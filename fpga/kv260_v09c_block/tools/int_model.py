"""Independent bit-exact integer model of the v09c block route.

Written from fpga/kv260_v09c_block/README.md (ABI, Arithmetic, Bundles) only.
No floats in the recurrence: every binary64 input is decomposed exactly
(fractions.Fraction) and rounded once, to nearest-even, at its format.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "board"))
import block_bundle  # noqa: E402

DT_FRAC, DT_BITS = 24, 32       # ap_fixed<32,8>
ACC_FRAC, ACC_BITS = 32, 48     # ap_fixed<48,16>
DT_MIN, DT_MAX = -(1 << 31), (1 << 31) - 1
ACC_MIN, ACC_MAX = -(1 << 47), (1 << 47) - 1
M64 = (1 << 64) - 1
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
NONE_IDX = M64  # UINT64_MAX

ERR_BAD_BLOCKS = 8


def to_fixed(x, frac, lo, hi):
    """binary64 -> raw int at `frac` fraction bits, RNE, saturating to [lo, hi]."""
    x = float(x)
    if math.isnan(x):
        raise ValueError("NaN")
    if math.isinf(x):
        return hi if x > 0 else lo
    r = round(Fraction(x) * (1 << frac))  # Fraction.__round__ is ties-to-even
    return max(lo, min(hi, r))


def to_dt(x):
    return to_fixed(x, DT_FRAC, DT_MIN, DT_MAX)


def to_acc(x):
    return to_fixed(x, ACC_FRAC, ACC_MIN, ACC_MAX)


def rne_shift(v, s):
    """Round the integer v / 2^s to nearest, ties to even (Python ints)."""
    q = v >> s
    rem = v - (q << s)
    half = 1 << (s - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return q


def sat(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# ---------------------------------------------------------------- validation
def validate(bd):
    """Return 0 or ERR_BAD_BLOCKS (8) per the README block-route rules
    (dimension errors, code 2, are not modelled)."""
    n, nb = bd["n"], bd["n_blocks"]
    if not 1 <= nb <= 128:
        return ERR_BAD_BLOCKS
    pos = 0
    for w in bd["words"]:
        w = int(w)
        L = w & 0xF
        if w & ~(0xF | 0x100) or not 1 <= L <= 8:
            return ERR_BAD_BLOCKS
        pos += L
    if pos > n:
        return ERR_BAD_BLOCKS
    for arr in (bd["lo"], bd["hi"]):
        for v in arr:
            v = float(v)
            if math.isnan(v) or not -128.0 <= v < 128.0:
                return ERR_BAD_BLOCKS
    lo = [to_dt(v) for v in bd["lo"]]
    hi = [to_dt(v) for v in bd["hi"]]
    if any(a > b for a, b in zip(lo, hi)):
        return ERR_BAD_BLOCKS
    p = 0
    for k, w in enumerate(bd["words"]):
        L = int(w) & 0xF
        c = float(bd["total"][k])
        if math.isnan(c) or not -32768.0 <= c < 32768.0:
            return ERR_BAD_BLOCKS
        if int(w) & 0x100:
            c32 = to_acc(c)
            if not (sum(lo[p:p + L]) << 8) <= c32 <= (sum(hi[p:p + L]) << 8):
                return ERR_BAD_BLOCKS
        p += L
    return 0


# ----------------------------------------------------------------- Hessian
def _part_add(part, prod):
    """part (32 frac) += prod (48 frac, exact); round the exact sum to 32 frac
    (ties-to-even), saturate to 48-bit.  prod = ph*2^16 + pl keeps int64 safe."""
    ph = prod >> 16
    pl = prod & 0xFFFF
    base = part + ph
    up = (pl > 32768) | ((pl == 32768) & ((base & 1) == 1))
    return np.clip(base + up, ACC_MIN, ACC_MAX)


def _hessian(A3, x3, n):
    prod = A3 * x3[None, :, :]                      # (n, G, 8) exact, 48 frac
    lo = np.zeros(prod.shape[:2], dtype=np.int64)
    hi = np.zeros_like(lo)
    for c in range(4):
        lo = _part_add(lo, prod[:, :, c])
        hi = _part_add(hi, prod[:, :, 4 + c])
    acc = np.zeros(n, dtype=np.int64)
    for g in range(lo.shape[1]):
        acc = np.clip(acc + lo[:, g], ACC_MIN, ACC_MAX)
        acc = np.clip(acc + hi[:, g], ACC_MIN, ACC_MAX)
    q = acc >> 8
    rem = acc & 0xFF
    q = q + ((rem > 128) | ((rem == 128) & ((q & 1) == 1)))
    return np.clip(q, DT_MIN, DT_MAX)               # Ax raw, 24 frac


# -------------------------------------------------------------- projection
def project_block(y, lo, hi, c32, has_sum):
    """y, lo, hi: lists of dt raw ints; c32: acc raw int.  Returns
    (out list, tau (acc raw), n_lower, n_upper)."""
    L = len(y)
    if not has_sum:
        tau = 0
    else:
        y32 = [v << 8 for v in y]
        l32 = [v << 8 for v in lo]
        h32 = [v << 8 for v in hi]

        def phi(t):
            return sum(min(max(y32[u] - t, l32[u]), h32[u]) for u in range(L))

        bps = sorted({y32[u] - h32[u] for u in range(L)} |
                     {y32[u] - l32[u] for u in range(L)})
        ta = None
        for t in reversed(bps):
            pt = phi(t)
            if pt >= c32:
                ta, pta = t, pt
                break
        assert ta is not None
        if pta == c32:
            tau = ta
        else:
            tb = min(t for t in bps if t > ta)
            k = sum(1 for u in range(L)
                    if y32[u] - h32[u] <= ta and y32[u] - l32[u] >= tb)
            assert k >= 1
            tau = ta + (pta - c32) // k
    out, nl, nu = [], 0, 0
    for u in range(L):
        v = (y[u] << 8) - tau
        if v < (lo[u] << 8):
            out.append(lo[u])
            nl += 1
        elif v > (hi[u] << 8):
            out.append(hi[u])
            nu += 1
        else:
            out.append(sat(rne_shift(v, 8), DT_MIN, DT_MAX))
    return out, tau, nl, nu


def run_model(bd, iters=None, outer_base=0):
    """Run the block route.  Returns dict(x_raw=list[int], tel=list of 13
    entries, tel[0] unused (None), tel[1..12] as the README defines)."""
    n = bd["n"]
    K = int(bd["iters"] if iters is None else iters)
    G = (n + 7) // 8
    npad = G * 8
    Araw = np.zeros((n, npad), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            Araw[i, j] = to_dt(bd["A"][i, j])
    A3 = Araw.reshape(n, G, 8)
    b = [to_dt(v) for v in bd["b"]]
    x = [to_dt(v) for v in bd["x0"]]
    lo = [to_dt(v) for v in bd["lo"]]
    hi = [to_dt(v) for v in bd["hi"]]
    k0 = to_dt(bd["k0"])
    totals = [to_acc(v) for v in bd["total"]]
    blocks, p = [], 0
    for k, w in enumerate(bd["words"]):
        L = int(w) & 0xF
        blocks.append((p, L, bool(int(w) & 0x100), totals[k]))
        p += L

    moved = sum_moved = nlow = nup = 0
    digest = FNV_OFFSET
    first = last = NONE_IDX
    xbuf = np.zeros(npad, dtype=np.int64)
    for it in range(K):
        outer = it + outer_base
        xbuf[:n] = x
        Ax = _hessian(A3, xbuf.reshape(G, 8), n).tolist()
        y = []
        for i in range(n):
            s = (Ax[i] << 8) + (b[i] << 8)                 # acc_t(Ax)+acc_t(b)
            pr = (k0 << 8) * s                             # 64 fraction bits
            d = (x[i] << 40) - pr                          # 64 fraction bits
            d32 = sat(rne_shift(d, 32), ACC_MIN, ACC_MAX)  # to acc_t
            y.append(sat(rne_shift(d32, 8), DT_MIN, DT_MAX))  # to dt
        xn = list(y)                                       # free coordinates
        for k, (p0, L, hs, c32) in enumerate(blocks):
            yb = y[p0:p0 + L]
            out, tau, nl, nu = project_block(yb, lo[p0:p0 + L], hi[p0:p0 + L],
                                             c32, hs)
            nlow += nl
            nup += nu
            xn[p0:p0 + L] = out
            if out != yb:
                moved += 1
                sum_moved += hs
                if first == NONE_IDX:
                    first = k
                last = k
                for w in (outer, k, tau & M64):
                    digest = ((digest ^ ((w + 1) & M64)) * FNV_PRIME) & M64
        x = xn
    tel = [None, 0, K, K, 1, moved, sum_moved, nlow, nup, 0, digest, first, last]
    return dict(x_raw=x, tel=tel)


if __name__ == "__main__":
    bd = block_bundle.read_block_bundle(sys.argv[1])
    r = run_model(bd, int(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(r["x_raw"], r["tel"][1:])
