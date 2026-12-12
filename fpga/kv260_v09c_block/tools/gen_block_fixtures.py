#!/usr/bin/env python3
"""Deterministic MSRPBK1 fixture family for the v09c block route.

Usage: gen_block_fixtures.py OUTDIR

Writes valid bundles `ok_*.bin` and deliberately invalid ones `invalid_*.bin`.
Every valid bundle is checked with the model's README-rule validator before it
is written.  All randomness is seeded from the fixture name.
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "board"))
import block_bundle as bb  # noqa: E402
import int_model as im  # noqa: E402

KS = (1, 2, 50, 500, 2000)
NS = (1, 4, 7, 16, 33, 64, 128)
U = 2.0 ** -24


def rng_for(name):
    return np.random.default_rng(zlib.crc32(name.encode()) & 0xFFFFFFFF)


def spd(rng, n, lo=0.2, hi=3.0):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    if n > 1:
        ev[0], ev[-1] = lo, hi
    A = (q * ev) @ q.T
    A = (A + A.T) / 2
    return A, float(np.linalg.eigvalsh(A).max())


def dt_val(v):
    return im.to_dt(v) / float(1 << 24)  # exact double


def rand_blocks(rng, n, cover=0.85, maxlen=8):
    sizes, p = [], 0
    target = max(1, int(round(cover * n)))
    while p < target and len(sizes) < 128:
        L = int(rng.integers(1, maxlen + 1))
        L = min(L, n - p)
        if L < 1:
            break
        sizes.append(L)
        p += L
    return sizes


def rand_bounds(rng, n, base=(-60.0, 20.0), width=(0.0, 80.0), pt=0.1, quant=True):
    lo = rng.uniform(*base, n)
    hi = lo + rng.uniform(*width, n)
    if quant:  # half the time snap to the dt grid, half keep raw doubles
        m = rng.random(n) < 0.5
        lo = np.where(m, np.round(lo / U) * U, lo)
        hi = np.where(m, np.round(hi / U) * U, hi)
    eq = rng.random(n) < pt
    hi = np.where(eq, lo, hi)
    return np.clip(lo, -127.5, 127.5), np.clip(hi, -127.5, 127.5)


def totals_for(rng, sizes, has_sum, lo, hi, mode="interior", c_grid=None):
    """Valid per-block totals (as doubles) using the converted bounds."""
    tot, p = [], 0
    for L, hs in zip(sizes, has_sum):
        sl = sum(im.to_dt(v) for v in lo[p:p + L]) / float(1 << 24)
        sh = sum(im.to_dt(v) for v in hi[p:p + L]) / float(1 << 24)
        if not hs:
            tot.append(0.0)
        elif mode == "lo":
            tot.append(sl)
        elif mode == "hi":
            tot.append(sh)
        else:
            f = rng.uniform(0.02, 0.98) if mode == "interior" else rng.choice(
                [0.0, 1.0, 0.5, rng.uniform(0, 1)])
            c = sl + f * (sh - sl)
            if c_grid:  # land on a coarse grid (2^-25 multiples) to provoke ties
                c = np.floor(c / c_grid) * c_grid
                c = min(max(c, sl), sh)
            tot.append(float(c))
        p += L
    return np.asarray(tot)


class Set:
    def __init__(self, outdir):
        self.out = Path(outdir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.names = []

    def add(self, name, A, b, x0, k0, K, sizes, lo, hi, total, has_sum=None):
        b = np.clip(b, -127.0, 127.0)
        path = self.out / f"ok_{name}.bin"
        bb.write_block_bundle(path, A, b, x0, k0, K, sizes, lo, hi, total, has_sum)
        bd = bb.read_block_bundle(path)
        assert im.validate(bd) == 0, f"fixture {name} is not valid per README"
        self.names.append(name)
        return path


def random_case(S, n, K, idx):
    name = f"rand_n{n}_K{K}"
    rng = rng_for(name)
    A, lmax = spd(rng, n)
    k0 = 0.5 / lmax
    sizes = rand_blocks(rng, n, cover=1.0 if idx % 3 else 0.8)
    nb = len(sizes)
    hs = list(rng.random(nb) < 0.75)
    regime = idx % 4  # 0 interior, 1 far outside, 2 mixed, 3 near state range
    if regime == 3:
        lo, hi = rand_bounds(rng, n, base=(-120.0, -20.0), width=(10.0, 140.0), pt=0.05)
        x0 = rng.uniform(-100, 100, n)
    else:
        lo, hi = rand_bounds(rng, n)
        x0 = rng.uniform(lo.min(), hi.max(), n)
    if regime == 0:
        xt = rng.uniform(lo, np.maximum(hi, lo + 1e-9))
    elif regime == 1:
        xt = np.where(rng.random(n) < 0.5, lo - 40, hi + 40) + rng.uniform(-5, 5, n)
    elif regime == 2:
        xt = np.where(rng.random(n) < 0.5, rng.uniform(lo, hi + 1e-9),
                      np.where(rng.random(n) < 0.5, lo - 25, hi + 25))
    else:
        xt = rng.uniform(-110, 110, n)
    b = -(A @ xt)
    tot = totals_for(rng, sizes, hs, lo, hi, mode="interior" if idx % 2 else "edge",
                     c_grid=2.0 ** -25 if idx % 5 == 0 else None)
    S.add(name, A, b, x0, k0, K, sizes, lo, hi, tot, hs)


def main(outdir):
    S = Set(outdir)

    # (a) counterexample
    S.add("counterexample", np.eye(4), -np.array([64.0, -5.0, 9.0, 10.0]),
          np.full(4, 19.5), 1.0, 3, [4], np.full(4, 5.0), np.full(4, 60.0),
          [78.0])

    # (b)+(c)+(d)+(g)+(h)+(i) random SPD family; every (n, K) pair once
    idx = 0
    for n in NS:
        for K in KS:
            random_case(S, n, K, idx)
            idx += 1

    # (c) all block lengths 1..8, sums on/off, free trailing coordinates
    for L in range(1, 9):
        for hsv in (True, False):
            name = f"len{L}_{'sum' if hsv else 'nosum'}"
            rng = rng_for(name)
            n = 24 + L
            A, lmax = spd(rng, n)
            sizes = [L] * 3 + [1, 2]
            hs = [hsv, True, hsv, False, True]
            lo, hi = rand_bounds(rng, n)
            x0 = rng.uniform(-30, 30, n)
            b = -(A @ rng.uniform(-60, 60, n))
            tot = totals_for(rng, sizes, hs, lo, hi)
            S.add(name, A, b, x0, 0.5 / lmax, 20, sizes, lo, hi, tot, hs)
    # mixed 1..8 in one problem, tail free
    rng = rng_for("mixed18")
    n = 50
    sizes = [1, 2, 3, 4, 5, 6, 7, 8, 1, 8, 2, 3]
    hs = [True, False, True, True, False, True, True, False, True, True, False, True]
    A, lmax = spd(rng, n)
    lo, hi = rand_bounds(rng, n, pt=0.15)
    tot = totals_for(rng, sizes, hs, lo, hi)
    S.add("mixed_1to8", A, -(A @ rng.uniform(-50, 50, n)), rng.uniform(-30, 30, n),
          0.5 / lmax, 200, sizes, lo, hi, tot, hs)

    # (d) heterogeneous / negative bounds, lo == hi on some coordinates
    for j in range(3):
        name = f"hetero{j}"
        rng = rng_for(name)
        n = 16
        A, lmax = spd(rng, n)
        sizes = [4, 4, 3, 5]
        lo = rng.uniform(-90, -10, n)
        hi = lo + rng.uniform(0, 30, n)
        pin = rng.random(n) < 0.3
        hi = np.where(pin, lo, hi)
        hs = [True, True, True, True]
        tot = totals_for(rng, sizes, hs, lo, hi)
        S.add(name, A, -(A @ rng.uniform(-80, 20, n)), rng.uniform(-60, -5, n),
              0.5 / lmax, 100, sizes, lo, hi, tot, hs)
    # fully pinned block (lo == hi everywhere)
    rng = rng_for("pinned")
    n = 8
    A, lmax = spd(rng, n)
    lo = rng.uniform(-20, 20, n)
    S.add("pinned_block", A, -(A @ rng.uniform(-40, 40, n)), rng.uniform(-10, 10, n),
          0.5 / lmax, 30, [8], lo, lo.copy(),
          [sum(dt_val(v) for v in lo)], [True])

    # (e) totals exactly at sum(lo) and at sum(hi)
    for mode in ("lo", "hi"):
        for n, K in ((8, 5), (33, 50)):
            name = f"total_at_{mode}_n{n}"
            rng = rng_for(name)
            A, lmax = spd(rng, n)
            sizes = rand_blocks(rng, n, cover=1.0)
            hs = [True] * len(sizes)
            lo, hi = rand_bounds(rng, n, pt=0.1)
            tot = totals_for(rng, sizes, hs, lo, hi, mode=mode)
            S.add(name, A, -(A @ rng.uniform(-60, 60, n)), rng.uniform(-30, 30, n),
                  0.5 / lmax, K, sizes, lo, hi, tot, hs)

    # (f) duplicate breakpoints: equal y, equal bounds, y-hi == y'-lo coincidences
    for d in range(4):
        name = f"dup{d}"
        rng = rng_for(name)
        n = 8
        A = np.zeros((n, n)) if d % 2 == 0 else np.eye(n) * 0.5
        x0 = np.full(n, 12.0) if d < 2 else np.array([10, 20, 10, 20, 0, 10, 20, 0.0])
        lo = np.zeros(n) if d != 3 else np.array([0, 0, 5, 5, 0, 0, 0, 5.0])
        hi = np.full(n, 10.0) if d != 3 else np.array([10, 10, 15, 15, 10, 10, 10, 15.0])
        b = np.zeros(n)
        sizes = [4, 4] if d != 3 else [2, 2, 4]
        hs = [True] * len(sizes)
        c0 = {0: [20.0, 17.5], 1: [32.0, 8.0], 2: [20.0, 17.0], 3: [10.0, 15.0, 30.0]}[d]
        S.add(name, A, b, x0, 0.5, 4, sizes, lo, hi, c0, hs)
    # pure projection (A = 0), x0 on the dt grid, totals on 2^-25 grid: tie-prone
    for j in range(6):
        name = f"proj_only{j}"
        rng = rng_for(name)
        n = 40
        sizes = rand_blocks(rng, n, cover=1.0, maxlen=8)
        hs = list(rng.random(len(sizes)) < 0.85)
        lo, hi = rand_bounds(rng, n, pt=0.1)
        lo, hi = np.round(lo / U) * U, np.round(hi / U) * U
        x0 = np.round(rng.uniform(-80, 80, n) / U) * U
        tot = totals_for(rng, sizes, hs, lo, hi, mode="interior" if j % 2 else "edge",
                         c_grid=2.0 ** -25)
        S.add(name, np.zeros((n, n)), np.zeros(n), x0, 0.5, 3, sizes, lo, hi, tot, hs)
    # many length-1 / length-8 blocks at n = 128
    rng = rng_for("n128_len1")
    n = 128
    A, lmax = spd(rng, n)
    lo, hi = rand_bounds(rng, n, pt=0.2)
    hs = list(rng.random(n) < 0.5)
    sizes = [1] * n
    tot = totals_for(rng, sizes, hs, lo, hi)
    S.add("n128_len1", A, -(A @ rng.uniform(-60, 60, n)), rng.uniform(-30, 30, n),
          0.5 / lmax, 50, sizes, lo, hi, tot, hs)
    rng = rng_for("n128_len8")
    sizes = [8] * 16
    hs = [True] * 16
    lo, hi = rand_bounds(rng, n, pt=0.05)
    tot = totals_for(rng, sizes, hs, lo, hi)
    S.add("n128_len8", A, -(A @ rng.uniform(-60, 60, n)), rng.uniform(-30, 30, n),
          0.5 / lmax, 50, sizes, lo, hi, tot, hs)

    # (h) total above 128 and values near the state range
    A = np.eye(6) * 0.5
    S.add("total290", A, -(A @ np.array([70, 65, 80, 90, 61, 99.0])),
          np.full(6, 50.0), 1.0, 5, [6], np.full(6, -60.0), np.full(6, 60.0), [290.0])
    rng = rng_for("nearrange")
    n = 8
    A, lmax = spd(rng, n, 0.5, 2.0)
    lo = np.full(n, -127.0)
    hi = np.full(n, 127.0)
    S.add("nearrange", A, -(A @ rng.uniform(-125, 125, n)), rng.uniform(-100, 100, n),
          0.5 / lmax, 100, [4, 4], lo, hi, [400.0, -300.0], [True, True])
    # |A| large and x large: provokes Hessian partial / dt saturation
    A = np.full((8, 8), 20.0) + np.eye(8) * 5.0
    S.add("hess_saturate", A, np.zeros(8), np.full(8, 90.0), 0.001, 10, [8],
          np.full(8, -127.0), np.full(8, 127.0), [100.0])

    # Hessian ties: A entries are odd multiples of 2^-9, so a_raw * x_raw is
    # congruent to 2^15 mod 2^16 whenever x_raw is odd (exact half-ulp ties at
    # the 48 -> 32 fraction-bit rounding of every partial add).
    for n, K in ((16, 40), (33, 40), (64, 20)):
        name = f"hess_ties_n{n}"
        rng = rng_for(name)
        M = (2 * rng.integers(-30, 31, (n, n)) + 1) * 2.0 ** -9
        A = np.tril(M) + np.tril(M, -1).T
        A += np.diag(np.full(n, float(np.abs(A).sum(1).max()) + 0.5))
        A = np.round(A * 512) / 512
        lmax = float(np.linalg.eigvalsh(A).max())
        sizes = rand_blocks(rng, n, cover=1.0)
        hs = [True] * len(sizes)
        lo, hi = rand_bounds(rng, n, base=(-30.0, 0.0), width=(5.0, 60.0), pt=0.0)
        x0 = np.round(rng.uniform(-20, 20, n) / U) * U + U
        tot = totals_for(rng, sizes, hs, lo, hi)
        S.add(name, A, -(A @ rng.uniform(-20, 20, n)), x0, 0.25 / lmax, K,
              sizes, lo, hi, tot, hs)

    # invalid bundles (native must exit non-zero with mailbox error 8)
    inv = []
    rng = rng_for("invalid")
    n = 8
    A = np.eye(n)
    z = np.zeros(n)

    def base(name, **kw):
        a = dict(sizes=[4, 4], lo=np.full(n, 0.0), hi=np.full(n, 10.0),
                 total=[20.0, 20.0], has_sum=[True, True])
        a.update(kw)
        p = S.out / f"invalid_{name}.bin"
        bb.write_block_bundle(p, A, z, z + 5.0, 0.5, 3, a["sizes"], a["lo"], a["hi"],
                              a["total"], a["has_sum"])
        return p

    def patch_word(p, k, val):
        raw = bytearray(p.read_bytes())
        nb = int.from_bytes(raw[16:20], "little")
        off = len(raw) - 4 * nb + 4 * k
        raw[off:off + 4] = int(val).to_bytes(4, "little")
        p.write_bytes(bytes(raw))

    p = base("badword")
    patch_word(p, 1, 4 | 0x100 | 0x20000)  # stray high bit
    inv.append(p)
    p = base("total_out", total=[41.0, 20.0])  # sum hi of block 0 is 40
    inv.append(p)
    lo = np.full(n, 0.0)
    lo[2] = 11.0  # lo > hi
    p = base("lo_gt_hi", lo=lo)
    inv.append(p)
    p = base("past_n")
    patch_word(p, 1, 5 | 0x100)  # 4 + 5 > 8
    inv.append(p)
    for p in inv:
        bd = bb.read_block_bundle(p)
        assert im.validate(bd) == 8, p
    return S


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    S = main(sys.argv[1])
    print(f"wrote {len(S.names)} valid + 4 invalid bundles to {sys.argv[1]}")
