"""MSRPBK1 block-route bundles for snn_qp_v09c (layout: ../../README.md, Bundles)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MAGIC = b"MSRPBK1\0"
VERSION = 1
LEN_MASK = 0xF
HAS_SUM = 0x100
MAX_LEN = 8
MAX_BLOCKS = 128
MAX_N = 128


def block_words(sizes, has_sum=None):
    """Block table words from block lengths (and per-block sum flags, default all True)."""
    sizes = [int(s) for s in sizes]
    if has_sum is None:
        has_sum = [True] * len(sizes)
    if len(has_sum) != len(sizes):
        raise ValueError("has_sum must have one flag per block")
    words = []
    for size, flag in zip(sizes, has_sum):
        if not 1 <= size <= MAX_LEN:
            raise ValueError(f"block length {size} outside 1..{MAX_LEN}")
        words.append(size | (HAS_SUM if flag else 0))
    return np.asarray(words, dtype="<u4")


def write_block_bundle(path, A, b, x0, k0, iters, sizes, lo, hi, total,
                       has_sum=None):
    """Write one block-route problem: x+ = P_X(x - k0 (A x + b)) for iters steps.

    sizes: block lengths, contiguous from coordinate 0 (coordinates past
    sum(sizes) are free). lo, hi: per-coordinate bounds (length n). total:
    per-block sums (length n_blocks; ignored for a block without a sum).
    Values are the kernel's units: scaling is the caller's job.
    """
    A = np.ascontiguousarray(A, dtype="<f8")
    n = A.shape[0]
    if A.shape != (n, n) or not 1 <= n <= MAX_N:
        raise ValueError(f"A must be square with 1 <= n <= {MAX_N}")
    words = block_words(sizes, has_sum)
    nb = len(words)
    if not 1 <= nb <= MAX_BLOCKS:
        raise ValueError(f"n_blocks {nb} outside 1..{MAX_BLOCKS}")
    if int(sum(int(s) for s in sizes)) > n:
        raise ValueError("blocks run past n")
    vecs = {}
    for name, value, length in (("b", b, n), ("x0", x0, n), ("lo", lo, n),
                                ("hi", hi, n), ("total", total, nb)):
        arr = np.ascontiguousarray(value, dtype="<f8").reshape(-1)
        if arr.shape != (length,):
            raise ValueError(f"{name} must have length {length}")
        vecs[name] = arr
    if not (isinstance(iters, (int, np.integer)) and iters > 0):
        raise ValueError("iters must be a positive integer")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", VERSION, n, nb, int(iters)))
        f.write(struct.pack("<d", float(k0)))
        f.write(A.tobytes())
        for name in ("b", "x0", "lo", "hi", "total"):
            f.write(vecs[name].tobytes())
        f.write(words.tobytes())


def read_block_bundle(path):
    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(f"{path}: not an MSRPBK1 bundle")
    version, n, nb, iters = struct.unpack_from("<4I", raw, 8)
    if version != VERSION:
        raise ValueError(f"{path}: unsupported version {version}")
    (k0,) = struct.unpack_from("<d", raw, 24)
    pos = 32
    count = n * n + 4 * n + nb
    arr = np.frombuffer(raw, dtype="<f8", count=count, offset=pos)
    pos += 8 * count
    words = np.frombuffer(raw, dtype="<u4", count=nb, offset=pos)
    if pos + 4 * nb != len(raw):
        raise ValueError(f"{path}: trailing or missing bytes")
    o = 0

    def take(k):
        nonlocal o
        v = arr[o:o + k].copy()
        o += k
        return v

    A = take(n * n).reshape(n, n)
    b, x0, lo, hi = take(n), take(n), take(n), take(n)
    total = take(nb)
    sizes = [int(w & LEN_MASK) for w in words]
    has_sum = [bool(w & HAS_SUM) for w in words]
    return dict(n=n, n_blocks=nb, iters=iters, k0=k0, A=A, b=b, x0=x0,
                lo=lo, hi=hi, total=total, sizes=sizes, has_sum=has_sum,
                words=words.copy())


def read_native_output(path):
    """Raw state words (int, 24 fraction bits), 16 telemetry words, 64 mailbox words."""
    raw = Path(path).read_bytes()
    magic, = struct.unpack_from("<Q", raw, 0)
    version, n, mb_words = struct.unpack_from("<3I", raw, 8)
    pos = 20
    x_raw = np.frombuffer(raw, dtype="<i8", count=n, offset=pos).copy()
    pos += 8 * n
    tel = np.frombuffer(raw, dtype="<u8", count=16, offset=pos).copy()
    pos += 8 * 16
    mb = np.frombuffer(raw, dtype="<u4", count=mb_words, offset=pos).copy()
    return dict(magic=magic, n=n, x_raw=x_raw, x=x_raw / float(1 << 24),
                telemetry=tel, mailbox=mb)
