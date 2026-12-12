"""Pack a block box-and-sum QP for the v09c block route.

The QP is  min 1/2 x'Hx + q'x  s.t.  lo <= x <= hi,  1'x_B = c_B  per block,
solved by the projected-gradient recurrence x+ = P_X(x - step (Hx + q)) that
the library's single-shot block projector runs. The kernel runs
x+ = P_X(x - k0 (A x + b)). With A = alpha H, b = alpha q, k0 = step / alpha
the two recurrences are the same map in real arithmetic for every alpha > 0.

alpha only moves where the fixed-point grid sits: A x and b are stored in the
state format (range [-128, 128), resolution 2^-24), so the gradient is
resolved to about 2^-24 / alpha in the problem's units. The adapter takes the
largest alpha that keeps every |A_ij|, every |b_i| and every bound on
|(A x)_i| over the box below `margin * 128`. The bound on |(A x)_i| is
sum_j |A_ij| max(|lo_j|, |hi_j|), valid for every x in the box. Coordinates
outside every block are not bounded by the box, so a problem with free
coordinates must pass `x_bound` (a bound on |x| along the trajectory).

The variables themselves are not rescaled: x, lo, hi and x0 must already lie
in [-128, 128). Block totals may exceed that range (they are held in the
accumulator). k0 is quantized by the kernel to 2^-24; that changes the step
and therefore the convergence rate, not the fixed point of the recurrence.
"""

from __future__ import annotations

import math

import numpy as np

from . import block_bundle as bb

STATE_LIMIT = 128.0
LSB = 2.0 ** -24


def choose_alpha(H, q, lo, hi, x_bound=None, margin=0.9):
    H = np.asarray(H, float)
    q = np.asarray(q, float)
    xmax = np.maximum(np.abs(np.asarray(lo, float)), np.abs(np.asarray(hi, float)))
    if x_bound is not None:
        xmax = np.maximum(xmax, float(x_bound))
    limits = []
    a_max = float(np.max(np.abs(H)))
    if a_max > 0:
        limits.append(margin * STATE_LIMIT / a_max)
    q_max = float(np.max(np.abs(q)))
    if q_max > 0:
        limits.append(margin * STATE_LIMIT / q_max)
    ax_max = float(np.max(np.abs(H) @ xmax))
    if ax_max > 0:
        limits.append(margin * STATE_LIMIT / ax_max)
    if not limits:
        return 1.0
    return min(limits)


def pack_block_qp(path, H, q, sizes, lo, hi, total, x0, step, iters,
                  has_sum=None, x_bound=None, margin=0.9):
    """Write an MSRPBK1 bundle and return the scaling record."""
    H = np.asarray(H, float)
    q = np.asarray(q, float)
    n = H.shape[0]
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    x0 = np.asarray(x0, float)
    covered = int(sum(int(s) for s in sizes))
    if covered < n and x_bound is None:
        raise ValueError("free coordinates past the last block need x_bound")
    for name, v in (("lo", lo), ("hi", hi), ("x0", x0)):
        if np.any(v < -STATE_LIMIT) or np.any(v >= STATE_LIMIT):
            raise ValueError(f"{name} outside the state range [-128, 128)")
    if not (step > 0 and math.isfinite(step)):
        raise ValueError("step must be positive and finite")
    alpha = choose_alpha(H, q, lo, hi, x_bound, margin)
    A = alpha * H
    b = alpha * q
    k0 = step / alpha
    k0_quanta = int(round(k0 / LSB))
    if k0_quanta < 1 or k0 >= STATE_LIMIT:
        raise ValueError(f"k0 = {k0:g} is not representable in the state format")
    bb.write_block_bundle(path, A, b, x0, k0, int(iters), sizes, lo, hi, total,
                          has_sum)
    return {
        "alpha": alpha,
        "k0": k0,
        "k0_quanta": k0_quanta,
        "k0_relative_quantization": abs(k0_quanta * LSB - k0) / k0,
        "gradient_resolution": LSB / alpha,
        "max_abs_A": float(np.max(np.abs(A))),
        "max_abs_b": float(np.max(np.abs(b))),
        "margin": margin,
        "step": float(step),
        "iters": int(iters),
    }
