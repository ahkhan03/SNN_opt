"""Gate 2: block-route accuracy of the fixed-point recurrence against the double solver.

Input: an NPZ of instances (object arrays, one entry per instance) with keys
H, q, sizes, lo, hi, c, x0, step, K, x_ref_K, x_conv, label. Each instance is
packed with block_adapter.pack_block_qp and run through the native oracle,
which is bit-exact with the board, for round(iters_scale * K) iterations.
The result is compared with:
  x_conv   the double solver's converged point. This is THE criterion
           (fixed-point equivalence): ||x - x_conv||_inf <= tol;
  x_ref_K  the double solver after K iterations (early stopping off). This is
           a trajectory diagnostic only: the kernel's quantized k0 changes the
           convergence rate, not the fixed point.
Feasibility is checked against the double bounds and totals.

Usage (from the repository root):
  python -m fpga.kv260_v09c_block.tools.gate2_accuracy FIXTURES.npz \
      --native PATH --work DIR --json-out OUT.json [--tol 1e-3] [--workers 4] \
      [--iters-scale 1.0]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .board import block_adapter, block_bundle

LSB = 2.0 ** -24


def run_one(i, inst, native, work, tol, iters_scale=1.0):
    sizes = [int(s) for s in inst["sizes"]]
    bundle = work / f"inst{i:04d}.bin"
    out = work / f"inst{i:04d}.out"
    iters = max(1, int(round(iters_scale * int(inst["K"]))))
    scaling = block_adapter.pack_block_qp(
        bundle, inst["H"], inst["q"], sizes, inst["lo"], inst["hi"], inst["c"],
        inst["x0"], float(inst["step"]), iters)
    proc = subprocess.run([str(native), str(bundle), str(out)],
                          capture_output=True, text=True)
    rec = {"index": i, "label": str(inst.get("label", "")), "n": len(inst["q"]),
           "n_blocks": len(sizes), "K": int(inst["K"]), "iters_run": iters,
           "scaling": scaling, "native_exit": proc.returncode}
    if proc.returncode != 0:
        rec["error"] = (proc.stderr or proc.stdout).strip()[-300:]
        rec["pass"] = False
        return rec
    o = block_bundle.read_native_output(out)
    x = o["x"]
    tel = o["telemetry"]
    lo = np.asarray(inst["lo"], float)
    hi = np.asarray(inst["hi"], float)
    c = np.asarray(inst["c"], float)
    off = np.r_[0, np.cumsum(sizes)].astype(int)
    sum_res = np.array([abs(x[off[k]:off[k + 1]].sum() - c[k]) for k in range(len(sizes))])
    # State rounding (half an LSB per coordinate), the 2^-32 floor step, and
    # the conversion of an off-grid total to 2^-32.
    sum_tol = np.array([s * LSB / 2 + (s + 1) * 2.0 ** -32 for s in sizes])
    box_viol = float(max(np.max(lo - x), np.max(x - hi), 0.0))
    err_K = float(np.max(np.abs(x - np.asarray(inst["x_ref_K"], float))))
    err_conv = float(np.max(np.abs(x - np.asarray(inst["x_conv"], float))))
    rec.update({
        "err_vs_conv": err_conv,
        "err_vs_ref_K": err_K,
        "box_violation": box_viol,
        "sum_residual_max": float(sum_res.max()),
        "sum_residual_ok": bool(np.all(sum_res <= sum_tol)),
        "range_flag": int(tel[15]),
        "status": int(tel[1]),
        "executed": int(tel[3]),
        "moved_blocks": int(tel[5]),
    })
    # Box: a bound off the 2^-24 grid is stored rounded to nearest, so the
    # result may sit up to half an LSB outside the double bound.
    rec["pass"] = bool(err_conv <= tol and box_viol <= LSB / 2 and rec["sum_residual_ok"]
                       and rec["range_flag"] == 0 and rec["status"] == 0
                       and rec["executed"] == iters)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fixtures")
    ap.add_argument("--native", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iters-scale", type=float, default=1.0)
    a = ap.parse_args(argv)
    data = np.load(a.fixtures, allow_pickle=True)
    keys = list(data.keys())
    count = len(data[keys[0]])
    if a.limit:
        count = min(count, a.limit)
    insts = [{k: data[k][i] for k in keys} for i in range(count)]
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        recs = list(pool.map(
            lambda t: run_one(t[0], t[1], Path(a.native), work, a.tol, a.iters_scale),
            enumerate(insts)))
    ok = [r for r in recs if r.get("native_exit") == 0]

    def stat(key, fn):
        vals = [r[key] for r in ok]
        return float(fn(vals)) if vals else None

    summary = {
        "fixtures": str(a.fixtures), "instances": len(recs), "tol_s": a.tol,
        "criterion": "err_vs_conv <= tol; box and sums hold; no range flag",
        "iters_scale": a.iters_scale,
        "passed": sum(r["pass"] for r in recs),
        "failed": [r["index"] for r in recs if not r["pass"]],
        "err_vs_conv_max": stat("err_vs_conv", np.max),
        "err_vs_conv_median": stat("err_vs_conv", np.median),
        "err_vs_ref_K_max": stat("err_vs_ref_K", np.max),
        "err_vs_ref_K_median": stat("err_vs_ref_K", np.median),
        "box_violation_max": stat("box_violation", np.max),
        "sum_residual_max": stat("sum_residual_max", np.max),
        "range_flags": sum(r.get("range_flag", 0) != 0 for r in ok),
    }
    Path(a.json_out).write_text(json.dumps({"summary": summary, "instances": recs}, indent=1))
    print(json.dumps(summary))
    return 0 if summary["passed"] == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
