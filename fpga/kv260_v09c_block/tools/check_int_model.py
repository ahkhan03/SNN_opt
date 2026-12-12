#!/usr/bin/env python3
"""Gate 1: native v09c block route vs the independent integer model.

Usage: check_int_model.py [--native PATH] [--fixtures DIR] [--jobs N]
                          [--only SUBSTR] [--iters K] [--outer-base B]

Generates the fixture family into DIR (default: a fresh temp dir) unless DIR
already holds bundles, runs the native one-shot on every valid fixture and
--persistent on every third, runs the model, and compares raw state words and
telemetry words 1..12.  Also asserts box, sum and counterexample properties
on the native output, and that the 4 invalid bundles exit non-zero with
mailbox error 8.  Prints one line per cell and `GATE1 cells=N failures=F`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "board"))
import block_bundle as bb  # noqa: E402
import gen_block_fixtures as gen  # noqa: E402
import int_model as im  # noqa: E402

DEFAULT_NATIVE = str(HERE.parent / "build" / "work" / "native" / "native_fixed_v09c")


def run_native(native, bundle, out, persistent):
    cmd = [native, str(bundle), str(out)] + (["--persistent"] if persistent else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def model_job(args):
    path, iters, outer_base = args
    t = time.time()
    bd = bb.read_block_bundle(path)
    r = im.run_model(bd, iters, outer_base)
    return path, r, time.time() - t


def properties(bd, x_raw, ran_iters):
    """Box, sum-block and counterexample assertions on a native final state."""
    errs = []
    lo = [im.to_dt(v) for v in bd["lo"]]
    hi = [im.to_dt(v) for v in bd["hi"]]
    p = 0
    for k, (L, hs) in enumerate(zip(bd["sizes"], bd["has_sum"])):
        for u in range(p, p + L):
            if not lo[u] <= x_raw[u] <= hi[u]:
                errs.append(f"box: x[{u}]={x_raw[u]} outside [{lo[u]},{hi[u]}]")
        if hs and ran_iters:
            c = Fraction(im.to_acc(bd["total"][k]), 1 << 32)
            s = Fraction(sum(int(v) for v in x_raw[p:p + L]), 1 << 24)
            bound = L * Fraction(1, 1 << 25) + L * Fraction(1, 1 << 32)
            if abs(s - c) > bound:
                errs.append(f"sum: block {k} |{float(s)}-{float(c)}| > {float(bound)}")
        p += L
    return errs


def compare(x_native, tel_native, model, nwords=13):
    diffs = []
    xm = model["x_raw"]
    for i, (a, b) in enumerate(zip(x_native, xm)):
        if int(a) != int(b):
            diffs.append(f"x[{i}] native={int(a)} model={int(b)}")
    for w in range(1, nwords):
        if int(tel_native[w]) != int(model["tel"][w]):
            diffs.append(f"tel[{w}] native={int(tel_native[w])} model={int(model['tel'][w])}")
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", default=DEFAULT_NATIVE)
    ap.add_argument("--fixtures")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--outer-base", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    fx = Path(a.fixtures) if a.fixtures else Path(tempfile.mkdtemp(prefix="v09c_fx_"))
    if not list(fx.glob("ok_*.bin")):
        gen.main(fx)
    work = Path(tempfile.mkdtemp(prefix="v09c_out_"))
    oks = sorted(p for p in fx.glob("ok_*.bin") if a.only in p.name)
    invalid = sorted(fx.glob("invalid_*.bin")) if not a.only else []

    # model runs in parallel, largest first
    jobs = sorted(oks, key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {p: ex.submit(model_job, (p, a.iters, a.outer_base)) for p in jobs}
        cells = fails = 0
        for i, p in enumerate(oks):
            name = p.stem
            bd = bb.read_block_bundle(p)
            iters = a.iters if a.iters is not None else bd["iters"]
            if a.iters is not None:  # native has no iteration override: rewrite
                q = work / f"{name}_it{a.iters}.bin"
                bb.write_block_bundle(q, bd["A"], bd["b"], bd["x0"], bd["k0"], a.iters,
                                      bd["sizes"], bd["lo"], bd["hi"], bd["total"],
                                      bd["has_sum"])
                src = q
            else:
                src = p
            _, model, mt = futs[p].result()
            modes = [False] + ([True] if i % 3 == 0 else [])
            for pers in modes:
                cells += 1
                out = work / f"{name}_{int(pers)}.out"
                rc, so, se = run_native(a.native, src, out, pers)
                tag = f"{name}{' [persistent]' if pers else ''}"
                if rc != 0 or not out.exists():
                    fails += 1
                    print(f"FAIL {tag}: native rc={rc} {so} {se}")
                    continue
                o = bb.read_native_output(out)
                errs = compare(o["x_raw"], o["telemetry"], model)
                errs += properties(bd, o["x_raw"], iters)
                je = json.loads(so).get("error") if so.startswith("{") else None
                if je != 0:
                    errs.append(f"native JSON error {je}")
                # one-shot: mailbox word 1 is the error word.  Under --persistent
                # the native leaves 6 there (protocol state, JSON error is 0), so it
                # is only checked for the one-shot launch.
                if not pers and o["mailbox"][1] != 0:
                    errs.append(f"mailbox error {o['mailbox'][1]}")
                if name == "ok_counterexample":
                    want = [int(round(v * (1 << 24))) for v in (60, 5, 6, 7)]
                    if [int(v) for v in o["x_raw"]] != want:
                        errs.append(f"counterexample is {list(o['x_raw'])}, want {want}")
                if errs:
                    fails += 1
                    print(f"FAIL {tag} (n={bd['n']} K={iters}, model {mt:.1f}s): "
                          + "; ".join(errs[:6]) + (" ..." if len(errs) > 6 else ""))
                else:
                    print(f"ok   {tag} (n={bd['n']} K={iters}, model {mt:.1f}s)")

    for p in invalid:
        cells += 1
        out = work / f"{p.stem}.out"
        rc, so, se = run_native(a.native, p, out, False)
        err = None
        if out.exists():
            err = int(bb.read_native_output(out)["mailbox"][1])
        je = json.loads(so).get("error") if so.startswith("{") else None
        if rc != 0 and err == 8 and je in (8, None):
            print(f"ok   {p.stem} (rc={rc}, mailbox error {err}, JSON error {je})")
        else:
            fails += 1
            print(f"FAIL {p.stem}: rc={rc} mailbox error={err} {so} {se}")

    print(f"GATE1 cells={cells} failures={fails}  ({time.time() - t0:.0f}s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
