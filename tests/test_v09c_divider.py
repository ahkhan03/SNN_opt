"""v09c block projector: the reciprocal-multiply divider is exact floor division.

The kernel computes floor(N / k) for 0 <= N < 2^47 and k in 1..8 by one
multiply and a shift (fpga/kv260_v09c_block/README.md, Block projection
step 4). This compiles the kernel source on x86 and checks that expression,
through a native-only probe, against integer division. Set ``HLS_INCLUDE`` to
a directory containing ``ap_fixed.h`` or the test skips.
"""

import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fpga" / "kv260_v09c_block" / "src"

DRIVER = r"""
#include <cstdio>
#include <cstdlib>
unsigned long long snn_qp_v09c_debug_divide(unsigned long long, int);
int main() {
    unsigned long long n; int d;
    while (std::scanf("%llu %d", &n, &d) == 2)
        std::printf("%llu\n", snn_qp_v09c_debug_divide(n, d));
    return 0;
}
"""


def _cases():
    rng = random.Random(20261212)
    top = (1 << 47) - 1
    cases = []
    for d in range(1, 9):
        for n in (0, 1, d - 1, d, d + 1, top, top - 1, top - d, 1 << 46,
                  (1 << 46) - 1):
            cases.append((n, d))
        for q in (1, 7, 1 << 20, (top // d) - 1, top // d):
            for r in (-1, 0, 1, d - 1):
                n = q * d + r
                if 0 <= n <= top:
                    cases.append((n, d))
        cases.extend((rng.randrange(top + 1), d) for _ in range(20000))
    return cases


def test_divider_is_floor_division(tmp_path):
    include = os.environ.get("HLS_INCLUDE", "")
    if not include or not (Path(include) / "ap_fixed.h").exists():
        pytest.skip("HLS_INCLUDE is unset or has no ap_fixed.h")
    if shutil.which("g++") is None:
        pytest.skip("g++ is absent")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER)
    binary = tmp_path / "divide"
    subprocess.run(
        ["g++", "-O1", "-std=c++17", "-w", f"-I{include}", f"-I{SRC}",
         str(driver), str(SRC / "snn_qp_v09c_kernel.cpp"), "-o", str(binary)],
        check=True)
    cases = _cases()
    feed = "".join(f"{n} {d}\n" for n, d in cases)
    out = subprocess.run([str(binary)], input=feed, capture_output=True,
                         text=True, check=True).stdout.split()
    assert len(out) == len(cases)
    bad = [(n, d, int(q)) for (n, d), q in zip(cases, out) if int(q) != n // d]
    assert not bad, bad[:5]
