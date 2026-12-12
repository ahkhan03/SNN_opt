# v09c block-projection qualification, 2026-12-13

Application and bitstream: `snn_qp_v09c_200m_bc1149dc74a2`. Source commit
`e89d6f9`, no working-tree changes. Framed kernel source sha256:
`b275e3bdec946ca782b7ac1fb57f494f7490487dc7727f0c6fa4c5cf1e24071b`
(`SOURCE_HASH.md` gives the file set, framing, and the meaning of the app
suffix).

v09c is the v09b BRAM kernel plus an exact block box-and-sum projection
route (`proj_mode = 1`), specified in `../../README.md`.

## Gates

- Gate 0, row route = v09b: the v09c native oracle is byte-identical to the
  v09b native oracle (raw state, error, route, all 16 telemetry words,
  mailbox) on 28 cells in both launch modes: prob 6x18, 20x60, 64x64, square
  T16/T32/T64/T80 at K=2000, T80 at K=30000, and the generated shapes
  10x2, 40x2, 7x42, 128x8, 128x128, 1x1.
- Gate 1, independent integer model: a Python model written from the README
  alone (`tools/int_model.py`) matches the native oracle on 110 cells
  (the 79 valid fixtures from `tools/gen_block_fixtures.py` one-shot, every
  third of them also persistent, 27 cells, and 4 invalid tables that must
  and do return `ERR_BAD_BLOCKS`), comparing raw state and telemetry words
  1..12: `GATE1 cells=110 failures=0`.
- Gate 2, accuracy against the double solver (`tools/gate2_accuracy.py`,
  criterion: error against the converged double solution at most 1e-3 in
  the problem's units, boxes and sums hold, no range flag):
  static 240/240 (n 4..64), max error 2.78e-5, median 5.2e-7;
  closed loop 40/40 (n up to 100), max error 1.23e-4, median 1.9e-7.
  Box violation at most 3.0e-8, sum residual at most 1.6e-7, 0 range flags.
- Divider: the reciprocal-multiply floor division equals integer floor
  division on every tested dividend below 2^47 (`tests/test_v09c_divider.py`).
- HLS C simulation of the counterexample bundle is byte-identical to the
  native oracle (`csynth/csim_sha256.txt`). csynth estimated Fmax 251.19 MHz.
- Routed 200 MHz implementation: WNS +0.006 ns, TNS 0.000 ns, WHS +0.009 ns,
  THS 0.000 ns; all user constraints met. Resources: 80523 CLB LUT (68.75%),
  95950 FF (40.96%), 88 BRAM tiles (61.11%), 387 DSP (31.01%), 0 URAM.
- Board row route: 30 MATCH (v06 framework fixtures, fleet n=10/40, square
  T16..T80 at K=2000 and K=30000, both launch modes; two decay cells in both
  modes), fleet n=160/320 SKIP (over the cap), warm3_ok,
  `identity failures=0`. References are v09c native records
  (`board_records/row_records_sha256.txt`); the three framework records are
  byte-identical to the committed v09b records.
- Board block route: `BLOCK_IDENTITY cells=718 failures=0`: 359 bundles (the
  79 gate-1 fixtures and the 280 gate-2 instances) in both launch modes,
  each matching the native oracle in raw state, all 16 telemetry words and
  route. Every block JSON has `backend:"xrt"` and `proj_mode:1`. Inputs and
  references: `board_records/block_inputs_sha256.txt`.
- `kria-clock load`: verdict OK, `kernel_hz_measured` 199999998
  (`board_records/clock_measured.json`; pl0_ref 249999998 through the 0.8 clock
  wizard).

## Timing fix

The first routed build missed 200 MHz (WNS -0.188 ns, 1778 failing
endpoints) on paths from the top-level FSM through LUTRAM into the shared
Hessian multiplier operands. The projector read and wrote `x[start + u]` with
a data-dependent index on the banked iterate array. The qualified source
gives the projector its own `block_y` / `block_out` buffers and copies the
result back with a sequential loop; the native oracle's output did not
change (all 280 gate-2 dumps byte-identical before and after).

## Artifact hashes

- xo: `35b70e346b6ce195944582261a9e7ee0f54b32e4937997abbb9e781934fd3a20`
- xclbin: `bab101df92d4e98d8b08e4c5567ee5493620c527358347192d7a3b66bab4bd29`
- bit.bin: `f83cf211399918375d27b29504ab292ea512d6c65a38bd8c7bc979da2414196b`
- dtbo: `c1a5e6623e4fdbf45b70533dbb2a72e31040c53407c2613f19ad513f3e11e45a`
- clock.json: `a553204aabeeef831dfcb597fb04243e88ee94a8d591f01e0e0e0e9ca3e4cb7e`
- native oracle (x86, `build/build_native.sh`):
  `3a9ddad34ad26d0cc1a78999ea45a5748283d0938eaa248e1ca00038d86efe0b`
- board XRT host: `5310dda1b37ae828dd5b188baa40f9463cb9381f0aea932c54080c8b18e50326`

## Commands and records

Vitis 2022.1, 200 MHz, 2.5 ns HLS uncertainty,
`Performance_ExplorePostRoutePhysOpt`:

```
bash fpga/kv260_v09c_block/build/build_native.sh
V09_CSIM_PROBLEM=ce.bin V09_CSIM_OUTPUT=ce.csim.out \
  vitis_hls -f fpga/kv260_v09c_block/build/run_hls.tcl
KRIA_CLOCK=kria-clock bash fpga/kv260_v09c_block/build/build_xclbin.sh <work>/implementation
bash fpga/kv260_v09c_block/build/build_host.sh <work>/host
kria-clock load snn_qp_v09c_200m_bc1149dc74a2 --json-out clock_measured.json
XCLBIN=/lib/firmware/xilinx/snn_qp_v09c_200m_bc1149dc74a2/snn_qp_v09c.xclbin \
HOST=<work>/host/host_kv260_v09c CLOCK_JSON=clock_measured.json \
FLEET_DIR=<work>/set/fleet FIX_DIR=<work>/set/fix SQUARE_DIR=<work>/set/square \
RECORDS=<work>/set/records RESULTS=board_records/identity \
  bash fpga/kv260_v09c_block/tools/board/run.sh
XCLBIN=... HOST=... CLOCK_JSON=... BUNDLE_DIR=<work>/set/blocks RESULTS=board_records/blocks \
  bash fpga/kv260_v09c_block/tools/board/run_blocks.sh
```

`board_records/identity.txt` and `board_records/blocks.txt` are the board logs.
Routed reports are in `implementation/`, the synthesis report in `csynth/`.
The build archive on the build host keeps the bitstream, raw reports, the
staged board input set and every board dump, JSON and host log.

## Board state after the run

The app stays installed for measurement. The dfx-mgr 18-app cap needed one
slot: the superseded `snn_qp_v09u_200m_3488f60ec826` app was moved out of the
firmware directory with a hash manifest and is kept on the board. The
previously active app was re-selected afterwards.
