# SNN-QP v09c: v09b plus an exact block box-and-sum projection route

v09c is the v09b resident BRAM kernel (`fpga/kv260_v09_bram`) with one
addition: a second projection mode that replaces the residual matvec and the
greedy one-halfspace sweep by an exact Euclidean projection onto a product
of blocks

    X = { x : lo_i <= x_i <= hi_i for i in a block, sum_{i in B_k} x_i = c_k }

applied once per outer iteration. It is the hardware counterpart of the
library's `block_box_sum_projector` with the solver's single-shot projection
path (`SNNSolver._project_single_shot`): each outer step is

    x+ = P_X(x - k0 (A x + b)).

The greedy sweep of v08/v09b converges to a wrong point on box-intersect-sum
blocks (y = (64, -5, 9, 10), c = 78, box [5, 60] gives (59.8, 5, 6.1, 7.1)
where the projection is (60, 5, 6, 7)), so problems of this class need this
route, not equality rows.

The top function is `snn_qp_v09c`. With `proj_mode = PROJ_ROWS` (0) every
byte of output is the v09b kernel's (gate 0 below). The cap stays
n <= 128 (and m <= 128 on the row route).

## ABI

Arguments 0..33 are the v09b list unchanged. v09c appends six:

| index | argument | type | port |
| ---: | --- | --- | --- |
| 34 | `blk_len_cfg` | `const uint32_t*` (n_blocks words) | m_axi g0 |
| 35 | `blk_lo_cfg` | `const double*` (n) | m_axi g0 |
| 36 | `blk_hi_cfg` | `const double*` (n) | m_axi g0 |
| 37 | `blk_total_cfg` | `const double*` (n_blocks) | m_axi g0 |
| 38 | `n_blocks` | `int` | s_axilite |
| 39 | `proj_mode` | `int`, 0 = PROJ_ROWS, 1 = PROJ_BLOCKS | s_axilite |

A v09b host that leaves the six at null / zero runs the row route.
`proj_mode` and the block table are read at CONFIGURE only; SOLVE,
REFRESH_A, STOP and the mailbox are the v09b protocol. A proj_mode other than
0 or 1 is `ERR_BAD_DIMENSIONS` (2).

Block-route CONFIGURE rules (checked before any resident state changes; a
rejected configure keeps the previous one):

- `m = 0`, `has_lower = has_upper = 0`, `1 <= n <= 128`, `n_iters > 0`,
  else `ERR_BAD_DIMENSIONS` (2). `projmax`, `ctol`, `lower_f`, `upper_f` and
  the row pointers are not read.
- Block word: bits 0..3 = length L (1..8), bit 8 = the block has a sum
  equality, all other bits zero. Blocks are contiguous from coordinate 0
  (block k starts where block k-1 ends). Coordinates past the last block are
  free (no projection).
- Violations return `ERR_BAD_BLOCKS` (8): `n_blocks` outside 1..128, a null
  table pointer, a bad word, a block that runs past n, a bound outside the
  state range [-128, 128) or NaN, `lo > hi` after conversion, a total
  outside [-32768, 32768) or NaN, or (sum blocks) a converted total outside
  [sum of converted lo, sum of converted hi].

The configure error stays in the mailbox only until the next command: on a
kernel with no accepted configure, a SOLVE after the rejected CONFIGURE
reports `ERR_NOT_CONFIGURED` (4), as on v09b. The native driver therefore
stops after a failed CONFIGURE, so its record carries the configure error (and `configure_error` in its JSON).

Telemetry stays 16 words. On the block route words 5..12 mean: 5 = block
projections that changed x (summed over iterations), 6 = of those, blocks
with a sum, 7 / 8 = coordinates clipped to their lower / upper bound
(counted every iteration, whether or not x changed), 9 = 0, 10 = event
digest, 11 / 12 = first / last moved block index (`UINT64_MAX` if none).
Status (word 1) is always 0 on the block route: there is no sweep cap.
Words 0, 2, 3, 4, 13, 14, 15 keep their v09b meaning.

## Arithmetic (normative; the native oracle is the authority)

Formats: state `dt = ap_fixed<32,8,AP_RND_CONV,AP_SAT>` (24 fraction bits,
range [-128, 128)), accumulator `acc_t = ap_fixed<48,16,AP_RND_CONV,AP_SAT>`
(32 fraction bits, range [-32768, 32768)). AP_RND_CONV is round to nearest,
ties to even; AP_SAT clamps to the format's range. Every binary64 input
(A, b, x0, k0, lo, hi) is converted to `dt` by that rounding; a total is
converted to `acc_t`.

**Hessian** (unchanged v09b): for each row i, columns are taken in groups of
eight from column 0. Each group is two partials: `part_lo` over columns
j..j+3 and `part_hi` over j+4..j+7, each starting at zero, each `part +=
A[i][jj]*x[jj]` in ascending column order. The product has 48 fraction bits
and is exact; each add rounds the exact sum to `acc_t`. Then `acc += part_lo`
and `acc += part_hi` (two separate `acc_t` adds). Columns >= n contribute
nothing. `Ax[i] = dt(acc)` (round, saturate).

**Gradient step** (unchanged v09b): `s = acc_t(Ax[i]) + acc_t(b[i])` exactly
(49 bits), `p = acc_t(k0) * s` exactly, `y_i = dt(acc_t(acc_t(x[i]) - p))`:
the exact difference is rounded to `acc_t` first, then to `dt`.

**Block projection** (new), per block B with length L, inputs y_u, lo_u,
hi_u (all `dt`) and total c (`acc_t`). The working type is the accumulator's
binary point with no rounding; every quantity below is exact.

1. A block without a sum: tau = 0.
2. Otherwise form the 2L breakpoints `y_u - hi_u` and `y_u - lo_u`, and at
   each breakpoint t evaluate `phi(t) = sum_u clip(y_u - t, lo_u, hi_u)`.
3. `t_a` = the largest breakpoint with `phi(t_a) >= c`.
4. If `phi(t_a) == c`, tau = t_a. Otherwise `t_b` = the smallest breakpoint
   strictly greater than t_a, `k` = the number of u with
   `y_u - hi_u <= t_a` and `y_u - lo_u >= t_b` (k >= 1), and
   `tau = t_a + floor((phi(t_a) - c) / k)` where the division is on the
   2^-32 grid: the raw (32-fraction-bit) integer of `phi(t_a) - c` is
   divided by k with floor (it is positive). The kernel does that division
   by one multiply by a reciprocal constant; it is exact for every
   dividend below 2^47 (`tests/test_v09c_divider.py`).
5. Output, per coordinate: `v = y_u - tau` exactly; if `v < lo_u` the
   result is lo_u (count a lower clip); else if `v > hi_u` it is hi_u
   (count an upper clip); else `dt(v)` (round to nearest even at 2^-24).

Blocks are processed in index order; the block outputs overwrite x. In the
hardware the gradient step writes y into a dedicated `block_y` buffer (as
well as x), the projector reads only `block_y` and writes `block_out`, and a
sequential loop then copies `block_out[0..covered)` into x, where `covered`
is the sum of the block lengths. Free coordinates keep y. Keeping the
projector's data-dependent indexing off the banked x array is what lets the
route close timing; the result is the same as projecting x in place. A block
"moved" when any output differs from its y_u. The event digest starts at
the FNV-64 offset 14695981039346656037 and, for every moved block in order,
folds `outer` (the 0-based outer iteration), then `k` (block index), then
the 48-bit tau raw integer
sign-extended to 64 bits, each with `h = (h ^ (w + 1)) * 1099511628211 mod
2^64`. k0 decay (`k0_floor_f`, `decay_segment`) works on both routes exactly
as on v09b.

## Bundles

`MSRPBK1` (`src/v09c_block_bundle.hpp`, written by
`tools/board/block_bundle.py`): magic, u32 version 1, n, n_blocks,
iterations, f64 k0, f64 A (n*n row-major), b, x0, lo, hi (n each),
totals (n_blocks), then u32 block words, and nothing after. The native
driver and the host select the block route when the bundle has this magic;
an `MSRPDL1` bundle runs the row route.

## Status

Qualified 2026-12-13 (`evidence/board_2026-12-13_bc1149dc74a2/`, board app
`snn_qp_v09c_200m_bc1149dc74a2`, `kernel_hz_measured` 199999998) and named in
`fpga/CURRENT` as the polyhedral `block_` lineage. Gates:

- gate 0: row route byte-identical to the v09b native oracle (raw state,
  telemetry, mailbox), 28 cells in both launch modes;
- gate 1: block route native oracle identical to an independent integer
  model written from this README (`tools/int_model.py`), 110 cells;
- gate 2: block route accuracy against the double solver on 280 recorded
  block QPs (240 static, n 4..64; 40 closed loop, n up to 100), 280/280
  within 1e-3 of the converged solution (`tools/gate2_accuracy.py`);
- HLS C simulation = native; 200 MHz routed (WNS +0.006 ns); board
  identity 30 row-route cells and 718 block-route cells (both launch modes)
  with no failure; `kria-clock` OK; same-solver CPU baseline:
  `fpga/cpu_baseline` runs MSRPBK1 bundles on the block route.

Writing a block problem: `tools/board/block_adapter.py` (`pack_block_qp`)
scales H and q into the state range and writes the bundle through
`tools/board/block_bundle.py`; `tools/board/run_blocks.sh` is the board
identity runner.
