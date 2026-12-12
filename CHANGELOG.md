# Changelog

All notable changes to `snn_opt` are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.12.0] - 2026-12-13

### Added

- **Exact box-and-sum block projection.** `box_sum_project` returns the
  Euclidean projection onto `{lower <= x <= upper, sum(x) = total}` in closed
  form (a breakpoint search on the piecewise-linear `phi(tau)`, no inner
  iteration). `box_sum_projector` wraps one block as a projector candidate,
  and `block_box_sum_projector` projects many disjoint blocks of mixed sizes
  in one vectorised call. An infeasible total raises at construction.
- **Single-shot projection path.** When a problem has no rows and no scalar
  box, and every nonlinear candidate is a direct exact projector
  (`kkt_data['single_shot']`) on disjoint coordinates, `SNNSolver` applies
  each projector once per step, so the loop is exactly
  `x+ = P_X(x - alpha grad f(x))`. The greedy sweep, which converges to a
  wrong point on box-intersect-sum blocks, is not used there.
- **KV260 v09c block route** (`fpga/kv260_v09c_block`): the v09b kernel plus
  an exact per-block box-and-sum projector in fixed point (`proj_mode 1`,
  blocks of up to 8 coordinates, n <= 128), with its `MSRPBK1` bundle format,
  bundle writer and scaling adapter (`tools/board/block_bundle.py`,
  `block_adapter.py`), an independent integer model, and the matching block
  route in `fpga/cpu_baseline`. The row route is byte-identical to v09b.
  Qualified on the board at 200 MHz; `fpga/CURRENT` names it as the
  polyhedral `block_` lineage.

### Fixed

- Version derivation (build and runtime) considers only `v*` release tags.
  The default `git describe` matched any tag containing a digit, so a
  non-release tag on the nearest commit (for example a downstream pin
  `paper/<slug>/<date>`) was parsed as a version and every build and import
  from that checkout failed to derive one.

## [0.11.2] - 2026-11-09

### Added

- The KV260 v09b host JSON records the quantized decay schedule: start and
  floor quanta, the executed chain, and whether the segment was left at its
  default. A zero floor still reports empty chains. A positive floor in the
  near-floor band (`2*start quanta <= 3*floor quanta`) is rejected, because
  `level_count` under-counts the chain the kernel executes.
  `decay_choice.py` turns a problem bundle into that schedule using the
  fixed-point contract in `fpga/kv260_v09_bram/env.yaml`. The confirmation
  solve at the quantized floor disables early stopping, runs the full
  iteration budget, and gates the decision. `cmp_out.py --decision`
  checks the host record against it. `run.sh` runs the choice for each
  pinned decay fixture when `DECAY_AUTO=1` and, when `NATIVE` is set,
  compares the host with a native record generated for the emitted
  arguments.

### Changed

- `decay_choice.py` takes the contract file as `--contract-path`. The
  previous `--contract` flag accepted either a path or a loaded contract
  object depending on its type; the function now takes a contract object
  only, and the CLI resolves the path. One argument, one type.

### Fixed

- `cmp_out.py` full-record comparison reports an unreadable `--json` or
  `--decision` file as exit 2 with the reason on stderr, matching the
  schedule-only mode, instead of raising a traceback.
- The v09b board-tool tests build their mock host with a shell script for the
  Linux target; they now skip where that build is unavailable, so the wheel
  matrix passes on Windows and macOS.

## [0.11.1] - 2026-11-08

### Fixed

- The off-path regression fixture is compared with a tight tolerance instead
  of bit equality. The reference was captured on x86-64, and arm64 builds
  order the same arithmetic differently in the last bits, so the 0.11.0 wheel
  matrix failed on its two arm64 legs and 0.11.0's tag never reached PyPI.
  The guard still catches any real change to the constant-step path.

## [0.11.0] - 2026-11-08

### Added

- **Opt-in k0-decay schedule.** `SolverConfig.k0_decay_floor` (absolute k0)
  and `k0_decay_segment` run a piecewise-constant geometric schedule: the
  step starts at the configured value, halves while it is above 1.5 times the
  floor, and lands exactly on the floor. `None` (the default) keeps the
  constant-step path byte for byte. `SolverResult.decay_levels` and
  `decay_iterations` report the levels that ran.
- **`recommend_k0_decay`.** Measures whether a problem sits at the O(k0)
  fixed-point offset of a constant step, proposes an absolute floor, and
  verifies the actual staircase, so the schedule is chosen deliberately
  rather than tuned by hand. It returns a `DecayRecommendation` carrying the
  floor, the level split and the measurement evidence; the solver contract
  stays explicit and no default changes.
- The KV260 v09b reference kernel gains the same opt-in schedule (two
  appended configure arguments, `floor=0` bit-exact) and is requalified.

### Changed

- The sdist ships the installable package and no longer includes `tests/` or
  `tools/`. The 0.10.1 sdist already contained a suite that could not collect:
  those tests import `benchmarks`, `docs`, and `fpga`, and those trees are not
  in the sdist. An install receives the same package files as before.

## [0.10.1] - 2026-11-07

### Fixed

- The wheel matrix builds and publishes again. The macOS leg moves from the
  retired `macos-14` hosted image to `macos-latest`, and the CPU-baseline tests
  skip where their toolchain is absent: they build with `g++ -fopenmp` and run
  the resulting binaries, which macOS and Windows cannot do. Package content is
  unchanged from 0.10.0, whose tag was cut but never reached PyPI.

## [0.10.0] - 2026-11-07

### Added

- **`box_projector(lower, upper, coordinates=None)`: an exact built-in box
  set**, usable alone or as a Dykstra member. Bounds are scalars or 1-D
  arrays broadcast to the coordinate block; `-inf`/`+inf` leave a side open,
  and NaN, an empty set or `lower > upper` raise `ValueError`. It is native
  on the compiled backend (descriptor kind 9, a clip in
  `snn_qp_extended.hpp`; one-sided bounds travel as `+-DBL_MAX`), so
  `joint_dykstra_projector(C, d, members=(box_projector(lo, hi),))` now runs
  in C with the same Dykstra cycle counts as the Python reference.
  Previously a box inside Dykstra needed an `np.clip` callable, which the
  compiled backend rejects; that rejection now names `box_projector`. On the
  n=40 economic-dispatch band problem the native run is about 20x faster
  than the Python reference per iteration
  (`tests/test_ed_band_dykstra_regression.py` bounds the error at most 0.003 MW
  (measured 0.0028) at 1000 iterations; `SNN_OPT_SLOW_TESTS=1` adds the 20000-iteration reproduction
  (at most 0.0025 MW, measured 0.0024)). `benchmarks/05_exact_projection.py` gains a rows-plus-box
  table.
- `docs/capabilities.md`: the feature by backend capability matrix, generated
  by `tools/render_capabilities.py`, which runs every software cell through
  the public API (`snn_opt.capabilities`) and adds the FPGA packages' declared
  boundaries; `tests/test_capabilities.py` fails when a cell's behaviour
  differs from its declared expectation or the page is stale.

### Changed

- **Breaking: one KKT acceptance gate.** The absolute floor is gone. There
  is one acceptance decision, `KKTCertificate.passed`: `fit_status == "ok"`
  and `residual <= effective_kkt_target() * scale`, with no additive
  absolute term, at any scale including zero. At scale 0 that accepts only
  a residual of exactly 0. `ConvergenceConfig.kkt_target` stays `None` when
  the caller did not choose a number (the sentinel still round-trips);
  `effective_kkt_target()` returns `1e-4` in that case. The default
  preserves ordinary decisions except inside a band of width `1e-9`, the
  retired absolute tolerance. Residual `1.00005e-4` at scale 1 was accepted
  by `1e-9 + 1e-4 * scale` and is rejected by `1e-4 * scale`. A
  caller-supplied `kkt_abs_tol` is dropped, not translated:
  `kkt_abs_tol=1e-2` with `kkt_rel_tol=1e-4` becomes target `1e-4` and can
  reject a point the old threshold accepted at ordinary scale. An explicit target still requires the
  KKT optimality test. A stored `None` with `optimality_test="none"` does
  not raise, because that selector does not consult the target.
  `kkt_abs_tol` and `kkt_rel_tol` are deprecated constructor aliases:
  `kkt_rel_tol` sets `kkt_target` when the target is unset, `kkt_abs_tol`
  is ignored and warns that the absolute floor was removed, and supplying
  either with an explicit `kkt_target` raises `ValueError`.
  `SolverResult.kkt_tolerance` now reports the gate in force,
  `effective_kkt_target() * kkt_scale`. `kkt_normalized` is still
  `kkt_residual / kkt_scale` when the scale is positive, and NaN otherwise;
  the decision is the inequality either way. The fit budget and the Dykstra
  positional margin use that same product. The Euler step, the projection
  sweep, and `optimality_test="legacy_projected_gradient"` are unchanged.
  `summary()` still prints the normalized line only when a target is set.

- `main` carries a development version (`0.9.0.dev0`): the 0.8.1 patch
  release was merged forward with its release version, so a checkout of
  `main` (with unreleased work such as `box_projector`) reported `0.8.1`.
  `tests/test_version.py` now fails when an untagged commit reports a
  release version; the procedure is in `RELEASING.md`.

- The hand-kept backend table in `docs/api.md` is replaced by a pointer to the
  generated matrix.

### Fixed

- Three misleading errors now name the unsupported setting: a scipy sparse
  `C` with `transform='eigenbasis'` reports the dense-`A`-and-`C` requirement
  instead of a NumPy conversion error, `joint_dykstra_projector` rejects a
  sparse `C` explicitly, and a cutter passed as a Dykstra member reports
  "must be a ProjectorCandidate or callable" instead of "must be an iterable".

- **`fpga/CURRENT` is back on the released line.** The resolver the paper
  protocols read for the qualified FPGA package existed only on an
  experimental branch and still named v05. It now carries one block per
  problem class: `polyhedral` (rows and box bounds) resolves to
  `fpga/kv260_v06`, `conic` (native ball and scaled-SOC resets) to
  `fpga/kv260_v07`, each with its boundary README, CPU baseline (none yet
  for conic) and datapath-width source. `tests/test_fpga_current.py` fails
  if any named path stops existing.
- The baseline test modules build and execute POSIX binaries, so they skip
  where the toolchain is not POSIX instead of failing the Windows wheel job,
  and the `fpga/CURRENT` history test skips when a shallow checkout cannot
  resolve the old commit it reads. The KKT scale-homogeneity test no longer
  asserts a 1e-9 relative bound at scale 1e-20, where the least-squares fit's
  rounding moves the ratio on some BLAS builds; the decision is still
  asserted at every scale.

## [0.8.1] - 2026-10-11

### Fixed

- **`snn_opt.reference` no longer gives up on feasible box QPs.** The
  tightening loop that looks for a provably feasible point ran at most four
  rounds; each re-solve can land the least-distance point on another
  near-active row, so on box QPs the violation moved between rows and the
  call returned `"unverified": no provably feasible point after tightening`
  (1.2% of random feasible box QPs, 3.4% when each side carries three
  parallel bounds, as manipulator position, velocity and acceleration limits
  do). It now runs up to twelve rounds; only calls that need them pay for the
  extra rounds. Certified results are unchanged: the dependent-row regression
  fixture still verifies 400/400 at the same points.

## [0.8.0] - 2026-10-10

### Added

- **`snn_opt.reference`: a certified reference solver.** `solve_reference(A, b,
  C, d)` solves the strictly convex QP independently of the spiking solver, as
  a least-distance problem with one Lawson-Hanson NNLS call, and returns the
  point with an a-posteriori bound on `||x - x*||` plus the multipliers,
  active rows, `lambda_min(A)`, stationarity and complementarity that enter
  it. The bound is rigorous for the returned floating-point point: only a
  provably feasible point is certified, and every term carries a
  forward-error bound (assumptions stated in `docs/api.md`). `(A, b)` is
  normalised by a power of two before the solve, so the result does not
  depend on the units of the objective. An uncertified point raises
  `ReferenceNotVerified` (or, with `on_unverified="return"`, comes back with
  `x=None`); it is never returned as an answer. `status == "infeasible"` is
  an LP verdict (HiGHS), not a certificate. NumPy and SciPy only.

### Changed

- `benchmarks/qpref.py` is now a thin shim over `snn_opt.reference`. The
  previous active-set KKT solve had no check on its answer: with nearly
  parallel active rows its KKT system becomes ill-conditioned, and a nearly
  singular system could return an inaccurate point unchecked. `solve_exact`
  keeps its `(x, f, active_rows)` signature, raises on an uncertified point,
  and ignores `x_guess`/`max_swaps`. Its docstring no longer quotes 1e-10
  agreement with CVXPY/Clarabel as accuracy: below the certificate (of
  order 1e-6 on the benchmark problems) such agreement is two-solver agreement.

### Documentation

- **README rewritten around the dynamics.** It opens with an animation of a
  real run (drift, spikes onto the walls, certification; frames drawn from
  `result.X` and the recorded spike events) and adds a section on the v0.7
  conic constraints with a second animation of a force sliding along its
  friction cone. The v0.5/v0.6 migration narratives moved to
  `docs/correctness.md`; the accuracy section gains the exact
  `joint_projector` option, which removes the step-size offset of the
  greedy row sweep.
- `docs/api.md`: full reference for `snn_opt.nonlinear` (candidate kinds,
  built-in sets, Dykstra intersections, SOC lifts, backend support, the
  nonlinear certificate and its state-unit error bound, result fields).
- `docs/theory.md`: new Section 8 on nonlinear and conic constraints
  (cutters, exact projectors, why exact projection removes the step-size
  offset, Dykstra's algorithm, certification).
- New worked example `examples/example8_friction_cone_grasp.py`: the
  least-effort three-finger grasp with friction cones, solved with one
  Dykstra candidate and compared with separate candidates and Clarabel.
- The Neurocomputing 2026 paper describing the adaptive-projection solver
  is listed in `docs/applications.md`, the README and `CITATION.cff`.
- New `benchmarks/05_exact_projection.py`: on the Figure 1 problem, one
  `joint_projector` candidate removes the step-size floor of the greedy row
  sweep (objective gap 6.7e-4 -> 2.1e-10).
- Corrected the scope of the v0.7.0 state-unit certificate (stated too
  broadly in the 0.7.0 notes): it applies to strongly convex problems whose
  candidates carry an exact certificate projector (`DykstraProjector`, PSD
  cone, spectral ball or cutter) on disjoint coordinates; bare balls and
  cones use the gradient-unit fit. Also documented: `kkt_fit_status`
  `"not_available"`, the candidate term of the projection watchdog, that a
  capped Dykstra call aborts the solve unless
  `continue_after_projection_budget`, the non-default check schedule behind
  the warm-start figure, and the measured v0.5 KV260 kernel clock
  (160 MHz).

## [0.7.1] - 2026-10-08

### Changed

- **Prebuilt wheels for CPython 3.14** on Linux (x86_64, aarch64), macOS
  (arm64) and Windows (AMD64). The wheel build moved from cibuildwheel 2.21
  to 4.3: Linux wheels target `manylinux_2_28` (as before), and Windows wheels
  are now repaired with `delvewheel`, which bundles non-system DLL
  dependencies. No solver changes.

## [0.7.0] - 2026-10-08

### Added

- **Convex nonlinear and conic constraints in the same event loop** (opt-in,
  `snn_opt.nonlinear`). `OptimizationProblem(..., nonlinear_candidates=...)`
  accepts normalised supporting-halfspace cutters (`affine_cutter`,
  `spectral_norm_cutter`, `spectral_ball_cutter`) and exact-projector sets:
  Euclidean ball, second-order cone, scaled second-order cone
  `||z|| <= mu t` (friction cones), PSD cone, spectral-norm ball and affine
  subspaces. Intersections use the Dykstra inner projector
  (`dykstra_projector`, `joint_projector`); `lift_soc_l1` / `lift_soc_l2`
  build lifted second-order-cone problems. Problems without nonlinear
  candidates run exactly as before.
- **KKT certificate for the nonlinear path**: an exact extended certificate on
  nonsmooth faces (cone apex, cutter row stacks, exact-projector gradient
  map). For strongly convex problems whose nonlinear candidates all have an
  exact projector, the certificate bounds the error in state units,
  `||x - x*|| <= ||x - T(x)|| / (alpha mu)`.
- **Native (C++) backend for the built-in conic sets** (`backend='c'`),
  including single-level Dykstra and the spectral-norm ball, spectral cutter
  and PSD cone up to 8x8 blocks, with Python-parity tests.
- **KV260 v07 resident kernel** (`fpga/kv260_v07/`): native ball and
  scaled-SOC resets on the resident datapath, board-qualified at 200 MHz with
  raw state and telemetry equal to native emulation on cone and cones-off
  fixtures. `build/run_cone_parity.sh` checks the bit-accurate model against
  the native build and against binary64 and Clarabel references.
- The KV260 kernel clock is now derived from the built `xclbin` and checked on
  the board (v05/v06 build, device-tree and `env.yaml` records).

### Fixed

- **Corrected the NeurIPS 2020 attribution** in `README.md`, `CITATION.cff`
  and the package docstring: the paper is by Mancoo, **Keemink** and Machens.
  "Boerlin" was a conflation with the separate 2013 Boerlin/Machens/Deneve
  paper, which `docs/theory.md` already cited correctly.
- `SolverResult.summary()` reported the maximum raw row violation over the
  whole trajectory labelled as if it were a final-point quantity; it now
  prints the documented final-point field `max_violation_rows_raw`. On any
  infeasible-start problem the old line showed the initial violation (for
  example `2.0`) directly under `Joint feasible: True`.
- `benchmarks/01_convergence.py` now prints the v0.6.0 KKT certificate
  (`kkt_residual`, scale, relative defect) instead of the legacy
  `stationarity_residual`, making the README's quoted `8.9e-4` relative
  defect reproducible from the script. `examples/example7_svm_dual.py`
  likewise prints the certificate and labels the projected-gradient norm
  legacy.

### Documentation

- `docs/api.md`: corrected the `max_projection_iters` default (`None`,
  auto-sized watchdog; exhaustion aborts), replaced the stale "box clipping"
  wording (bounds are implicit facets since v0.5.0), and documented the
  projection-event observer fields and `record_spike_history`.
- `docs/theory.md`: the adaptive-projection winner rule now shows the
  normalized-distance selection the solver actually performs (v0.5.0), the
  plateau criterion shows the range-over-window form, and the legacy
  projected-gradient formula notes that only descent-blocking components are
  removed.
- `README.md`: removed the claim that sparse/non-adaptive problems
  "transparently use Python" under `backend='c'` (they are rejected with a
  clear error), and refreshed the stale example-table insights.
- `examples/README.md`: listed all runnable scripts, corrected the
  warm-start insight (1 -> 0 projection events on the toy; the quantitative
  benchmark is Figure 3), and updated the diagnostics list to the KKT
  certificate fields.

## [0.6.0] - 2026-08-15

### Changed

- **`converged` is now a scale-invariant KKT certificate** (breaking change in
  meaning, not in API). The pre-0.6 criterion compared an absolute
  projected-gradient norm against `1e-6`; it could never fire on problems with
  a large gradient scale (rescaling the objective rescales every gradient),
  and it was structurally nonzero at constrained optima with correlated active
  normals because it removes per-facet gradient components independently.
  Reported by an MPC user whose per-step QPs have ~1e10 gradient scale and
  reproduced on vanilla well-conditioned QPs at natural scale. The new
  criterion (`ConvergenceConfig.optimality_test="kkt"`, the default) fits
  `-grad f(x)` onto the cone of ALL unit-normalized facet normals with one
  augmented nonnegative least-squares (complementarity row included; no
  active-set window) and accepts when
  `r_kkt <= kkt_abs_tol + kkt_rel_tol * max(||Ax||, ||b||, ||N^T mu||)`
  (defaults `1e-9`, `1e-4`). The decision is invariant under positive
  objective rescaling, constraint row order, row duplication, and per-row
  scaling while the relative term dominates the threshold (the
  `kkt_abs_tol` floor deliberately takes over at near-zero gradient scale).
  Runs that reported `converged=False` under v0.5 can legitimately
  report `converged=True` (and stop earlier) at an unchanged solution;
  reproduce old flags with `optimality_test="legacy_projected_gradient"`.
  Sparse constraint matrices take a sparse bounded-least-squares fit path
  (memory proportional to nnz); an oversized dense facet family fails the
  gate closed with `kkt_fit_status="too_large"` instead of allocating. The
  IVP integration path certifies its stuck-at-boundary stall heuristic with
  the same certificate before reporting `converged=True` under the "kkt"
  criterion (the flag was previously set by the stall alone, which cannot
  distinguish a boundary stall with a remaining feasible descent
  direction).
- **Compiled backends are driven in checkpoint-sized chunks** with the
  stopping policy (feasibility gate, cheap window criteria, KKT certificate)
  evaluated host-side by the same implementation the Python backend uses, so
  `converged` means one thing on every backend. Kernel-side dynamics are
  unchanged and chunking is bit-exact (measured overhead ~3.6 us per chunk,
  within noise end-to-end); observer telemetry (event digests, counts,
  candidate IDs) is chained across chunks and matches monolithic runs
  exactly. The in-kernel convergence path is retained verbatim for the legacy
  criterion.
- `SolverResult.summary()` now leads with the KKT certificate; the
  `stationarity_residual` and `final_proj_grad_norm` diagnostics are labeled
  legacy.

### Added

- `ConvergenceConfig.optimality_test` selector
  (`"kkt" | "legacy_projected_gradient" | "none"`), with
  `kkt_abs_tol` / `kkt_rel_tol` tolerances.
- `SolverResult` KKT certificate fields: `optimality_test`, `kkt_residual`,
  `kkt_stationarity_residual`, `kkt_complementarity_residual`, `kkt_scale`,
  `kkt_tolerance`, `kkt_fit_status`. The certificate is reported on every
  solve regardless of which criterion governed the flag, and a failed fit
  fails the convergence gate closed (`kkt_fit_status != "ok"`).
- Native kernel chunk support: `iter_offset`, observer resume seeding, and
  objective/iterate window-tail export (additive, default-off parameters; the
  frozen KV260 adapter compiles unchanged against the updated core).

### Deprecated

- `ConvergenceConfig.use_projected_gradient` and
  `ConvergenceConfig.proj_grad_tol` are deprecated constructor-only aliases
  (dataclass `InitVar`s: consumed at construction, never stored, so
  `dataclasses.replace()`/`asdict()` round-trips of a resolved config cannot
  re-trigger alias interpretation). Supplying either selects the legacy
  criterion (or `"none"`) with a `DeprecationWarning`; combining them with
  explicit new-style settings raises. They are never silently mapped onto
  the KKT tolerances; the legacy tolerance lives in the regular
  `legacy_proj_grad_tol` field.

### Added (accumulated since 0.5.0, first released here)

- **Opt-in projection-event observer** (`SolverConfig.observe_projection_events`,
  default off): constant-memory per-row / per-coordinate committed-event
  counts, a canonical order-sensitive event-stream digest
  (`fnv1a64-word-v2`) with first/last candidate IDs, an observed total
  projection distance that works on lean solves, and a cap-recheck counter.
  Identical semantics on the Python and compiled backends (digests chained
  across kernel chunks). See `docs/api.md` for the field reference.
- Added `fpga/kv260_v05/`, a restricted fixed-horizon Kria K26 reference for
  the v0.5 unified-projection recurrence. The subtree preserves the physically
  qualified source and build contract, records the measured support boundary,
  and includes fast source-identity, semantic, adapter-compilation, and
  toolchain-contract tests. It is not exposed as a general `solve_qp` backend.

### Fixed (accumulated since 0.5.0)

- **`stationarity_residual` now reports the intended eps-KKT residual.** Its
  active-set window scales with `k0` so the NNLS fit retains normals from
  facets that the iterate coasts away from between projections. The reported
  value is the maximum of stationarity, complementarity, and primal defects;
  the complementarity term prevents a widened window from falsely certifying
  a point by loading a slack constraint. Regression tests cover both failure
  modes against exact active-set QP references.

### Documentation and figures

Documentation and visualisation overhaul, with the
`stationarity_residual` correction described above. The warm-start benchmark
and Figure 3 were regenerated under the new default criterion (221 cold / 101
warm iterations, 2.19x); the spike-raster benchmark pins its historical fixed
400-iteration horizon explicitly.

- **All figures regenerated against v0.5.0.** Every figure in the repository
  predated the v0.5.0 projection rewrite by three to seven months.
- **Benchmark reference optima are now exact.** New `benchmarks/qpref.py`
  computes the optimum by an active-set KKT solve (NumPy only, ~1e-10). The
  previous convention took the reference from a long run of `snn_opt` itself,
  which measures the solver against its own fixed point and so could not reveal
  the standing offset between that fixed point and the true minimiser. On the
  Figure 1 problem that offset is 6.7e-4 and had been reported as ~1e-6.
- **New Figure 4** (`04_accuracy_tuning.py`) maps the objective gap against
  `k0_scale` at three iteration budgets.
- **Figure 2 reworked** onto an 8-D polytope problem with genuine active-set
  turnover. The old box problem reached its answer in about three iterations and
  every active face then fired on every step, so the raster was solid bars.
- **`benchmarks/run_all.py` fixed.** Each script ends in `sys.exit(main())` and
  the runner did not catch `SystemExit`, so it stopped after the first script
  while still exiting 0. It had been regenerating only Figure 1.
- **`examples/example_raw_mode.py` fixed.** Its demo problem had a feasible
  unconstrained minimiser, so no constraint ever bound and the convergence panel
  plotted the objective *value* underflowing toward `f* = 0` (down to 1e-113),
  which the README quoted as "30 orders of magnitude per 100 iterations". The
  start marker also fell outside the axes and the spike markers never rendered.
- **`docs/theory.md` §7.5 corrected.** It still recommended the terminal box
  clip removed in v0.5.0, including the claim that bounds and row projections
  "decouple". They do not, which is the POCS failure v0.5.0 fixed.
- **README and `docs/api.md`** now document `joint_feasible`,
  `stationarity_residual` and `projection_budget_exhausted`, carry a new
  "Accuracy and tuning" section, and correct the eigenbasis transform entry
  (v0.5.0 accepts box bounds; the docs still said it rejects them).
- Version metadata synchronised to 0.5.0 in the README badge, the citation
  snippet and `CITATION.cff`, all of which still said 0.4.0.
- Typography normalized across documentation and figure text.

## [0.5.0] — 2026-07-15

### Fixed
- **Clip-after-project defect (structural correctness fix).** Pre-0.5, box
  bounds were enforced by a TERMINAL clip applied after the greedy halfspace
  sweep, with nothing re-projecting behind it. Composing the two mechanisms is
  not a projection onto the intersection (a classical POCS failure), so on
  problems where the box and an interacting row are simultaneously active the
  solver stalled at an infeasible point whose objective can UNDERCUT the true
  optimum while reporting box violation exactly 0. Bounds are now implicit
  unit-normal **constraint facets inside the unified projection sweep** (facet
  spike = exact O(1) single-coordinate correction with an O(m) lateral residual
  update); the terminal clip is gone. Box-only problems (`m == 0`) dispatch to
  the exact vectorized box projection, unchanged.
- **Feasibility was rows-only.** The convergence gate (and the C kernel's
  feasibility check) now use the JOINT geometric violation: row violation
  distances (raw residual / ‖c_j‖) and box violations together.

### Changed
- **Normalized-distance winner selection.** The sweep selects the most-violated
  constraint by Euclidean distance instead of raw residual, making selection
  invariant to positive row rescaling and `constraint_tol` a geometric distance
  tolerance. Zero rows are screened at init (`d > tol` ⇒ certified infeasible,
  raises; else inert).
- **`max_projection_iters` is now a safety watchdog** (default `None` → auto
  `max(1000, 10·(m + #facets))`). The sweep is meant to reach joint tolerance;
  hitting the cap ABORTS the solve with
  `convergence_reason='projection_budget_exhausted'` (never reported as
  convergence, never silently continued from a knowingly infeasible point).
- `projection_method='fixed'` with box bounds now raises (the fixed-step
  legacy path cannot enforce bounds correctly without the removed clip).
- **`EigenbasisTransform` accepts box bounds** by materializing bound facets as
  explicit rotated unit-norm rows (`m` grows by up to `2n`; the implicit O(1)
  facet advantage is deliberately surrendered under a transform).

### Added
- `SolverResult.joint_feasible`, `.max_violation_rows_raw`,
  `.max_distance_rows`, `.max_violation_box`, `.projection_budget_exhausted`.
- `SolverResult.stationarity_residual`: an NNLS-based KKT certificate
  `min_{μ≥0} ‖∇f + Σ μ_i a_i‖` over active unified normals, computed host-side
  at the final point for every backend. `converged` detects the network's
  fixed point; this residual quantifies its distance from stationarity (the
  O(k0) floor at oblique active corners — see the framework paper, Sec. III).
- Frozen candidate/tie ordering shared by all backends: rows in input order,
  then lower facets `0..n-1`, then upper facets `0..n-1`; first maximal index
  wins. Facet spike IDs in `spike_constraints`: lower facet i → `m + i`,
  upper facet i → `m + n + i`.

## [0.4.0] — 2026-06-19

### Added
- **Transform axis** (`snn_opt.transforms`): an explicit, backend-agnostic
  problem-rewrite layer, opted in via `SolverConfig(transform=...)`. The canonical
  solver stays the default; transforms compose with any backend.
- **`EigenbasisTransform`** (`transform='eigenbasis'`): rotates a symmetric-PSD
  Hessian into its eigenbasis so the dominant `O(n²)` `A @ x` gradient step
  collapses to an `O(n)` elementwise product (measured ~1.25–1.5× faster on CPU,
  growing with `n`). Works across all four backends. **Box constraints are
  unsupported** — raises `ValueError` when `lower_bound`/`upper_bound` are set,
  since the rotation does not preserve per-coordinate box bounds.
- **Diagonal-Hessian fast path** in the compiled kernel (`apply_hessian`, exposed
  via `use_diag`/`a_diag`) and the Python lean path — a general structure
  exploitation reusable by any future transform that yields a diagonal `A`.

## [0.3.0] — 2026-06-19

### Removed
- **The six projection-variant solvers** (`solve_qp_penalty`,
  `solve_qp_lagrangian`, `solve_qp_heun_penalty`, `solve_qp_heavyball_penalty`,
  `solve_qp_nesterov_penalty`, `solve_qp_expeuler_penalty`) are no longer part of
  the public API. The package now ships only the canonical solver (Euler +
  adaptive projection) across its four backends (`python`, `c`, `c_serial`,
  `c_openmp`). The variants are being re-scoped for a staged, individually
  documented re-release; until then they remain available in `0.2.0`.

## [0.2.0] — 2026-06-19

### Added
- **Multicore C++ backend variants.** The compiled kernel now exposes three
  numerically identical backends differing only in matvec threading:
  `backend='c'` (auto — OpenMP multicore when the wheel was built with it, else
  single-thread), `'c_serial'` (forced single-thread), and `'c_openmp'` (forced
  multicore; raises if the build lacks OpenMP). Only the inner matrix–vector
  products are parallelized; the Euler recurrence and greedy projection remain
  serial (Amdahl-bound). The threaded path is automatically skipped below a work
  threshold so small/medium problems never pay fork/join overhead, and it honours
  `OMP_NUM_THREADS`.
- `snn_opt._kernel.HAS_OPENMP` and `snn_opt._kernel.max_threads()` report the
  build's OpenMP capability.

### Changed
- `backend='c'` now uses the OpenMP multicore matvec on large problems when the
  wheel was built with OpenMP (previously single-thread); results are unchanged.
- The build probes the compiler for `-fopenmp` and enables it when available,
  falling back to SIMD-only (`-fopenmp-simd`) otherwise — the extension always
  builds; only the multicore capability is conditional.

## [0.1.0] — 2026-05-23

Initial PyPI release. The solver itself is unchanged from the development
version that backs the published portfolio-optimization application
(Khan, Mohammed & Li, *Biomimetics* 2025) and supports an ongoing
research program. This release packages, documents, licenses, and ships
that codebase as a `pip install`-able distribution.

### Added
- **PyPI distribution** as `snn-opt` (import name `snn_opt`); prebuilt wheels
  for manylinux x86_64, linux aarch64, macOS x86_64 + arm64, and Windows
  AMD64 across CPython 3.9–3.13.
- **Compiled C++ backend** (`snn_opt._kernel`, pybind11), enabled via
  `backend='c'` in `SolverConfig` / `solve_qp`. Faithful port of the
  reference Python solver — golden-parity tested in
  `tests/test_c_backend_parity.py`. Roughly an order-of-magnitude faster on
  the inner adaptive-projection loop; the same kernel source is HLS-compatible
  and is the basis for the planned FPGA deployment track.
- **Gram-matrix projection** (event-driven lateral update): when the
  constraint Gram matrix fits in memory, the inner-loop residual is
  updated in O(m) per projection event instead of O(m·n) recomputation.
  Implemented in both backends.
- **Lean solve path** for the C backend: skips trajectory recording for
  cases where only the final solution is needed (the common production
  setting). Gated by a config flag in the Python backend; default in C.
- **`src/`-layout Python package** with a stable public API exported from
  `snn_opt.__init__`: `OptimizationProblem`, `SolverConfig`,
  `ConvergenceConfig`, `SolverResult`, `SNNSolver`, `solve_qp`.
- `pyproject.toml` with build-system metadata, optional extras
  (`[examples]`, `[benchmarks]`, `[dev]`), and PEP 621 project URLs.
- Apache-2.0 `LICENSE` and `CITATION.cff` for academic citation.
- `docs/` (`theory.md`, `applications.md`, `api.md`, `index.md`), `tests/`,
  `benchmarks/`, `examples/`, `figures/` directories establishing a
  conventional research-software layout.
- `cibuildwheel` GitHub Actions workflow that builds the full matrix and
  publishes to PyPI via OIDC trusted publishing on `v*` tag push.
- Top-level `git` history (initialized 2026-04-18).

### Changed
- `snn_solver.py` moved to `src/snn_opt/solver.py`. All public symbols are
  now imported from `snn_opt`.
- Examples and `tests/test_installation.py` updated to import from the new
  package path.
- `README.md` rewritten with an academic-paper structure (problem statement,
  method, examples, citations) and now leads with `pip install snn-opt`.
- `snn_optimization_framework.md` moved to `docs/theory.md`.
- `.gitignore` no longer excludes `figures/`, `*.png`, or `*.pdf` — example
  and benchmark figures are part of the repository so the rendered README
  and documentation work without a build step.
