"""
SNN-Inspired Constrained Optimization Solver

Solves convex optimization problems with linear inequality constraints:
    minimize    (1/2) x^T A x + b^T x
    subject to  C x + d <= 0   (optionally including scalar box bounds l <= x <= u)

The algorithm alternates between gradient descent and discrete boundary projections,
inspired by spiking neural network dynamics.

Since v0.5.0, box bounds are handled INSIDE the projection sweep as implicit
unit-normal constraint facets (one constraint neuron per bound facet), selected
by the same normalized-distance winner-take-all rule as the general rows. The
pre-v0.5 terminal clip (applied after the halfspace sweep, with nothing
re-projecting behind it) was a structural correctness defect: composing the two
mechanisms is not a projection onto the intersection, so on problems where the
box and an interacting row are simultaneously active the solver stalled at an
infeasible point whose objective can undercut the true optimum. Box-only
problems (m == 0) still dispatch to the exact vectorized box projection.
"""

import math
from dataclasses import InitVar, dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as _sp
from scipy.integrate import solve_ivp

from .nonlinear import (
    _SNN_NATIVE_PSD_TOKEN,
    _SNN_NATIVE_SPECTRAL_TOKEN,
    AffineSubspaceProjector,
    CutterCandidate,
    DykstraProjector,
    ProjectorCandidate,
)


def _issparse(x):
    """Check if x is a scipy sparse matrix."""
    return _sp.issparse(x)


# Cap on the constraint count m for precomputing the m x m constraint Gram
# matrix G = C C^T (used by the event-driven adaptive projection). Above this,
# the m x m matrix is judged too costly; the Python path falls back to
# recomputing the residual and backend='c' raises a clear error.
_MAX_GRAM_M = 4096

# Compiled-kernel backends. All three route to the same C++ kernel; they differ
# only in the matvec threading the kernel uses:
#   'c'        -- auto: multicore if the wheel was built with OpenMP, else serial
#   'c_serial' -- force single-threaded (SIMD only)
#   'c_openmp' -- force OpenMP multicore (raises if the wheel lacks OpenMP)
_C_BACKENDS = frozenset({'c', 'c_serial', 'c_openmp'})
_VALID_BACKENDS = frozenset({'python'}) | _C_BACKENDS

# Canonical constant-memory projection-event stream digest. Each committed
# event updates three unsigned 64-bit words in order: outer iteration, ordinal
# within that projection sweep, and canonical candidate ID. Every word uses
#     h <- (h xor (word + 1)) * prime  (mod 2^64).
# The C++ observer uses the same constants and unsigned-wrap semantics.
_EVENT_DIGEST_ALGORITHM = "fnv1a64-word-v2"
_EVENT_DIGEST_OFFSET = 14695981039346656037
_EVENT_DIGEST_PRIME = 1099511628211
_UINT64_MASK = (1 << 64) - 1


# Former relative tolerance. Stored ``kkt_target is None`` selects this
# number in ``effective_kkt_target`` without writing the field, so a
# round-trip still shows that the caller did not choose one. At scales
# well above 1e-5 the retired threshold ``1e-9 + 1e-4 * scale`` and
# ``1e-4 * scale`` differ only by that removed 1e-9 floor.
_DEFAULT_KKT_TARGET = 1e-4


def _effective_kkt_target(kkt_target: Optional[float]) -> float:
    """Normalized target in force. ``None`` selects ``1e-4``."""
    if kkt_target is None:
        return _DEFAULT_KKT_TARGET
    return float(kkt_target)


@dataclass
class ConvergenceConfig:
    """Configuration for convergence detection.

    Since v0.6.0 the authoritative optimality criterion is a scale-invariant
    KKT certificate (``optimality_test="kkt"``): a nonnegative least-squares
    fit of the gradient onto the cone of all facet normals, augmented with a
    complementarity row. There is one acceptance gate:

        fit_status == "ok" and residual <= effective_kkt_target() * scale

    with no additive absolute term, at any scale including zero. At scale 0
    the inequality accepts only a residual of exactly 0. ``kkt_target``
    stored as ``None`` means the caller did not choose a number;
    ``effective_kkt_target()`` then returns ``1e-4``. That default is the
    former relative tolerance, so at scales well above ``1e-5`` ordinary
    problems keep the decision the retired threshold
    ``1e-9 + 1e-4 * scale`` made. The absolute floor is gone. A target
    that the caller did set requires ``optimality_test="kkt"``;
    ``validate()`` raises otherwise. A stored ``None`` is not consulted
    when the selector is ``"none"``. The v0.5 projected-gradient test
    compared an absolute norm against ``1e-6`` and therefore could never
    fire on problems with a large gradient scale, and stalled structurally
    at constrained optima with correlated active normals.

    For a strongly convex QP constrained only by an exact-set projector (or
    disjoint exact projectors), the certificate instead bounds state error.
    Its scale is max(1, ||x||), and the same gate is applied in state units.
    See ``KKTCertificate`` for the bound and the iterative-projector variant.

    The cheap criteria (objective plateau, solution stability) and the
    feasibility gate are evaluated first; the KKT fit only runs when they
    already pass, so its cost is confined to near-termination checkpoints.
    """
    # Enable/disable early stopping
    enable_early_stopping: bool = True

    # Authoritative optimality criterion:
    #   "kkt"                       -- scale-invariant KKT certificate (default)
    #   "legacy_projected_gradient" -- pre-v0.6 absolute projected-gradient test
    #   "none"                      -- no optimality test (cheap criteria only)
    # None means "not explicitly chosen" and resolves to "kkt" (or to the mode
    # implied by a deprecated alias) in __post_init__. The sentinel is what
    # lets dataclasses.replace()/asdict() round-trips distinguish an explicit
    # choice from the default, so a resolved config re-enters cleanly.
    optimality_test: Optional[str] = None

    # Normalized acceptance target (residual / scale). None means "not
    # explicitly chosen" and is NOT resolved here: replace()/asdict() must
    # round-trip the sentinel. effective_kkt_target() returns 1e-4 in that
    # case. The number is the former kkt_rel_tol default, calibrated to the
    # O(k0) fixed-point floor of the default dynamics (k0_scale=0.5): it
    # certifies the residual the solver genuinely reaches, roughly 1e-3
    # relative solution error. It is a KKT-residual tolerance, not a
    # solution-error bound. Strongly convex exact-projector certificates
    # use the same target in state units (see KKTCertificate). A value the
    # caller sets is valid only with optimality_test="kkt".
    kkt_target: Optional[float] = None

    # Tolerances (cheap criteria)
    obj_rel_tol: float = 1e-8          # Relative objective change over window
    x_rel_tol: float = 1e-8            # Relative solution change
    feasibility_tol: float = 1e-2      # Max constraint violation for convergence (default: relaxed)

    # Timing control
    check_every: int = 50              # Check convergence every N iterations
    min_iterations: int = 100          # Minimum iterations before checking
    window_size: int = 10              # Window size for objective plateau detection
    patience: int = 3                  # Consecutive converged checks needed

    # Which cheap criteria to use (ALL enabled criteria must be satisfied,
    # together with the selected optimality test)
    use_objective_plateau: bool = True
    use_solution_stable: bool = False   # Disabled by default (can cause false positives)
    require_feasibility: bool = True    # Require feasibility for convergence

    # Tolerance of the legacy projected-gradient criterion (only read when
    # optimality_test == "legacy_projected_gradient"). A regular field so it
    # round-trips; the deprecated `proj_grad_tol` alias below writes it.
    # None = unset, resolved to 1e-6 (same sentinel rationale as above).
    legacy_proj_grad_tol: Optional[float] = None

    # ------------------------------------------------------------------
    # Deprecated CONSTRUCTOR-ONLY aliases (pre-v0.6 projected-gradient
    # criterion). InitVar: they exist only as __init__ parameters, are
    # consumed by __post_init__, and are never stored -- so
    # dataclasses.replace() / asdict() round-trips of a resolved config
    # cannot re-trigger alias interpretation. Explicitly supplying either
    # selects the legacy test (or "none") and warns; supplying either
    # together with ANY explicit new-style criterion setting raises.
    # ------------------------------------------------------------------
    use_projected_gradient: InitVar[Optional[bool]] = None
    proj_grad_tol: InitVar[Optional[float]] = None

    # Deprecated CONSTRUCTOR-ONLY aliases for the retired absolute-plus-
    # relative threshold. InitVar: consumed by __post_init__, never stored,
    # so replace()/asdict() of a resolved config cannot re-apply them.
    # kkt_rel_tol writes kkt_target when the target is unset. kkt_abs_tol
    # is accepted, ignored, and warned: the absolute floor was removed.
    # Supplying either together with an explicit kkt_target raises.
    kkt_abs_tol: InitVar[Optional[float]] = None
    kkt_rel_tol: InitVar[Optional[float]] = None

    def __post_init__(self, use_projected_gradient, proj_grad_tol,
                      kkt_abs_tol, kkt_rel_tol):
        legacy_supplied = (use_projected_gradient is not None
                          or proj_grad_tol is not None)
        if legacy_supplied:
            if (self.optimality_test is not None
                    or kkt_abs_tol is not None
                    or kkt_rel_tol is not None
                    or self.kkt_target is not None
                    or self.legacy_proj_grad_tol is not None):
                raise ValueError(
                    "deprecated projected-gradient options "
                    "(use_projected_gradient / proj_grad_tol) cannot be "
                    "combined with explicit optimality_test / kkt_* / "
                    "legacy_proj_grad_tol settings; supply exactly one "
                    "criterion family")
            import warnings
            if proj_grad_tol is not None:
                self.legacy_proj_grad_tol = float(proj_grad_tol)
            if use_projected_gradient is False:
                self.optimality_test = "none"
                warnings.warn(
                    "use_projected_gradient=False is deprecated; use "
                    "optimality_test='none'", DeprecationWarning, stacklevel=3)
            else:
                self.optimality_test = "legacy_projected_gradient"
                warnings.warn(
                    "use_projected_gradient / proj_grad_tol are deprecated; "
                    "the scale-invariant default is optimality_test='kkt'. "
                    "Selecting optimality_test='legacy_projected_gradient' "
                    "for backward compatibility",
                    DeprecationWarning, stacklevel=3)
        if kkt_abs_tol is not None or kkt_rel_tol is not None:
            if self.kkt_target is not None:
                raise ValueError(
                    "deprecated KKT tolerance aliases "
                    "(kkt_abs_tol / kkt_rel_tol) cannot be combined with "
                    "an explicit kkt_target; supply exactly one style")
            import warnings
            if kkt_rel_tol is not None:
                self.kkt_target = float(kkt_rel_tol)
                warnings.warn(
                    "kkt_rel_tol is deprecated; set kkt_target instead. "
                    "kkt_rel_tol now sets the normalized target, and the "
                    "absolute floor was removed. kkt_rel_tol=0 accepts only "
                    "an exactly zero residual; it used to mean an absolute "
                    "1e-9 floor. Combining kkt_rel_tol with an "
                    "optimality_test other than 'kkt' raises ValueError; "
                    "old code accepted that unused tolerance.",
                    DeprecationWarning, stacklevel=3)
            if kkt_abs_tol is not None:
                warnings.warn(
                    "kkt_abs_tol is deprecated and ignored; the absolute "
                    "floor was removed. Acceptance is "
                    "residual <= kkt_target * scale with no additive "
                    "absolute term. A supplied kkt_abs_tol is dropped, not "
                    "translated. kkt_abs_tol alone does not set a target, so "
                    "an optimality_test other than 'kkt' does not raise; "
                    "combining it with kkt_rel_tol does, because kkt_rel_tol "
                    "sets the target.",
                    DeprecationWarning, stacklevel=3)
        if self.optimality_test is None:
            self.optimality_test = "kkt"
        if self.legacy_proj_grad_tol is None:
            self.legacy_proj_grad_tol = 1e-6
        # kkt_target is deliberately left as None when the caller did not
        # set it. effective_kkt_target() is the only resolution.
        self.validate()

    def effective_kkt_target(self) -> float:
        """Normalized target the gate uses.

        The stored field stays ``None`` when the caller did not choose one,
        so ``dataclasses.replace`` and ``asdict`` round-trip the sentinel.
        ``None`` selects ``1e-4``.
        """
        return _effective_kkt_target(self.kkt_target)

    def validate(self):
        """Validate the resolved criterion settings.

        Called from __post_init__ and again at solve time, so a config whose
        fields were mutated after construction (dataclasses are not frozen)
        is still checked before it can steer a backend dispatch. A stored
        ``kkt_target is None`` is not a request: ``optimality_test="none"``
        does not raise, because that selector does not consult the target.
        """
        valid = ("kkt", "legacy_projected_gradient", "none")
        if self.optimality_test not in valid:
            raise ValueError(
                f"optimality_test must be one of {valid}, "
                f"got {self.optimality_test!r}")
        v = self.legacy_proj_grad_tol
        if v is None or not (np.isfinite(v) and v >= 0.0):
            raise ValueError(
                f"legacy_proj_grad_tol must be finite and >= 0, got {v!r}")
        if self.kkt_target is not None and not (
                np.isfinite(self.kkt_target) and self.kkt_target >= 0.0):
            raise ValueError(
                "kkt_target must be None or finite and >= 0, "
                f"got {self.kkt_target!r}")
        if self.kkt_target is not None and self.optimality_test != "kkt":
            raise ValueError(
                "kkt_target requires optimality_test='kkt'; "
                f"got optimality_test={self.optimality_test!r} with "
                f"kkt_target={self.kkt_target!r}. A strict target requires "
                "the KKT optimality test.")


def _requested_certificate_resolution(kkt_target, scale):
    """Fit and Dykstra admission budget: effective target times ``scale``.

    ``kkt_target`` may be the stored sentinel ``None`` (resolved to
    ``1e-4``). Callers that only know a lower bound on the certificate
    scale pass that bound (``scale_gb``). The product is then a
    conservative, smaller residual demand. There is no legacy tolerance
    left to take a minimum against.
    """
    return _effective_kkt_target(kkt_target) * float(scale)


@dataclass
class SolverConfig:
    """Configuration parameters for the SNN solver."""
    k0: float = None  # Gradient descent step size (None = auto-compute from Lipschitz constant)
    t_end: float = 100.0  # Simulation end time (for IVP mode)
    max_step: float = 0.1  # Maximum integration step size (for IVP mode)
    # Geometric (Euclidean-distance) constraint tolerance: a row counts as
    # satisfied when its violation DISTANCE (raw residual / ||c_j||) is <= tol.
    # Box facets have unit normals, so their raw violation is already a distance.
    constraint_tol: float = 1e-6
    # Safety watchdog for the inner projection sweep. None (default) resolves to
    # max(1000, 10 * (m + box facets + nonlinear candidates)). The sweep runs to
    # joint tolerance; hitting this cap aborts the solve with
    # convergence_reason='projection_budget_exhausted' (never silently continued
    # from a knowingly infeasible point).
    max_projection_iters: Optional[int] = None

    # Opt-in hardware-shaped experiment mode for the nonlinear extension. A
    # capped extended sweep returns its truncated point and lets the outer
    # Euler loop continue when this is true. The released row/facet path never
    # consults this switch and retains its abort semantics.
    continue_after_projection_budget: bool = False
    
    # Integration method: 'ivp' (continuous ODE) or 'euler' (discrete steps)
    integration_method: str = 'euler'  # Default to euler for better stability
    max_iterations: int = 2000  # Maximum iterations (for Euler mode)
    
    # Projection method: 'adaptive' (exact step to boundary) or 'fixed' (fixed k1 step)
    projection_method: str = 'adaptive'  # Default to adaptive (eliminates k1 hyperparameter)
    k1: float = 0.05  # Projection step size (only used when projection_method='fixed')
    
    # Scaling factor for auto-computed k0 (k0 = scale / L where L is Lipschitz constant)
    # Values < 1.0 are more conservative (slower but safer), > 1.0 are aggressive
    k0_scale: float = 0.5  # Default to 0.5 for stability

    # Scalar box bounds (for problems like SVM with 0 <= x <= C). Since v0.5.0
    # these are NOT enforced by a terminal clip: each bound facet participates
    # in the unified projection sweep as an implicit unit-normal constraint
    # (facet spike = exact single-coordinate correction). Box-only problems
    # (m == 0) use the exact vectorized box projection instead.
    lower_bound: float = None  # If set, enforce x >= lower_bound
    upper_bound: float = None  # If set, enforce x <= upper_bound
    
    # Convergence detection
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)

    # Instrumentation / performance
    # record_trajectory=True (default) keeps the full iterate trajectory and
    # per-projection spike-event metadata -- needed for figures and diagnostics.
    # record_trajectory=False runs the lean solve path: no trajectory or spike
    # storage, one fused A@x matvec per iteration. Use this for benchmarking.
    record_trajectory: bool = True

    # If False, do not retain per-projection spike_info (delta_x, constraints,
    # violations) across outer iterations. Saves O(max_iterations *
    # max_projection_iters) memory which is the dominant cost for long runs at
    # large projection budgets. Default True preserves backward-compat with
    # figure / illustration scripts that read result.spike_*.
    record_spike_history: bool = True

    # Solve backend (euler + adaptive projection only; implies
    # record_trajectory=False for every compiled variant):
    #   'python'   -- pure-NumPy reference
    #   'c'        -- compiled pybind11 kernel; auto-uses OpenMP multicore matvec
    #                 when the build supports it, else single-threaded
    #   'c_serial' -- compiled kernel, forced single-threaded (SIMD only)
    #   'c_openmp' -- compiled kernel, forced OpenMP multicore (raises if the
    #                 build lacks OpenMP)
    # The three C variants are numerically identical; only the matvec threading
    # differs (the Euler recurrence + greedy projection are inherently serial).
    backend: str = 'python'

    # Problem transform (the "transform axis"): an explicit, backend-agnostic
    # rewrite of the problem that is solved in transformed coordinates and mapped
    # back. None (default) = canonical solve. A name ('eigenbasis') or a
    # snn_opt.transforms.Transform instance opts in. Composes with any backend;
    # implies the lean result (final-state fields only). See snn_opt.transforms.
    transform: Optional[Union[str, "object"]] = None

    # Constant-memory observation of committed adaptive-projection events.
    # Default False preserves the numerical and allocation behavior of v0.5.
    # When enabled, SolverResult reports per-row and per-coordinate counts plus
    # a canonical event-stream digest and its first/last candidate IDs.
    observe_projection_events: bool = False

    # Opt-in piecewise-constant geometric step schedule. None (the default)
    # keeps today's constant k0 for the whole solve, byte for byte.
    # Absolute step size, in the same units as ``k0`` (not ``k0_scale``).
    # The normalized equivalent of a floor_scale is ``floor_scale / L``,
    # where L is the Lipschitz constant of the gradient. Levels start at
    # ``k0_eff`` and halve while the value is strictly above ``1.5 * floor``,
    # then the last level is exactly this floor. A halving that lands in
    # ``(floor, 1.5 * floor]`` is not a level. The historical
    # projection-watchdog floor of 1000 aborts the 13-level chain on the
    # stiff target QP, so when this field is set and ``max_projection_iters``
    # is None the watchdog resolves to ``max(5000, automatic cap)``. That
    # automatic cap is computed again at the start of ``solve`` when this
    # field is set, so assigning the floor after construction still raises
    # it. An explicit ``max_projection_iters`` is kept as the caller set it.
    # A ``projection_budget_exhausted`` abort ends the whole schedule; the
    # next level does not open a fresh cap. The schedule presumes a warm
    # start: a cold start far from feasibility can exhaust the projection
    # sweep on the first level even at the raised cap, and decay does not
    # repair a cold-start projection budget.
    k0_decay_floor: Optional[float] = None
    # Outer iterations per level. None splits ``max_iterations`` evenly and
    # puts the remainder on the final (floor) level. Requires
    # ``k0_decay_floor``. A value that cannot reach the floor is rejected.
    k0_decay_segment: Optional[int] = None


def _k0_decay_levels(k0_eff: float, floor: float) -> List[float]:
    """Absolute k0 on each level. The final entry is exactly ``floor``.

    ``k = k0_eff``; while ``k > 1.5 * floor``, append ``k`` and halve;
    then append ``floor``. A value in ``(floor, 1.5 * floor]`` is skipped.
    """
    step = float(k0_eff)
    floor_value = float(floor)
    if (not math.isfinite(step) or not math.isfinite(floor_value)
            or not floor_value > 0.0 or not step > floor_value):
        raise ValueError(
            "k0_decay_floor must be finite and strictly below k0_eff "
            f"({k0_eff!r}); got {floor!r}")
    levels: List[float] = []
    limit = 1.5 * floor_value
    while step > limit:
        levels.append(step)
        step *= 0.5
    levels.append(floor_value)
    return levels


def _k0_decay_n_levels(k0_eff: float, floor: float) -> int:
    """Number of piecewise-constant levels from ``k0_eff`` down to ``floor``."""
    return len(_k0_decay_levels(k0_eff, floor))


def _k0_decay_counts(n_levels: int, max_iterations: int,
                     segment: Optional[int]) -> List[int]:
    """Per-level outer iterations. Remainder goes to the final level."""
    if segment is None:
        width = int(max_iterations) // int(n_levels)
    else:
        width = int(segment)
    counts = [width] * (n_levels - 1)
    counts.append(int(max_iterations) - width * (n_levels - 1))
    return counts


def _sum_optional_int(phases: Sequence, name: str) -> Optional[int]:
    """Sum an optional integer field. All-None stays None."""
    values = [getattr(phase, name) for phase in phases]
    if all(value is None for value in values):
        return None
    return int(sum(int(value) for value in values if value is not None))


def _sum_optional_float(phases: Sequence, name: str) -> Optional[float]:
    """Sum an optional float field. All-None stays None."""
    values = [getattr(phase, name) for phase in phases]
    if all(value is None for value in values):
        return None
    return float(sum(float(value) for value in values if value is not None))


def _sum_optional_counts(phases: Sequence, name: str) -> Optional[np.ndarray]:
    """Add optional per-id count arrays. All-None stays None."""
    arrays = [getattr(phase, name) for phase in phases]
    if all(array is None for array in arrays):
        return None
    total = None
    for array in arrays:
        if array is None:
            continue
        values = np.asarray(array)
        total = values.astype(np.int64, copy=True) if total is None else total + values
    return total


def _concat_1d(phases: Sequence, name: str, dtype) -> np.ndarray:
    """Concatenate one 1-d history field across phases."""
    parts = [np.asarray(getattr(phase, name), dtype=dtype).reshape(-1) for phase in phases]
    if not parts:
        return np.empty((0,), dtype=dtype)
    return np.concatenate(parts)


@dataclass
class OptimizationProblem:
    """
    Defines a constrained quadratic/linear program.
    
    Minimize: (1/2) x^T A x + b^T x
    Subject to: C x + d <= 0
    
    Parameters
    ----------
    A : ndarray, shape (n, n)
        Hessian matrix (for QP) or zeros (for LP)
    b : ndarray, shape (n,)
        Linear cost vector
    C : ndarray, shape (m, n)
        Constraint matrix (m constraints, n variables)
    d : ndarray, shape (m,)
        Constraint offset vector
    """
    A: np.ndarray
    b: np.ndarray
    C: np.ndarray
    d: np.ndarray
    # Optional nonlinear/conic candidates.  The default is an empty tuple so
    # the released polyhedral path can retain its literal numerical fast path.
    nonlinear_candidates: Sequence[Union[CutterCandidate, ProjectorCandidate]] = field(
        default_factory=tuple)
    
    def __post_init__(self):
        """Validate problem dimensions."""
        n = self.A.shape[0]
        assert self.A.shape == (n, n), "A must be square"
        assert self.b.shape == (n,), f"b must have shape ({n},)"
        assert self.C.shape[1] == n, f"C must have {n} columns"
        assert self.C.shape[0] == self.d.shape[0], "C rows must match d length"
        try:
            candidates = tuple(self.nonlinear_candidates)
        except TypeError as exc:
            raise TypeError("nonlinear_candidates must be an iterable of candidate objects") from exc
        for q, candidate in enumerate(candidates):
            if not isinstance(candidate, (CutterCandidate, ProjectorCandidate)):
                raise TypeError(
                    f"nonlinear_candidates[{q}] must be a CutterCandidate or "
                    f"ProjectorCandidate, got {type(candidate).__name__}")
            coords = getattr(candidate, "coordinates", None)
            if coords is not None and any(int(i) >= n for i in coords):
                raise ValueError(
                    f"nonlinear_candidates[{q}] has a coordinate outside the "
                    f"problem dimension {n}")
        # Preserve caller order exactly.  This order is part of the tie rule
        # and therefore must not remain as a mutable list/generator.
        self.nonlinear_candidates = candidates
    
    @property
    def n_vars(self) -> int:
        """Number of optimization variables."""
        return self.A.shape[0]
    
    @property
    def n_constraints(self) -> int:
        """Number of inequality constraints."""
        return self.C.shape[0]
    
    def objective(self, x: np.ndarray) -> float:
        """Evaluate objective function value."""
        return 0.5 * x.T @ self.A @ x + self.b.T @ x
    
    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Evaluate objective gradient."""
        return self.A @ x + self.b
    
    def constraint_values(self, x: np.ndarray) -> np.ndarray:
        """Evaluate constraint function g(x) = Cx + d."""
        return self.C @ x + self.d
    
    def is_feasible(self, x: np.ndarray, tol: float = 1e-10) -> bool:
        """Check if x satisfies all constraints."""
        return np.all(self.constraint_values(x) <= tol)
    
    def max_violation(self, x: np.ndarray) -> float:
        """Return maximum constraint violation (positive means violated, 0 means satisfied)."""
        if self.n_constraints == 0:
            return 0.0
        g = self.constraint_values(x)
        return np.max(np.maximum(g, 0.0))


@dataclass
class KKTCertificate:
    """Scale-invariant KKT residual at a point (see ``optimality_test="kkt"``).

    On the ordinary row/box KKT path,
    ``residual = hypot(stationarity, complementarity)``. Both components carry
    gradient units:

        stationarity     ||grad f(x) + N^T mu||_2
        complementarity  |s|^T mu / max(1, ||x||_2)

    with ``mu >= 0`` fitted by one augmented nonnegative least-squares over
    ALL nondegenerate facets (explicit rows and box bounds, unit-normalized),
    no active-set window. ``scale = max(||A x||, ||b||, ||N^T mu||)`` and
    ``tolerance`` is the gate in force,
    ``effective_kkt_target() * scale``.
    ``passed`` is the only acceptance decision when the KKT optimality test
    is selected: ``fit_status == "ok"`` and
    ``residual <= effective_kkt_target() * scale``, with no additive
    absolute term, at any finite scale including zero. At scale 0 that
    accepts only a residual of exactly 0. A non-finite residual or a
    non-finite scale fails. ``kkt_normalized`` is NaN when the scale
    is not positive; the decision is still the inequality.
    For a strongly convex objective on one exact set or disjoint exact sets,
    the state-unit path reports ``residual = stationarity`` for a direct
    projector and ``residual = stationarity + complementarity`` for the
    iterative Dykstra witness path. Here stationarity is the projected
    fixed-point error bound, complementarity is zero (or the distance to a
    nearby witness for iterative Dykstra projectors), and scale is max(1,
    ||x||). Then the state error is at most residual for both direct
    projectors and the witness path. This requires an exact
    projector and numerically resolved positive minimum curvature; all other
    paths retain the ordinary gradient-unit residual above.
    On the Dykstra witness path, ``converged`` means that the projector is
    trusted to its configured positional tolerance. That oracle error is not
    amplified or otherwise bounded through the capped Euler step; the
    certificate admits it only with a strict 100x positional margin against
    the requested window. The window is ``effective_kkt_target() * scale``.
    A projector that cannot meet the window returns
    ``fit_status="fit_failed"``.
    ``fit_status`` is ``"ok"``, ``"non_finite"``, ``"fit_failed"``, or ``"too_large"``; any
    non-``"ok"`` status fails the convergence gate closed.
    """
    residual: float
    stationarity: float
    complementarity: float
    scale: float
    tolerance: float
    fit_status: str
    multipliers: Optional[np.ndarray] = None
    # Requested normalized target, or None when the caller did not set one.
    # None selects 1e-4 inside passed. The decision does not read tolerance.
    # Scale 0 is decided by the inequality. A non-finite scale fails.
    kkt_target: Optional[float] = None

    @property
    def passed(self) -> bool:
        """Acceptance decision. This property is the only place it is made.

        ``fit_status == "ok"`` and
        ``residual <= effective_kkt_target() * scale``, with no additive
        absolute term, at any finite scale including zero. A stored
        ``kkt_target`` of ``None`` uses ``1e-4``, the same rule as
        ``ConvergenceConfig.effective_kkt_target()``. At scale 0 the
        inequality accepts only a residual of exactly 0. A non-finite
        residual or a non-finite scale fails. The normalized ratio is not
        consulted.
        """
        if (self.fit_status != "ok"
                or not np.isfinite(self.residual)
                or not np.isfinite(self.scale)):
            return False
        return bool(self.residual <= _effective_kkt_target(self.kkt_target) * self.scale)


@dataclass
class SolverResult:
    """
    Results from optimization solve.
    
    Attributes
    ----------
    t : ndarray
        Time points / iteration indices
    X : ndarray, shape (len(t), n)
        State trajectory
    objective_values : ndarray
        Objective function values along trajectory
    constraint_violations : ndarray
        Maximum constraint violation at each time point
    n_projections : int
        Total number of projection iterations
    converged : bool
        Whether convergence criteria were satisfied
    convergence_reason : str
        Description of why solver stopped
    iterations_used : int
        Actual number of iterations executed
    final_x : ndarray
        Final solution vector
    final_objective : float
        Final objective value
    final_proj_grad_norm : float
        Projected gradient norm at final solution
    spike_times : ndarray
        Time stamps when projection spikes were applied
    spike_deltas : ndarray
        Projection displacements (len(spike_times) × n)
    spike_norms : ndarray
        L2 norm of each spike displacement
    spike_constraints : list of ndarray
        Indices of constraints that were active for each spike event. Row j is
        index j; box facets use the frozen convention: lower facet of coordinate
        i is m + i, upper facet is m + n + i.
    spike_violation_values : list of ndarray
        Positive constraint residuals at the moment each spike was applied
    total_projection_distance : float
        Sum of norms of all spike displacements (cumulative distance)
    joint_feasible : bool
        Whether the final point satisfies rows AND box to feasibility_tol
        (geometric distances). This is THE feasibility verdict; the legacy
        constraint_violations covers rows only, in raw (un-normalized) units.
    max_violation_rows_raw : float
        Max positive row residual max_j (c_j^T x + d_j)_+ in raw user units.
    max_distance_rows : float
        Max row violation as a Euclidean distance (raw residual / ||c_j||).
    max_violation_box : float
        Max box-bound violation (already a distance; unit normals).
    stationarity_residual : float
        LEGACY diagnostic (pre-v0.6): max of stationarity, complementarity,
        and primal defects on an eps-active set with
        eps = max(10 * constraint_tol, 3 * k0 * ||grad f(x)||). The three
        terms carry different units and the value can depend on constraint
        row order at rank-deficient active sets, so it is NOT the
        convergence criterion; see kkt_residual for the authoritative
        certificate. Retained for one compatibility release.
    optimality_test : str
        Which optimality criterion governed the `converged` flag:
        "kkt" (default), "legacy_projected_gradient", or "none".
    kkt_residual : float
        Scale-invariant KKT certificate at the final point:
        hypot(kkt_stationarity_residual, kkt_complementarity_residual), from
        one augmented NNLS over ALL unit-normalized facets (no active-set
        window). Unique under multiplier non-uniqueness and invariant to
        constraint row order and row duplication; the dimensional value
        scales with the objective (kkt_residual / kkt_scale is the
        invariant normalized defect). NaN when the fit failed (see
        kkt_fit_status). Strongly convex exact-projector certificates use
        state units and bound state error instead; see KKTCertificate.
    kkt_stationarity_residual : float
        ||grad f(x) + N^T mu||_2 component of the certificate, or the
        projected state-error term for an exact-projector path.
    kkt_complementarity_residual : float
        |s|^T mu / max(1, ||x||) component (gradient units), or the witness
        displacement in state units for a Dykstra exact-projector path.
    kkt_scale : float
        Scale reference max(||A x||, ||b||, ||N^T mu||) used by the
        acceptance threshold, or max(1, ||x||) for state-unit certificates.
    kkt_tolerance : float
        The gate in force at the final point:
        effective_kkt_target() * kkt_scale. A stored target of None uses
        1e-4. The extended fit and the Dykstra positional window use this
        same product (with scale_gb where that lower bound is what the
        caller has).
    kkt_fit_status : str
        "ok", "non_finite", "fit_failed", or "too_large". Anything but "ok" means the
        certificate could not be evaluated and convergence failed closed.
    kkt_normalized : float
        kkt_residual / kkt_scale when kkt_scale is finite and positive,
        otherwise NaN (the ratio is undefined at scale 0). Reported ratio
        at a positive scale. The acceptance decision is the inequality in
        KKTCertificate.passed, including when this ratio is NaN, and only
        when the KKT optimality test is selected.
    kkt_target : float or None
        Normalized target requested via ConvergenceConfig.kkt_target.
        None when the caller did not set one; the gate then uses 1e-4.
    kkt_multipliers : ndarray or None
        Nonnegative fit coefficients in the certificate row order.  The
        extended path includes candidate normals; the legacy path may leave
        this field unset.
    projection_budget_exhausted : bool
        True when an inner sweep hit the safety cap before reaching joint
        tolerance; the solve is aborted at that iteration with
        convergence_reason='projection_budget_exhausted'.
    projection_truncated_sweeps : int
        Number of extended-path projection sweeps that consumed the configured
        ``max_projection_iters`` cap. In continuation mode these sweeps return
        their truncated point and the outer solve continues; with the default
        mode the first still-infeasible capped sweep aborts.
    explicit_row_event_counts : ndarray or None
        Per-explicit-row committed projection-event counts. None when the
        opt-in observer is disabled.
    implicit_lower_event_counts, implicit_upper_event_counts : ndarray or None
        Per-coordinate implicit-bound event counts. None when disabled.
    explicit_row_events, implicit_lower_events, implicit_upper_events : int or None
        Totals of the corresponding count arrays.
    projection_event_digest : int or None
        Canonical unsigned 64-bit digest of committed candidate IDs, in event
        order, including outer-iteration and within-sweep ordinal tokens. The
        empty observed stream has the fixed offset-basis digest.
    projection_event_digest_algorithm : str or None
        Frozen digest identifier, `fnv1a64-word-v2`, when observation is on.
    observed_total_projection_distance : float or None
        Sum of Euclidean norms of all committed corrections, accumulated by
        the optional observer. Distinct from the legacy
        `total_projection_distance`, which depends on retained spike history
        and is therefore zero on lean solves.
    projection_first_candidate_id, projection_last_candidate_id : int or None
        First and last canonical candidate IDs. Rows use j, implicit lower
        facets m+i, and implicit upper facets m+n+i. None for an empty stream
        or when observation is disabled.
    projection_cap_rechecks : int or None
        Number of inner projection sweeps that consumed the configured cap and
        therefore performed a fresh joint-violation recheck. A recheck can pass
        and allow the outer solve to continue, so this is distinct from the
        terminal `projection_budget_exhausted` flag. None when observation is
        disabled.
    spike_event_kinds, spike_event_indices : list / ndarray
        Parallel per-event metadata.  Legacy rows use ``row``, ``lo`` and
        ``hi``; opt-in candidates use ``cutter`` or ``set``.
    nonlinear_event_counts : dict
        Counts for opt-in candidate events, keyed by event kind and, when
        available, by candidate name/index.
    max_violation_nonlinear : float
        Final maximum normalized violation over the opt-in candidate family.
    decay_levels : list of float or None
        Absolute k0 used on each level that actually ran, when
        ``k0_decay_floor`` is set. None on the constant-k0 path.
    decay_iterations : list of int or None
        Outer iterations spent on each corresponding level. None on the
        constant-k0 path. ``iterations_used`` is the sum of this list.
        ``n_projections`` and ``total_projection_distance`` are the sums
        across those levels, as are ``projection_truncated_sweeps``,
        ``dykstra_inner_cap_hits``, and the numeric observer counters
        (event totals, per-id counts, observed distance, cap rechecks,
        nonlinear event counts). ``projection_event_digest`` cannot be
        summed; it is the last level's digest. The candidate-id endpoints
        are the first id of the earliest level that observed an event and
        the last id of the latest such level. A recorded trajectory
        concatenates every level. Compiled backends stay lean, with
        one-element ``t`` equal to the summed iteration count.
    """
    t: np.ndarray
    X: np.ndarray
    objective_values: np.ndarray
    constraint_violations: np.ndarray
    n_projections: int
    converged: bool
    convergence_reason: str
    iterations_used: int
    final_x: np.ndarray
    final_objective: float
    final_proj_grad_norm: float
    spike_times: np.ndarray
    spike_deltas: np.ndarray
    spike_norms: np.ndarray
    spike_constraints: List[np.ndarray]
    spike_violation_values: List[np.ndarray]
    total_projection_distance: float
    joint_feasible: bool = False
    max_violation_rows_raw: float = 0.0
    max_distance_rows: float = 0.0
    max_violation_box: float = 0.0
    stationarity_residual: float = float("nan")
    projection_budget_exhausted: bool = False
    projection_truncated_sweeps: int = 0
    # --- v0.6.0 scale-invariant KKT certificate at the final point ---------
    # Always computed at the final iterate regardless of optimality_test, so
    # every solve reports the same authoritative optimality diagnostic. The
    # convergence FLAG uses it only when optimality_test="kkt".
    optimality_test: str = "kkt"
    kkt_residual: float = float("nan")
    kkt_stationarity_residual: float = float("nan")
    kkt_complementarity_residual: float = float("nan")
    kkt_scale: float = float("nan")
    kkt_tolerance: float = float("nan")
    kkt_fit_status: str = "not_computed"
    kkt_normalized: float = float("nan")
    kkt_target: Optional[float] = None
    kkt_multipliers: Optional[np.ndarray] = None
    explicit_row_event_counts: Optional[np.ndarray] = None
    implicit_lower_event_counts: Optional[np.ndarray] = None
    implicit_upper_event_counts: Optional[np.ndarray] = None
    explicit_row_events: Optional[int] = None
    implicit_lower_events: Optional[int] = None
    implicit_upper_events: Optional[int] = None
    projection_event_digest: Optional[int] = None
    projection_event_digest_algorithm: Optional[str] = None
    observed_total_projection_distance: Optional[float] = None
    projection_first_candidate_id: Optional[int] = None
    projection_last_candidate_id: Optional[int] = None
    projection_cap_rechecks: Optional[int] = None
    spike_event_kinds: List[str] = field(default_factory=list)
    spike_event_indices: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=int))
    nonlinear_event_counts: Dict[str, int] = field(default_factory=dict)
    max_violation_nonlinear: float = 0.0
    # Dykstra diagnostics.  Each entry aggregates one outer Euler/projection
    # sweep, so callers can see the cost of the inner exact-set projection
    # without reconstructing it from the event stream.
    dykstra_inner_iterations: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=int))
    dykstra_inner_projection_events: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=int))
    dykstra_inner_converged: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=bool))
    dykstra_inner_cap_hits: int = 0
    # Absolute k0 and outer-iteration count per level that actually ran.
    # None unless k0_decay_floor is set, so existing callers are unchanged.
    decay_levels: Optional[List[float]] = None
    decay_iterations: Optional[List[int]] = None

    @property
    def inner_iterations(self) -> np.ndarray:
        """Alias for per-outer-step Dykstra cycle counts."""
        return self.dykstra_inner_iterations

    @property
    def inner_projection_events(self) -> np.ndarray:
        """Alias for per-outer-step Dykstra member-event counts."""
        return self.dykstra_inner_projection_events

    @property
    def dykstra_inner_iterations_per_step(self) -> np.ndarray:
        """Explicit per-outer-step spelling of ``dykstra_inner_iterations``."""
        return self.dykstra_inner_iterations

    @property
    def dykstra_inner_projection_events_per_step(self) -> np.ndarray:
        """Explicit per-outer-step spelling of inner event counts."""
        return self.dykstra_inner_projection_events
    
    def summary(self) -> str:
        """Generate summary statistics string."""
        lines = [
            "Solver Result Summary:",
            f"  Converged: {self.converged}",
            f"  Convergence reason: {self.convergence_reason}",
            f"  Iterations used: {self.iterations_used}",
            f"  Final objective: {self.final_objective:.6e}",
            f"  Joint feasible: {self.joint_feasible} "
            f"(rows dist={self.max_distance_rows:.2e}, box={self.max_violation_box:.2e})",
            f"  KKT certificate: residual={self.kkt_residual:.6e} "
            f"(tol={self.kkt_tolerance:.2e}, scale={self.kkt_scale:.2e}, "
            f"status={self.kkt_fit_status})",
        ]
        if self.kkt_target is not None:
            lines.append(
                f"  KKT normalized: {self.kkt_normalized:.6e} "
                f"(target={self.kkt_target:.2e})")
        lines.extend([
            f"  eps-KKT residual (legacy NNLS): {self.stationarity_residual:.6e}",
            f"  Final proj. gradient norm (legacy heuristic): {self.final_proj_grad_norm:.6e}",
            f"  Max row violation at final point (raw): {self.max_violation_rows_raw:.6e}",
            f"  Total projections: {self.n_projections}",
            f"  Total spikes recorded: {len(self.spike_times)}",
        ])
        if self.projection_budget_exhausted:
            lines.append("  WARNING: projection budget exhausted (solve aborted)")
        if self.projection_truncated_sweeps:
            lines.append(f"  Truncated projection sweeps: {self.projection_truncated_sweeps}")
        if self.dykstra_inner_cap_hits:
            lines.append(
                f"  Dykstra inner cap hits: {self.dykstra_inner_cap_hits}")
        if self.decay_levels is not None:
            lines.append(
                f"  k0 decay levels: {len(self.decay_levels)} "
                f"(final k0={self.decay_levels[-1]:.6e})")

        if len(self.spike_norms) > 0:
            lines.append(f"  Avg spike norm: {self.spike_norms.mean():.6e}")
        lines.append(f"  Total projection distance: {self.total_projection_distance:.6e}")
        lines.append(f"  Final solution: {self.final_x}")
        return "\n".join(lines) + "\n"


def _automatic_projection_cap(problem: "OptimizationProblem",
                              config: "SolverConfig",
                              n_candidates: int = 0,
                              decay: bool = False) -> int:
    """Inner-sweep watchdog for this problem/config.

    ``max(1000, 10 * (rows + box facets + candidates))``. ``decay=True``
    raises that to ``max(5000, ...)`` because the staircase exhausts the
    1000 default on a stiff target QP. There is one implementation:
    ``SNNSolver._resolve_projection_cap`` and the decay recommender both
    call this, so a probe raises the cap exactly when a real decay run
    would.
    """
    n_facets = ((problem.n_vars if config.lower_bound is not None else 0)
                + (problem.n_vars if config.upper_bound is not None else 0))
    cap = max(1000, 10 * (problem.n_constraints + n_facets + int(n_candidates)))
    if decay:
        cap = max(5000, cap)
    return int(cap)


class SNNSolver:
    """
    SNN-inspired solver for constrained convex optimization.
    
    Implements gradient descent with discrete boundary projections to solve
    quadratic and linear programs with linear inequality constraints.
    
    Parameters
    ----------
    problem : OptimizationProblem
        The optimization problem to solve
    config : SolverConfig, optional
        Solver configuration parameters
    """
    
    def __init__(self, problem: OptimizationProblem, config: Optional[SolverConfig] = None):
        self.problem = problem
        self.config = config or SolverConfig()

        # Nonlinear/conic candidates are an explicitly opt-in Python path.  Do
        # this dispatch guard before any backend-specific setup so unsupported
        # combinations fail with a useful message rather than a later,
        # misleading kernel/trajectory error.
        self._nonlinear_candidates = tuple(
            getattr(self.problem, "nonlinear_candidates", ()) or ())
        self._native_descriptor_cache = None
        # Single-shot mode: only direct exact projectors on disjoint coordinates
        # and no rows or scalar box, so one projection per Euler step IS the
        # exact set projection and the greedy winner sweep is not needed.
        self._single_shot = self._single_shot_eligible()
        if self._nonlinear_candidates:
            unsupported = []
            native_backend = self.config.backend in _C_BACKENDS
            if (not native_backend and not self.config.record_trajectory
                    and not self._single_shot):
                unsupported.append("record_trajectory=False (lean path)")
            if self.config.transform is not None:
                unsupported.append("transform")
            if self.config.integration_method != "euler":
                unsupported.append(
                    f"integration_method={self.config.integration_method!r}")
            if self.config.projection_method != "adaptive":
                unsupported.append(
                    f"projection_method={self.config.projection_method!r}")
            if unsupported:
                raise ValueError(
                    "nonlinear_candidates are supported only with the Python "
                    "recorded Euler adaptive path; unsupported combination: "
                    + ", ".join(unsupported))
            self._validate_candidate_coordinates()
            if native_backend:
                # Validate the descriptor boundary before importing the
                # optional extension, so unsupported callbacks fail with
                # the actionable candidate-index/backend message promised by
                # the public API.
                self._native_descriptor_cache = self._native_candidate_descriptors()

        # Diagonal Hessian fast-path hint. None = dense A (the usual case). Set
        # to the length-n diagonal by the transform path (e.g. eigenbasis) so the
        # O(n^2) A @ x step collapses to an O(n) elementwise product.
        self._a_diag = None

        # Auto-compute k0 from Lipschitz constant if not provided
        if self.config.k0 is None:
            self._k0 = self._compute_adaptive_k0()
        else:
            self._k0 = self.config.k0
        
        # Pre-compute constraint norms squared for efficiency
        if self.problem.n_constraints > 0:
            C = self.problem.C
            if _issparse(C):
                self._c_norms_sq = np.asarray(C.multiply(C).sum(axis=1)).ravel()
            else:
                self._c_norms_sq = np.sum(C ** 2, axis=1)
        else:
            self._c_norms_sq = np.array([])

        # Normalized-distance selection scales: dist_j = (c_j^T x + d_j) / ||c_j||.
        # Zero rows are screened here: with c_j = 0 the row is either redundant
        # (d_j <= tol: never violated, scale 0 makes it inert in selection) or a
        # certificate that the problem is infeasible (d_j > tol: 0 <= -d_j < 0).
        self._c_norms = np.sqrt(self._c_norms_sq)
        with np.errstate(divide="ignore"):
            self._row_scale = np.where(self._c_norms > 1e-12,
                                       1.0 / np.maximum(self._c_norms, 1e-300), 0.0)
        if self.problem.n_constraints > 0:
            degenerate = self._c_norms <= 1e-12
            if np.any(degenerate & (np.asarray(self.problem.d).ravel()
                                    > self.config.constraint_tol)):
                bad = int(np.argmax(degenerate & (np.asarray(self.problem.d).ravel()
                                                  > self.config.constraint_tol)))
                raise ValueError(
                    f"constraint row {bad} has a zero normal and d > 0: the "
                    f"problem is certifiably infeasible (0 <= {-self.problem.d[bad]})")

        # The legacy fixed-step projection predates the unified facet sweep and
        # cannot enforce box bounds correctly; fail fast rather than silently
        # reintroduce the clip-after-project defect.
        if (self.config.observe_projection_events
                and self.config.projection_method != 'adaptive'):
            raise ValueError(
                "observe_projection_events=True supports "
                "projection_method='adaptive' only")
        if (self.config.projection_method == 'fixed'
                and (self.config.lower_bound is not None
                     or self.config.upper_bound is not None)):
            raise ValueError(
                "projection_method='fixed' does not support box bounds since "
                "v0.5.0 (the terminal clip was removed as a correctness defect); "
                "use projection_method='adaptive'")

        # Inner-sweep safety watchdog (see SolverConfig.max_projection_iters).
        # solve() recomputes this when a decay floor is set and the cap was
        # left automatic, so a floor assigned after construction is honored.
        self._resolve_projection_cap()
        self._projection_budget_exhausted = False
        self._projection_truncated_sweeps = 0
        self._decay_levels = None
        self._decay_iterations = None

        # Pre-compute the constraint Gram matrix G = C C^T (the constraint-
        # coupling / recurrent matrix). Both the compiled C kernel and the
        # Python adaptive projection use it for the event-driven update: a
        # projection spike on constraint j applies the lateral update
        # g <- g - k1 * G[:,j] (O(m)) instead of recomputing C x (O(m*n)).
        # Built for dense C with m <= _MAX_GRAM_M; sparse C or larger m keeps
        # the residual-recompute path (and backend='c' then raises).
        self._c_gram = None
        if (self.problem.n_constraints > 0
                and not _issparse(self.problem.C)
                and self.problem.n_constraints <= _MAX_GRAM_M):
            C = np.asarray(self.problem.C, dtype=float)
            self._c_gram = np.ascontiguousarray(C @ C.T, dtype=np.float64)

        # Storage for trajectory segments
        self._t_segments: List[np.ndarray] = []
        self._x_segments: List[np.ndarray] = []
        self._n_projections = 0
        self._spike_times: List[float] = []
        self._spike_deltas: List[np.ndarray] = []
        self._spike_constraints: List[np.ndarray] = []
        self._spike_violation_values: List[np.ndarray] = []
        self._spike_event_kinds: List[str] = []
        self._spike_event_indices: List[int] = []
        self._nonlinear_event_counts: Dict[str, int] = {}
        self._dykstra_inner_iterations: List[int] = []
        self._dykstra_inner_projection_events: List[int] = []
        self._dykstra_inner_converged: List[bool] = []
        self._dykstra_inner_cap_hits = 0
        self._reset_projection_event_observer()
        
        # Convergence tracking
        self._converged = False
        self._convergence_reason = "max_iterations"
        self._iterations_used = 0

    def _validate_candidate_coordinates(self) -> None:
        """Validate candidate coordinate declarations against ``n_vars``."""
        n = self.problem.n_vars
        def validate(candidate, path: str) -> None:
            coords = getattr(candidate, "coordinates", None)
            if coords is None:
                coords_tuple = None
            else:
                try:
                    coords_tuple = tuple(int(i) for i in coords)
                except (TypeError, ValueError) as exc:  # defensive for hand-made objects
                    raise ValueError(
                        f"nonlinear candidate {path} has invalid coordinates") from exc
                if (len(set(coords_tuple)) != len(coords_tuple)
                        or any(i < 0 or i >= n for i in coords_tuple)):
                    raise ValueError(
                        f"nonlinear candidate {path} coordinates must be unique indices "
                        f"in [0, {n})")
            if isinstance(candidate, DykstraProjector):
                for member_index, member in enumerate(candidate.members):
                    validate(member, f"{path} member {member_index}")

        for q, candidate in enumerate(self._nonlinear_candidates):
            validate(candidate, str(q))

    @staticmethod
    def _candidate_kind(candidate: Union[CutterCandidate, ProjectorCandidate]) -> str:
        return "cutter" if isinstance(candidate, CutterCandidate) else "set"

    # Descriptor layout consumed by snn_qp_extended.hpp.  Keep this as one
    # named constant because the C++ binding validates the width at its choke
    # point and hidden parity fixtures inspect the packed arrays directly.
    _EXT_DESCRIPTOR_WIDTH = 11

    def _native_candidate_descriptors(self):
        """Serialize built-in set candidates and spectral cutters for C++.

        The native path accepts only immutable built-ins.  All affine factors
        are taken from the Python candidate (which computed them at
        construction time), so the extension never factorizes a user matrix
        and never receives a Python callback.
        """
        coords_data: List[int] = []
        numeric_data: List[float] = []
        top_meta: List[List[int]] = []
        member_meta: List[List[int]] = []

        def fail(path: str, detail: str):
            raise ValueError(
                f"backend='c' does not support nonlinear candidate {path}: "
                f"{detail}; use backend='python'")

        def add_coords(values) -> Tuple[int, int]:
            if values is None:
                return 0, 0
            vals = tuple(int(v) for v in values)
            offset = len(coords_data)
            coords_data.extend(vals)
            return offset, len(vals)

        def add_data(values) -> Tuple[int, int]:
            vals = [float(v) for v in values]
            if not np.all(np.isfinite(np.asarray(vals, dtype=float))):
                raise ValueError("native candidate descriptor data must be finite")
            offset = len(numeric_data)
            numeric_data.extend(vals)
            return offset, len(vals)

        def matrix_set_descriptor(candidate, path: str, kdata: dict):
            """Cross-check factory closures, metadata, and coordinate order."""
            is_cutter = isinstance(candidate, CutterCandidate)
            callback = candidate.value if is_cutter else candidate.project
            stamp = getattr(callback, "_snn_native_set", None)
            family = kdata.get("set")
            token = (_SNN_NATIVE_SPECTRAL_TOKEN if family == "spectral_ball"
                     else _SNN_NATIVE_PSD_TOKEN)
            if (not isinstance(stamp, dict) or stamp.get("token") is not token
                    or stamp.get("family") != family
                    or stamp.get("coordinates") != candidate.coordinates):
                fail(path, "matrix-set callback lacks a matching native factory stamp")
            certificate_project = kdata.get("euclidean_project")
            if is_cutter:
                if (stamp.get("jacobian") is not candidate.jacobian
                        or stamp.get("project") is not certificate_project):
                    fail(path, "spectral cutter callbacks do not match the factory stamp")
                project_stamp = getattr(certificate_project, "_snn_native_set", None)
                if (not isinstance(project_stamp, dict)
                        or any(project_stamp.get(key) != stamp.get(key)
                               for key in ("token", "family", "shape", "radius",
                                           "coordinates"))):
                    fail(path, "spectral certificate projector stamp does not match")
            elif certificate_project is not candidate.project:
                fail(path, "matrix-set certificate projector does not match the factory")
            try:
                shape = tuple(kdata.get("shape", ()))
                if family == "spectral_ball":
                    rows, cols = stamp["shape"]
                    radius = float(stamp["radius"])
                    valid = (shape == (rows, cols)
                             and float(kdata.get("radius", np.nan)) == radius
                             and np.isfinite(radius) and radius >= 0)
                else:
                    rows = cols = stamp["n"]
                    radius = None
                    valid = (shape == (rows, cols)
                             and kdata.get("packed_dimension") == rows * (rows + 1) // 2)
                valid = (valid and isinstance(rows, (int, np.integer))
                         and isinstance(cols, (int, np.integer))
                         and rows > 0 and cols > 0)
            except (TypeError, ValueError, KeyError):
                valid = False
            if not valid:
                fail(path, "matrix-set shape/radius metadata does not match the factory stamp")
            if rows > 8 or cols > 8:
                cap = "8x8" if family == "spectral_ball" else "n=8"
                fail(path, f"{family} exceeds the native {cap} cap")
            size = rows * cols if family == "spectral_ball" else rows * (rows + 1) // 2
            coords = candidate.coordinates
            if coords is None:
                if self.problem.n_vars != size:
                    fail(path, f"matrix block needs {size} entries, "
                         f"but the ambient state has {self.problem.n_vars}")
                coord_offset, coord_count = 0, 0
            else:
                if len(coords) != size:
                    fail(path, f"matrix block coordinates must cover {size} entries")
                coord_offset, coord_count = add_coords(coords)
            data_offset, data_count = add_data([] if radius is None else [radius])
            kind = (7 if is_cutter else 6) if family == "spectral_ball" else 8
            return [kind, coord_offset, coord_count, -1, 0, 0,
                    rows, cols if family == "spectral_ball" else 0, 0,
                    data_offset, data_count]

        def descriptor(candidate, path: str, destination: List[List[int]]) -> int:
            if not isinstance(candidate, (CutterCandidate, ProjectorCandidate)):
                fail(path, f"unsupported type {type(candidate).__name__!r}")
            kdata = getattr(candidate, "kkt_data", None)
            if isinstance(candidate, CutterCandidate):
                if (destination is member_meta or not isinstance(kdata, dict)
                        or kdata.get("set") != "spectral_ball"):
                    fail(path, "callbacks/cutters require backend='python'")
                destination.append(matrix_set_descriptor(candidate, path, kdata))
                return len(destination) - 1
            if isinstance(candidate, DykstraProjector):
                members = tuple(candidate.members)
                member_offset = len(member_meta)
                for i, member in enumerate(members):
                    member_path = f"{path} member {i}"
                    if isinstance(member, DykstraProjector):
                        fail(member_path, "nested Dykstra projectors are not native built-ins")
                    if candidate.coordinates is not None:
                        block = set(candidate.coordinates)
                        member_coords = getattr(member, "coordinates", None)
                        if member_coords is None:
                            if len(block) != self.problem.n_vars:
                                fail(member_path,
                                     "ambient member is outside the scoped Dykstra block")
                        elif not set(member_coords).issubset(block):
                            fail(member_path,
                                 "member coordinates are outside the scoped Dykstra block")
                    descriptor(member, member_path, member_meta)
                kdata = getattr(candidate, "kkt_data", None)
                tolerance = float(getattr(candidate, "tolerance", 0.0))
                max_iterations = int(getattr(candidate, "max_iterations", 0))
                if (not np.isfinite(tolerance) or tolerance <= 0
                        or max_iterations <= 0):
                    fail(path, "invalid Dykstra tolerance or iteration cap")
                coord_offset, coord_count = add_coords(candidate.coordinates)
                data_offset, data_count = add_data([tolerance])
                row = [5, coord_offset, coord_count, -1,
                       member_offset, len(members), max_iterations, 0, 0,
                       data_offset, data_count]
                destination.append(row)
                return len(destination) - 1

            kdata = getattr(candidate, "kkt_data", None)
            if not isinstance(kdata, dict):
                fail(path, "opaque projector callbacks require backend='python' "
                     "(for a box such as np.clip, use box_projector)")
            set_name = kdata.get("set")
            if set_name in ("spectral_ball", "psd_cone"):
                destination.append(matrix_set_descriptor(candidate, path, kdata))
                return len(destination) - 1
            coords = getattr(candidate, "coordinates", None)
            coord_offset, coord_count = add_coords(coords)
            if set_name == "ball":
                if coords is None:
                    fail(path, "ball projector is missing its coordinate declaration")
                radius = float(kdata.get("radius"))
                center = np.asarray(kdata.get("center"), dtype=float).reshape(-1)
                if center.size != len(coords):
                    fail(path, "ball center and coordinates have different lengths")
                data_offset, data_count = add_data([radius, *center])
                row = [0, coord_offset, coord_count, -1, 0, 0, 0, 0, 0,
                       data_offset, data_count]
            elif set_name == "box":
                lower = np.asarray(kdata.get("lower"), dtype=float).reshape(-1)
                upper = np.asarray(kdata.get("upper"), dtype=float).reshape(-1)
                size = len(coords) if coords is not None else self.problem.n_vars
                if coords is None and lower.size == upper.size == 1:
                    lower = np.repeat(lower, size)
                    upper = np.repeat(upper, size)
                if lower.size != size or upper.size != size:
                    fail(path, f"box bounds need {size} entries per side")
                if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
                    fail(path, "box bounds must be ordered and not NaN")
                # One-sided bounds travel as +-DBL_MAX so the descriptor data
                # stays finite.  The kernel only compares against them (a
                # clip), so the sentinel never enters any arithmetic.
                big = np.finfo(float).max
                lower = np.where(lower == -np.inf, -big, lower)
                upper = np.where(upper == np.inf, big, upper)
                data_offset, data_count = add_data([*lower, *upper])
                row = [9, coord_offset, coord_count, -1, 0, 0, size, 0, 0,
                       data_offset, data_count]
            elif set_name in ("soc", "scaled_soc"):
                if coords is None or len(coords) < 2:
                    fail(path, "SOC projector needs scalar and lateral coordinates")
                t_index = int(coords[0])
                if set(coords[1:]) & {t_index}:
                    fail(path, "SOC scalar coordinate overlaps its lateral block")
                mu = float(kdata.get("mu", 1.0))
                data_offset, data_count = add_data(
                    [mu] if set_name == "scaled_soc" else [])
                row = [1 if set_name == "soc" else 2, coord_offset,
                       coord_count, t_index, 0, 0, 0, 0, 0,
                       data_offset, data_count]
            elif isinstance(candidate, AffineSubspaceProjector) or set_name == "affine_subspace":
                if coords is not None and tuple(coords) != tuple(range(self.problem.n_vars)):
                    fail(path, "affine coordinates must be in ambient order")
                B = np.asarray(getattr(candidate, "B", None), dtype=float)
                h = np.asarray(getattr(candidate, "h", None), dtype=float).reshape(-1)
                correction = np.asarray(
                    getattr(candidate, "_projection_correction_map", None),
                    dtype=float)
                graph_inverse = np.asarray(
                    getattr(candidate, "_graph_inverse", None), dtype=float)
                if (B.ndim != 2 or h.size != B.shape[0]
                        or correction.shape != (B.shape[1], B.shape[0])
                        or graph_inverse.shape != (B.shape[1], B.shape[1])):
                    fail(path, "affine projector is missing precomputed factors")
                local_size = (len(coords)
                              if coords is not None else self.problem.n_vars)
                if local_size not in (B.shape[1], B.shape[1] + B.shape[0]):
                    fail(path, "affine coordinates do not match equality or graph dimension")
                graph_map = graph_inverse @ B.T
                data_offset, data_count = add_data(
                    [*B.reshape(-1), *h, *correction.reshape(-1),
                     *graph_map.reshape(-1)])
                row = [3, coord_offset, coord_count, -1, 0, 0,
                       B.shape[1], B.shape[0], 0, data_offset, data_count]
            elif set_name == "halfspace":
                normal = np.asarray(kdata.get("normal"), dtype=float).reshape(-1)
                offset = float(kdata.get("offset"))
                if coords is not None and len(coords) != normal.size:
                    fail(path, "halfspace normal and coordinates have different lengths")
                if coords is None and normal.size != self.problem.n_vars:
                    fail(path, "ambient halfspace normal has the wrong dimension")
                # Halfspace coordinates are stored in the same packed array as
                # every other descriptor; the normal itself stays in data.
                if coords is None:
                    coord_offset, coord_count = 0, 0
                data_offset, data_count = add_data([*normal, offset])
                row = [4, coord_offset, coord_count, -1, 0, 0,
                       normal.size, 0, 0, data_offset, data_count]
            else:
                fail(path, f"unsupported projector set {set_name!r}")

            destination.append(row)
            return len(destination) - 1

        for q, candidate in enumerate(self._nonlinear_candidates):
            descriptor(candidate, str(q), top_meta)
        if not top_meta:
            raise ValueError("backend='c' native descriptor list is empty")
        return (
            np.ascontiguousarray(np.asarray(top_meta, dtype=np.int64)),
            np.ascontiguousarray(np.asarray(member_meta, dtype=np.int64)
                                 .reshape((-1, self._EXT_DESCRIPTOR_WIDTH))),
            np.ascontiguousarray(np.asarray(coords_data, dtype=np.int64)),
            np.ascontiguousarray(np.asarray(numeric_data, dtype=np.float64)),
        )

    def _candidate_id(self, index: int) -> int:
        """Canonical ID for a nonlinear candidate (bound slots stay reserved)."""
        return self.problem.n_constraints + 2 * self.problem.n_vars + int(index)

    def _candidate_vector(self, raw: Any, candidate, *, label: str,
                          allow_scalar: bool = False) -> np.ndarray:
        """Coerce a callback vector to ambient coordinates."""
        n = self.problem.n_vars
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 0:
            if allow_scalar:
                return arr.reshape(1)
            raise ValueError(f"nonlinear candidate {label} returned a scalar vector")
        arr = arr.reshape(-1)
        coords = getattr(candidate, "coordinates", None)
        if arr.size == n:
            out = arr
        elif coords is not None and arr.size == len(coords):
            out = np.zeros(n, dtype=float)
            out[list(coords)] = arr
        else:
            expected = f"{n}"
            if coords is not None:
                expected += f" or {len(coords)} local"
            raise ValueError(
                f"nonlinear candidate {label} returned a vector of length "
                f"{arr.size}; expected {expected}")
        if not np.all(np.isfinite(out)):
            raise ValueError(f"nonlinear candidate {label} returned non-finite data")
        return np.asarray(out, dtype=float)

    def _evaluate_nonlinear_candidate(self, index: int, x: np.ndarray) -> dict:
        """Evaluate and validate one candidate, returning a cached score/data dict."""
        candidate = self._nonlinear_candidates[index]
        kind = self._candidate_kind(candidate)
        label = getattr(candidate, "name", f"candidate[{index}]")
        if kind == "cutter":
            try:
                value_raw = candidate.value(x)
                value_arr = np.asarray(value_raw, dtype=float).reshape(-1)
            except Exception as exc:
                raise ValueError(
                    f"cutter candidate {index} ({label!r}) value callback failed") from exc
            if value_arr.size != 1 or not np.isfinite(value_arr[0]):
                raise ValueError(
                    f"cutter candidate {index} ({label!r}) value must be one finite scalar")
            try:
                jac = self._candidate_vector(
                    candidate.jacobian(x), candidate,
                    label=f"{index} ({label!r}) jacobian")
            except Exception as exc:
                if isinstance(exc, ValueError):
                    raise
                raise ValueError(
                    f"cutter candidate {index} ({label!r}) jacobian callback failed") from exc
            norm_sq = float(jac @ jac)
            value = float(value_arr[0])
            if not np.isfinite(norm_sq):
                raise ValueError(
                    f"cutter candidate {index} ({label!r}) jacobian norm is non-finite")
            if value > self.config.constraint_tol and norm_sq <= 1e-24:
                raise ValueError(
                    f"cutter candidate {index} ({label!r}) has a near-zero gradient "
                    "at a violated point")
            norm = float(np.sqrt(norm_sq))
            score = max(value, 0.0) / norm if norm > 1e-12 else 0.0
            return {"candidate": candidate, "kind": kind, "index": index,
                    "value": value, "jacobian": jac, "norm": norm,
                    "norm_sq": norm_sq, "score": float(score)}

        # Exact projector candidate.
        try:
            projected_raw = candidate.project(x)
        except Exception as exc:
            raise ValueError(
                f"projector candidate {index} ({label!r}) project callback failed") from exc
        projected = self._candidate_vector(
            projected_raw, candidate, label=f"{index} ({label!r}) projection")
        delta = projected - x
        coords = getattr(candidate, "coordinates", None)
        if coords is not None:
            outside = np.ones(self.problem.n_vars, dtype=bool)
            outside[list(coords)] = False
            if np.any(np.abs(delta[outside]) > 1e-12):
                raise ValueError(
                    f"projector candidate {index} ({label!r}) changed coordinates "
                    "outside its declaration")
            score = float(np.linalg.norm(delta[list(coords)]))
        else:
            score = float(np.linalg.norm(delta))
        if not np.isfinite(score):
            raise ValueError(
                f"projector candidate {index} ({label!r}) returned non-finite data")
        # DykstraProjector keeps a callback-local diagnostics record so its
        # exact-set projection can remain a normal one-vector callback.  Copy
        # the event list here because subsequent score probes reuse the same
        # mutable record in place.
        dykstra_diag = getattr(candidate.project, "_dykstra_diagnostics", None)
        if isinstance(dykstra_diag, dict):
            dykstra_diag = dict(dykstra_diag)
            dykstra_diag["events"] = [
                dict(event) for event in dykstra_diag.get("events", ())]
        return {"candidate": candidate, "kind": kind, "index": index,
                "projected": projected, "delta": delta, "score": score,
                "dykstra_diagnostics": dykstra_diag}

    def _validate_nonlinear_callbacks(self, x: np.ndarray) -> None:
        """Run a construction-time state check for callback dimensions/finiteness."""
        for index in range(len(self._nonlinear_candidates)):
            self._evaluate_nonlinear_candidate(index, x)

    def _record_nonlinear_event(self, kind: str, index: int) -> None:
        """Increment the public candidate-kind/name event counters."""
        counts = self._nonlinear_event_counts
        counts[kind] = int(counts.get(kind, 0)) + 1
        key = f"{kind}:{int(index)}"
        counts[key] = int(counts.get(key, 0)) + 1
        candidate = self._nonlinear_candidates[index]
        name = getattr(candidate, "name", None)
        if name and str(name) != kind:
            counts[str(name)] = int(counts.get(str(name), 0)) + 1

    def _append_spike_event_history(self, info: dict) -> None:
        """Append parallel kind/index metadata for committed spike info."""
        ids = np.asarray(info.get("constraints", ()), dtype=int).reshape(-1)
        m = self.problem.n_constraints
        n = self.problem.n_vars
        for candidate_id in ids:
            cid = int(candidate_id)
            if cid < m:
                kind, index = "row", cid
            elif cid < m + n:
                kind, index = "lo", cid - m
            elif cid < m + 2 * n:
                kind, index = "hi", cid - m - n
            else:
                q = cid - m - 2 * n
                # The projection methods only emit valid IDs; retain a clear
                # internal error if a future method violates that invariant.
                if q < 0 or q >= len(self._nonlinear_candidates):
                    raise AssertionError(f"invalid nonlinear candidate id {cid}")
                kind = self._candidate_kind(self._nonlinear_candidates[q])
                index = q
            self._spike_event_kinds.append(kind)
            self._spike_event_indices.append(int(index))

    def _reset_projection_event_observer(self) -> None:
        """Reset the optional constant-memory projection-event observer."""
        self._nonlinear_event_counts = {}
        if self.config.observe_projection_events:
            self._explicit_row_event_counts = np.zeros(
                self.problem.n_constraints, dtype=np.int64)
            self._implicit_lower_event_counts = np.zeros(
                self.problem.n_vars, dtype=np.int64)
            self._implicit_upper_event_counts = np.zeros(
                self.problem.n_vars, dtype=np.int64)
            self._projection_event_digest = _EVENT_DIGEST_OFFSET
            self._observed_total_projection_distance = 0.0
            self._projection_first_candidate_id = None
            self._projection_last_candidate_id = None
            self._projection_cap_rechecks = 0
        else:
            self._explicit_row_event_counts = None
            self._implicit_lower_event_counts = None
            self._implicit_upper_event_counts = None
            self._projection_event_digest = None
            self._observed_total_projection_distance = None
            self._projection_first_candidate_id = None
            self._projection_last_candidate_id = None
            self._projection_cap_rechecks = None

    def _observe_nonlinear_event(self, kind: str, index: int,
                                 outer_iteration: int, ordinal: int,
                                 correction_norm: float) -> None:
        """Record one committed opt-in candidate event.

        The legacy row/facet observer remains untouched.  This companion uses
        the same canonical digest token format and reserves the candidate ID
        range above all row and bound slots.
        """
        self._record_nonlinear_event(kind, index)
        if self._explicit_row_event_counts is None:
            return
        candidate_id = self._candidate_id(index)
        if self._projection_first_candidate_id is None:
            self._projection_first_candidate_id = int(candidate_id)
        self._projection_last_candidate_id = int(candidate_id)
        for word in (outer_iteration, ordinal, candidate_id):
            self._projection_event_digest = (
                (self._projection_event_digest ^ (int(word) + 1))
                * _EVENT_DIGEST_PRIME
            ) & _UINT64_MASK
        self._observed_total_projection_distance += float(correction_norm)

    def _observe_projection_event(self, kind: str, index: int,
                                  outer_iteration: int, ordinal: int,
                                  correction_norm: float) -> None:
        """Record one already-committed adaptive projection event."""
        if self._explicit_row_event_counts is None:
            return

        m = self.problem.n_constraints
        n = self.problem.n_vars
        if kind == "row":
            self._explicit_row_event_counts[index] += 1
            candidate_id = index
        elif kind == "lo":
            self._implicit_lower_event_counts[index] += 1
            candidate_id = m + index
        elif kind == "hi":
            self._implicit_upper_event_counts[index] += 1
            candidate_id = m + n + index
        else:  # pragma: no cover - internal invariant
            raise AssertionError(f"unknown projection event kind {kind!r}")

        if self._projection_first_candidate_id is None:
            self._projection_first_candidate_id = int(candidate_id)
        self._projection_last_candidate_id = int(candidate_id)
        for word in (outer_iteration, ordinal, candidate_id):
            self._projection_event_digest = (
                (self._projection_event_digest ^ (int(word) + 1))
                * _EVENT_DIGEST_PRIME
            ) & _UINT64_MASK
        self._observed_total_projection_distance += float(correction_norm)

    def _projection_event_result_fields(self) -> dict:
        """Return detached observer fields for SolverResult construction."""
        if self._explicit_row_event_counts is None:
            return {
                "explicit_row_event_counts": None,
                "implicit_lower_event_counts": None,
                "implicit_upper_event_counts": None,
                "explicit_row_events": None,
                "implicit_lower_events": None,
                "implicit_upper_events": None,
                "projection_event_digest": None,
                "projection_event_digest_algorithm": None,
                "observed_total_projection_distance": None,
                "projection_first_candidate_id": None,
                "projection_last_candidate_id": None,
                "projection_cap_rechecks": None,
            }

        row_counts = self._explicit_row_event_counts.copy()
        lower_counts = self._implicit_lower_event_counts.copy()
        upper_counts = self._implicit_upper_event_counts.copy()
        return {
            "explicit_row_event_counts": row_counts,
            "implicit_lower_event_counts": lower_counts,
            "implicit_upper_event_counts": upper_counts,
            "explicit_row_events": int(row_counts.sum(dtype=np.int64)),
            "implicit_lower_events": int(lower_counts.sum(dtype=np.int64)),
            "implicit_upper_events": int(upper_counts.sum(dtype=np.int64)),
            "projection_event_digest": int(self._projection_event_digest),
            "projection_event_digest_algorithm": _EVENT_DIGEST_ALGORITHM,
            "observed_total_projection_distance": float(
                self._observed_total_projection_distance),
            "projection_first_candidate_id": self._projection_first_candidate_id,
            "projection_last_candidate_id": self._projection_last_candidate_id,
            "projection_cap_rechecks": int(self._projection_cap_rechecks),
        }
    
    def _clip_to_bounds(self, x: np.ndarray) -> np.ndarray:
        """
        Exact projection onto the box (vectorized clip).

        Since v0.5.0 this is ONLY the box-only (m == 0) fast path of the unified
        projection: with no general rows the box projection is separable and
        exact, so a single vectorized clip is the correct projection. For mixed
        problems the bound facets are handled inside the sweep instead --
        clipping AFTER the halfspace sweep was the clip-after-project defect.
        """
        if self.config.lower_bound is not None:
            x = np.maximum(x, self.config.lower_bound)
        if self.config.upper_bound is not None:
            x = np.minimum(x, self.config.upper_bound)
        return x
    
    def _violation_split(self, x: np.ndarray) -> Tuple[float, float, float]:
        """(max raw row violation, max row violation DISTANCE, max box violation).

        Row distances divide the raw residual by ||c_j||; box violations are
        already distances (unit facet normals). All three are 0 when satisfied.
        """
        raw = dist = 0.0
        if self.problem.n_constraints > 0:
            g = np.asarray(self.problem.constraint_values(x)).ravel()
            raw = float(np.max(np.maximum(g, 0.0)))
            dist = float(np.max(np.maximum(g * self._row_scale, 0.0)))
        box = 0.0
        if self.config.lower_bound is not None:
            box = max(box, float(np.max(np.maximum(self.config.lower_bound - x, 0.0))))
        if self.config.upper_bound is not None:
            box = max(box, float(np.max(np.maximum(x - self.config.upper_bound, 0.0))))
        return raw, dist, box

    def _joint_max_violation(self, x: np.ndarray) -> float:
        """Joint geometric infeasibility: max of row distances and box violations.

        This is the feasibility quantity used by the convergence gate and the
        result report. The legacy `OptimizationProblem.max_violation` covers
        rows only, in raw units, and never sees the box.
        """
        _, dist, box = self._violation_split(x)
        if self._nonlinear_candidates:
            return max(dist, box, self._max_nonlinear_violation(x))
        return max(dist, box)

    def _exact_projector_violation(self, x: np.ndarray) -> float:
        """Largest ||x - Pi(x)|| over candidates that carry an exact projector.

        The candidate score comes from the event oracle, which may be inexact
        (e.g. a truncated power iteration underestimates a spectral norm and
        reports an infeasible point as feasible). When
        ``kkt_data['euclidean_project']`` is supplied, the convergence gate
        measures primal feasibility with the exact set instead.
        """
        worst = 0.0
        xv = np.asarray(x, dtype=float).ravel()
        for candidate in self._nonlinear_candidates:
            metadata = getattr(candidate, "kkt_data", None)
            if not isinstance(metadata, dict):
                continue
            project = metadata.get("euclidean_project")
            if not callable(project):
                continue
            projected = self._certificate_project(
                {"candidate": candidate, "project": project}, xv)
            worst = max(worst, float(np.linalg.norm(xv - projected)))
        return worst

    def _max_nonlinear_violation(self, x: np.ndarray) -> float:
        """Return the largest normalized violation in the opt-in family."""
        if not self._nonlinear_candidates:
            return 0.0
        best = 0.0
        for q in range(len(self._nonlinear_candidates)):
            data = self._evaluate_nonlinear_candidate(q, np.asarray(x, dtype=float))
            best = max(best, float(data["score"]))
        return float(best)

    def _stationarity_residual(self, x: np.ndarray) -> float:
        """eps-KKT residual at x (host-side instrumentation).

        Returns max of the three KKT defects, measured on the eps-active set:

            stationarity     min_{mu >= 0} ||grad f(x) + N^T mu||
            complementarity  max_i mu_i * s_i
            primal           max_i (-s_i)_+

        with s_i the normalized slack of row i and

            eps = max(10 * constraint_tol, 3 * k0 * ||grad f(x)||).

        The window MUST scale with k0: between projections the iterate coasts
        O(k0) off each facet, so a fixed window drops truly-active rows and the
        NNLS then reports ~||grad f(x)|| regardless of solution quality (the
        value is then flat in k0 and anti-correlated with the true error). The
        complementarity term is what keeps the widened window honest: without
        it the fit may load a slack row's normal and report ~0 at a point that
        is not optimal. Returns ||grad|| when nothing is eps-active, NaN if the
        fit fails.
        """
        grad = np.asarray(self.problem.gradient(x), dtype=float).ravel()
        n = self.problem.n_vars
        # Detection window tied to the limit-cycle amplitude, not to a constant.
        active_tol = max(self.config.constraint_tol * 10,
                         3.0 * self._k0 * float(np.linalg.norm(grad)))
        normals, slacks = [], []
        if self.problem.n_constraints > 0:
            g = np.asarray(self.problem.constraint_values(x)).ravel()
            dist = g * self._row_scale          # signed; > 0 means violated
            for j in np.nonzero(dist >= -active_tol)[0]:
                if self._c_norms[j] <= 1e-12:
                    continue
                c_j = self.problem.C[j]
                c_j = (np.asarray(c_j.todense()).ravel() if _issparse(c_j)
                       else np.asarray(c_j, dtype=float).ravel())
                normals.append(c_j * self._row_scale[j])
                slacks.append(-dist[j])
        if self.config.lower_bound is not None:
            for i in np.nonzero(self.config.lower_bound - x >= -active_tol)[0]:
                e = np.zeros(n)
                e[i] = -1.0
                normals.append(e)
                slacks.append(x[i] - self.config.lower_bound)
        if self.config.upper_bound is not None:
            for i in np.nonzero(x - self.config.upper_bound >= -active_tol)[0]:
                e = np.zeros(n)
                e[i] = 1.0
                normals.append(e)
                slacks.append(self.config.upper_bound - x[i])
        if not normals:
            return float(np.linalg.norm(grad))
        try:
            from scipy.optimize import nnls
            N = np.asarray(normals)              # (k, n)
            s = np.asarray(slacks, dtype=float)  # (k,) signed slack, >=0 feasible
            mu, rnorm = nnls(N.T, -grad)         # min ||N^T mu + grad||, mu >= 0
            comp = float(np.max(mu * np.abs(s))) if mu.size else 0.0
            prim = float(max(0.0, np.max(-s)))
            return float(max(rnorm, comp, prim))
        except Exception:
            return float("nan")

    def _new_kkt_certificate(self, residual, stationarity, complementarity,
                             scale, tolerance, fit_status, multipliers=None
                             ) -> KKTCertificate:
        """Stamp every certificate with the caller's stored target.

        ``passed`` reads ``effective_kkt_target()``. ``tolerance`` is the
        gate in force, that target times the certificate scale.
        """
        if multipliers is not None:
            multipliers = np.asarray(multipliers, dtype=float).copy()
        conv = self.config.convergence
        return KKTCertificate(
            residual, stationarity, complementarity, scale, tolerance,
            fit_status, multipliers,
            kkt_target=conv.kkt_target,
        )

    def _kkt_result_fields(self, final_x: np.ndarray) -> dict:
        """KKT-certificate result fields at the final point (all backends)."""
        cert = self._compute_kkt_certificate(np.asarray(final_x, dtype=float))
        scale = cert.scale
        residual = cert.residual
        if (np.isfinite(residual) and np.isfinite(scale) and scale > 0.0):
            normalized = float(residual) / float(scale)
        else:
            normalized = float("nan")
        return dict(
            kkt_residual=residual,
            kkt_stationarity_residual=cert.stationarity,
            kkt_complementarity_residual=cert.complementarity,
            kkt_scale=scale,
            kkt_tolerance=cert.tolerance,
            kkt_fit_status=cert.fit_status,
            kkt_normalized=normalized,
            kkt_target=cert.kkt_target,
            kkt_multipliers=(None if cert.multipliers is None
                             else np.asarray(cert.multipliers, dtype=float).copy()),
        )

    # Dense-path guard for the certificate: refuse to materialize an augmented
    # matrix beyond this many float64 entries (~400 MB) and fail the gate
    # closed instead of risking an OOM kill. Sparse constraint matrices never
    # hit this: they take the sparse fit path whose memory scales with nnz.
    _DENSE_CERT_MAX_ENTRIES = 50_000_000

    def _certificate_facet_count(self) -> int:
        """Number of certificate facets WITHOUT building anything."""
        n = self.problem.n_vars
        p = 0
        if self.problem.n_constraints > 0:
            p += int(np.count_nonzero(self._c_norms > 1e-12))
        if self.config.lower_bound is not None:
            p += n
        if self.config.upper_bound is not None:
            p += n
        return p

    def _certificate_facets(self, x: np.ndarray, force_sparse: bool = False):
        """Unified unit-normalized facet family at x: (N, s, is_sparse).

        N stacks every nondegenerate facet normal as a row (explicit rows
        divided by ||c_j||, box facets as +/- e_i); s holds the matching
        signed slacks (>= 0 feasible). N is sparse (CSR) when the constraint
        matrix is a SciPy sparse matrix or when ``force_sparse`` is set (used
        for box-dominated families whose dense identity blocks would be the
        biggest allocation of the whole solve); otherwise dense. Both are
        empty when there are no facets.
        """
        n = self.problem.n_vars
        m = self.problem.n_constraints
        blocks, slacks = [], []
        sparse_rows = force_sparse or (m > 0 and _issparse(self.problem.C))
        if m > 0:
            g = np.asarray(self.problem.constraint_values(x), dtype=float).ravel()
            keep = self._c_norms > 1e-12  # degenerate rows: preflight owns them
            if np.any(keep):
                scale = self._row_scale[keep]
                if sparse_rows:
                    if _issparse(self.problem.C):
                        rows = self.problem.C.tocsr()[np.nonzero(keep)[0]]
                    else:
                        rows = _sp.csr_matrix(
                            np.asarray(self.problem.C, dtype=float)[keep])
                    blocks.append(_sp.diags(scale) @ rows)
                else:
                    C = np.asarray(self.problem.C, dtype=float)
                    blocks.append(C[keep] * scale[:, None])
                slacks.append(-g[keep] * scale)
        if self.config.lower_bound is not None:
            eye = _sp.identity(n, format="csr") if sparse_rows else np.eye(n)
            blocks.append(-eye)
            slacks.append(x - float(self.config.lower_bound))
        if self.config.upper_bound is not None:
            eye = _sp.identity(n, format="csr") if sparse_rows else np.eye(n)
            blocks.append(eye)
            slacks.append(float(self.config.upper_bound) - x)
        if not blocks:
            empty = _sp.csr_matrix((0, n)) if sparse_rows else np.empty((0, n))
            return empty, np.empty((0,)), sparse_rows
        N = (_sp.vstack(blocks, format="csr") if sparse_rows
             else np.vstack(blocks))
        return N, np.concatenate(slacks), sparse_rows

    def _fit_cone_multipliers(self, N, s: np.ndarray, g: np.ndarray,
                              lx: float, tolerance: float):
        """Solve the augmented nonnegative fit; returns mu or None on failure.

        Dense facet families use Lawson-Hanson NNLS. Sparse families keep the
        augmented matrix sparse and use the bounded least-squares path
        (LSMR-based), with an inner tolerance far below the acceptance
        threshold so fit inaccuracy cannot flip the public decision.
        """
        abs_s = np.abs(s)
        try:
            if _issparse(N):
                comp_row = _sp.csr_matrix((abs_s / lx)[None, :])
                M = _sp.vstack([N.T.tocsr(), comp_row], format="csr")
                rhs = np.concatenate([-g, [0.0]])
                # Generous inner budget: LSMR's default maxiter, min(m, n),
                # is routinely insufficient on near-collinear facet families,
                # and lsq_linear can report success from its
                # unconstrained-candidate shortcut even when the embedded
                # LSMR stopped at its iteration limit -- which was observed
                # to flip the public decision relative to the identical
                # dense problem. So: solve the unconstrained system first
                # with an explicit convergence status, accept it only when
                # LSMR genuinely converged AND the candidate is already in
                # the cone; otherwise fall to the bounded solver with the
                # same generous budget.
                # Krylov budget bounded by the smaller dimension (the space
                # LSMR actually explores), with a floor for tiny systems.
                maxiter = max(2000, 10 * min(M.shape))
                from scipy.sparse.linalg import lsmr
                # conlim=0 disables LSMR's condition-limit stop (istop=3):
                # a near-collinear facet family sits exactly at that limit,
                # and stopping there returns an inaccurate multiplier that
                # was observed to flip the public decision vs the identical
                # dense problem. With the limit off, the call either
                # genuinely converges (istop 0/1/2) or exhausts maxiter
                # (istop 7) and is rejected -- never silently degraded.
                sol = lsmr(M, rhs, atol=1e-14, btol=1e-14,
                           conlim=0.0, maxiter=maxiter)
                mu_u, istop = sol[0], int(sol[1])
                if (istop in (0, 1, 2) and np.all(np.isfinite(mu_u))
                        and np.all(mu_u >= 0.0)):
                    return mu_u, "ok"
                from scipy.optimize import lsq_linear
                res = lsq_linear(M, rhs, bounds=(0.0, np.inf),
                                 lsq_solver="lsmr", tol=1e-12,
                                 lsmr_tol=1e-14, lsmr_maxiter=maxiter)
                if not res.success or not np.all(np.isfinite(res.x)):
                    return None, "fit_failed"
                # lsq_linear's unconstrained-candidate shortcut (status 3)
                # accepts whatever its embedded LSMR returned, including a
                # condition-limit or iteration-limit stop -- the exact hole
                # the explicit call above closes. When the shortcut was
                # taken, require the embedded termination to be an accepted
                # LSMR status too; TRF-iterated results (status 1/2) carry
                # their own convergence test and stand on it.
                if res.status == 3:
                    unb = getattr(res, "unbounded_sol", None)
                    if unb is None or int(unb[1]) not in (0, 1, 2):
                        return None, "fit_failed"
                return res.x, "ok"
            if (g.size + 1) * N.shape[0] > self._DENSE_CERT_MAX_ENTRIES:
                return None, "too_large"
            M = np.concatenate([N.T, (abs_s / lx)[None, :]], axis=0)
            rhs = np.concatenate([-g, [0.0]])
            from scipy.optimize import nnls
            mu, _ = nnls(M, rhs)
            if not np.all(np.isfinite(mu)):
                return None, "fit_failed"
            return mu, "ok"
        except Exception:
            return None, "fit_failed"

    def _compute_kkt_certificate(self, x: np.ndarray) -> KKTCertificate:
        """Scale-invariant KKT certificate at x (host-side; all backends).

        One augmented NNLS over ALL nondegenerate facets:

            mu = argmin_{mu >= 0} || [N^T; |s|^T/lx] mu - [-g; 0] ||_2,
            lx = max(1, ||x||_2)

        The appended complementarity row makes loading a slack facet's normal
        expensive inside the fit itself, so no active-set window is needed
        and the residual is independent of the integrator step k0. The
        components are

            stationarity     = ||g + N^T mu||_2      (gradient units)
            complementarity  = |s|^T mu / lx          (gradient units)
            residual         = hypot(stationarity, complementarity)

        residual is unique even when mu is not (the projected augmented
        vector is unique), so constraint row order and duplicated rows cannot
        change the convergence decision. With no facets the residual reduces
        to ||g||. Failures (non-finite data, NNLS failure) return fit_status
        != "ok" and the convergence gate fails closed.
        """
        # The released row/box certificate below is intentionally left as the
        # ordinary path.  Candidate normals are assembled by a separate
        # extension only when the caller has explicitly opted in.
        if self._nonlinear_candidates:
            return self._compute_kkt_certificate_extended(np.asarray(x, dtype=float))
        conv = self.config.convergence
        g = np.asarray(self.problem.gradient(x), dtype=float).ravel()
        b = np.asarray(self.problem.b, dtype=float).ravel()
        Ax = g - b
        scale_gb = max(float(np.linalg.norm(Ax)), float(np.linalg.norm(b)))

        def _cert(res, stat, comp, scale, status, multipliers=None):
            tol = _requested_certificate_resolution(conv.kkt_target, scale)
            # Fail closed on ANY non-finite reported scalar: a certificate
            # whose numbers cannot be trusted must not read as "ok".
            if status == "ok" and not all(
                    np.isfinite(v) for v in (res, stat, comp, scale, tol)):
                res = stat = comp = float("nan")
                status = "non_finite"
            return self._new_kkt_certificate(
                res, stat, comp, scale, tol, status, multipliers)

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(g)):
            return _cert(float("nan"), float("nan"), float("nan"),
                         scale_gb, "non_finite")
        # Raw facet data must be validated BEFORE degeneracy screening: a
        # NaN/inf constraint row makes its norm non-finite, and a
        # `norm > 1e-12` keep-test would silently DROP such a row as if it
        # were degenerate and then certify without it.
        if self.problem.n_constraints > 0:
            d_vec = np.asarray(self.problem.d, dtype=float).ravel()
            if (not np.all(np.isfinite(self._c_norms))
                    or not np.all(np.isfinite(d_vec))):
                return _cert(float("nan"), float("nan"), float("nan"),
                             scale_gb, "non_finite")

        # Choose the facet representation from the COUNT, before building
        # anything: a box-dominated family (e.g. n=10^4 with bounds) would
        # otherwise allocate dense identity blocks bigger than the guard is
        # trying to prevent. Dense C rows that alone exceed the guard fail
        # closed without any allocation at all.
        n_vars = self.problem.n_vars
        p = self._certificate_facet_count()
        rows_sparse = (self.problem.n_constraints > 0
                       and _issparse(self.problem.C))
        force_sparse = False
        if not rows_sparse and (n_vars + 1) * p > self._DENSE_CERT_MAX_ENTRIES:
            kept_rows = p
            if self.config.lower_bound is not None:
                kept_rows -= n_vars
            if self.config.upper_bound is not None:
                kept_rows -= n_vars
            if (n_vars + 1) * kept_rows > self._DENSE_CERT_MAX_ENTRIES:
                return _cert(float("nan"), float("nan"), float("nan"),
                             scale_gb, "too_large")
            force_sparse = True  # box blocks dominate: build them sparse

        try:
            N, s, _ = self._certificate_facets(x, force_sparse=force_sparse)
        except MemoryError:
            return _cert(float("nan"), float("nan"), float("nan"),
                         scale_gb, "too_large")
        if N.shape[0] == 0:
            gnorm = float(np.linalg.norm(g))
            return _cert(gnorm, gnorm, 0.0, scale_gb, "ok")
        if not np.all(np.isfinite(s)):
            return _cert(float("nan"), float("nan"), float("nan"),
                         scale_gb, "non_finite")

        lx = max(1.0, float(np.linalg.norm(x)))
        # scale_gb lower-bounds the certificate scale. The row/cone NNLS
        # fit does not consume this hint; the budget is the gate anyway.
        tol_hint = _requested_certificate_resolution(conv.kkt_target, scale_gb)
        mu, fit_status = self._fit_cone_multipliers(N, s, g, lx, tol_hint)
        if mu is None:
            return _cert(float("nan"), float("nan"), float("nan"),
                         scale_gb, fit_status)
        Ntmu = np.asarray(N.T @ mu).ravel()
        stat = float(np.linalg.norm(g + Ntmu))
        comp = float(np.abs(s) @ mu / lx)
        resid = float(np.hypot(stat, comp))
        scale = max(scale_gb, float(np.linalg.norm(Ntmu)))
        return _cert(resid, stat, comp, scale, "ok", mu)

    def _candidate_kkt_rows(self, x: np.ndarray, *, return_models: bool = False,
                            polar_fallback: bool = False):
        """Collect active candidate normals and exact normal-cone models.

        The returned rows are unit-normalized and oriented outwards.  A
        cutter may provide a finite row stack.  A candidate carrying an exact
        ``kkt_data['euclidean_project']`` callback is represented by a natural
        map instead of a guessed finite normal stack.  Built-in SOC candidates
        can use a polar-cone model near their apex after the radial-ray fit
        fails.  The optional fourth
        return value is intentionally internal; the three-value form is kept
        for callers that only need the legacy row collection.
        """
        n = self.problem.n_vars
        grad = np.asarray(self.problem.gradient(x), dtype=float).ravel()
        active_tol = max(self.config.constraint_tol * 10.0,
                         3.0 * self._k0 * float(np.linalg.norm(grad)))
        rows: List[np.ndarray] = []
        slacks: List[float] = []
        models: List[dict] = []

        def metadata_slack(candidate, xx, count: int, default: float,
                           *, require_per_row: bool = False):
            data = getattr(candidate, "kkt_data", None)
            fn = None
            if isinstance(data, dict):
                fn = data.get("slack")
            elif callable(data):
                fn = data
            if fn is None:
                if require_per_row:
                    raise LookupError("not_available")
                values = np.full(count, default, dtype=float)
            else:
                try:
                    values = np.asarray(fn(xx), dtype=float).reshape(-1)
                except Exception as exc:
                    raise ValueError("candidate KKT slack callback failed") from exc
                if values.size == 1 and require_per_row:
                    raise LookupError("not_available")
                if values.size == 1:
                    values = np.repeat(values, count)
                elif values.size != count:
                    if require_per_row:
                        raise LookupError("not_available")
                    raise ValueError(
                        "candidate KKT slack callback returned an incompatible length")
            if not np.all(np.isfinite(values)):
                raise ValueError("candidate KKT slack is non-finite")
            return values

        for q, candidate in enumerate(self._nonlinear_candidates):
            data = self._evaluate_nonlinear_candidate(q, x)
            metadata = getattr(candidate, "kkt_data", None)
            metadata_dict = metadata if isinstance(metadata, dict) else {}
            exact_project = metadata_dict.get("euclidean_project")
            if exact_project is not None:
                if not callable(exact_project):
                    raise ValueError("candidate euclidean_project must be callable")
                models.append({"kind": "natural", "project": exact_project,
                               "candidate": candidate, "index": q})
                # The exact projector is the authoritative normal-cone model;
                # adding a single callback normal here would make a spectral
                # tie depend on an arbitrary SVD basis.
                continue
            if data["kind"] == "cutter":
                signed_distance = float(data["value"] / data["norm"]
                                         if data["norm"] > 1e-12 else 0.0)
                # A cutter's analytic gradient is always a valid supporting
                # normal.  The optional hook may refine its active-set policy.
                normal_raw = None
                if candidate.normal is not None:
                    try:
                        normal_raw = candidate.normal(x)
                    except Exception as exc:
                        raise ValueError("cutter normal callback failed") from exc
                if normal_raw is None:
                    normal_raw = data["jacobian"]
                arr = np.asarray(normal_raw, dtype=float)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                elif arr.ndim != 2:
                    raise ValueError(
                        "cutter normal must be a vector or a 2-D row stack")
                if signed_distance < -active_tol:
                    continue
                candidate_rows = []
                kept_indices = []
                for row_index, row in enumerate(arr):
                    normal_arr = self._candidate_vector(
                        row, candidate,
                        label=f"{q} ({getattr(candidate, 'name', 'cutter')!r}) normal")
                    norm = float(np.linalg.norm(normal_arr))
                    if norm > 1e-12:
                        candidate_rows.append(normal_arr / norm)
                        kept_indices.append(row_index)
                if not candidate_rows:
                    if data["value"] >= -self.config.constraint_tol:
                        raise ValueError("active cutter normal is near zero")
                    continue
                rows.extend(candidate_rows)
                values = metadata_slack(
                    candidate, x, arr.shape[0], -signed_distance,
                    require_per_row=(arr.shape[0] > 1))
                slacks.extend(float(values[i]) for i in kept_indices)
                continue

            # Try the ordinary radial normal first, even when a smooth SOC
            # boundary lies inside the apex band.  The complete polar model
            # is a fallback only if that first fit fails to certify.  It
            # records the local point and prices its complementarity.
            polar_project = metadata_dict.get("polar_project")
            coords = getattr(candidate, "coordinates", None)
            if polar_project is not None and callable(polar_project) and coords:
                local = np.asarray(x, dtype=float).ravel()[list(coords)]
                if polar_fallback and float(np.linalg.norm(local)) <= active_tol:
                    models.append({"kind": "polar", "project": polar_project,
                                   "candidate": candidate, "index": q,
                                   "coordinates": tuple(coords),
                                   "local_point": local.copy()})
                    continue

            # A zero-radius ball is a singleton.  Its normal cone is the
            # entire local space, so a radial representative would be
            # incomplete even at the exact center.
            if (metadata_dict.get("set") == "ball"
                    and float(metadata_dict.get("radius", -1.0)) == 0.0
                    and coords is not None):
                center = np.asarray(metadata_dict.get("center", 0.0), dtype=float)
                local = np.asarray(x, dtype=float).ravel()[list(coords)]
                if center.size == 1:
                    center = np.repeat(center, len(coords))
                singleton_tol = 64.0 * np.finfo(float).eps * max(
                    1.0, float(np.linalg.norm(local)), float(np.linalg.norm(center)))
                if (center.size == len(coords)
                        and np.linalg.norm(local - center) <= singleton_tol):
                    models.append({"kind": "free", "candidate": candidate,
                                   "index": q, "coordinates": tuple(coords)})
                    continue

            # Projector candidates without a normal model remain deliberately
            # conservative: solving is valid, but the certificate must not
            # invent a normal for an unknown set.
            if candidate.normal is None:
                raise LookupError("not_available")
            try:
                normal_raw = candidate.normal(x)
            except Exception as exc:
                raise ValueError("projector normal callback failed") from exc
            if normal_raw is None:
                if data["score"] > active_tol:
                    raise LookupError("not_available")
                continue
            arr = np.asarray(normal_raw, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2:
                raise ValueError("candidate normal must be a vector or a 2-D row stack")
            candidate_rows = []
            for row in arr:
                vec = self._candidate_vector(
                    row, candidate,
                    label=f"{q} ({getattr(candidate, 'name', 'set')!r}) normal")
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12:
                    candidate_rows.append(vec / norm)
            if not candidate_rows:
                if data["score"] > active_tol:
                    raise LookupError("not_available")
                continue
            default_slack = -float(data["score"])
            values = metadata_slack(candidate, x, len(candidate_rows), default_slack)
            rows.extend(candidate_rows)
            slacks.extend(float(v) for v in values)

        if not rows:
            result = (np.empty((0, n), dtype=float), np.empty((0,), dtype=float),
                      "ok")
        else:
            result = (np.asarray(rows, dtype=float), np.asarray(slacks, dtype=float),
                      "ok")
        if return_models:
            return (*result, models)
        return result

    def _certificate_project(self, model: dict, y: np.ndarray) -> np.ndarray:
        """Call an exact-set certificate projector and restore ambient shape."""
        candidate = model["candidate"]
        coords = getattr(candidate, "coordinates", None)
        try:
            raw = model["project"](np.asarray(y, dtype=float).copy())
        except Exception as exc:
            raise ValueError("candidate euclidean_project callback failed") from exc
        arr = np.asarray(raw, dtype=float).reshape(-1)
        n = self.problem.n_vars
        if arr.size == n:
            out = arr
        elif coords is not None and arr.size == len(coords):
            out = np.asarray(y, dtype=float).copy()
            out[list(coords)] = arr
        else:
            raise ValueError(
                "candidate euclidean_project returned an incompatible dimension")
        if not np.all(np.isfinite(out)):
            raise ValueError("candidate euclidean_project returned non-finite data")
        if coords is not None:
            outside = np.ones(n, dtype=bool)
            outside[list(coords)] = False
            if np.any(np.abs(out[outside] - np.asarray(y)[outside]) > 1e-10):
                raise ValueError(
                    "candidate euclidean_project changed coordinates outside its declaration")
        return np.asarray(out, dtype=float)

    def _fit_certificate_models(self, x: np.ndarray, N, s: np.ndarray, g: np.ndarray,
                                lx: float, models: List[dict],
                                tolerance: float):
        """Fit row multipliers jointly with polar and natural-map models.

        ``N`` contains the ordinary row/bound normals and any finite normal
        stacks from other candidates.  A polar model contributes an arbitrary
        vector in a supplied cone; a natural model contributes the curvature-
        scaled projected-gradient residual of an exact set, with the gap
        between the feasible base and the projected trial point priced as
        complementarity.  Alternating the nonnegative row fit and each cone
        update is a small block-coordinate solve.  The pass cap is
        deliberately finite and a non-settling fit fails closed.
        """
        n = self.problem.n_vars
        row_count = int(N.shape[0])
        if row_count:
            mu = np.zeros(row_count, dtype=float)
        else:
            mu = np.empty(0, dtype=float)
        cone_vectors = [np.zeros(n, dtype=float) for _ in models]
        cone_sum = np.zeros(n, dtype=float)
        natural_comp = 0.0
        previous_h = None
        previous_mu = None

        def row_fit(target):
            if row_count == 0:
                return np.empty(0, dtype=float), "ok"
            return self._fit_cone_multipliers(
                N, s, target, lx, tolerance)

        try:
            # Evaluate each natural map at a feasible base point.  Otherwise
            # a sub-tolerance primal defect appears as infeasibility/alpha in
            # stationarity even though primal feasibility has its own gate.
            natural_bases = {
                id(model): self._certificate_project(model, x)
                for model in models if model["kind"] == "natural"
            }
            settled = False
            for _ in range(512):
                target = np.asarray(g, dtype=float) + cone_sum
                mu_new, status = row_fit(target)
                if mu_new is None or status != "ok":
                    return None, None, None, status
                mu_new = np.asarray(mu_new, dtype=float).reshape(-1)
                if not np.all(np.isfinite(mu_new)):
                    return None, None, None, "fit_failed"
                row_term = (np.asarray(N.T @ mu_new).ravel()
                            if row_count else np.zeros(n, dtype=float))
                base_h = np.asarray(g, dtype=float) + row_term
                new_vectors = []
                running = np.zeros(n, dtype=float)
                old_processed = np.zeros(n, dtype=float)
                iter_natural_comp = 0.0
                for model, old_vec in zip(models, cone_vectors):
                    # Replace already-updated blocks in the running sum while
                    # removing the current block's previous contribution.
                    h_without = (base_h + running +
                                 (cone_sum - old_processed - old_vec))
                    kind = model["kind"]
                    if kind == "polar":
                        coords = tuple(model["coordinates"])
                        local = np.asarray(h_without, dtype=float)[list(coords)]
                        normal_local = np.asarray(
                            model["project"](-local), dtype=float).reshape(-1)
                        if normal_local.size != len(coords):
                            raise ValueError(
                                "SOC polar projector returned an incompatible dimension")
                        vec = np.zeros(n, dtype=float)
                        vec[list(coords)] = normal_local
                    elif kind == "free":
                        coords = tuple(model["coordinates"])
                        vec = np.zeros(n, dtype=float)
                        vec[list(coords)] = -np.asarray(h_without)[list(coords)]
                    elif kind == "natural":
                        base = natural_bases[id(model)]
                        direction_norm = float(np.linalg.norm(h_without))
                        if direction_norm <= 1e-14:
                            vec = np.zeros(n, dtype=float)
                            new_vectors.append(vec)
                            running += vec
                            old_processed += old_vec
                            continue
                        # alpha = 1/L (see _natural_map_step). A fixed
                        # 1e-5 state step divides a face gap delta by that
                        # step and rejects a point 1e-9 inside an
                        # ill-conditioned face. The normal below is
                        # supported at the projected trial point; the gap
                        # back to the feasible base is complementarity,
                        # same units as slack * multiplier, and is what
                        # keeps a swallowed long step from certifying.
                        alpha = self._natural_map_step(base, direction_norm)
                        y = base - alpha * np.asarray(h_without, dtype=float)
                        projected = self._certificate_project(model, y)
                        vec = (y - projected) / alpha
                        coords = getattr(model["candidate"], "coordinates", None)
                        if coords is not None:
                            outside = np.ones(n, dtype=bool)
                            outside[list(coords)] = False
                            vec[outside] = 0.0
                        gap = np.asarray(base, dtype=float) - np.asarray(
                            projected, dtype=float)
                        iter_natural_comp += abs(float(np.dot(vec, gap))) / lx
                    else:  # pragma: no cover - defensive for future metadata
                        raise ValueError(f"unknown certificate model kind {kind!r}")
                    if not np.all(np.isfinite(vec)):
                        return None, None, None, "fit_failed"
                    new_vectors.append(vec)
                    running += vec
                    old_processed += old_vec
                natural_comp = iter_natural_comp
                h = base_h + running
                h_norm = float(np.linalg.norm(h))
                comp_iter = (float(np.abs(s) @ mu_new / lx)
                             if row_count else 0.0)
                scale = max(1.0, float(np.linalg.norm(g)),
                            float(np.linalg.norm(row_term)),
                            float(np.linalg.norm(running)))
                if previous_h is not None:
                    delta_h = float(np.linalg.norm(h - previous_h))
                    delta_mu = float(np.linalg.norm(mu_new - previous_mu))
                    delta_n = (float(np.sqrt(sum(
                        np.sum((a - b) ** 2)
                        for a, b in zip(new_vectors, cone_vectors))))
                               if new_vectors else 0.0)
                    # The fit only needs to settle at the certificate's
                    # acceptance resolution.  Requiring machine epsilon here
                    # would reject a perfectly valid alternating cone fit
                    # after the finite pass cap (the SOC/row apex case is
                    # geometrically a linear contraction).
                    settle = max(1e-12 * scale, 1e-3 * max(tolerance, 0.0))
                    if (max(delta_h, delta_mu, delta_n) <= settle
                            or (h_norm <= tolerance and comp_iter <= tolerance)):
                        settled = True
                previous_h = h.copy()
                previous_mu = mu_new.copy()
                mu = mu_new
                cone_vectors = new_vectors
                cone_sum = running
                if settled:
                    break
            if not settled:
                return None, None, None, "fit_failed"
            model_comp = float(natural_comp)
            for model, vec in zip(models, cone_vectors):
                if model["kind"] != "polar":
                    continue
                coords = tuple(model["coordinates"])
                local_point = np.asarray(model["local_point"], dtype=float)
                local_vec = np.asarray(vec, dtype=float)[list(coords)]
                model_comp += abs(float(np.dot(local_point, local_vec))) / lx
            return mu, cone_sum, model_comp, "ok"
        except Exception:
            return None, None, None, "fit_failed"

    def _compute_kkt_certificate_extended(self, x: np.ndarray) -> KKTCertificate:
        """KKT certificate with a polar fallback for near-apex SOC points."""
        first = self._compute_kkt_certificate_extended_once(x)
        if first.passed:
            return first
        grad = np.asarray(self.problem.gradient(x), dtype=float).ravel()
        apex_band = max(self.config.constraint_tol * 10.0,
                        3.0 * self._k0 * float(np.linalg.norm(grad)))
        eligible = False
        for candidate in self._nonlinear_candidates:
            metadata = getattr(candidate, "kkt_data", None)
            if not isinstance(metadata, dict):
                continue
            if not callable(metadata.get("polar_project")):
                continue
            coords = getattr(candidate, "coordinates", None)
            if coords is not None and np.linalg.norm(
                    np.asarray(x, dtype=float).ravel()[list(coords)]) <= apex_band:
                eligible = True
                break
        if not eligible:
            return first
        fallback = self._compute_kkt_certificate_extended_once(
            x, polar_fallback=True)
        if (fallback.passed or first.fit_status != "ok"
                or (fallback.fit_status == "ok"
                    and fallback.residual < first.residual)):
            return fallback
        return first

    def _compute_kkt_certificate_extended_once(
            self, x: np.ndarray, *, polar_fallback: bool = False
            ) -> KKTCertificate:
        """Fit one radial or polar model for the opt-in candidate union."""
        conv = self.config.convergence
        g = np.asarray(self.problem.gradient(x), dtype=float).ravel()
        b = np.asarray(self.problem.b, dtype=float).ravel()
        scale_gb = max(float(np.linalg.norm(g - b)), float(np.linalg.norm(b)))

        def cert(res, stat, comp, scale, status, multipliers=None):
            tol = _requested_certificate_resolution(conv.kkt_target, scale)
            if status == "ok" and not all(
                    np.isfinite(v) for v in (res, stat, comp, scale, tol)):
                return self._new_kkt_certificate(
                    float("nan"), float("nan"), float("nan"),
                    scale, tol, "non_finite", None)
            return self._new_kkt_certificate(
                res, stat, comp, scale, tol, status, multipliers)

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(g)):
            return cert(float("nan"), float("nan"), float("nan"),
                        scale_gb, "non_finite")
        try:
            base_N, base_s, base_sparse = self._certificate_facets(x)
            cand_N, cand_s, status, models = self._candidate_kkt_rows(
                x, return_models=True, polar_fallback=polar_fallback)
        except LookupError:
            return cert(float("nan"), float("nan"), float("nan"),
                        scale_gb, "not_available")
        except ValueError:
            return cert(float("nan"), float("nan"), float("nan"),
                        scale_gb, "non_finite")

        if cand_N.shape[0]:
            if base_sparse:
                N = _sp.vstack([base_N, _sp.csr_matrix(cand_N)], format="csr")
                sparse = True
            else:
                N = np.vstack([base_N, cand_N])
                sparse = False
            s = np.concatenate([base_s, cand_s])
        else:
            N, s, sparse = base_N, base_s, base_sparse

        if not np.all(np.isfinite(s)):
            return cert(float("nan"), float("nan"), float("nan"),
                        scale_gb, "non_finite")
        # A product of disjoint exact-set models has an exact projector.
        # Its fixed-point residual admits a state error bound; normal-cone
        # magnitude must not set the accuracy of that bound. Explicit rows and
        # boxes may be ignored only after the resulting state bound proves
        # every such facet strictly inactive at x.
        all_natural = (bool(models)
                       and len(models) == len(self._nonlinear_candidates))
        if all_natural:
            projected_cert = self._exact_projector_certificate(x, models)
            if projected_cert is not None:
                if projected_cert.fit_status != "ok":
                    return projected_cert
                if (base_N.shape[0] == 0
                        or np.all(np.asarray(base_s, dtype=float)
                                  > projected_cert.residual)):
                    return projected_cert
        if N.shape[0] == 0:
            if not models:
                norm_g = float(np.linalg.norm(g))
                return cert(norm_g, norm_g, 0.0, scale_gb, "ok")
        if (not sparse and (g.size + 1) * N.shape[0]
                > self._DENSE_CERT_MAX_ENTRIES):
            return cert(float("nan"), float("nan"), float("nan"),
                        scale_gb, "too_large")
        lx = max(1.0, float(np.linalg.norm(x)))
        # scale_gb lower-bounds the certificate scale, so
        # effective_kkt_target() * scale_gb is a conservative residual demand.
        # The row/cone NNLS fit does not consume this hint.
        tol_hint = _requested_certificate_resolution(conv.kkt_target, scale_gb)
        if models:
            mu, model_term, model_comp, fit_status = self._fit_certificate_models(
                x, N, s, g, lx, models, tol_hint)
        else:
            mu, fit_status = self._fit_cone_multipliers(
                N, s, g, lx, tol_hint)
            model_term = np.zeros_like(g)
            model_comp = 0.0
        if mu is None:
            return cert(float("nan"), float("nan"), float("nan"),
                        scale_gb, fit_status)
        Ntmu = np.asarray(N.T @ mu).ravel()
        model_term = np.asarray(model_term, dtype=float).ravel()
        stat = float(np.linalg.norm(g + Ntmu + model_term))
        comp = float(np.abs(s) @ mu / lx) + float(model_comp)
        resid = float(np.hypot(stat, comp))
        scale = max(scale_gb, float(np.linalg.norm(Ntmu)),
                    float(np.linalg.norm(model_term)))
        return cert(resid, stat, comp, scale, "ok", mu)

    def _strong_convexity(self) -> float:
        """Resolved minimum curvature, cached with L for the solver lifetime.

        Dense symmetric Hessians need one eigvalsh (also supplies L); sparse
        ones use extremal eigsh calls without densifying. Curvature below a
        relative roundoff floor retains the ordinary convex KKT path, so a
        rank-deficient Hessian cannot acquire a spurious state-error bound.
        """
        cached = getattr(self, "_strong_convexity_cache", None)
        if cached is not None:
            return cached
        A = self.problem.A
        n = A.shape[0]
        self._strong_convexity_status = "ok"
        try:
            if _issparse(A):
                delta = (A - A.T).tocsr()
                asym = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0
                S = ((A + A.T) * 0.5).tocsr().astype(float)
                S.eliminate_zeros()
                # A zero sparse Hessian is a resolved merely-convex case.
                # ARPACK can report a zero starting vector on this operator.
                if S.nnz == 0:
                    self._strong_convexity_status = "not_spd"
                    self._strong_convexity_cache = 0.0
                    return 0.0
                if n == 1:
                    eigen_min = float(S[0, 0])
                    eigen_max = abs(eigen_min)
                else:
                    from scipy.sparse.linalg import ArpackNoConvergence, eigsh
                    # ``SA`` is the algebraically smallest eigenvalue. A
                    # shift-invert solve at zero instead returns the nearest
                    # eigenvalue and can turn an unbounded Hessian into a
                    # falsely positive state-unit certificate.
                    eigsh_kw = dict(k=1, tol=1e-8,
                                    maxiter=max(2000, 20 * n),
                                    # A wider Krylov space resolves graded
                                    # spectra without shift-invert.
                                    ncv=min(n, 40),
                                    return_eigenvectors=False)
                    try:
                        eigen_min = float(eigsh(S, which="SA", **eigsh_kw)[0])
                    except ArpackNoConvergence:
                        # ARPACK's non-convergence is recoverable for a
                        # symmetric operator: the Gershgorin lower bound is
                        # conservative and remains valid for the contraction
                        # proof. Other exceptions still fail closed below.
                        diagonal = np.asarray(S.diagonal(), dtype=float)
                        radius = np.asarray(np.abs(S).sum(axis=1)).ravel() \
                            - np.abs(diagonal)
                        eigen_min = float(np.min(diagonal - radius))
                    try:
                        eigen_max = float(abs(eigsh(S, which="LM", **eigsh_kw)[0]))
                    except ArpackNoConvergence:
                        diagonal = np.asarray(S.diagonal(), dtype=float)
                        radius = np.asarray(np.abs(S).sum(axis=1)).ravel() \
                            - np.abs(diagonal)
                        eigen_max = float(np.max(np.abs(diagonal) + radius))
                mu = eigen_min - 0.5 * n * asym
                self._state_lipschitz_cache = eigen_max
            else:
                asym = float(np.max(np.abs(A - A.T))) if A.size else 0.0
                S = (np.asarray(A, dtype=float)
                     + np.asarray(A, dtype=float).T) * 0.5
                eigenvalues = np.linalg.eigvalsh(S)
                mu = float(eigenvalues[0] - 0.5 * n * asym)
                self._state_lipschitz_cache = float(np.max(np.abs(eigenvalues)))
        except Exception:
            # An eigensolver failure is different from a resolved zero or
            # negative eigenvalue: the exact-projector path must fail closed,
            # rather than silently falling through to the old scale.
            self._strong_convexity_status = "solve_failed"
            self._strong_convexity_cache = 0.0
            return 0.0
        L_state = float(getattr(self, "_state_lipschitz_cache", 0.0))
        if not np.isfinite(L_state) or L_state <= 0.0:
            self._strong_convexity_status = "not_spd"
            self._strong_convexity_cache = 0.0
            return 0.0
        if not np.isfinite(mu) or mu > L_state:
            self._strong_convexity_status = "solve_failed"
            self._strong_convexity_cache = 0.0
            return 0.0
        floor = 64.0 * np.finfo(float).eps * n * L_state
        if not np.isfinite(mu) or mu <= floor:
            mu = 0.0
        self._strong_convexity_cache = mu
        return mu

    def _exact_projector_certificate(self, x: np.ndarray, models: List[dict]):
        """State-unit certificate for a strongly convex QP on an exact set.

        Disjoint coordinate projectors compose to the exact product-set
        projector P. For 0 < alpha <= 1/L, T = P(I - alpha*grad f) is a
        contraction of factor at most 1-alpha*mu. Thus

            ||x-x*|| <= ||x-T(x)|| / (alpha*mu).

        Use 1/L for direct projectors. Iterative Dykstra projectors keep the
        bounded trial step, and first move to a nearby witness z. This clears
        tiny inward face gaps without dividing them by the capped step:

            ||x-x*|| <= ||x-z|| + ||z-T(z)|| / (alpha*mu).

        The two terms are reported as complementarity and stationarity in
        STATE units. Their sum is the triangle bound on state error (constant
        1). Row/cone mixtures and
        non-strongly-convex objectives retain the ordinary KKT residual.

        A converged Dykstra projection is trusted to its configured
        positional tolerance, just as a direct projector callback is trusted
        to implement its exact set. The positional error is not amplified or
        otherwise bounded through the capped Euler step; the certificate only
        admits a configured tolerance below one percent of the requested
        state window. That window is ``effective_kkt_target() * scale``.
        A projector that cannot meet it fails the fit closed.
        """
        occupied = set()
        iterative = False
        for model in models:
            if model["kind"] != "natural":
                return None
            coords = getattr(model["candidate"], "coordinates", None)
            coords = set(range(x.size) if coords is None else coords)
            if occupied.intersection(coords):
                return None
            occupied.update(coords)
            iterative |= bool(getattr(model["project"],
                                      "_is_dykstra_projector", False))
        mu = self._strong_convexity()
        if getattr(self, "_strong_convexity_status", "ok") == "solve_failed":
            scale = max(1.0, float(np.linalg.norm(x)))
            tolerance = _requested_certificate_resolution(
                self.config.convergence.kkt_target, scale)
            return self._new_kkt_certificate(
                float("nan"), float("nan"), float("nan"),
                scale, tolerance, "fit_failed", None)
        if mu <= 0.0:
            return None
        L = float(getattr(self, "_state_lipschitz_cache", 0.0))
        conv = self.config.convergence
        scale = max(1.0, float(np.linalg.norm(x)))
        # The stored tolerance and the positional window are the same gate.
        tolerance = _requested_certificate_resolution(conv.kkt_target, scale)
        window = tolerance

        iterative_tolerance = None
        for model in models:
            if getattr(model["project"], "_is_dykstra_projector", False):
                configured = getattr(model["candidate"], "tolerance", None)
                if configured is None:
                    return self._new_kkt_certificate(
                        float("nan"), float("nan"), float("nan"),
                        scale, tolerance, "fit_failed", None)
                iterative_tolerance = max(float(configured),
                                          float(iterative_tolerance or 0.0))
        # Resolve the same capped step that the iterative trial will use
        # before pricing its stopping tolerance. The Dykstra tolerance is a
        # positional error (already in state units), so it must be strictly
        # below one percent of the requested state window. A tolerance at the
        # boundary is rejected closed after rounding in the inner cycle.
        gate_alpha = 1.0 / L
        gate_gradient = np.asarray(self.problem.gradient(x), dtype=float)
        if iterative:
            gate_norm_g = float(np.linalg.norm(gate_gradient))
            if gate_norm_g > 0.0:
                gate_alpha = min(
                    gate_alpha,
                    max(1.0, float(np.linalg.norm(x))) / gate_norm_g)
        gate_input = x - gate_alpha * gate_gradient
        z_scale = max(1.0, float(np.linalg.norm(gate_input)))
        # The 0.999 factor is an intentional strict-inequality guard at the
        # 100x positional margin, so a configured tolerance exactly on the
        # boundary fails closed after inner-cycle rounding. The window is
        # effective_kkt_target() * scale, with no absolute floor.
        state_budget = 0.999 * 0.01 * window
        if (iterative_tolerance is not None
                and iterative_tolerance * z_scale
                >= state_budget):
            return self._new_kkt_certificate(
                float("nan"), float("nan"), float("nan"),
                scale, tolerance, "fit_failed", None)

        # A direct projector has an eps-level positional floor. If dividing
        # that floor by alpha*mu would consume 25% of the requested state
        # window, the state bound is numerically unresolved. With no strict
        # target, preserve the ordinary gradient-unit certificate. With a
        # target set, fail the fit closed.
        alpha_floor = 1.0 / L
        if iterative:
            norm_g = float(np.linalg.norm(self.problem.gradient(x)))
            if norm_g > 0.0:
                alpha_floor = min(alpha_floor,
                                  max(1.0, float(np.linalg.norm(x))) / norm_g)
        roundoff = (64.0 * np.finfo(float).eps * np.sqrt(x.size)
                    * max(1.0, float(np.linalg.norm(x))))
        if roundoff / (alpha_floor * mu) > 0.25 * window:
            # An explicit target that the state bound cannot resolve fails
            # closed. An unset target keeps the ordinary gradient-unit
            # certificate: the caller did not ask for a tighter state bound
            # than the curvature can support. The acceptance gate on
            # whichever certificate is produced is still the one inequality.
            if conv.kkt_target is not None:
                return self._new_kkt_certificate(
                    float("nan"), float("nan"), float("nan"),
                    scale, tolerance, "fit_failed", None)
            return None

        def trial(point):
            g = np.asarray(self.problem.gradient(point), dtype=float)
            alpha = 1.0 / L
            if iterative:
                norm_g = float(np.linalg.norm(g))
                if norm_g > 0.0:
                    alpha = min(alpha, self._natural_map_step(point, norm_g))
            projected = point - alpha * g
            for model in models:
                projected = self._certificate_project(model, projected)
                diagnostics = getattr(model["project"],
                                      "_dykstra_diagnostics", None)
                if diagnostics is not None and not diagnostics["converged"]:
                    raise ValueError("certificate projector did not converge")
            return projected, alpha

        try:
            witness = x
            displacement = 0.0
            if iterative:
                witness, _ = trial(x)
                displacement = float(np.linalg.norm(x - witness))
            projected, alpha = trial(witness)
            stationarity = float(np.linalg.norm(witness - projected) / (alpha * mu))
            residual = float(stationarity + displacement)
            if not all(np.isfinite(v) for v in (residual, scale, tolerance)):
                raise ValueError("non-finite projected certificate")
            return self._new_kkt_certificate(
                residual, stationarity, displacement,
                scale, tolerance, "ok", np.empty(0))
        except Exception:
            return self._new_kkt_certificate(
                float("nan"), float("nan"), float("nan"),
                scale, tolerance, "fit_failed", None)

    def _gradient_lipschitz(self) -> float:
        """Spectral norm of the QP Hessian, the Lipschitz constant of ∇f.

        Returns 0 when the Hessian is absent. Cached: ``A`` is fixed for
        the life of the solver, and the certificate must not redo an
        ``n x n`` eigensolve on every call.
        """
        cached = getattr(self, "_lipschitz_cache", None)
        if cached is not None:
            return cached
        A = self.problem.A
        if _issparse(A):
            if A.nnz == 0:
                L = 0.0
            else:
                from scipy.sparse.linalg import eigsh
                try:
                    eigenvalues, _ = eigsh(A.astype(float), k=1, which="LM")
                    L = float(np.abs(eigenvalues[0]))
                except Exception:
                    L = float(_sp.linalg.norm(A, "fro"))
        elif not np.any(A):
            # Exact zero only: a uniformly scaled-down objective must keep a
            # proportional L, or the certificate would lose scale invariance.
            L = 0.0
        elif np.allclose(A, A.T):
            L = float(np.max(np.abs(np.linalg.eigvalsh(A))))
        else:
            L = float(np.linalg.norm(A, 2))
        if not np.isfinite(L) or L < 0.0:
            L = 0.0
        self._lipschitz_cache = L
        return L

    def _natural_map_step(self, base: np.ndarray, direction_norm: float) -> float:
        """Step length for an exact-set projected-gradient certificate.

        ``alpha = 1/L`` makes ``||base - P(base - alpha h)|| / alpha`` the
        curvature-scaled gap ``L * ||base - z||``, in gradient units and
        independent of the Euler step. Objective scaling multiplies ``L``
        and ``h`` together, so the trial point ``base - alpha h`` does not
        move. The trial step is capped at the set's own length scale
        ``max(1, ||base||)``: that still clears any slack inside the
        acceptance window (about ``effective_kkt_target() * ||x||``) and reaches the
        support of ``-h`` on an order-one set, while an iterative projector
        (Dykstra) is never asked to walk back from a point ``||g||/L`` away,
        where its cycle cap would return an infeasible point and reject the
        optimum. A flat Hessian (below the ``_compute_adaptive_k0`` floor)
        uses the capped step alone.
        """
        cap = max(1.0, float(np.linalg.norm(base))) / direction_norm
        lipschitz = self._gradient_lipschitz()
        if lipschitz >= 1e-10:
            return min(1.0 / lipschitz, cap)
        return cap

    def _compute_adaptive_k0(self) -> float:
        """
        Compute adaptive step size based on Lipschitz constant of the gradient.
        
        For QP: f(x) = (1/2) x^T A x + b^T x
        Gradient: ∇f(x) = A x + b
        Lipschitz constant: L = ||A||_2 = λ_max(A) (largest eigenvalue)
        
        Safe step size: k0 = 1/L ensures convergence for convex QP.
        We use k0 = k0_scale / L for additional stability margin.
        """
        A = self.problem.A
        # Zero / negligible Hessian (linear program): fixed default step.
        if (A.nnz == 0) if _issparse(A) else np.allclose(A, 0):
            return 0.01
        L = self._gradient_lipschitz()
        if L < 1e-10:
            return 0.01
        return self.config.k0_scale / L
    
    def _compute_projected_gradient_norm(self, x: np.ndarray) -> float:
        """
        Compute norm of gradient projected onto feasible descent directions.
        
        LEGACY heuristic diagnostic (pre-v0.6 convergence criterion; still
        drives optimality_test="legacy_projected_gradient"). It removes each
        near-active facet's gradient component INDEPENDENTLY (no joint fit),
        so at a constrained optimum with correlated active normals the
        cross-terms leave an O(mu * cos-angle) residue: the value is
        structurally nonzero at valid optima unless the active normals are
        mutually orthogonal, and it scales with the objective. Use the
        scale-invariant KKT certificate (kkt_residual) as the optimality
        measure; this quantity is retained for diagnostics and backward
        compatibility only.

        Mathematical basis:
        - Constraint: c_j · x + d_j ≤ 0
        - At boundary: c_j · x + d_j = 0
        - Descent direction: -∇f
        - Feasible if: c_j · (-∇f) ≤ 0, i.e., c_j · ∇f ≥ 0
        - If c_j · ∇f < 0: descent would violate, so project out this component
        """
        grad = self.problem.gradient(x)
        proj_grad = grad.copy()
        
        # Handle linear inequality constraints
        if self.problem.n_constraints > 0:
            g = self.problem.constraint_values(x)
            active_tol = self.config.constraint_tol * 10  # Slightly larger for "near-active"
            
            for j in range(self.problem.n_constraints):
                # Check if constraint is active (at or very near boundary)
                if g[j] >= -active_tol:
                    c_j = self.problem.C[j]
                    # Convert sparse row to dense 1D array
                    if _issparse(c_j):
                        c_j = np.asarray(c_j.todense()).ravel()
                    else:
                        c_j = np.asarray(c_j).ravel()
                    c_norm_sq = self._c_norms_sq[j]

                    if c_norm_sq < 1e-12:
                        continue

                    # Component of gradient in constraint normal direction
                    component = np.dot(grad, c_j) / c_norm_sq

                    # If component < 0, descent (-grad) would push in +c_j direction (violating)
                    # So we need to remove this component from the gradient
                    if component < 0:
                        proj_grad = proj_grad - component * c_j
        
        # Handle box constraints
        if self.config.lower_bound is not None:
            lower_tol = self.config.lower_bound + self.config.constraint_tol * 10
            at_lower = x <= lower_tol
            # At lower bound: can only increase. If grad > 0, descent would decrease → infeasible
            proj_grad[at_lower & (grad > 0)] = 0
        
        if self.config.upper_bound is not None:
            upper_tol = self.config.upper_bound - self.config.constraint_tol * 10
            at_upper = x >= upper_tol
            # At upper bound: can only decrease. If grad < 0, descent would increase → infeasible
            proj_grad[at_upper & (grad < 0)] = 0
        
        return np.linalg.norm(proj_grad)
    
    def _check_convergence(self, iteration: int, x_curr: np.ndarray, 
                           obj_history: List[float], x_history: List[np.ndarray]) -> Tuple[bool, str, bool]:
        """
        Check multiple convergence criteria with safeguards against false detection.
        
        Returns (converged: bool, reason: str, should_check: bool)
        
        The third return value indicates whether this was a check iteration.
        If False, the caller should NOT reset the patience counter.
        """
        conv_cfg = self.config.convergence
        
        # Don't check before minimum iterations
        if iteration < conv_cfg.min_iterations:
            return False, "", False  # Not a check iteration
        
        # Only check at specified intervals
        if iteration % conv_cfg.check_every != 0:
            return False, "", False  # Not a check iteration
        
        # 1. Feasibility gate first (if required) -- JOINT: rows + box. When
        # infeasible, the outcome is "not converged" regardless of the other
        # criteria, so nothing else needs evaluating.
        if conv_cfg.require_feasibility:
            max_viol = self._joint_max_violation(x_curr)
            if self._nonlinear_candidates:
                max_viol = max(max_viol,
                               self._exact_projector_violation(x_curr))
            if max_viol > conv_cfg.feasibility_tol:
                return False, "still_infeasible", True  # Check happened but failed

        # 2. Cheap criteria (objective plateau, solution stability). ALL
        # enabled cheap criteria must pass BEFORE the optimality test runs, so
        # the NNLS certificate is a near-termination cost, not an
        # every-checkpoint cost.
        cheap_ok, reasons_met = self._cheap_criteria_pass(x_curr, obj_history,
                                                          x_history)
        if not cheap_ok:
            return False, "", True

        # 3. Authoritative optimality test.
        opt_ok, opt_reason = self._optimality_criterion_pass(x_curr)
        if not opt_ok:
            return False, "", True
        if opt_reason:
            reasons_met = [opt_reason] + reasons_met

        if not reasons_met:
            # Nothing is enabled at all: never report convergence.
            return False, "", True
        return True, f"converged({'; '.join(reasons_met)})", True

    def _cheap_criteria_pass(self, x_curr: np.ndarray,
                             obj_history: List[float],
                             x_history: List[np.ndarray]
                             ) -> Tuple[bool, List[str]]:
        """Evaluate the enabled cheap criteria. Returns (all_pass, reasons).

        A criterion whose window is not yet filled counts as failed (matching
        the historical behavior of requiring the full window).
        """
        conv_cfg = self.config.convergence
        reasons: List[str] = []

        if conv_cfg.use_objective_plateau:
            if len(obj_history) < conv_cfg.window_size:
                return False, reasons
            window = obj_history[-conv_cfg.window_size:]
            obj_range = max(window) - min(window)
            # Keep the released polyhedral gate aligned with its unchanged C
            # kernel. The extended path needs a wider near-zero floor because
            # its native iterates can jitter by a few ulps at a conic apex.
            obj_scale = max(abs(window[-1]),
                            1e-8 if self._nonlinear_candidates else 1e-10)
            obj_rel_change = obj_range / obj_scale
            if obj_rel_change >= conv_cfg.obj_rel_tol:
                return False, reasons
            reasons.append(f"obj_plateau(range={obj_rel_change:.2e})")

        if conv_cfg.use_solution_stable:
            if len(x_history) < conv_cfg.window_size:
                return False, reasons
            recent = x_history[-conv_cfg.window_size:]
            x_norm = max(np.linalg.norm(x_curr), 1e-10)
            max_dist = max(np.linalg.norm(x - x_curr) for x in recent)
            x_rel_change = max_dist / x_norm
            if x_rel_change >= conv_cfg.x_rel_tol:
                return False, reasons
            reasons.append(f"x_stable(range={x_rel_change:.2e})")

        return True, reasons

    def _optimality_criterion_pass(self, x_curr: np.ndarray
                                   ) -> Tuple[bool, Optional[str]]:
        """Evaluate the configured optimality test at x_curr.

        Returns (passed, reason-fragment). "none" always passes with no
        fragment; "kkt" runs the scale-invariant certificate (fails closed on
        fit failure); "legacy_projected_gradient" reproduces the pre-v0.6
        absolute projected-gradient test.
        """
        conv_cfg = self.config.convergence
        mode = conv_cfg.optimality_test
        if mode == "none":
            return True, None
        if mode == "legacy_projected_gradient":
            proj_grad_norm = self._compute_projected_gradient_norm(x_curr)
            if proj_grad_norm < conv_cfg.legacy_proj_grad_tol:
                return True, f"proj_grad(norm={proj_grad_norm:.2e})"
            return False, None
        if mode != "kkt":
            # Defense in depth: solve() validates the selector up front, so
            # this only fires on mid-solve mutation. Never fall through to a
            # catch-all criterion.
            raise ValueError(f"unknown optimality_test {mode!r}")
        cert = self._compute_kkt_certificate(x_curr)
        self._last_kkt_certificate = cert
        if cert.passed:
            return True, (f"kkt(residual={cert.residual:.2e}"
                          f"<=tol={cert.tolerance:.2e})")
        return False, None

    def _resolve_projection_cap(self) -> None:
        """Store the inner-sweep watchdog from the current config.

        ``max_projection_iters is None`` selects
        ``max(1000, 10 * (m + box facets + nonlinear candidates))``. A set
        ``k0_decay_floor`` raises that to ``max(5000, automatic)``. An
        explicit cap is stored unchanged. ``__init__`` always calls this.
        ``solve`` calls it again only when the cap is automatic and a
        decay floor is set, so a floor assigned after construction is
        honored and a phase that already installed an explicit cap is not.
        """
        if self.config.max_projection_iters is None:
            self._proj_cap = _automatic_projection_cap(
                self.problem, self.config,
                n_candidates=len(self._nonlinear_candidates),
                decay=self.config.k0_decay_floor is not None)
        else:
            self._proj_cap = int(self.config.max_projection_iters)

    def solve(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """
        Solve the optimization problem starting from x0.
        
        Parameters
        ----------
        x0 : ndarray, shape (n,)
            Initial guess
        verbose : bool, optional
            Print progress information
            
        Returns
        -------
        result : SolverResult
            Optimization results including trajectory and statistics
        """
        x0 = np.asarray(x0, dtype=float).copy()
        assert x0.shape == (self.problem.n_vars,), f"x0 must have shape ({self.problem.n_vars},)"
        
        # Reset trajectory storage
        self._t_segments = []
        self._x_segments = []
        self._n_projections = 0
        self._spike_times = []
        self._spike_deltas = []
        self._spike_constraints = []
        self._spike_violation_values = []
        self._spike_event_kinds = []
        self._spike_event_indices = []
        self._dykstra_inner_iterations = []
        self._dykstra_inner_projection_events = []
        self._dykstra_inner_converged = []
        self._dykstra_inner_cap_hits = 0
        self._reset_projection_event_observer()
        # Re-validate criterion settings at solve time: the config dataclass
        # is not frozen, and a mutated-invalid selector must fail loudly here
        # rather than silently steering the two backends differently.
        self.config.convergence.validate()
        self._converged = False
        self._last_kkt_certificate = None
        self._chunked_reason = None
        self._convergence_reason = "max_iterations"
        self._iterations_used = 0
        self._projection_budget_exhausted = False
        self._projection_truncated_sweeps = 0
        self._decay_levels = None
        self._decay_iterations = None
        self._validate_k0_decay()
        # The constant-k0 path keeps the cap from __init__. Decay reads the
        # floor live, so a post-construction assignment still raises it.
        # Phases pass an explicit cap and a cleared floor, and skip this.
        if (self.config.max_projection_iters is None
                and self.config.k0_decay_floor is not None):
            self._resolve_projection_cap()

        if self._nonlinear_candidates:
            # Validate callback output dimensions and finiteness against the
            # actual initial state before entering the iterative path.
            self._validate_nonlinear_callbacks(x0)

        # Transform axis: an explicit problem transform (e.g. eigenbasis) rewrites
        # the problem, solves the equivalent system, and maps the solution back.
        if self.config.transform is not None:
            return self._solve_with_transform(x0, verbose)

        # Opt-in staircase. One phase loop above every backend. None keeps
        # the dispatch below on the constant-k0 path.
        if self.config.k0_decay_floor is not None:
            return self._solve_k0_decay_schedule(x0, verbose)

        # Dispatch to appropriate solver
        if self.config.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"unknown backend {self.config.backend!r}; expected one of "
                f"{sorted(_VALID_BACKENDS)}")
        if self.config.backend in _C_BACKENDS:
            return self._solve_euler_c(x0, verbose)
        if self.config.integration_method == 'euler':
            if self.config.record_trajectory:
                return self._solve_euler(x0, verbose)
            return self._solve_euler_lean(x0, verbose)
        return self._solve_ivp(x0, verbose)

    def _validate_k0_decay(self) -> None:
        """Reject a schedule that cannot be run as specified.

        ``k0_decay_floor is None`` is the constant-k0 path and is not
        checked, except that a segment without a floor is still an error.
        Messages name the field and the rule.
        """
        floor = self.config.k0_decay_floor
        segment = self.config.k0_decay_segment
        if segment is not None and floor is None:
            raise ValueError(
                "k0_decay_segment requires k0_decay_floor to be set; "
                f"got k0_decay_segment={segment!r} with k0_decay_floor=None")
        if floor is None:
            return
        if self.config.integration_method != "euler":
            raise ValueError(
                "k0_decay_floor requires integration_method='euler'; got "
                f"integration_method={self.config.integration_method!r}. The "
                "IVP path integrates to t_end and ignores the per-level "
                "max_iterations, so the staircase budget and time axis would "
                "be meaningless.")
        if isinstance(floor, bool) or isinstance(floor, (str, bytes)):
            raise ValueError(
                f"k0_decay_floor must be finite and > 0, got {floor!r}")
        try:
            floor_value = float(floor)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"k0_decay_floor must be finite and > 0, got {floor!r}") from exc
        if not math.isfinite(floor_value) or not floor_value > 0.0:
            raise ValueError(
                f"k0_decay_floor must be finite and > 0, got {floor!r}")
        k0_eff = float(self._k0)
        if not math.isfinite(k0_eff) or not floor_value < k0_eff:
            raise ValueError(
                "k0_decay_floor must be finite and strictly below k0_eff "
                f"({k0_eff!r}); got {floor!r}")
        segment_value: Optional[int] = None
        if segment is not None:
            if isinstance(segment, bool) or not isinstance(segment, (int, np.integer)):
                raise ValueError(
                    "k0_decay_segment must be a positive int when set, "
                    f"got {segment!r}")
            segment_value = int(segment)
            if segment_value <= 0:
                raise ValueError(
                    "k0_decay_segment must be a positive int when set, "
                    f"got {segment!r}")
        n_levels = _k0_decay_n_levels(k0_eff, floor_value)
        max_iterations = int(self.config.max_iterations)
        if n_levels > max_iterations:
            raise ValueError(
                "k0_decay_floor budget cannot reach the floor: "
                f"n_levels={n_levels} > max_iterations={max_iterations}")
        if segment_value is not None and segment_value * n_levels > max_iterations:
            raise ValueError(
                "k0_decay_segment * n_levels exceeds max_iterations: "
                f"k0_decay_segment={segment_value} * n_levels={n_levels} "
                f"= {segment_value * n_levels} > max_iterations={max_iterations}")

    def _solve_k0_decay_schedule(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """Run the staircase above the backend dispatch.

        Each level assigns ``self._k0``, solves with that level's iteration
        budget, and feeds ``final_x`` to the next level. Non-final levels
        disable early stopping. The floor level keeps the caller's
        convergence config. A projection-budget abort returns immediately
        and does not open a new cap.

        Summed across the phases that ran: ``iterations_used``,
        ``n_projections``, ``total_projection_distance``,
        ``projection_truncated_sweeps``, ``dykstra_inner_cap_hits``, and,
        when the observer is on, ``observed_total_projection_distance``,
        ``projection_cap_rechecks``, ``explicit_row_events``,
        ``implicit_lower_events``, ``implicit_upper_events``, the three
        per-id count arrays, and ``nonlinear_event_counts``.

        Not summed: ``projection_event_digest`` (fnv1a64 of one phase's
        stream; the result keeps the last phase's digest) and
        ``projection_event_digest_algorithm``.
        ``projection_first_candidate_id`` and
        ``projection_last_candidate_id`` are endpoints, not sums: the
        first id of the earliest phase that observed an event, and the
        last id of the latest such phase.

        Dykstra's per-sweep arrays are concatenated in phase order.
        A recorded Python trajectory is concatenated: ``t`` and
        ``spike_times`` shift by the iterations already spent, and each
        phase after the first drops its initial state, which repeats the
        previous phase's final point. ``X``, ``objective_values``,
        ``constraint_violations``, and the spike arrays follow that join.
        Lean results, including every compiled backend (those ignore
        ``record_trajectory``), keep a one-element ``t`` equal to the
        summed iteration count.
        """
        original = self.config
        saved_k0 = self._k0
        saved_cap = self._proj_cap
        k0_eff = float(saved_k0)
        floor = float(original.k0_decay_floor)
        levels = _k0_decay_levels(k0_eff, floor)
        counts = _k0_decay_counts(
            len(levels), int(original.max_iterations), original.k0_decay_segment)
        if sum(counts) != int(original.max_iterations) or any(c < 1 for c in counts):
            raise ValueError(
                "k0_decay_floor budget cannot reach the floor: "
                f"per-level iterations {counts} do not cover "
                f"max_iterations={original.max_iterations}")
        cap = int(saved_cap)
        x = np.asarray(x0, dtype=float).copy()
        executed: List[float] = []
        phases: List[SolverResult] = []
        try:
            for index, (level, n_iter) in enumerate(zip(levels, counts)):
                is_final = index == len(levels) - 1
                phase_kwargs = dict(
                    k0=float(level),
                    k0_decay_floor=None,
                    k0_decay_segment=None,
                    max_iterations=int(n_iter),
                    max_projection_iters=cap,
                )
                if not is_final:
                    phase_kwargs["convergence"] = replace(
                        original.convergence, enable_early_stopping=False)
                self.config = replace(original, **phase_kwargs)
                self._k0 = float(level)
                self._proj_cap = cap
                phase = self.solve(x, verbose=verbose)
                phases.append(phase)
                executed.append(float(level))
                x = np.asarray(phase.final_x, dtype=float).copy()
                if (phase.projection_budget_exhausted
                        or phase.convergence_reason == "projection_budget_exhausted"):
                    break
            if not phases:
                raise RuntimeError("k0 decay schedule produced no phase")
            return self._aggregate_decay_phases(phases, executed)
        finally:
            self.config = original
            self._k0 = saved_k0
            self._proj_cap = saved_cap

    def _aggregate_decay_phases(self, phases: List[SolverResult],
                                executed: List[float]) -> SolverResult:
        """Stamp one schedule result from the phases that ran."""
        phase_iters = [int(phase.iterations_used) for phase in phases]
        total = int(sum(phase_iters))
        last = phases[-1]
        self._join_decay_trajectory(phases, phase_iters, last)

        last.n_projections = int(sum(int(phase.n_projections) for phase in phases))
        last.total_projection_distance = float(sum(
            float(phase.total_projection_distance) for phase in phases))
        last.projection_truncated_sweeps = int(sum(
            int(phase.projection_truncated_sweeps) for phase in phases))
        last.dykstra_inner_cap_hits = int(sum(
            int(phase.dykstra_inner_cap_hits) for phase in phases))
        last.observed_total_projection_distance = _sum_optional_float(
            phases, "observed_total_projection_distance")
        last.projection_cap_rechecks = _sum_optional_int(
            phases, "projection_cap_rechecks")
        last.explicit_row_events = _sum_optional_int(phases, "explicit_row_events")
        last.implicit_lower_events = _sum_optional_int(
            phases, "implicit_lower_events")
        last.implicit_upper_events = _sum_optional_int(
            phases, "implicit_upper_events")
        last.explicit_row_event_counts = _sum_optional_counts(
            phases, "explicit_row_event_counts")
        last.implicit_lower_event_counts = _sum_optional_counts(
            phases, "implicit_lower_event_counts")
        last.implicit_upper_event_counts = _sum_optional_counts(
            phases, "implicit_upper_event_counts")
        merged: Dict[str, int] = {}
        for phase in phases:
            for key, value in (phase.nonlinear_event_counts or {}).items():
                merged[key] = merged.get(key, 0) + int(value)
        last.nonlinear_event_counts = merged

        first_id: Optional[int] = None
        last_id: Optional[int] = None
        for phase in phases:
            if phase.projection_first_candidate_id is not None and first_id is None:
                first_id = int(phase.projection_first_candidate_id)
            if phase.projection_last_candidate_id is not None:
                last_id = int(phase.projection_last_candidate_id)
        # Digest stays the last phase's. It is a hash of that phase's
        # stream, not an accumulator.
        last.projection_first_candidate_id = first_id
        last.projection_last_candidate_id = last_id
        last.dykstra_inner_iterations = _concat_1d(
            phases, "dykstra_inner_iterations", int)
        last.dykstra_inner_projection_events = _concat_1d(
            phases, "dykstra_inner_projection_events", int)
        last.dykstra_inner_converged = _concat_1d(
            phases, "dykstra_inner_converged", bool)

        last.iterations_used = total
        last.decay_levels = list(executed)
        last.decay_iterations = list(phase_iters)
        self._iterations_used = total
        self._decay_levels = list(executed)
        self._decay_iterations = list(phase_iters)
        self._n_projections = last.n_projections
        self._projection_truncated_sweeps = last.projection_truncated_sweeps
        self._dykstra_inner_cap_hits = last.dykstra_inner_cap_hits
        self._observed_total_projection_distance = (
            last.observed_total_projection_distance)
        self._projection_cap_rechecks = last.projection_cap_rechecks
        self._explicit_row_event_counts = (
            None if last.explicit_row_event_counts is None
            else np.array(last.explicit_row_event_counts, copy=True))
        self._implicit_lower_event_counts = (
            None if last.implicit_lower_event_counts is None
            else np.array(last.implicit_lower_event_counts, copy=True))
        self._implicit_upper_event_counts = (
            None if last.implicit_upper_event_counts is None
            else np.array(last.implicit_upper_event_counts, copy=True))
        self._projection_first_candidate_id = first_id
        self._projection_last_candidate_id = last_id
        self._nonlinear_event_counts = dict(merged)
        self._dykstra_inner_iterations = [
            int(v) for v in last.dykstra_inner_iterations]
        self._dykstra_inner_projection_events = [
            int(v) for v in last.dykstra_inner_projection_events]
        self._dykstra_inner_converged = [
            bool(v) for v in last.dykstra_inner_converged]
        self._spike_event_kinds = list(last.spike_event_kinds)
        self._spike_event_indices = [
            int(v) for v in np.asarray(last.spike_event_indices, dtype=int).reshape(-1)]
        return last

    def _join_decay_trajectory(self, phases: List[SolverResult],
                               phase_iters: List[int], last: SolverResult) -> None:
        """Concatenate recorded phases. Lean phases keep a one-element stamp."""
        lean = [np.shape(phase.t) == (1,) for phase in phases]
        if all(lean):
            last.t = np.array([float(sum(phase_iters))], dtype=float)
            return
        if any(lean):
            raise ValueError(
                "k0_decay_floor with record_trajectory=True produced a mix of "
                "recorded and lean phase trajectories; set record_trajectory=False")
        n_vars = int(self.problem.n_vars)
        t_parts: List[np.ndarray] = []
        x_parts: List[np.ndarray] = []
        obj_parts: List[np.ndarray] = []
        viol_parts: List[np.ndarray] = []
        spike_times: List[np.ndarray] = []
        spike_deltas: List[np.ndarray] = []
        spike_norms: List[np.ndarray] = []
        spike_constraints: List[np.ndarray] = []
        spike_violations: List[np.ndarray] = []
        spike_kinds: List[str] = []
        spike_indices: List[np.ndarray] = []
        offset = 0
        for index, phase in enumerate(phases):
            t = np.asarray(phase.t, dtype=float).reshape(-1)
            X = np.asarray(phase.X, dtype=float)
            if X.ndim == 1:
                X = X.reshape(1, -1)
            obj = np.asarray(phase.objective_values, dtype=float).reshape(-1)
            viol = np.asarray(phase.constraint_violations, dtype=float).reshape(-1)
            if not (t.shape[0] == X.shape[0] == obj.shape[0] == viol.shape[0]):
                raise ValueError(
                    "k0_decay_floor trajectory phase has mismatched t, X, "
                    "objective_values, and constraint_violations lengths; "
                    "set record_trajectory=False")
            if index == 0:
                t_parts.append(t)
                x_parts.append(X)
                obj_parts.append(obj)
                viol_parts.append(viol)
            else:
                # Row 0 repeats the previous phase's final state.
                t_parts.append(t[1:] + float(offset))
                x_parts.append(X[1:])
                obj_parts.append(obj[1:])
                viol_parts.append(viol[1:])
            times = np.asarray(phase.spike_times, dtype=float).reshape(-1)
            deltas = np.asarray(phase.spike_deltas, dtype=float)
            if deltas.size == 0:
                deltas = np.empty((0, n_vars))
            norms = np.asarray(phase.spike_norms, dtype=float).reshape(-1)
            constraints = list(phase.spike_constraints)
            violations = list(phase.spike_violation_values)
            if (deltas.shape[0] != times.shape[0] or norms.shape[0] != times.shape[0]
                    or len(constraints) != times.shape[0]
                    or len(violations) != times.shape[0]):
                raise ValueError(
                    "k0_decay_floor spike arrays have mismatched lengths; "
                    "set record_trajectory=False")
            if times.size:
                spike_times.append(times + float(offset))
                spike_deltas.append(deltas)
                spike_norms.append(norms)
            spike_constraints.extend(constraints)
            spike_violations.extend(violations)
            kinds = list(phase.spike_event_kinds)
            indices = np.asarray(phase.spike_event_indices, dtype=int).reshape(-1)
            if len(kinds) != indices.shape[0]:
                raise ValueError(
                    "k0_decay_floor spike arrays have mismatched lengths; "
                    "set record_trajectory=False")
            spike_kinds.extend(kinds)
            if indices.size:
                spike_indices.append(indices)
            offset += int(phase_iters[index])
        last.t = np.concatenate(t_parts)
        last.X = np.vstack(x_parts)
        last.objective_values = np.concatenate(obj_parts)
        last.constraint_violations = np.concatenate(viol_parts)
        last.spike_times = (np.concatenate(spike_times) if spike_times
                            else np.array([], dtype=float))
        last.spike_deltas = (np.vstack(spike_deltas) if spike_deltas
                             else np.empty((0, n_vars)))
        last.spike_norms = (np.concatenate(spike_norms) if spike_norms
                            else np.empty((0,), dtype=float))
        last.spike_constraints = spike_constraints
        last.spike_violation_values = spike_violations
        last.spike_event_kinds = spike_kinds
        last.spike_event_indices = (np.concatenate(spike_indices) if spike_indices
                                    else np.empty((0,), dtype=int))

    def _solve_with_transform(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """Solve via an explicit problem transform (the transform axis).

        Resolves ``config.transform``, checks applicability (e.g. eigenbasis
        requires a symmetric-PSD Hessian; box bounds are materialized as
        explicit rotated rows), rewrites the problem into transformed
        coordinates, solves the equivalent system with the canonical dynamics on
        the chosen backend (using the diagonal Hessian fast path when the
        transform diagonalizes A), then maps the solution back. Always returns
        the lean result (final-state fields); the transform is a performance
        path, so the inner solve runs lean regardless of ``record_trajectory``.
        """
        from .transforms import resolve_transform

        transform = resolve_transform(self.config.transform)
        transform.check_applicable(self.problem, self.config)
        ctx = transform.forward(self.problem, x0, self.config)

        # Inner solve on the transformed problem: canonical dynamics (no nested
        # transform), lean, same backend + convergence config. When the
        # transform folded the box into explicit rows (consumes_bounds), the
        # inner solve must run bound-free -- the scalar bounds are meaningless
        # in the transformed coordinates.
        inner_problem = OptimizationProblem(A=ctx.A, b=ctx.b, C=ctx.C, d=ctx.d)
        inner_kwargs = dict(transform=None, record_trajectory=False)
        if getattr(ctx, "consumes_bounds", False):
            inner_kwargs.update(lower_bound=None, upper_bound=None)
        inner_config = replace(self.config, **inner_kwargs)
        inner = SNNSolver(inner_problem, inner_config)
        inner._a_diag = ctx.a_diag  # enable the O(n) diagonal Hessian fast path
        inner_result = inner.solve(ctx.x0, verbose=verbose)

        # Map the solution back to the original coordinates and report metrics
        # against the ORIGINAL problem.
        final_x = ctx.recover(inner_result.final_x)
        self._converged = inner._converged
        self._convergence_reason = inner._convergence_reason
        self._iterations_used = inner._iterations_used
        self._decay_levels = (None if inner._decay_levels is None
                              else list(inner._decay_levels))
        self._decay_iterations = (None if inner._decay_iterations is None
                                  else list(inner._decay_iterations))
        self._n_projections = inner._n_projections
        self._projection_budget_exhausted = inner._projection_budget_exhausted
        self._explicit_row_event_counts = inner._explicit_row_event_counts
        self._implicit_lower_event_counts = inner._implicit_lower_event_counts
        self._implicit_upper_event_counts = inner._implicit_upper_event_counts
        self._projection_event_digest = inner._projection_event_digest
        self._observed_total_projection_distance = (
            inner._observed_total_projection_distance)
        self._projection_first_candidate_id = inner._projection_first_candidate_id
        self._projection_last_candidate_id = inner._projection_last_candidate_id
        self._projection_cap_rechecks = inner._projection_cap_rechecks
        self._projection_truncated_sweeps = getattr(
            inner, "_projection_truncated_sweeps", 0)
        self._spike_event_kinds = list(getattr(inner, "_spike_event_kinds", []))
        self._spike_event_indices = list(getattr(inner, "_spike_event_indices", []))
        self._nonlinear_event_counts = dict(
            getattr(inner, "_nonlinear_event_counts", {}))
        self._dykstra_inner_iterations = list(
            getattr(inner, "_dykstra_inner_iterations", []))
        self._dykstra_inner_projection_events = list(
            getattr(inner, "_dykstra_inner_projection_events", []))
        self._dykstra_inner_converged = list(
            getattr(inner, "_dykstra_inner_converged", []))
        self._dykstra_inner_cap_hits = int(
            getattr(inner, "_dykstra_inner_cap_hits", 0))
        return self._build_lean_result(final_x)

    def _solve_euler(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """
        Solve using discrete Euler integration with convergence detection.
        
        More stable for tightly constrained problems like SVM.
        """
        x_current = x0.copy()
        trajectory = [x_current.copy()]
        
        # History for convergence checking
        obj_history: List[float] = []
        x_history: List[np.ndarray] = []
        patience_counter = 0
        
        if verbose:
            print(f"Using k0 = {self._k0:.6e} (auto-computed: {self.config.k0 is None})")
            if self.config.convergence.enable_early_stopping:
                print(f"Early stopping enabled: check every {self.config.convergence.check_every} iters, "
                      f"min {self.config.convergence.min_iterations} iters")
        
        for iteration in range(self.config.max_iterations):
            # Phase 1: Gradient descent step
            gradient = self.problem.gradient(x_current)
            x_current = x_current - self._k0 * gradient
            
            # Phase 2: Project to feasible region
            x_current, n_proj, spike_info = self._project_to_feasible(
                x_current,
                build_info=(self.config.record_spike_history
                            or not self._nonlinear_candidates),
                outer_iteration=iteration)
            self._n_projections += n_proj

            if n_proj > 0 and self.config.record_spike_history:
                for info in spike_info:
                    self._spike_times.append(float(iteration))
                    self._spike_deltas.append(info["delta_x"])
                    self._spike_constraints.append(info["constraints"])
                    self._spike_violation_values.append(info["violations"])
                    self._append_spike_event_history(info)

            # (v0.5.0: the former Phase-3 terminal box clip is gone -- bounds
            # are facets inside the Phase-2 sweep; clipping here broke rows.)
            if self._projection_budget_exhausted:
                self._convergence_reason = "projection_budget_exhausted"
                self._iterations_used = iteration + 1
                trajectory.append(x_current.copy())
                break

            trajectory.append(x_current.copy())
            
            # Track history for convergence
            obj_current = self.problem.objective(x_current)
            obj_history.append(obj_current)
            x_history.append(x_current.copy())
            
            # Keep history bounded
            max_history = self.config.convergence.window_size * 2
            if len(obj_history) > max_history:
                obj_history = obj_history[-max_history:]
                x_history = x_history[-max_history:]
            
            # Verbose output
            if verbose and iteration % 100 == 0:
                viol = self.problem.max_violation(x_current)
                proj_grad = self._compute_projected_gradient_norm(x_current)
                print(f"Iter {iteration}: obj={obj_current:.6e}, max_viol={viol:.6e}, "
                      f"proj_grad={proj_grad:.6e}")
            
            # Check convergence (with patience)
            if self.config.convergence.enable_early_stopping:
                converged, reason, was_check = self._check_convergence(iteration, x_current, obj_history, x_history)
                
                if was_check:  # Only update patience on actual check iterations
                    if converged:
                        patience_counter += 1
                        if patience_counter >= self.config.convergence.patience:
                            self._converged = True
                            self._convergence_reason = reason
                            self._iterations_used = iteration + 1
                            if verbose:
                                print(f"Iter {iteration}: Early stop - {reason}")
                            break
                    else:
                        patience_counter = 0  # Reset patience only if check failed
        
        # If we didn't converge early (and didn't abort), record final state
        if (not self._converged
                and self._convergence_reason != "projection_budget_exhausted"):
            self._iterations_used = self.config.max_iterations
            self._convergence_reason = "max_iterations"
        
        # Build result
        X = np.array(trajectory)
        t = np.arange(len(trajectory), dtype=float)
        
        self._t_segments = [t]
        self._x_segments = [X]

        return self._build_result()

    def _solve_euler_lean(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """
        Lean discrete-Euler solve: no trajectory or spike-event storage.

        Numerically tracks :meth:`_solve_euler` but drops every per-iteration
        instrumentation cost: the full iterate trajectory, the per-projection
        spike-event dicts, and the full-trajectory recompute in the result
        builder. The objective needed for the plateau check reuses the
        gradient's ``A @ x`` matvec instead of computing a second one, which
        roughly halves the dense matvec count per iteration.

        This method is the reference implementation that the compiled C/C++
        backend mirrors; keep the two in lockstep.
        """
        conv_cfg = self.config.convergence
        A = self.problem.A
        b = self.problem.b
        track_x_history = conv_cfg.use_solution_stable

        x_current = np.asarray(x0, dtype=float).copy()
        obj_history: List[float] = []
        x_history: List[np.ndarray] = []
        patience_counter = 0

        if verbose:
            print(f"[lean] Using k0 = {self._k0:.6e} (auto-computed: {self.config.k0 is None})")

        # A @ x for the current iterate; recomputed once per iteration and
        # reused for both the gradient step and the plateau-check objective.
        # When a transform has diagonalized A (self._a_diag set), use the O(n)
        # elementwise product instead of the dense O(n^2) matvec.
        a_diag = self._a_diag
        Ax = (a_diag * x_current) if a_diag is not None else A @ x_current

        for iteration in range(self.config.max_iterations):
            # Phase 1: gradient descent step (gradient = A x + b, A x cached)
            gradient = Ax + b
            x_current = x_current - self._k0 * gradient

            # Phase 2: project to feasible region (no spike-info dicts)
            x_current, n_proj, _ = self._project_to_feasible(
                x_current, build_info=False, outer_iteration=iteration)
            self._n_projections += n_proj

            # (v0.5.0: the former Phase-3 terminal box clip is gone -- bounds
            # are facets inside the Phase-2 sweep; clipping here broke rows.)
            if self._projection_budget_exhausted:
                self._convergence_reason = "projection_budget_exhausted"
                self._iterations_used = iteration + 1
                break

            # Objective for the plateau check: reuse the A @ x we need anyway
            # for the next iteration's gradient (O(n^2) once, not twice; O(n)
            # elementwise when the Hessian is diagonal).
            Ax = (a_diag * x_current) if a_diag is not None else A @ x_current
            obj_current = 0.5 * float(x_current @ Ax) + float(b @ x_current)
            obj_history.append(obj_current)
            if track_x_history:
                x_history.append(x_current.copy())

            # Keep history bounded
            max_history = conv_cfg.window_size * 2
            if len(obj_history) > max_history:
                obj_history = obj_history[-max_history:]
                if track_x_history:
                    x_history = x_history[-max_history:]

            if verbose and iteration % 100 == 0:
                viol = self.problem.max_violation(x_current)
                print(f"[lean] Iter {iteration}: obj={obj_current:.6e}, max_viol={viol:.6e}")

            # Check convergence (with patience)
            if conv_cfg.enable_early_stopping:
                converged, reason, was_check = self._check_convergence(
                    iteration, x_current, obj_history, x_history)
                if was_check:
                    if converged:
                        patience_counter += 1
                        if patience_counter >= conv_cfg.patience:
                            self._converged = True
                            self._convergence_reason = reason
                            self._iterations_used = iteration + 1
                            if verbose:
                                print(f"[lean] Iter {iteration}: Early stop - {reason}")
                            break
                    else:
                        patience_counter = 0

        if (not self._converged
                and self._convergence_reason != "projection_budget_exhausted"):
            self._iterations_used = self.config.max_iterations
            self._convergence_reason = "max_iterations"

        return self._build_lean_result(x_current)

    def _build_lean_result(self, final_x: np.ndarray) -> SolverResult:
        """
        Build a minimal :class:`SolverResult` for the lean solve path.

        Only final-state fields are populated; trajectory and spike-event
        arrays are intentionally empty (``record_trajectory=False``). The
        reported ``final_objective`` is computed with the exact objective
        formula, not the matvec-reuse approximation used internally for the
        plateau check.
        """
        final_x = np.asarray(final_x, dtype=float)
        final_objective = self.problem.objective(final_x)
        final_proj_grad_norm = self._compute_projected_gradient_norm(final_x)
        final_violation = self.problem.max_violation(final_x)
        raw_rows, dist_rows, box_viol = self._violation_split(final_x)
        n = self.problem.n_vars

        return SolverResult(
            t=np.array([float(self._iterations_used)]),
            X=final_x.reshape(1, -1),
            objective_values=np.array([final_objective]),
            constraint_violations=np.array([final_violation]),
            n_projections=self._n_projections,
            converged=self._converged,
            convergence_reason=self._convergence_reason,
            iterations_used=self._iterations_used,
            final_x=final_x,
            final_objective=final_objective,
            final_proj_grad_norm=final_proj_grad_norm,
            spike_times=np.array([], dtype=float),
            spike_deltas=np.empty((0, n)),
            spike_norms=np.empty((0,), dtype=float),
            spike_constraints=[],
            spike_violation_values=[],
            total_projection_distance=0.0,
            joint_feasible=((self._joint_max_violation(final_x)
                             if self._nonlinear_candidates
                             else max(dist_rows, box_viol))
                            <= self.config.convergence.feasibility_tol),
            max_violation_rows_raw=raw_rows,
            max_distance_rows=dist_rows,
            max_violation_box=box_viol,
            stationarity_residual=self._stationarity_residual(final_x),
            optimality_test=self.config.convergence.optimality_test,
            **self._kkt_result_fields(final_x),
            projection_budget_exhausted=self._projection_budget_exhausted,
            projection_truncated_sweeps=int(self._projection_truncated_sweeps),
            **self._projection_event_result_fields(),
            spike_event_kinds=list(self._spike_event_kinds),
            spike_event_indices=np.asarray(self._spike_event_indices, dtype=int),
            nonlinear_event_counts=dict(self._nonlinear_event_counts),
            max_violation_nonlinear=(
                self._max_nonlinear_violation(final_x)
                if self._nonlinear_candidates else 0.0),
            dykstra_inner_iterations=np.asarray(
                self._dykstra_inner_iterations, dtype=int),
            dykstra_inner_projection_events=np.asarray(
                self._dykstra_inner_projection_events, dtype=int),
            dykstra_inner_converged=np.asarray(
                self._dykstra_inner_converged, dtype=bool),
            dykstra_inner_cap_hits=int(self._dykstra_inner_cap_hits),
            decay_levels=(None if self._decay_levels is None
                          else list(self._decay_levels)),
            decay_iterations=(None if self._decay_iterations is None
                              else list(self._decay_iterations)),
        )

    def _drive_chunked_kernel(self, kernel_call, x0c: np.ndarray):
        """Drive the compiled kernel in checkpoint-sized chunks (kkt mode).

        The kernel advances the dynamics with early stopping disabled; between
        chunks the host applies EXACTLY the same convergence policy as the
        Python backend (feasibility gate, cheap window criteria via
        :meth:`_cheap_criteria_pass`, KKT certificate via
        :meth:`_optimality_criterion_pass`, and the patience counter), so the
        two backends share one stopping-policy implementation. Chunk
        boundaries land on the iterations the Python loop would check
        (iteration >= min_iterations and iteration % check_every == 0), and
        the kernel exports its objective / iterate window tails so windowed
        criteria see the same history a monolithic run would. Observer
        telemetry is chained across chunks (absolute iteration tokens, seeded
        digest), producing the identical event stream to a monolithic run.

        Returns the same tuple shape as a monolithic ``solve_euler`` call:
        (final_x, iterations_used, n_projections, converged, reason_code).
        """
        conv = self.config.convergence
        max_it = self.config.max_iterations
        ce = max(1, conv.check_every)
        W = max(1, conv.window_size)
        n = self.problem.n_vars

        # First checkpoint: smallest k >= min_iterations with k % ce == 0.
        k1 = ((max(conv.min_iterations, 0) + ce - 1) // ce) * ce
        boundaries = list(range(k1, max_it, ce))

        obj_tail = np.zeros(W, dtype=np.float64)
        obj_tail_len = np.zeros(1, dtype=np.int64)
        tails = {"obj_tail_out": obj_tail, "obj_tail_len_out": obj_tail_len}
        want_x = conv.use_solution_stable
        if want_x:
            x_tail = np.zeros((W, n), dtype=np.float64)
            x_tail_len = np.zeros(1, dtype=np.int64)
            tails.update({"x_tail_out": x_tail, "x_tail_len_out": x_tail_len})

        x_cur = np.asarray(x0c, dtype=np.float64)
        abs_iter = 0
        n_proj_total = 0
        patience_counter = 0
        obj_hist: List[float] = []
        x_hist: List[np.ndarray] = []

        def run(length):
            nonlocal x_cur, abs_iter, n_proj_total, obj_hist, x_hist
            fx, iters, n_proj, _, reason_code = kernel_call(
                x_cur, length, early_stop=False,
                iter_offset=abs_iter, resume=(abs_iter > 0), extra=tails)
            x_cur = np.asarray(fx, dtype=np.float64)
            abs_iter += int(iters)
            n_proj_total += int(n_proj)
            cnt = int(obj_tail_len[0])
            obj_hist = (obj_hist + [float(v) for v in obj_tail[:cnt]])[-W:]
            if want_x:
                xcnt = int(x_tail_len[0])
                x_hist = (x_hist + [x_tail[i].copy()
                                    for i in range(xcnt)])[-W:]
            return int(reason_code)

        for kb in boundaries:
            reason_code = run(kb + 1 - abs_iter)
            if reason_code == 2:  # projection budget exhausted mid-chunk
                return x_cur, abs_iter, n_proj_total, False, 2

            # --- host-side convergence policy (same helpers as backend='python')
            if (conv.require_feasibility
                    and self._joint_max_violation(x_cur) > conv.feasibility_tol):
                patience_counter = 0
                continue
            cheap_ok, reasons = self._cheap_criteria_pass(x_cur, obj_hist,
                                                          x_hist)
            passed = False
            if cheap_ok:
                opt_ok, opt_reason = self._optimality_criterion_pass(x_cur)
                if opt_ok and (reasons or opt_reason):
                    if opt_reason:
                        reasons = [opt_reason] + reasons
                    passed = True
            if passed:
                patience_counter += 1
                if patience_counter >= conv.patience:
                    self._chunked_reason = f"converged({'; '.join(reasons)})"
                    return x_cur, kb + 1, n_proj_total, True, 1
            else:
                patience_counter = 0

        # No stop: run out the remaining iterations (no further checkpoints).
        if abs_iter < max_it:
            reason_code = run(max_it - abs_iter)
            if reason_code == 2:
                return x_cur, abs_iter, n_proj_total, False, 2
        return x_cur, max_it, n_proj_total, False, 0

    def _solve_euler_c(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """
        Solve via the compiled C++ kernel (``snn_opt._kernel``).

        A faithful compiled port of :meth:`_solve_euler_lean`. Supported
        configuration: ``integration_method='euler'``,
        ``projection_method='adaptive'``, dense ``A`` and ``C``. Always lean
        (``record_trajectory`` is ignored) -- only final-state fields of the
        returned :class:`SolverResult` are populated.
        """
        try:
            from . import _kernel
        except ImportError as exc:
            raise ImportError(
                "backend='c' requires the compiled snn_opt._kernel extension. "
                "Build it with `python setup.py build_ext --inplace`."
            ) from exc

        if self._nonlinear_candidates:
            return self._solve_euler_c_extended(x0, verbose)

        if self.config.projection_method != 'adaptive':
            raise ValueError(
                "backend='c' supports projection_method='adaptive' only "
                f"(got {self.config.projection_method!r})")
        if _issparse(self.problem.A) or _issparse(self.problem.C):
            raise ValueError(
                "backend='c' requires dense A and C (scipy sparse not supported)")

        prob = self.problem
        conv = self.config.convergence
        n, m = prob.n_vars, prob.n_constraints

        A = np.ascontiguousarray(prob.A, dtype=np.float64)
        b = np.ascontiguousarray(prob.b, dtype=np.float64)
        C = np.ascontiguousarray(prob.C, dtype=np.float64).reshape(m, n)
        d = np.ascontiguousarray(prob.d, dtype=np.float64)
        c_norms_sq = np.ascontiguousarray(self._c_norms_sq, dtype=np.float64).reshape(m)
        if self._c_gram is not None:
            c_gram = np.ascontiguousarray(self._c_gram, dtype=np.float64).reshape(m, m)
        elif m == 0:
            c_gram = np.zeros((0, 0), dtype=np.float64)
        else:
            raise ValueError(
                f"backend='c' needs the constraint Gram matrix, but m={m} "
                f"exceeds the precompute cap (_MAX_GRAM_M={_MAX_GRAM_M}); "
                f"use backend='python'")
        x0c = np.ascontiguousarray(x0, dtype=np.float64)

        has_lower = self.config.lower_bound is not None
        has_upper = self.config.upper_bound is not None

        # Resolve the matvec threading from the backend string. Only the matvec
        # is data-parallel (the Euler recurrence + greedy projection are serial
        # -- the Amdahl ceiling), so results are identical across all three; the
        # flag only changes how the matvec rows are distributed.
        has_omp = bool(getattr(_kernel, 'HAS_OPENMP', False))
        backend = self.config.backend
        if backend == 'c_serial':
            parallel = False
        elif backend == 'c_openmp':
            if not has_omp:
                raise ValueError(
                    "backend='c_openmp' requires the compiled kernel to be "
                    "built with OpenMP (-fopenmp), but this build is SIMD-only "
                    "(_kernel.HAS_OPENMP is False). Use backend='c' (auto) or "
                    "'c_serial', or rebuild with an OpenMP-capable compiler.")
            parallel = True
        else:  # 'c' -- auto: multicore when the build supports it, else serial
            parallel = has_omp

        # Diagonal Hessian fast path: when a transform has diagonalized A, hand
        # the kernel the length-n diagonal so its A @ x step is O(n) elementwise.
        use_diag = self._a_diag is not None
        a_diag_c = (np.ascontiguousarray(self._a_diag, dtype=np.float64)
                    if use_diag else np.zeros(0, dtype=np.float64))

        row_scale = np.ascontiguousarray(self._row_scale, dtype=np.float64).reshape(m)

        observer_kwargs = {}
        observer_meta = None
        observer_distance = None
        if self.config.observe_projection_events:
            row_event_counts = np.zeros(m, dtype=np.int64)
            lower_event_counts = np.zeros(n, dtype=np.int64)
            upper_event_counts = np.zeros(n, dtype=np.int64)
            observer_meta = np.zeros(4, dtype=np.uint64)
            observer_distance = np.zeros(1, dtype=np.float64)
            observer_kwargs = {
                "row_event_counts": row_event_counts,
                "lower_event_counts": lower_event_counts,
                "upper_event_counts": upper_event_counts,
                "observer_meta": observer_meta,
                "observer_distance": observer_distance,
            }

        def kernel_call(x_start, iterations, *, early_stop, iter_offset=0,
                        resume=False, extra=None):
            kwargs = dict(observer_kwargs)
            if resume and observer_kwargs:
                kwargs["resume_observer"] = True
            if extra:
                kwargs.update(extra)
            return _kernel.solve_euler(
                A, b, C, d, c_norms_sq, row_scale, c_gram,
                np.ascontiguousarray(x_start, dtype=np.float64),
                self._k0, self.config.constraint_tol,
                iterations, self._proj_cap,
                early_stop, conv.check_every, conv.min_iterations,
                conv.window_size, conv.patience,
                conv.obj_rel_tol, conv.x_rel_tol, conv.legacy_proj_grad_tol,
                conv.feasibility_tol,
                conv.use_objective_plateau, (conv.optimality_test == "legacy_projected_gradient"),
                conv.use_solution_stable, conv.require_feasibility,
                has_lower, float(self.config.lower_bound) if has_lower else 0.0,
                has_upper, float(self.config.upper_bound) if has_upper else 0.0,
                parallel=parallel,
                a_diag=a_diag_c, use_diag=use_diag,
                iter_offset=iter_offset,
                **kwargs,
            )

        # The KKT certificate is host-side policy shared by every backend, so
        # the compiled kernel is driven in fixed chunks ending at each
        # convergence checkpoint; the host evaluates the same feasibility /
        # cheap-criteria / certificate gates the Python backend uses (kernel
        # early stopping stays off). The legacy projected-gradient and "none"
        # criteria still run monolithically with the in-kernel checks, which
        # preserves the pre-v0.6 native behavior exactly.
        chunked = (conv.enable_early_stopping
                   and conv.optimality_test == "kkt"
                   and self.config.max_iterations > 0)
        if not chunked:
            final_x, iters, n_proj, converged, reason_code = kernel_call(
                x0c, self.config.max_iterations,
                early_stop=conv.enable_early_stopping)
        else:
            final_x, iters, n_proj, converged, reason_code = (
                self._drive_chunked_kernel(kernel_call, x0c))

        self._n_projections = int(n_proj)
        if self.config.observe_projection_events:
            self._explicit_row_event_counts = row_event_counts
            self._implicit_lower_event_counts = lower_event_counts
            self._implicit_upper_event_counts = upper_event_counts
            self._projection_event_digest = int(observer_meta[0])
            self._observed_total_projection_distance = float(
                observer_distance[0])
            no_candidate = np.iinfo(np.uint64).max
            self._projection_first_candidate_id = (
                None if observer_meta[1] == no_candidate else int(observer_meta[1]))
            self._projection_last_candidate_id = (
                None if observer_meta[2] == no_candidate else int(observer_meta[2]))
            self._projection_cap_rechecks = int(observer_meta[3])
        self._converged = bool(converged)
        self._iterations_used = int(iters)
        if reason_code == 1:
            # The chunked (host-policy) driver supplies the same reason string
            # the Python backend produces; the monolithic legacy path keeps
            # its historical label.
            self._convergence_reason = (self._chunked_reason
                                        or "converged(c-backend)")
        elif reason_code == 2:
            self._convergence_reason = "projection_budget_exhausted"
            self._projection_budget_exhausted = True
        else:
            self._convergence_reason = "max_iterations"

        if verbose:
            print(f"[c] iterations={iters}, n_projections={n_proj}, "
                  f"converged={bool(converged)}")

        return self._build_lean_result(np.asarray(final_x, dtype=float))

    def _solve_euler_c_extended(self, x0: np.ndarray,
                                verbose: bool = False) -> SolverResult:
        """Run the descriptor-driven native path for built-in projectors.

        The C++ side owns the Euler recurrence and extended winner sweep.  The
        host keeps the stopping policy and KKT certificate, exactly as the
        released native path does for the polyhedral kernel.  Event arrays are
        returned per chunk and concatenated here so lean native results still
        expose the canonical kind/index stream used by parity tests.
        """
        try:
            from . import _kernel
        except ImportError as exc:
            raise ImportError(
                "backend='c' requires the compiled snn_opt._kernel extension. "
                "Build it with `python setup.py build_ext --inplace`."
            ) from exc

        if self.config.projection_method != "adaptive":
            raise ValueError(
                "backend='c' supports projection_method='adaptive' only "
                f"(got {self.config.projection_method!r})")
        if _issparse(self.problem.A) or _issparse(self.problem.C):
            raise ValueError(
                "backend='c' requires dense A and C (scipy sparse not supported)")

        n, m = self.problem.n_vars, self.problem.n_constraints
        A = np.ascontiguousarray(self.problem.A, dtype=np.float64)
        b = np.ascontiguousarray(self.problem.b, dtype=np.float64)
        C = np.ascontiguousarray(self.problem.C, dtype=np.float64).reshape(m, n)
        d = np.ascontiguousarray(self.problem.d, dtype=np.float64)
        c_norms_sq = np.ascontiguousarray(self._c_norms_sq,
                                          dtype=np.float64).reshape(m)
        if self._c_gram is not None:
            c_gram = np.ascontiguousarray(self._c_gram,
                                          dtype=np.float64).reshape(m, m)
        elif m == 0:
            c_gram = np.zeros((0, 0), dtype=np.float64)
        else:
            raise ValueError(
                f"backend='c' needs the constraint Gram matrix, but m={m} "
                f"exceeds the precompute cap (_MAX_GRAM_M={_MAX_GRAM_M}); "
                "use backend='python'")

        candidate_meta, member_meta, descriptor_coords, candidate_data = (
            self._native_descriptor_cache
            if self._native_descriptor_cache is not None
            else self._native_candidate_descriptors())
        x0c = np.ascontiguousarray(x0, dtype=np.float64)
        has_lower = self.config.lower_bound is not None
        has_upper = self.config.upper_bound is not None
        has_omp = bool(getattr(_kernel, "HAS_OPENMP", False))
        if self.config.backend == "c_serial":
            parallel = False
        elif self.config.backend == "c_openmp":
            if not has_omp:
                raise ValueError(
                    "backend='c_openmp' requires the compiled kernel to be "
                    "built with OpenMP (-fopenmp), but this build is SIMD-only "
                    "(_kernel.HAS_OPENMP is False). Use backend='c' (auto) or "
                    "'c_serial', or rebuild with an OpenMP-capable compiler.")
            parallel = True
        else:
            parallel = has_omp

        empty_i64 = np.empty((0,), dtype=np.int64)
        row_event_counts = (np.zeros(m, dtype=np.int64)
                            if self.config.observe_projection_events else empty_i64)
        lower_event_counts = (np.zeros(n, dtype=np.int64)
                              if self.config.observe_projection_events else empty_i64)
        upper_event_counts = (np.zeros(n, dtype=np.int64)
                              if self.config.observe_projection_events else empty_i64)
        # The metadata is kept even when the public observer is off: it seeds
        # the FNV digest across host-driven chunks, while the result simply
        # omits those fields when observation was not requested.
        observer_meta = np.zeros(4, dtype=np.uint64)
        observer_distance = np.zeros(1, dtype=np.float64)

        event_ids: List[int] = []
        event_kinds: List[int] = []
        event_members: List[int] = []
        dykstra_iterations: List[int] = []
        dykstra_events: List[int] = []
        dykstra_converged: List[bool] = []
        dykstra_cap_hits: List[int] = []
        projection_truncated: List[int] = []

        conv = self.config.convergence
        W = max(1, conv.window_size)

        def kernel_call(x_start, iterations, *, early_stop=False,
                        iter_offset=0, resume=False, extra=None):
            kwargs = {
                "row_event_counts": row_event_counts,
                "lower_event_counts": lower_event_counts,
                "upper_event_counts": upper_event_counts,
                "observer_meta": observer_meta,
                "observer_distance": observer_distance,
                "iter_offset": iter_offset,
                "resume_observer": resume,
                "window_size": W,
                "use_solution_stable": conv.use_solution_stable,
            }
            if extra:
                kwargs.update(extra)
            raw = _kernel.solve_euler_extended(
                A, b, C, d, c_norms_sq, np.ascontiguousarray(self._row_scale),
                c_gram, np.ascontiguousarray(x_start, dtype=np.float64),
                self._k0, self.config.constraint_tol, int(iterations),
                self._proj_cap, has_lower,
                float(self.config.lower_bound) if has_lower else 0.0,
                has_upper, float(self.config.upper_bound) if has_upper else 0.0,
                candidate_meta, descriptor_coords, candidate_data,
                member_meta, self.config.continue_after_projection_budget,
                parallel, **kwargs)
            event_ids.extend(int(v) for v in np.asarray(raw[5]).reshape(-1))
            event_kinds.extend(int(v) for v in np.asarray(raw[6]).reshape(-1))
            event_members.extend(int(v) for v in np.asarray(raw[7]).reshape(-1))
            dykstra_iterations.extend(int(v) for v in np.asarray(raw[9]).reshape(-1))
            dykstra_events.extend(int(v) for v in np.asarray(raw[10]).reshape(-1))
            dykstra_converged.extend(
                bool(v) for v in np.asarray(raw[11]).reshape(-1))
            dykstra_cap_hits.extend(int(v) for v in np.asarray(raw[12]).reshape(-1))
            projection_truncated.extend(
                int(v) for v in np.asarray(raw[13]).reshape(-1))
            return raw[:5]

        chunked = (bool(self._nonlinear_candidates)
                   and conv.enable_early_stopping
                   and self.config.max_iterations > 0)
        if chunked:
            final_x, iters, n_proj, converged, reason_code = (
                self._drive_chunked_kernel(kernel_call, x0c))
        else:
            final_x, iters, n_proj, converged, reason_code = kernel_call(
                x0c, self.config.max_iterations, early_stop=False)

        self._n_projections = int(n_proj)
        if self.config.observe_projection_events:
            self._explicit_row_event_counts = row_event_counts
            self._implicit_lower_event_counts = lower_event_counts
            self._implicit_upper_event_counts = upper_event_counts
            self._projection_event_digest = int(observer_meta[0])
            self._observed_total_projection_distance = float(observer_distance[0])
            no_candidate = np.iinfo(np.uint64).max
            self._projection_first_candidate_id = (
                None if observer_meta[1] == no_candidate else int(observer_meta[1]))
            self._projection_last_candidate_id = (
                None if observer_meta[2] == no_candidate else int(observer_meta[2]))
            self._projection_cap_rechecks = int(observer_meta[3])

        self._spike_event_kinds = []
        self._spike_event_indices = []
        self._nonlinear_event_counts = {}
        for candidate_id, event_kind, member_index in zip(
                event_ids, event_kinds, event_members):
            cid = int(candidate_id)
            ek = int(event_kind)
            if ek == 0:
                if self.config.record_spike_history:
                    self._spike_event_kinds.append("row")
                    self._spike_event_indices.append(cid)
            elif ek == 1:
                if self.config.record_spike_history:
                    self._spike_event_kinds.append("lo")
                    self._spike_event_indices.append(cid - m)
            elif ek == 2:
                if self.config.record_spike_history:
                    self._spike_event_kinds.append("hi")
                    self._spike_event_indices.append(cid - m - n)
            elif ek == 3:
                q = cid - m - 2 * n
                if q < 0 or q >= len(self._nonlinear_candidates):
                    raise RuntimeError(
                        f"native extended kernel returned invalid candidate id {cid}")
                candidate = self._nonlinear_candidates[q]
                kind = self._candidate_kind(candidate)
                if self.config.record_spike_history:
                    self._spike_event_kinds.append(kind)
                    self._spike_event_indices.append(q)
                self._record_nonlinear_event(kind, q)
                if (member_index >= 0 and isinstance(candidate, DykstraProjector)
                        and member_index < len(candidate.members)):
                    member_name = str(getattr(
                        candidate.members[member_index], "name", member_index))
                    key = f"dykstra:{q}:{member_name}"
                    self._nonlinear_event_counts[key] = int(
                        self._nonlinear_event_counts.get(key, 0)) + 1
            else:
                raise RuntimeError(f"native extended kernel returned event kind {ek}")

        self._dykstra_inner_iterations = dykstra_iterations
        self._dykstra_inner_projection_events = dykstra_events
        self._dykstra_inner_converged = dykstra_converged
        self._dykstra_inner_cap_hits = int(sum(dykstra_cap_hits))
        self._projection_truncated_sweeps = int(sum(projection_truncated))
        self._converged = bool(converged)
        self._iterations_used = int(iters)
        if reason_code == 2:
            self._convergence_reason = "projection_budget_exhausted"
            self._projection_budget_exhausted = True
        elif reason_code == 1:
            self._convergence_reason = (self._chunked_reason
                                        or "converged(c-backend)")
        else:
            self._convergence_reason = "max_iterations"

        if verbose:
            print(f"[c-extended] iterations={iters}, n_projections={n_proj}, "
                  f"events={len(event_ids)}, converged={bool(converged)}")
        return self._build_lean_result(np.asarray(final_x, dtype=float))

    def _solve_ivp(self, x0: np.ndarray, verbose: bool = False) -> SolverResult:
        """
        Solve using continuous ODE integration (original method).
        
        Uses solve_ivp with event detection for constraint violations.
        """
        # Store initial point
        self._t_segments.append(np.array([0.0]))
        self._x_segments.append(x0.reshape(1, -1))
        
        # Main optimization loop
        t_current = 0.0
        t_previous = -1.0
        x_current = x0
        projection_sweep_index = 0
        
        while t_current < self.config.t_end:
            # Phase 1: Project back into feasible region
            x_current, n_proj, spike_info = self._project_to_feasible(
                x_current,
                build_info=(self.config.record_spike_history
                            or not self._nonlinear_candidates),
                outer_iteration=projection_sweep_index)
            projection_sweep_index += 1
            self._n_projections += n_proj

            if n_proj > 0 and self.config.record_spike_history:
                for info in spike_info:
                    self._spike_times.append(t_current)
                    self._spike_deltas.append(info["delta_x"])
                    self._spike_constraints.append(info["constraints"])
                    self._spike_violation_values.append(info["violations"])
                    self._append_spike_event_history(info)
            
            if verbose and n_proj > 0:
                print(f"t={t_current:.3f}: Applied {n_proj} projections")
            
            # Phase 2: Gradient descent until constraint hit
            t_span = (t_current, self.config.t_end)
            result = self._integrate_gradient_descent(t_span, x_current)
            
            # Store trajectory segment, dropping duplicate boundary sample if needed
            t_segment = result.t
            x_segment = result.y.T

            if self._t_segments:
                last_t = self._t_segments[-1][-1]
                if t_segment.size > 0 and np.isclose(t_segment[0], last_t, atol=1e-12, rtol=0.0):
                    t_segment = t_segment[1:]
                    x_segment = x_segment[1:]

            if t_segment.size > 0:
                self._t_segments.append(t_segment)
                self._x_segments.append(x_segment)
            
            # Update current state
            t_previous = t_current
            t_current = result.t[-1]
            x_current = result.y[:, -1]
            
            # Check if time is not advancing (stuck at constraint boundary)
            if abs(t_current - t_previous) < 1e-9:
                if verbose:
                    print(f"t={t_current:.3f}: Terminating - No progress (optimal on boundary)")
                self._converged = True
                self._convergence_reason = "stuck_at_boundary"
                break
            
            # Check if we've reached the end
            if t_current >= self.config.t_end:
                break
            
            if verbose:
                obj = self.problem.objective(x_current)
                viol = self.problem.max_violation(x_current)
                print(f"t={t_current:.3f}: obj={obj:.6e}, max_viol={viol:.6e}")
        
        if not self._converged:
            self._convergence_reason = "t_end_reached"

        # The IVP loop's stuck-at-boundary detector is a stall heuristic, not
        # an optimality test: integration can stall at a boundary point that
        # still has a feasible descent direction. Under the authoritative
        # "kkt" criterion the flag must mean the certificate passed, so
        # certify the final state before reporting convergence (the stop
        # REASON keeps describing why integration ended). The legacy and
        # "none" modes keep the historical heuristic flag verbatim.
        if (self._converged
                and self.config.convergence.optimality_test == "kkt"):
            conv_cfg = self.config.convergence
            if not conv_cfg.enable_early_stopping:
                # The stall still TERMINATES integration (it cannot make
                # progress), but with the master switch off no path is
                # allowed to report early convergence -- the euler and
                # native fixed-horizon paths already behave this way.
                self._converged = False
            else:
                feasible = (not conv_cfg.require_feasibility
                            or (self._joint_max_violation(x_current)
                                <= conv_cfg.feasibility_tol))
                cert_ok, _ = self._optimality_criterion_pass(x_current)
                if not (feasible and cert_ok):
                    self._converged = False

        self._iterations_used = len(self._t_segments)

        # Compile results
        return self._build_result()
    
    def _project_to_feasible(self, x: np.ndarray,
                             build_info: bool = True,
                             outer_iteration: int = 0
                             ) -> Tuple[np.ndarray, int, List[dict]]:
        """
        Project x back into feasible region using discrete corrections.

        Supports two projection methods:
        - 'adaptive': Computes exact step to reach constraint boundary (k1 = g_j / ||c_j||²)
        - 'fixed': Uses fixed step size k1 (original method)

        Parameters
        ----------
        x : ndarray
            Point to project.
        build_info : bool, optional
            If True (default) build per-projection spike-event metadata. The
            lean solve path passes False to skip the dict allocations; the
            projected point and iteration count are unaffected.
        outer_iteration : int, optional
            Zero-based outer/sweep index included only in the optional event
            digest. It never enters winner selection or numerical updates.

        Returns
        -------
        x_proj : ndarray
            Projected point
        n_iters : int
            Number of projection iterations performed
        spike_info : list of dict
            Metadata for each projection applied (empty when build_info=False)
        """
        if self.config.projection_method == 'adaptive':
            return self._project_adaptive(
                x, build_info=build_info, outer_iteration=outer_iteration)
        else:
            return self._project_fixed(x, build_info=build_info)

    def _project_adaptive(self, x: np.ndarray,
                          build_info: bool = True,
                          outer_iteration: int = 0
                          ) -> Tuple[np.ndarray, int, List[dict]]:
        """
        Unified adaptive projection: exact steps onto the currently most-violated
        constraint, where "constraints" means the general rows AND the implicit
        box facets in one candidate family.

        Selection is winner-take-all on the NORMALIZED violation distance
        (raw row residual / ||c_j||; box facets have unit normals), so the
        winner choice is invariant to positive row rescaling and
        `constraint_tol` is a geometric distance. For a violated row the exact
        step is k1 = g_j / ||c_j||^2 (one step to the boundary); for a violated
        facet it is the exact single-coordinate correction to the bound (an
        O(1) primal update). The frozen candidate order for ties is: rows in
        input order, then lower facets 0..n-1, then upper facets 0..n-1
        (first maximal index wins) -- identical across all backends.

        The sweep runs until JOINT tolerance (rows + box) or the safety cap
        `self._proj_cap`; cap exhaustion sets
        `self._projection_budget_exhausted` and the caller aborts the solve.

        When the constraint Gram matrix G = C C^T has been precomputed (dense C,
        m <= _MAX_GRAM_M), the row residual g = C x_proj + d is maintained
        incrementally: a row spike on j applies the lateral update
        g <- g - k1 * G[:,j] (O(m)) and a facet spike on coordinate i applies
        g <- g + delta * C[:,i] (O(m)). For sparse C or large m it falls back
        to recomputing the residual each micro-step. Facet residuals are read
        directly off x, so they are always fresh.

        Box-only problems (m == 0) dispatch to the exact vectorized box
        projection (separable, so the clip IS the projection).
        """
        if self._nonlinear_candidates:
            if self._single_shot:
                return self._project_single_shot(
                    x, build_info=build_info, outer_iteration=outer_iteration)
            return self._project_adaptive_extended(
                x, build_info=build_info, outer_iteration=outer_iteration)
        cfg = self.config
        lo, hi = cfg.lower_bound, cfg.upper_bound
        has_box = lo is not None or hi is not None
        m = self.problem.n_constraints
        n = self.problem.n_vars
        x_proj = x.copy()
        spike_info: List[dict] = []

        # Unconstrained case
        if m == 0 and not has_box:
            return x_proj, 0, spike_info

        # Box-only fast path: separable set, vectorized clip is the exact
        # projection (counted as one population event per clipped coordinate).
        if m == 0:
            clipped = self._clip_to_bounds(x_proj.copy())
            changed = np.nonzero(clipped != x_proj)[0]
            if changed.size and build_info:
                deltas = clipped - x_proj
                lo_side = deltas[changed] > 0  # pushed up -> lower facet
                ids = np.where(lo_side, m + changed, m + n + changed)
                spike_info.append({
                    "constraints": ids,
                    "delta_x": deltas,
                    "violations": np.abs(deltas[changed]),
                })
            if changed.size and self._explicit_row_event_counts is not None:
                # The box projection is simultaneous. Canonicalize only the
                # observer stream as lower coordinates first, then upper
                # coordinates, matching the frozen candidate-family order.
                deltas = clipped - x_proj
                lower_changed = changed[deltas[changed] > 0]
                upper_changed = changed[deltas[changed] < 0]
                ordinal = 0
                for i in lower_changed:
                    self._observe_projection_event(
                        "lo", int(i), outer_iteration, ordinal,
                        abs(float(deltas[i])))
                    ordinal += 1
                for i in upper_changed:
                    self._observe_projection_event(
                        "hi", int(i), outer_iteration, ordinal,
                        abs(float(deltas[i])))
                    ordinal += 1
            return clipped, int(changed.size), spike_info

        gram = self._c_gram  # None -> recompute path; else event-driven path
        tol = cfg.constraint_tol
        g = self.problem.constraint_values(x_proj)
        n_iters = 0

        for _ in range(self._proj_cap):
            if gram is None:
                g = self.problem.constraint_values(x_proj)

            # Winner-take-all over normalized distances, frozen candidate order
            # (rows, lower facets, upper facets; first maximal index wins).
            j_row = int(np.argmax(g * self._row_scale)) if m else -1
            best_val = g[j_row] * self._row_scale[j_row] if m else -np.inf
            kind = "row"
            j = j_row
            if lo is not None:
                v_lo = lo - x_proj
                i = int(np.argmax(v_lo))
                if v_lo[i] > best_val:
                    best_val, kind, j = float(v_lo[i]), "lo", i
            if hi is not None:
                v_hi = x_proj - hi
                i = int(np.argmax(v_hi))
                if v_hi[i] > best_val:
                    best_val, kind, j = float(v_hi[i]), "hi", i

            if best_val <= tol:
                break  # jointly satisfied (geometric tolerance)

            if kind == "row":
                c_j = self.problem.C[j]
                if _issparse(c_j):
                    c_j = np.asarray(c_j.todense()).ravel()
                else:
                    c_j = np.asarray(c_j).ravel()
                violation = g[j]  # raw residual; step uses raw / ||c||^2
                k1_adaptive = violation / self._c_norms_sq[j]
                delta_x = -k1_adaptive * c_j
                x_proj = x_proj + delta_x
                if gram is not None:
                    # Spike j propagates a lateral update to coupled rows.
                    g = g - k1_adaptive * gram[j]
                event_distance = abs(k1_adaptive) * self._c_norms[j]
                event_id, event_viol = j, violation
            else:
                # Facet spike: exact single-coordinate correction to the bound.
                delta = best_val if kind == "lo" else -best_val
                if build_info:
                    delta_x = np.zeros(n)
                    delta_x[j] = delta
                x_proj[j] += delta
                if gram is not None:
                    col = self.problem.C[:, j]
                    if _issparse(col):
                        col = np.asarray(col.todense()).ravel()
                    else:
                        col = np.asarray(col).ravel()
                    g = g + delta * col
                event_distance = abs(delta)
                event_id = (m + j) if kind == "lo" else (m + n + j)
                event_viol = best_val
            # Observe only after the selected event's primal and residual
            # updates have completed. This branch never feeds numerical state.
            if self._explicit_row_event_counts is not None:
                self._observe_projection_event(
                    kind, j, outer_iteration, n_iters, event_distance)
            n_iters += 1

            if build_info:
                spike_info.append({
                    "constraints": np.array([event_id]),
                    "delta_x": delta_x,
                    "violations": np.array([event_viol])
                })
        else:
            # Cap hit: re-check joint violation; if still above tolerance the
            # sweep failed and the solve must abort (see the euler loops).
            if self._projection_cap_rechecks is not None:
                self._projection_cap_rechecks += 1
            if self._joint_max_violation(x_proj) > tol:
                self._projection_budget_exhausted = True

        return x_proj, n_iters, spike_info

    def _single_shot_eligible(self) -> bool:
        """True when each step may apply its exact projectors once, unconditionally.

        Requires no rows, no scalar box, and candidates that are all projectors
        flagged ``kkt_data['single_shot']`` (a direct, non-iterative exact
        projector) on pairwise disjoint declared coordinates.
        """
        cands = self._nonlinear_candidates
        if not cands:
            return False
        cfg = self.config
        if (self.problem.n_constraints != 0 or cfg.lower_bound is not None
                or cfg.upper_bound is not None):
            return False
        seen = set()
        for cand in cands:
            data = getattr(cand, "kkt_data", None)
            if (getattr(cand, "kind", None) != "set" or not isinstance(data, dict)
                    or not data.get("single_shot")
                    or not callable(data.get("euclidean_project"))):
                return False
            coords = getattr(cand, "coordinates", None)
            if coords is None:
                return False
            coords = set(coords)
            if seen & coords:
                return False
            seen |= coords
        return True

    def _project_single_shot(self, x: np.ndarray, build_info: bool = True,
                             outer_iteration: int = 0
                             ) -> Tuple[np.ndarray, int, List[dict]]:
        """Apply every disjoint exact projector exactly once: x -> P_X(x).

        No tolerance dead zone and no idempotence test, so the Euler loop is
        literally ``x+ = P_X(x - alpha grad f(x))``. An event is counted for
        each candidate whose projection moved the point.
        """
        x_proj = np.asarray(x, dtype=float).copy()
        spike_info: List[dict] = []
        n_iters = 0
        for q, cand in enumerate(self._nonlinear_candidates):
            before = x_proj
            after = self._candidate_vector(
                cand.project(before), cand,
                label=f"{q} ({getattr(cand, 'name', 'set')!r}) projection")
            delta = after - before
            if np.any(delta != 0.0):
                dist = float(np.linalg.norm(delta))
                self._observe_nonlinear_event("set", q, outer_iteration, n_iters, dist)
                n_iters += 1
                if build_info:
                    spike_info.append({
                        "constraints": np.array([self._candidate_id(q)], dtype=int),
                        "delta_x": delta,
                        "violations": np.array([dist], dtype=float),
                    })
            x_proj = after
        return x_proj, n_iters, spike_info

    def _project_adaptive_extended(self, x: np.ndarray,
                                   build_info: bool = True,
                                   outer_iteration: int = 0
                                   ) -> Tuple[np.ndarray, int, List[dict]]:
        """Adaptive sweep including opt-in cutters and exact-set projectors.

        This is deliberately a sibling of the released implementation rather
        than a refactor of it.  Row/facet candidates retain their old ordering
        and arithmetic; nonlinear candidates are appended after the reserved
        lower/upper-bound slots and use one exact event per winning callback.
        """
        cfg = self.config
        lo, hi = cfg.lower_bound, cfg.upper_bound
        m = self.problem.n_constraints
        n = self.problem.n_vars
        tol = cfg.constraint_tol
        x_proj = np.asarray(x, dtype=float).copy()
        spike_info: List[dict] = []
        n_iters = 0

        # The extended branch has at least one candidate by construction, so
        # unlike the legacy path it must not dispatch to the box-only clip.
        gram = self._c_gram
        g = np.asarray(self.problem.constraint_values(x_proj), dtype=float).ravel()
        sweep_dykstra_iterations = 0
        sweep_dykstra_events = 0
        sweep_dykstra_converged = True

        def update_rows(delta: np.ndarray, *, row_index: Optional[int] = None,
                        row_step: Optional[float] = None) -> None:
            nonlocal g
            if m == 0:
                return
            if row_index is not None and row_step is not None and gram is not None:
                # Preserve the released Gram update for a row winner.  Every
                # arbitrary direction, including a candidate reset, uses the
                # actual displacement below.
                g = g - row_step * gram[row_index]
            else:
                delta_g = self.problem.C @ delta
                g = g + np.asarray(delta_g, dtype=float).ravel()

        for _ in range(self._proj_cap):
            if gram is None and m:
                g = np.asarray(self.problem.constraint_values(x_proj),
                               dtype=float).ravel()

            # Frozen winner order: explicit rows, lower facets, upper facets,
            # then nonlinear candidates in input order.  Candidate scores are
            # cached so the winner's exact step does not call a callback twice.
            j_row = int(np.argmax(g * self._row_scale)) if m else -1
            best_val = float(g[j_row] * self._row_scale[j_row]) if m else -np.inf
            kind = "row"
            j = j_row
            if lo is not None:
                v_lo = lo - x_proj
                i = int(np.argmax(v_lo))
                if float(v_lo[i]) > best_val:
                    best_val, kind, j = float(v_lo[i]), "lo", i
            if hi is not None:
                v_hi = x_proj - hi
                i = int(np.argmax(v_hi))
                if float(v_hi[i]) > best_val:
                    best_val, kind, j = float(v_hi[i]), "hi", i

            candidate_cache = []
            for q in range(len(self._nonlinear_candidates)):
                data = self._evaluate_nonlinear_candidate(q, x_proj)
                candidate_cache.append(data)
                if float(data["score"]) > best_val:
                    best_val = float(data["score"])
                    kind = data["kind"]
                    j = q

            if best_val <= tol:
                break

            if kind == "row":
                c_j = self.problem.C[j]
                if _issparse(c_j):
                    c_j = np.asarray(c_j.todense()).ravel()
                else:
                    c_j = np.asarray(c_j).ravel()
                violation = float(g[j])
                k1_adaptive = violation / self._c_norms_sq[j]
                delta_x = -k1_adaptive * c_j
                x_proj = x_proj + delta_x
                update_rows(delta_x, row_index=j, row_step=k1_adaptive)
                event_distance = abs(k1_adaptive) * self._c_norms[j]
                event_id, event_viol = j, violation
                if self._explicit_row_event_counts is not None:
                    self._observe_projection_event(
                        "row", j, outer_iteration, n_iters, event_distance)
            elif kind in ("lo", "hi"):
                delta = best_val if kind == "lo" else -best_val
                delta_x = np.zeros(n, dtype=float)
                delta_x[j] = delta
                x_proj = x_proj + delta_x
                update_rows(delta_x)
                event_distance = abs(delta)
                event_id = (m + j) if kind == "lo" else (m + n + j)
                event_viol = best_val
                if self._explicit_row_event_counts is not None:
                    self._observe_projection_event(
                        kind, j, outer_iteration, n_iters, event_distance)
            else:
                data = candidate_cache[j]
                if kind == "cutter":
                    value = float(data["value"])
                    delta_x = (-value / data["norm_sq"]) * data["jacobian"]
                    x_proj = x_proj + delta_x
                    update_rows(delta_x)
                    event_distance = float(np.linalg.norm(delta_x))
                    event_viol = value
                else:  # exact set/projector reset
                    delta_x = np.asarray(data["delta"], dtype=float)
                    x_proj = np.asarray(data["projected"], dtype=float).copy()
                    update_rows(delta_x)
                    event_distance = float(data["score"])
                    event_viol = float(data["score"])
                event_id = self._candidate_id(j)
                dykstra_diag = data.get("dykstra_diagnostics")
                if isinstance(dykstra_diag, dict):
                    # Dykstra is one candidate in the outer winner family,
                    # while every member projection remains a visible event.
                    inner_events = tuple(dykstra_diag.get("events", ()))
                    inner_count = int(dykstra_diag.get("iterations", 0))
                    inner_event_count = len(inner_events)
                    sweep_dykstra_iterations += inner_count
                    sweep_dykstra_events += inner_event_count
                    sweep_dykstra_converged = (
                        sweep_dykstra_converged
                        and bool(dykstra_diag.get("converged", False)))
                    self._dykstra_inner_cap_hits += int(
                        bool(dykstra_diag.get("cap_hit", False)))
                    if (dykstra_diag.get("cap_hit", False)
                            and not cfg.continue_after_projection_budget):
                        self._projection_budget_exhausted = True
                    member_names = dykstra_diag.get("member_names", ())
                    # The callback already applied the full Dykstra result.
                    # The per-member deltas are telemetry only, so use the
                    # cached final delta for the row residual update above.
                    if inner_events:
                        for local_ordinal, inner in enumerate(inner_events):
                            correction_norm = float(
                                inner.get("correction_norm", 0.0))
                            self._observe_nonlinear_event(
                                kind, j, outer_iteration,
                                n_iters + local_ordinal, correction_norm)
                            member_index = int(inner.get("member_index", -1))
                            member_name = (str(member_names[member_index])
                                           if 0 <= member_index < len(member_names)
                                           else str(inner.get("member_name", member_index)))
                            key = f"dykstra:{j}:{member_name}"
                            self._nonlinear_event_counts[key] = int(
                                self._nonlinear_event_counts.get(key, 0)) + 1
                            if build_info:
                                inner_delta = np.asarray(
                                    inner.get("delta", delta_x), dtype=float)
                                spike_info.append({
                                    "constraints": np.array([event_id], dtype=int),
                                    "delta_x": inner_delta,
                                    "violations": np.array([correction_norm], dtype=float),
                                })
                        n_iters += inner_event_count
                    else:
                        self._observe_nonlinear_event(
                            kind, j, outer_iteration, n_iters, event_distance)
                        n_iters += 1
                        if build_info:
                            spike_info.append({
                                "constraints": np.array([event_id], dtype=int),
                                "delta_x": np.asarray(delta_x, dtype=float),
                                "violations": np.array([event_viol], dtype=float),
                            })
                else:
                    # This helper also updates the nonlinear count dictionary
                    # when observation is disabled; the legacy observer remains
                    # separate from the released row/facet stream.
                    self._observe_nonlinear_event(
                        kind, j, outer_iteration, n_iters, event_distance)
                    n_iters += 1
                    if build_info:
                        spike_info.append({
                            "constraints": np.array([event_id], dtype=int),
                            "delta_x": np.asarray(delta_x, dtype=float),
                            "violations": np.array([event_viol], dtype=float),
                        })
            if kind in ("row", "lo", "hi"):
                n_iters += 1
                if build_info:
                    spike_info.append({
                        "constraints": np.array([event_id], dtype=int),
                        "delta_x": np.asarray(delta_x, dtype=float),
                        "violations": np.array([event_viol], dtype=float),
                    })
        else:
            # The loop exhausted its event budget without taking the normal
            # tolerance break.  Count this diagnostic on the extended path
            # even when the subsequent recheck happens to find the point
            # feasible.  Only the explicit continuation opt-in suppresses the
            # legacy abort flag; the released branch below is unchanged.
            self._projection_truncated_sweeps += 1
            if self._projection_cap_rechecks is not None:
                self._projection_cap_rechecks += 1
            if (not cfg.continue_after_projection_budget
                    and self._joint_max_violation(x_proj) > tol):
                self._projection_budget_exhausted = True

        self._dykstra_inner_iterations.append(int(sweep_dykstra_iterations))
        self._dykstra_inner_projection_events.append(int(sweep_dykstra_events))
        self._dykstra_inner_converged.append(
            bool(sweep_dykstra_converged if sweep_dykstra_events else True))
        return x_proj, n_iters, spike_info
    
    def _project_fixed(self, x: np.ndarray,
                       build_info: bool = True) -> Tuple[np.ndarray, int, List[dict]]:
        """
        Fixed projection: use constant step size k1 for all constraints.

        Original method that requires tuning k1 hyperparameter.
        """
        x_proj = x.copy()
        n_iters = 0
        spike_info: List[dict] = []

        for _ in range(self._proj_cap):
            g = self.problem.constraint_values(x_proj)
            violations = g > self.config.constraint_tol

            if not np.any(violations):
                break

            # Apply projection: x <- x - k1 * C^T * violations
            direction = self.problem.C.T @ violations.astype(float)
            delta_x = -self.config.k1 * direction
            x_proj = x_proj + delta_x
            n_iters += 1
            if build_info:
                spike_info.append({
                    "constraints": np.where(violations)[0],
                    "delta_x": delta_x,
                    "violations": g[violations].copy()
                })

        return x_proj, n_iters, spike_info
    
    def _integrate_gradient_descent(self, t_span: Tuple[float, float], x0: np.ndarray):
        """
        Integrate gradient descent dynamics until constraint violation.
        
        Uses scipy's solve_ivp with event detection to stop when constraints
        are violated.
        """
        def dynamics(t, x):
            """dx/dt = -k0 * grad(f)"""
            return -self._k0 * self.problem.gradient(x)
        
        def constraint_event(t, x):
            """Event: returns negative in feasible region, zero on boundary, positive when violated."""
            if self.problem.n_constraints == 0:
                return -1.0
            g_max = np.max(self.problem.constraint_values(x))
            return g_max - self.config.constraint_tol
        
        constraint_event.terminal = True
        constraint_event.direction = 1  # Detect only crossings from feasible (negative) to violated (positive)
        
        events = constraint_event if self.problem.n_constraints > 0 else None
        
        result = solve_ivp(
            dynamics,
            t_span,
            x0,
            events=events,
            max_step=self.config.max_step,
            dense_output=False,
            method='RK45'
        )
        
        return result
    
    def _build_result(self) -> SolverResult:
        """Compile trajectory segments into final result."""
        # Concatenate all segments
        t = np.concatenate(self._t_segments)
        X = np.vstack(self._x_segments)
        
        # Compute objective values and constraint violations
        objective_values = np.array([self.problem.objective(x) for x in X])
        constraint_violations = np.array([self.problem.max_violation(x) for x in X])
        
        # Spike metadata
        if self._spike_times:
            spike_times = np.array(self._spike_times, dtype=float)
        else:
            spike_times = np.array([], dtype=float)

        if self._spike_deltas:
            spike_deltas = np.vstack(self._spike_deltas)
            spike_norms = np.linalg.norm(spike_deltas, axis=1)
        else:
            spike_deltas = np.empty((0, self.problem.n_vars))
            spike_norms = np.empty((0,), dtype=float)

        spike_constraints = [np.array(idx, dtype=int) for idx in self._spike_constraints]
        spike_violation_values = [np.array(vals, dtype=float) for vals in self._spike_violation_values]
        total_projection_distance = float(spike_norms.sum()) if spike_norms.size else 0.0

        # Final solution
        final_x = X[-1]
        final_objective = objective_values[-1]
        final_proj_grad_norm = self._compute_projected_gradient_norm(final_x)
        raw_rows, dist_rows, box_viol = self._violation_split(final_x)

        return SolverResult(
            t=t,
            X=X,
            objective_values=objective_values,
            constraint_violations=constraint_violations,
            n_projections=self._n_projections,
            converged=self._converged,
            convergence_reason=self._convergence_reason,
            iterations_used=self._iterations_used,
            final_x=final_x,
            final_objective=final_objective,
            final_proj_grad_norm=final_proj_grad_norm,
            spike_times=spike_times,
            spike_deltas=spike_deltas,
            spike_norms=spike_norms,
            spike_constraints=spike_constraints,
            spike_violation_values=spike_violation_values,
            total_projection_distance=total_projection_distance,
            joint_feasible=((self._joint_max_violation(final_x)
                             if self._nonlinear_candidates
                             else max(dist_rows, box_viol))
                            <= self.config.convergence.feasibility_tol),
            max_violation_rows_raw=raw_rows,
            max_distance_rows=dist_rows,
            max_violation_box=box_viol,
            stationarity_residual=self._stationarity_residual(final_x),
            optimality_test=self.config.convergence.optimality_test,
            **self._kkt_result_fields(final_x),
            projection_budget_exhausted=self._projection_budget_exhausted,
            projection_truncated_sweeps=int(self._projection_truncated_sweeps),
            **self._projection_event_result_fields(),
            spike_event_kinds=list(self._spike_event_kinds),
            spike_event_indices=np.asarray(self._spike_event_indices, dtype=int),
            nonlinear_event_counts=dict(self._nonlinear_event_counts),
            max_violation_nonlinear=(
                self._max_nonlinear_violation(final_x)
                if self._nonlinear_candidates else 0.0),
            dykstra_inner_iterations=np.asarray(
                self._dykstra_inner_iterations, dtype=int),
            dykstra_inner_projection_events=np.asarray(
                self._dykstra_inner_projection_events, dtype=int),
            dykstra_inner_converged=np.asarray(
                self._dykstra_inner_converged, dtype=bool),
            dykstra_inner_cap_hits=int(self._dykstra_inner_cap_hits),
            decay_levels=(None if self._decay_levels is None
                          else list(self._decay_levels)),
            decay_iterations=(None if self._decay_iterations is None
                              else list(self._decay_iterations)),
        )


def solve_qp(A: np.ndarray, b: np.ndarray, C: np.ndarray, d: np.ndarray, 
             x0: np.ndarray, k0: float = None,
             t_end: float = 100.0, max_iterations: int = 2000,
             integration_method: str = 'euler',
             projection_method: str = 'adaptive',
             k0_scale: float = 0.5,
             lower_bound: float = None,
             upper_bound: float = None,
             enable_early_stopping: bool = True,
             record_trajectory: bool = True,
             backend: str = 'python',
             verbose: bool = False,
             nonlinear_candidates: Sequence[Union[CutterCandidate,
                                                  ProjectorCandidate]] = ()) -> SolverResult:
    """
    Convenience function to solve a QP without creating objects explicitly.
    
    Solves: minimize (1/2) x^T A x + b^T x, subject to C x + d <= 0
    
    Parameters
    ----------
    A : ndarray, shape (n, n)
        Hessian matrix
    b : ndarray, shape (n,)
        Linear cost vector
    C : ndarray, shape (m, n)
        Constraint matrix
    d : ndarray, shape (m,)
        Constraint offset
    x0 : ndarray, shape (n,)
        Initial guess
    k0 : float, optional
        Gradient descent step size. If None (default), auto-computed from 
        Lipschitz constant: k0 = k0_scale / λ_max(A)
    t_end : float
        Simulation end time (for IVP mode)
    max_iterations : int
        Maximum iterations (for Euler mode)
    integration_method : str
        'euler' (discrete steps) or 'ivp' (continuous ODE)
    projection_method : str
        'adaptive' (exact step to boundary) or 'fixed' (uses fixed k1)
    k0_scale : float
        Scaling factor for auto-computed k0 (only used when k0=None)
    lower_bound : float, optional
        Lower bound for box constraint clipping (e.g., 0 for SVM)
    upper_bound : float, optional
        Upper bound for box constraint clipping (e.g., C for SVM)
    enable_early_stopping : bool
        Whether to enable convergence-based early stopping
    record_trajectory : bool
        If True (default) record the full iterate trajectory and spike-event
        metadata. If False, run the lean solve path (no trajectory/spike
        storage, one fused matvec per iteration) -- use for benchmarking.
    backend : str
        'python' (reference), or one of the compiled pybind11 kernels (euler +
        adaptive projection only, implies record_trajectory=False): 'c' (auto,
        OpenMP multicore when available), 'c_serial' (single-threaded), or
        'c_openmp' (forced multicore). The C variants are numerically identical.
    verbose : bool
        Print progress
    nonlinear_candidates : sequence, optional
        Opt-in differentiable cutters and exact-set projectors.  Supplying any
        candidate selects the recorded Python Euler adaptive path.

    Returns
    -------
    result : SolverResult
        Optimization results
    """
    problem = OptimizationProblem(A=A, b=b, C=C, d=d,
                                  nonlinear_candidates=nonlinear_candidates)
    conv_config = ConvergenceConfig(enable_early_stopping=enable_early_stopping)
    config = SolverConfig(k0=k0, t_end=t_end,
                          max_iterations=max_iterations,
                          integration_method=integration_method,
                          projection_method=projection_method,
                          k0_scale=k0_scale,
                          lower_bound=lower_bound,
                          upper_bound=upper_bound,
                          record_trajectory=record_trajectory,
                          backend=backend,
                          convergence=conv_config)
    solver = SNNSolver(problem, config)
    return solver.solve(x0, verbose=verbose)
