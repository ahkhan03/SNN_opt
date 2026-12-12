"""Exact box-and-sum block projection: against Clarabel, Dykstra, and a full solve."""

import numpy as np
import pytest

from snn_opt import (
    AffineSubspaceProjector,
    ConvergenceConfig,
    DykstraProjector,
    OptimizationProblem,
    SNNSolver,
    SolverConfig,
    box_projector,
    box_sum_project,
    box_sum_projector,
)

cp = pytest.importorskip("cvxpy")


def _clarabel_projection(y, lo, hi, c):
    x = cp.Variable(y.size)
    cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x - y)),
               [x >= lo, x <= hi, cp.sum(x) == c]).solve(
        solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    return x.value


def test_counterexample_projection_is_exact():
    y = np.array([64.0, -5.0, 9.0, 10.0])
    x, info = box_sum_project(y, 5.0 * np.ones(4), 60.0 * np.ones(4), 78.0)
    np.testing.assert_allclose(x, [60.0, 5.0, 6.0, 7.0], atol=1e-13)
    assert info["status"] == "ok" and info["n_high"] == 1 and info["n_low"] == 1


@pytest.mark.parametrize("P", [2, 3, 4, 6, 8])
def test_matches_clarabel_and_dykstra(P):
    rng = np.random.default_rng(P)
    for t in range(40):
        lo = np.full(P, 5.0)
        hi = np.full(P, 60.0)
        c = rng.uniform(lo.sum(), hi.sum())
        if t % 10 == 0:
            c = lo.sum() if t % 20 == 0 else hi.sum()
        y = rng.uniform(-30, 120, P)
        x, info = box_sum_project(y, lo, hi, c)
        assert info["status"] == "ok"
        assert np.all(x >= lo) and np.all(x <= hi)
        assert abs(x.sum() - c) <= 4 * np.finfo(float).eps * np.abs(x).sum() + 1e-15
        ref = _clarabel_projection(y, lo, hi, c)
        assert np.max(np.abs(x - ref)) <= 1e-9 * max(1.0, np.max(np.abs(y)))
        dyk = DykstraProjector([box_projector(lo, hi),
                                AffineSubspaceProjector(np.ones((1, P)), np.array([c]))],
                               tolerance=1e-13)
        np.testing.assert_allclose(x, dyk.project(y), atol=1e-9)


def test_infeasible_total_is_flagged_and_rejected():
    lo, hi = np.full(3, 5.0), np.full(3, 60.0)
    for c in (14.0, 181.0):
        _, info = box_sum_project(np.zeros(3), lo, hi, c)
        assert info["status"] == "infeasible"
        with pytest.raises(ValueError):
            box_sum_projector([0, 1, 2], lo, hi, c)


def test_block_projector_is_blockwise_and_reports_diagnostics():
    cand = box_sum_projector([1, 2, 3], 5.0, 60.0, 78.0)
    y = np.array([99.0, 64.0, -5.0, 9.0, 10.0])
    out = cand.project(y)
    assert out[0] == 99.0 and out[4] == 10.0
    np.testing.assert_allclose(out[1:4], [60.0, 5.0, 13.0], atol=1e-12)
    d = cand.last_diagnostics
    assert d["moved"] and d["n_high"] == 1 and d["n_low"] == 1


@pytest.mark.parametrize("b", [-np.array([10, 8, 6, 4.]), -np.array([200, 0, 0, 0.]),
                               -np.array([60, 60, 60, -200.]), -np.array([300, 0, -40, -60.])])
def test_solve_with_candidate_passes_certificate(b):
    P, lo, u, c = 4, 5.0, 60.0, 78.0
    A = 2 * np.eye(P) + 0.15 * (np.ones((P, P)) - np.eye(P))
    cand = box_sum_projector(range(P), lo, u, c)
    prob = OptimizationProblem(A, b, np.zeros((0, P)), np.zeros(0),
                               nonlinear_candidates=(cand,))
    cfg = SolverConfig(max_iterations=20000,
                       convergence=ConvergenceConfig(kkt_target=1e-10))
    res = SNNSolver(prob, cfg).solve(np.full(P, c / P))
    ref = _clarabel_projection_qp(A, b, lo, u, c)
    assert np.max(np.abs(res.final_x - ref)) <= 1e-9
    assert abs(res.final_x.sum() - c) <= 1e-12


def _clarabel_projection_qp(A, b, lo, u, c):
    x = cp.Variable(b.size)
    cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, A) + b @ x),
               [x >= lo, x <= u, cp.sum(x) == c]).solve(
        solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    return x.value


# ---- vectorised multi-block projector and the single-shot solver path ----
from snn_opt import block_box_sum_projector  # noqa: E402


def test_block_projector_matches_scalar_with_mixed_sizes_and_per_coordinate_bounds():
    rng = np.random.default_rng(3)
    sizes = [2, 4, 4, 3, 6, 4]
    blocks, o = [], 0
    for sz in sizes:
        blocks.append(list(range(o, o + sz)))
        o += sz
    lo = rng.uniform(2, 10, o)
    hi = lo + rng.uniform(20, 60, o)
    tot = np.array([rng.uniform(lo[b].sum(), hi[b].sum()) for b in blocks])
    tot[1] = lo[blocks[1]].sum()           # boundary totals
    tot[2] = hi[blocks[2]].sum()
    cand = block_box_sum_projector(blocks, lo, hi, tot)
    for _ in range(20):
        y = rng.uniform(-40, 140, o)
        out = cand.project(y)
        for k, b in enumerate(blocks):
            ref, info = box_sum_project(y[b], lo[b], hi[b], tot[k])
            np.testing.assert_allclose(out[b], ref, atol=1e-12)
            assert cand.last_diagnostics["n_high"][k] == info["n_high"]
    with pytest.raises(ValueError):
        block_box_sum_projector(blocks, lo, hi, tot + np.r_[0, 0, 1000, 0, 0, 0])


def test_single_shot_solve_is_exactly_projected_gradient():
    """The solver's iterates are x+ = P_X(x - alpha grad f(x)) with no dead zone."""
    rng = np.random.default_rng(5)
    nb, P, lo, u, c = 5, 4, 5.0, 60.0, 74.0
    n = nb * P
    M = rng.normal(size=(n, n))
    A = M @ M.T / n + 0.5 * np.eye(n)
    b = -rng.uniform(0, 80, n)
    blocks = [list(range(k * P, (k + 1) * P)) for k in range(nb)]
    cand = block_box_sum_projector(blocks, lo, u, c)
    cfg = SolverConfig(max_iterations=60, record_trajectory=True, record_spike_history=False,
                       convergence=ConvergenceConfig(enable_early_stopping=False))
    solver = SNNSolver(OptimizationProblem(A, b, np.zeros((0, n)), np.zeros(0),
                                           nonlinear_candidates=(cand,)), cfg)
    assert solver._single_shot
    x0 = np.full(n, c / P)
    res = solver.solve(x0)
    alpha = solver._k0
    x = x0.copy()
    for t in range(60):
        x = x - alpha * (A @ x + b)
        for bl in blocks:
            x[bl], _ = box_sum_project(x[bl], np.full(P, lo), np.full(P, u), c)
        np.testing.assert_allclose(res.X[t + 1], x, atol=1e-12)
    # the lean (no-trajectory) path is allowed in single-shot mode and agrees
    cfg2 = SolverConfig(max_iterations=60, record_trajectory=False, record_spike_history=False,
                        convergence=ConvergenceConfig(enable_early_stopping=False))
    res2 = SNNSolver(OptimizationProblem(A, b, np.zeros((0, n)), np.zeros(0),
                                         nonlinear_candidates=(cand,)), cfg2).solve(x0)
    np.testing.assert_allclose(res2.final_x, x, atol=1e-12)


def test_single_shot_certificate_and_tight_sums_on_the_mixed_case():
    P, lo, u, c = 4, 5.0, 60.0, 78.0
    A = 2 * np.eye(P) + 0.15 * (np.ones((P, P)) - np.eye(P))
    b = -np.array([300, 0, -40, -60.0])
    cand = block_box_sum_projector([list(range(P))], lo, u, [c])
    cfg = SolverConfig(max_iterations=5000, record_spike_history=False,
                       convergence=ConvergenceConfig(optimality_test="kkt", kkt_target=1e-10,
                                                     min_iterations=1, check_every=1, patience=1,
                                                     use_objective_plateau=False))
    res = SNNSolver(OptimizationProblem(A, b, np.zeros((0, P)), np.zeros(0),
                                        nonlinear_candidates=(cand,)), cfg).solve(np.full(P, c / P))
    exact = np.array([60.0, 8.0, 5.0, 5.0])   # upper, lower, lower bounds active; sum fixes the rest
    assert res.converged and res.kkt_fit_status == "ok"
    assert np.max(np.abs(res.final_x - exact)) <= 1e-13
    assert abs(res.final_x.sum() - c) <= 1e-13
    assert res.kkt_residual >= np.max(np.abs(res.final_x - exact)) - 1e-12
