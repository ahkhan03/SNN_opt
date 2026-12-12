# Block projection: preregistered plan

Question: can the per-block feasible set {l <= g <= u, 1'g = c} be projected exactly
in closed, finite form, and does that make projected-gradient convergence apply
without an iterative inner projector?

Candidate: `box_sum_projector(coordinates, lower, upper, total)`. The projection is
P(y) = clip(y - tau 1, l, u), where tau is a root of the piecewise-linear,
non-increasing phi(tau) = sum clip(y_i - tau, l_i, u_i) - c. The 2P breakpoints are
sorted, the bracketing segment is found, and the linear piece is solved exactly.
A total outside [sum l, sum u] is rejected at construction.

Comparisons (same inputs):
1. an independent Clarabel projection QP (tolerance 1e-12);
2. `DykstraProjector([box_projector, AffineSubspaceProjector])` on main;
3. the alternating one-facet sweep (row form), as a negative control.

Gates:
- G1 max |P_box_sum - Clarabel| / max(1, |y|) <= 1e-9 over random blocks, including
  10 % boundary totals (c = sum l, c = sum u).
- G2 sum residual <= 4 eps sum|x|, and the bounds hold exactly.
- G3 agreement with Dykstra to 1e-9 on the same blocks.
- G4 a full solve with the candidate passes the solver's own state-unit KKT
  certificate and matches a reference QP solution to 1e-9.

Kill criterion: the candidate disagrees with Clarabel or Dykstra by more than
1e-12 * scale on a feasible block and the defect cannot be fixed in the same
session. Then the branch is abandoned and main's Dykstra path stays the only route.

Out of scope: native C++ backend (python backend only), any change to main.
