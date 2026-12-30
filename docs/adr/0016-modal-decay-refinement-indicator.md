# ADR 0016: Refine by modal decay, an estimate of the local truncation error

- Status: Accepted
- Date: 2026-12-30
- Approval: User, 2026-12-30 (approved as written, including the separate `refine_by_modal_decay` function and the limited-cell limitation)

## Context

ADR 0014 refines the elements with the largest density gradient. A gradient
finds steep features, but it says nothing about whether the degree-four
polynomial of an element resolves the solution there: a smooth wave that is
badly under-resolved can have a small gradient, and the relative threshold of
ADR 0014 is tied to the steepest feature of the mesh. ADR 0014 listed modal
decay among the indicators it did not select, because the shock and contact
problems of ADRs 0005 and 0011 did not need it. The user has now asked for an
error-based criterion and chose the modal decay method.

The solution is a degree-four nodal polynomial per element (ADRs 0003 and
0008), and ADR 0008 builds its operators from the orthonormal
Koornwinder-Dubiner basis. The size of the highest-degree modal coefficients
measures how well the polynomial resolves the field, which is the idea behind
the Persson and Peraire smoothness indicator.

Decision drivers: use the existing basis and nodal state, reuse the refinement
machinery of ADR 0014 unchanged (closure, limiter compatibility, solution
transfer), keep the operation host-side and deterministic (ADR 0007), add no
dependency, and state honestly what the indicator can and cannot see.

Two measurements on the current solver informed this ADR (16 by 16 oblique shock
case of ADR 0011, `rusanov` and `minmod`, \(t=0.8\), density):

- The ADR 0010 limiter replaces a troubled cell by a linear function, so such a
  cell has no content in modes of degree two to four. 419 of the 512 cells are
  exactly linear in density, mostly constant uniform flow, and so are 51 of the
  65 cells within 0.05 of the exact shock. The largest indicator value is
  \(1.2\times10^{-4}\), and it occurs in the few unlimited cells next to the
  shock.
- For the smooth field \(\rho=1+0.3\sin 4x\cos 3y\) on rectangle meshes with 4,
  8, and 16 cells per side, the largest indicator is \(2.0\times10^{-8}\),
  \(1.2\times10^{-10}\), and \(4.8\times10^{-13}\), and one uniform red split
  reduces it by a factor of 0.0042, close to \(2^{-8}\).

## Decision

- **Indicator:** For element \(K\), let \(c=V^{-1}\rho_K\) be the modal
  coefficients of the nodal density, with \(V\) the Vandermonde matrix of the
  orthonormal basis (`ReferenceTriangle.vandermonde`, ADR 0008). The indicator is
  \[
  S_K=\frac{\sum_{i+j=p}c_{ij}^2}{\sum_{i,j}c_{ij}^2},\qquad p=4 .
  \]
  Because the basis is orthonormal and the degree-\(p\) modes are orthogonal to
  all polynomials of lower degree, \(S_K=\|\rho_h-\Pi_{p-1}\rho_h\|^2/\|\rho_h\|^2\)
  on the element, with \(\Pi_{p-1}\) the \(L^2\) projection onto degree
  \(p-1\). \(S_K\in[0,1]\) is dimensionless. An affine element map scales every
  coefficient equally, so \(S_K\) does not depend on the element's size or
  shape. It is 0 for a polynomial of degree at most three, and 0 for a zero
  density. Density is used for consistency with ADR 0014.
- **Marking:** `tolerance` is required, has no default, and lies in
  \((0,1]\). Element \(K\) is marked when \(S_K\ge\) `tolerance` and its
  longest edge is longer than `min_edge_length` (default 0), which bounds
  repeated refinement as in ADR 0014. The tolerance is absolute, not relative to
  the largest indicator, because \(S_K\) is dimensionless: the same value means
  the same resolution on every mesh and flow. A user who prefers a logarithmic
  scale can pass `10 ** s` for the Persson-Peraire value \(s=\log_{10}S\).
  No round-off floor is needed: a uniform state gives exactly 0 and relative
  noise of \(10^{-14}\) gives at most \(5\times10^{-29}\).
- **API:** In `cfd_demo.refinement`, add `modal_indicator(state,
  reference=None)`, returning \(S_K\) of the nodal state `(Np, K, nvar)` with
  shape `(K,)`, and `refine_by_modal_decay(mesh, state, *, tolerance,
  min_edge_length=0.0)`. The latter returns the `RefinementResult` of ADR 0014
  and calls `refine_elements` and `transfer_state` unchanged, so the result is
  conforming, tagged, accepted by the ADR 0010 limiter or an error is raised,
  and conservative. The `indicator` field of `RefinementResult` then holds the
  indicator of the criterion that was used, and its documentation says so.
  `refine_by_gradient` and its semantics do not change.
- **What the indicator sees:** It reads the stored state, which is the result
  of the ADR 0010 limiter, so a limited element has \(S_K=0\) even where the
  shock is. The indicator therefore estimates the resolution of the smooth and
  unlimited parts of the solution. It does not rank limited cells, and a
  shock captured entirely in limited cells is found by the gradient indicator
  and not by this one. This ADR does not hide that: the docstring and the
  README state it and show the combination
  `marked = (gradient_indicator(mesh, q) >= 0.3 * gradient_indicator(mesh, q).max())
  | (modal_indicator(q) >= tolerance)`, passed to the public `refine_elements`
  and `transfer_state`.
- **Tests:** Unit tests in `tests/unit/test_refinement.py` check that: the
  indicator is 0 for a polynomial of degree at most three and for a uniform
  state, and 1 for a single degree-four orthonormal mode; it is the same on two
  elements of different size and shape; on a smooth field the maximum indicator
  falls by a factor between 1/400 and 1/100 for each uniform red split; marking
  follows `tolerance` and `min_edge_length`; the refined mesh builds an
  `EulerSolver`; the combination above works; invalid arguments are rejected
  (tolerance outside \((0,1]\), non-finite state, wrong shape); and the results
  are read-only.

## Alternatives considered

- **An `indicator="modal"` option on `refine_by_gradient`:** One entry point,
  but the name would be wrong, and the two criteria need different threshold
  semantics (relative to the maximum for the gradient, absolute for modal
  decay). A separate function leaves ADR 0014's interface untouched.
- **Threshold relative to the largest indicator, as in ADR 0014:** Uniform
  semantics, but a flow with one strong feature would never mark the smooth
  regions that the criterion is meant to find. With the oblique shock above, the
  largest indicator comes from the shock transition, and the ratio to the smooth
  regions is many orders of magnitude.
- **Normalise by the deviation from the mean instead of by the full norm:**
  More sensitive for nearly constant density, but a uniform state then gives
  0/0 and needs a round-off floor. The full norm is the Persson-Peraire form.
- **Pressure or the maximum over all variables:** Would add sensitivity to
  pressure waves that density hides. Density keeps the criteria comparable and
  can be extended by a later ADR.
- **Face-jump or residual indicators:** Jumps across faces are large at limited
  shocks, so they would complement the modal indicator, but they need the
  connectivity and a scaling, and are a separate decision.
- **Solver-supplied troubled-cell mask:** Would let the modal indicator treat
  limited cells as fully under-resolved. `RunResult` reports only a count of
  troubled cells, not the mask of the final stage, so this changes the solver's
  public result and needs its own ADR.
- **Adjoint-based, goal-oriented error estimation:** Estimates the error of a
  chosen output, but needs an adjoint solver that does not exist.
- **Error against an exact solution:** Only the oblique shock case has one, so it
  serves verification but not a general refinement criterion.

## Consequences

- Smooth, under-resolved regions can be refined to a stated tolerance. For a
  smooth field \(S_K\) falls by about \(2^{-2p}=1/256\) per red split, so a
  few passes meet any tolerance there.
- The indicator estimates resolution (truncation error of the stored
  polynomial), not the error of the computed solution: it does not account for
  how error is transported or for the time stepping, and it is not a bound.
- On a limited solution it cannot see shocks. Users who want both shocks and
  smooth features combine it with the gradient marking, as documented. Without
  that combination, a solution whose shock is entirely in limited cells is
  refined only at the unlimited transition cells.
- The refinement limits of ADR 0014 apply unchanged: green elements are not
  undone, and repeated refinement of one region can be rejected by the ADR 0010
  limiter with an error.
- The cost is one \(N_p\times N_p\) matrix product per element, negligible next
  to a solver step.
- Validation: the unit tests above, `uv run pytest -m "not verification"`, and
  `uv run pytest`, which must leave the ADR 0005 and ADR 0011 results unchanged,
  since no solver code is touched. A check on the oblique shock case that the
  refined mesh builds an `EulerSolver` and conserves the integral of the state.
- ADR 0014 is annotated as extended by this ADR on approval, and keeps its text.

## References

- ADR 0003, ADR 0008, ADR 0010, ADR 0014.
- Per-Olof Persson and Jaime Peraire, "Sub-cell shock capturing for
  discontinuous Galerkin methods," AIAA Paper 2006-112, 2006.
- Jan S. Hesthaven and Tim Warburton, *Nodal Discontinuous Galerkin Methods*,
  Springer, 2008.
