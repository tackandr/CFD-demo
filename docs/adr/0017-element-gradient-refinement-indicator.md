# ADR 0017: Refine by the density gradient in element coordinates

- Status: Accepted
- Date: 2026-12-30
- Approval: User, 2026-12-30 (approved as written: gradient in element coordinates, normalized by the mesh-wide density range, as a separate `refine_by_element_gradient` function)
- Amended by [ADR 0019](0019-edge-based-element-gradient-indicator.md), which measures the gradient along all three edges of an element, so that the value does not depend on the vertex order. It also corrects the factor \(\sqrt2\) stated below for that dependence to 1.618.

## Context

ADR 0014 marks the elements whose physical density gradient is at least a
fraction of the largest gradient on the mesh. That rule never stops: the
steepest element is always at the threshold, so every pass marks something,
however fine the mesh already is. Repeating the refinement (refine, solve or
resample, refine again) keeps splitting the smallest elements at the front. The
user asked for a gradient normalized by the element, that is, the gradient in
the coordinates of the reference element, so that recursive refinement does not
keep splitting small cells.

For an element with edge vectors \(e_1,e_2\) from its first vertex, the
reference coordinates \((r,s)\) (ADR 0003) map to physical space with a Jacobian
\(J=\tfrac12[e_1\ e_2]\), so \(\nabla_{r,s}\rho=J^{\mathsf T}\nabla_x\rho\). Its
size is the density change along the element's own edges: it is proportional to
the element size \(h\) for a smooth field and stays near the jump for a
discontinuity. The nodal differentiation matrices of ADR 0008 already give
\(\rho_r\) and \(\rho_s\); the geometric factors that ADR 0014 applies are
simply left out.

A probe on rectangle meshes (6 by 6 start, analytic density
\(\rho=1+0.5\tanh((x+0.3y-0.6)/w)\) resampled after every pass, repeated
red-green refinement of ADR 0014) gave the following marked cells per pass.

| Front | Rule | Marked cells per pass |
| --- | --- | --- |
| smooth, \(w=0.03\) | ADR 0014 gradient, threshold 0.3 | 20, 48, 144, 462, 1576, 5838, then 22426 of 27742 cells at level 6, after which the limiter check of ADR 0014 rejects the mesh |
| smooth, \(w=0.03\) | element-coordinate gradient, tolerance 0.1 | 28, 66, 184, 510, 1326, 1771, 15, then 0 at level 7 (17410 elements) |
| smooth, \(w=0.03\) | element-coordinate gradient, tolerance 0.25 | 24, 58, 152, 344, then the limiter check rejects the fourth generation (a known limit of ADR 0014, not a stop of the marking) |
| discontinuity, \(w=10^{-4}\) | either rule, tolerance 0.1 or 0.25 | 18, 34, 66, 134, 270, then the limiter check rejects the mesh |

The relative-to-maximum gradient keeps refining a front that is already
resolved, whereas the element-coordinate gradient with a fixed tolerance stops
once the field is smooth on the element scale. A true discontinuity does not
converge under any such rule: the jump is the same at every level. The existing
`min_edge_length` (ADR 0014) remains the stop there. For a linear density the
indicator below equals \(\sqrt{d_1^2+d_2^2}\) divided by the density range,
with \(d_1,d_2\) the density differences along the two edges at the first
vertex; this was checked on a sheared mesh.

Decision drivers: use the nodal state and the refinement machinery of ADR 0014
unchanged (closure, limiter compatibility, transfer), keep the operation
host-side and deterministic (ADR 0007), add no dependency, and state what the
rule can and cannot stop.

## Decision

- **Indicator:** For element \(K\) with nodal density \(\rho_{n,K}\), let
  \(\rho_r=D_r\rho\) and \(\rho_s=D_s\rho\) be the derivatives in element
  coordinates from the reference differentiation matrices (ADR 0008). The
  indicator is
  \[
  \omega_K=\frac{2\max_n\sqrt{\rho_{r}^2+\rho_{s}^2}}
  {\max_{n,K'}\rho_{n,K'}-\min_{n,K'}\rho_{n,K'}} .
  \]
  The reference element has edge length 2, so \(\omega_K\) estimates the
  density change along an element edge at the steepest node, as a fraction of
  the density range of the whole mesh. It is dimensionless, 0 for a uniform
  element, and invariant under \(\rho\to a\rho+b\) with \(a\ne0\). It needs no
  physical geometry. It is not bounded by 1 (a linear field can reach
  \(\sqrt2\), and the degree-four polynomial can overshoot at a jump). If the
  mesh-wide range is at most `ROUNDOFF_FACTOR` (ADR 0014) times \(\max|\rho|\),
  the density is treated as uniform and \(\omega_K=0\) for every element.
  Density is used for consistency with ADRs 0014 and 0016.
- **Orientation:** The norm \(\sqrt{\rho_r^2+\rho_s^2}\) weighs the two edges at
  the first vertex of an element and not the third, so for a given physical
  field it depends on the vertex order. It lies within a factor of \(\sqrt2\)
  of the largest density difference along any edge. Red children therefore
  do not halve \(\omega\) exactly (0.58 for the largest value on a sheared
  mesh in the probe), but it falls by about one half per split.
- **Marking:** `tolerance` is required, has no default, and lies in
  \((0,1]\). Element \(K\) is marked when \(\omega_K\ge\) `tolerance` and its
  longest edge is longer than `min_edge_length` (default 0). The tolerance is
  absolute, not relative to the largest indicator: that is the property that
  lets repeated refinement stop. A tolerance of 0.1 means "the density may not
  change by more than about 10 percent of the total change along an element
  edge". Weak waves beside a strong one are not refined unless the tolerance
  is lowered, because one global range sets the scale.
- **API:** In `cfd_demo.refinement`, add `element_gradient_indicator(state,
  reference=None)`, returning \(\omega_K\) with shape `(K,)` from a nodal
  state `(Np, K, nvar)`, and `refine_by_element_gradient(mesh, state, *,
  tolerance, min_edge_length=0.0)`, which returns the `RefinementResult` of
  ADR 0014 and calls `refine_elements` and `transfer_state` unchanged, so the
  mesh is conforming, tagged, accepted by the ADR 0010 limiter or an error is
  raised, and the state is transferred exactly. `refine_by_gradient`,
  `modal_indicator`, and `refine_by_modal_decay` do not change. The README
  states how to stop a recursion: a smooth field stops by itself, and a
  discontinuity needs `min_edge_length`.
- **Relation to the other indicators:** The modal indicator of ADR 0016 reads
  zero in the linear cells that the ADR 0010 limiter produces, whereas
  \(\omega_K\) sees the change of the nodal values and so sees a limited shock
  cell. The criteria can be combined as in ADR 0016, by passing the union of
  the marks to the public `refine_elements` and `transfer_state`.
- **Tests:** Unit tests in `tests/unit/test_refinement.py` check that: the
  indicator is 0 for a uniform density and a field below the round-off floor;
  for a linear density on a sheared mesh it equals
  \(\sqrt{d_1^2+d_2^2}\) over the range; one uniform red split reduces its
  maximum by a factor between 0.4 and 0.75; it is unchanged by
  \(\rho\to a\rho+b\) and by the other state components; a smooth tanh front
  resampled and refined repeatedly marks nothing after a bounded number of
  passes, whereas a step still marks until `min_edge_length` stops it;
  marking follows `tolerance` and `min_edge_length`; the refined mesh builds an
  `EulerSolver`; the results are read-only; and invalid arguments are rejected
  (tolerance outside \((0,1]\), non-finite state, wrong shape).

## Alternatives considered

- **An option on `refine_by_gradient`:** One entry point, but the threshold
  semantics differ (relative to the maximum there, absolute here), and ADR 0016
  already separates criteria by function.
- **Max minus min of the nodal density per element:** Independent of the
  element's orientation and exact for a linear density, and it stopped the
  smooth front at tolerance 0.25. The user preferred the gradient in element
  coordinates.
- **The physical gradient multiplied by the longest edge:** About the same
  value for smooth fields and independent of the vertex order, but it needs
  the geometry, and a single length ignores the shape of the element.
- **Normalizing by the local mean density instead of the mesh-wide range:**
  Sensitive to weak waves, independent of a strong jump elsewhere. It makes the
  tolerance a relative change per element, but it depends on the density level
  (a shift of \(\rho\) changes it) and is poorly scaled near zero density.
  It can be added later as an option.
- **Keeping the gradient and relying on `min_edge_length`:** Works, but the
  user has to choose a length that depends on the case, and every pass still
  marks many already resolved cells before the length is reached.
- **A refinement-level cap:** Needs the level of each element, which
  `RefinementResult` does not hold, and is equivalent to a length limit for
  uniform base meshes.
- **Treating the discontinuity case specially:** A discontinuity cannot be
  resolved to a tolerance, so no indicator can stop it without a size floor.

## Consequences

- Recursive refinement of smooth fronts stops by itself: the marking falls to
  zero once the density change along every element is below the tolerance.
- Discontinuities are still refined to `min_edge_length`, so users who refine
  a shock recursively must pass it.
- Because the range is mesh-wide, one strong feature sets the scale for the
  tolerance. The result depends on the state through its extremes.
- The value depends on the vertex order by up to a factor of \(\sqrt2\), so
  the tolerance is a guide and not a sharp bound. It is not an error bound.
- The refinement limits of ADR 0014 apply unchanged (green elements are not
  undone, and repeated refinement of one region can be rejected by the ADR
  0010 limiter), so a tolerance that is too small for the front can end in a
  `ValueError` before the marking reaches zero, as at tolerance 0.25 above.
- The cost is two matrix products per element, negligible next to a solver
  step.
- Validation: the unit tests above, `uv run pytest -m "not verification"`, and
  `uv run pytest`, which must leave the ADR 0005 and ADR 0011 results
  unchanged, since no solver code is touched.
- ADR 0014 is annotated as extended by this ADR on approval, and keeps its
  text.

## References

- ADR 0003, ADR 0007, ADR 0008, ADR 0010, ADR 0014, ADR 0016.
