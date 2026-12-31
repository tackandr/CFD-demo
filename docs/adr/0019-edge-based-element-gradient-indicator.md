# ADR 0019: Measure the element-coordinate gradient along the element's edges

- Status: Accepted
- Date: 2026-12-30
- Approval: User, 2026-12-30 (chose the edge-based formula over keeping the formula of ADR 0017 with a corrected factor)

## Context

ADR 0017 marks elements by the density gradient in element coordinates,
\[
\omega_K=\frac{2\max_n\sqrt{\rho_r^2+\rho_s^2}}
{\max\rho-\min\rho},
\]
where \(\rho_r\) and \(\rho_s\) are derivatives along the two edges that meet at
the element's first vertex. The third edge does not enter with the same weight,
so the value depends on which vertex is listed first. ADR 0017 accepts this
and states that it changes the value by at most \(\sqrt2\). Measured again:

- For a linear density, two vertex orders of the same element differ by a factor
  of up to 1.618 (the golden ratio), not \(\sqrt2\). ADR 0017's other statement,
  that the value is within \(\sqrt2\) of the largest density difference along
  an edge, is correct.
- The marks change with it. For \(\rho=1+0.5\tanh((x+0.3y-0.6)/0.1)\) on a 16 by
  16 rectangle mesh, tolerance 0.3 marks 111, 87, or 96 elements, depending only
  on the starting vertex. At tolerance 0.1 it marks 186, 173, or 179.
- Splitting an element into four halves its edges, so for a linear density the
  value should halve too. Depending on the direction of the gradient, a child
  has between 0.31 and 0.81 times the value of its parent.

The vertex order is a detail of how a mesh was generated or refined, so it
should not decide which elements are refined.

## Decision

- **Indicator:** Replace the norm of ADR 0017 by the largest derivative along the
  three edges:
  \[
  \omega_K=\frac{2\max_n\max\left(|\rho_r|,\,|\rho_s|,\,|\rho_s-\rho_r|\right)}
  {\max\rho-\min\rho}.
  \]
  In reference coordinates the edges are the vectors \((2,0)\), \((-2,2)\), and
  \((0,-2)\), so the three terms are the density change along each edge at the
  steepest rate found at a node. It is still the gradient in element
  coordinates, divided by the mesh-wide density range.
- **Properties:** The value does not depend on the vertex order. For a linear
  density it is the largest density difference along an edge, as a fraction of
  the range, and it halves exactly when an element is split into four. It is
  between \(1/\sqrt2\) and \(\sqrt2\) times the value of ADR 0017, so existing
  tolerances stay in the right range.
- **Unchanged:** The functions `element_gradient_indicator` and
  `refine_by_element_gradient` with their arguments, the absolute `tolerance` in
  \((0,1]\), `min_edge_length`, the round-off floor, and the density range.
- **Documentation:** The README no longer says that the indicator depends on the
  vertex order.

This ADR amends the indicator and the orientation paragraph of ADR 0017, which
is annotated on approval and keeps its text.

## Alternatives considered

- **Keep the formula and correct the stated factor to 1.618:** No change in
  results, but the marks still depend on the vertex order.
- **The gradient on an equilateral reference triangle,**
  \(\sqrt{\tfrac23(d_1^2+d_2^2+d_3^2)}\) **for a linear density with edge
  differences** \(d_i\)**:** Also independent of the vertex order and smooth in
  the gradient direction, but it is not the change along any edge, so
  `tolerance` is harder to explain.
- **Largest minus smallest nodal density of the element:** Also independent of
  the vertex order. ADR 0017 lists it, and the user chose the gradient.

## Consequences

- The same mesh and field always give the same marks, whatever vertex the
  elements start from. On the front above, the new indicator marks 102 elements
  at tolerance 0.3 and 180 at tolerance 0.1.
- Existing calls can mark more or fewer elements at the same tolerance. For the
  vertex order that `rectangle_mesh` produces, the front above changes from 111
  to 102 marked elements at tolerance 0.3 and from 186 to 180 at 0.1.
- A smooth front still stops by itself: at tolerance 0.2, a tanh front of width
  0.03 stopped after four or five passes on all five meshes tried. A
  discontinuity still needs `min_edge_length`.
- The value is still not an error bound. It is at most 1 for a linear density,
  but much larger at a jump (13.5 for a step on an 8 by 8 mesh), where the
  degree-four polynomial is steep at some nodes.
- Validation: unit tests in `tests/unit/test_refinement.py` for the value of a
  linear density, exact halving under a uniform split, the same value for all
  three starting vertices, and the tests of ADR 0017 for scaling, round-off,
  marking, and stopping. `uv run pytest` must pass.

## References

- ADR 0003, ADR 0008, ADR 0014, ADR 0017, ADR 0018.
