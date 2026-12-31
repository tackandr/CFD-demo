# ADR 0018: Close refinement with red-green-blue splitting along the longest edge

- Status: Accepted
- Date: 2026-12-30
- Approval: User, 2026-12-30 (chose red-green-blue closure over keeping red-green or offering both as an option, and approved the neighbor step of the limiter loop separately)

## Context

ADR 0014 splits a marked element into four and keeps the mesh conforming with
red-green closure: a neighbor with one split edge is bisected through that edge
(green), and a neighbor with two or three split edges is split into four (red).
A green bisection can cut the smallest angle of a triangle, and splitting a
green element again keeps the smaller angle. ADR 0014 records the consequence:
after several passes the ADR 0010 limiter finds no nonnegative neighbor
coefficients for some elements, and `refine_elements` raises. ADR 0017 made
repeated refinement the intended use, so this limit now matters.

ADR 0014 also contains a step that was never confirmed by the user: when a
rejected element cannot be helped by splitting its own parent, the parents of
its neighbors are split instead.

The measurements below use the limiter check after a round-off correction in
`_solve_neighbor_coefficients`: two neighbors in opposite directions could pass
as a valid pair, with coefficients of about \(10^{15}\). That correction
implements ADR 0010 as written and is not part of this decision. It changed no
coefficient on the 2060 rectangle and sheared meshes tried that the solver
accepts.

**Repeated refinement.** 15 percent of the elements marked at random, 25 runs
per mesh. "Failed" counts the calls of `refine_elements` that raised.

| Start mesh | Closure | Failed, passes 1 to 3 | Failed, pass 4 | Failed, pass 5 | Smallest angle, start and pass 4 |
| --- | --- | --- | --- | --- | --- |
| 8 by 8, square cells | red-green | 0 of 75 | 19 of 25 | 6 of 6 | 45.0° and 5.2° |
| | red-green-blue | 0 of 75 | 0 of 25 | 0 of 25 | 45.0° and 45.0° |
| 8 by 8, 10° shear | red-green | 0 of 75 | 19 of 25 | 6 of 6 | 39.6° and 4.4° |
| | red-green-blue | 0 of 75 | 0 of 25 | 0 of 25 | 39.6° and 39.6° |
| 8 by 8, 30° shear | red-green | 0 of 75 | 16 of 25 | 9 of 9 | 27.6° and 3.0° |
| | red-green-blue | 0 of 75 | 0 of 25 | 0 of 25 | 27.6° and 27.6° |
| 4 by 16, 4:1 cells | red-green | 0 of 75 | 19 of 25 | 6 of 6 | 14.0° and 2.0° |
| | red-green-blue | 0 of 75 | 0 of 25 | 0 of 25 | 14.0° and 14.0° |

On 15 fronts (a smooth front, a straight step, and a circular step on five
meshes), refined up to seven times with the indicator of ADR 0019 at tolerance
0.2, red-green raised in 9 and red-green-blue in none.

**Accuracy.** The Mach 2, 10° oblique shock of ADR 0011 on 12 by 12 and 16 by
16 start meshes, refined where the ADR 0019 indicator is at least 0.2 and run
on after each pass. The table gives the number of elements times the \(L^1\)
density error of red-green-blue divided by that of red-green, so values below 1
favor red-green-blue.

| Diagonals of the start mesh | Pass 1 | Pass 2 |
| --- | --- | --- |
| roughly along the shock, as `oblique_shock` builds them | 1.17 to 1.20 | 1.34 to 1.35 |
| the same, with vertices moved by up to 15 percent of a cell | 1.24 | 1.29 to 1.55 |
| across the shock | 0.72 to 0.73 | 0.59 to 0.65 |
| random in each cell (four meshes) | 0.91 to 1.11, mean 1.02 | 0.71 to 1.04, mean 0.85 |

Which closure is more accurate depends on whether it keeps edges lined up with
the shock. On meshes without a preferred direction, red-green-blue is as
accurate after one pass and on average more accurate after two. On the mesh of
the project's own case it is less accurate.

Decision drivers: repeated refinement must work, marked elements must still
become four, the solution transfer must stay exact, ADR 0007's mesh type should
not change, and the result must be deterministic.

## Decision

- **Closure:** Replace the red-green closure of ADR 0014. Split all three edges
  of every marked element. Then, while any element has a split edge but its
  longest edge is not split, split its longest edge. This only adds split
  edges, so it terminates. With \(a,b,c\) the corners in counterclockwise
  order, \(ab\) the longest edge, and \(m_{ab},m_{bc},m_{ca}\) the edge
  midpoints, an element becomes
  - *green*, only \(ab\) split: \((a,m_{ab},c)\), \((m_{ab},b,c)\);
  - *blue*, \(ab\) and \(bc\) split: \((a,m_{ab},c)\), \((m_{ab},b,m_{bc})\),
    \((m_{ab},m_{bc},c)\);
  - *blue*, \(ab\) and \(ca\) split: \((a,m_{ab},m_{ca})\),
    \((m_{ca},m_{ab},c)\), \((m_{ab},b,c)\);
  - *red*, all split: the four children of ADR 0014, in the same order.
- **Equal edges:** Edges whose lengths agree with the longest to a relative
  \(10^{-10}\) count as equally long, and the one with the lowest edge number is
  used. Edges are numbered in the order of their sorted vertex pairs.
  Bisecting stretched cells produces isosceles triangles, for which round-off
  or the starting vertex would otherwise decide the split.
- **Limiter compatibility:** Keep the loop of ADR 0014 unchanged and confirm its
  neighbor step. On the meshes of the stress test below, splitting only the
  parents of rejected elements failed in 301 of 1357 refinements; with the
  neighbor step, none of 2128 failed. Red-green closure needs the step as well.
- **Unchanged:** The public functions and their arguments, the marking, the
  boundary tags, `parent`, and the contiguous child order. Every child lies
  inside its parent, so the exact transfer of ADR 0014 applies as it is.
  `TriangleMesh` gets no new field, so ADR 0007 does not change.
- **Documentation:** The README and the docstrings describe the new closure and
  no longer warn that three or four passes can fail.

This ADR amends the closure of ADR 0014, which is annotated on approval and
keeps its text.

## Alternatives considered

- **Keep red-green closure:** No change for existing results, and more accurate
  when the mesh diagonals follow the shock. It fails after about three passes
  and is less accurate when they do not.
- **Offer both closures through an option:** Lets a user with an aligned mesh
  choose red-green, but doubles the closure code and its tests, and the user
  would have to know the alignment. It can be added later.
- **Red-green with a stricter limiter loop:** Requiring that every new element
  can itself be split again removed the failures in tests, but it about doubled
  the marked elements and left angles of 0.8° to 4.9°.
- **Undo green pairs before splitting them (Bank, Sherman, and Weiser):** Keeps
  the angles of red-green closure bounded, but the mesh would have to store its
  history (ADR 0007), and children that overlap two old elements need a
  projection instead of the exact transfer.
- **Store a refinement edge in every element (newest-vertex style):** About as
  robust, with fewer elements on strongly stretched cells and at most about 7
  percent fewer on fronts. It adds a field to `TriangleMesh` and amends
  ADR 0007.

## Consequences

- Refinement can be repeated. In a stress test of 4120 refinements over 19
  start meshes (rectangles up to 10:1, shear up to ±40°, equilateral, and
  randomly moved vertices; up to five passes) none raised, and the smallest
  angle never fell below half of its starting value. This is a measurement, not
  a proof, so `refine_elements` keeps its check and its error.
- On the project's oblique shock mesh, red-green-blue gives a larger error for
  about the same number of elements: from a 16 by 16 mesh, two passes give
  \(4.43\times10^{-3}\) with 1286 elements, against \(3.41\times10^{-3}\) with
  1236 for red-green. A uniform mesh of 1152 elements gives
  \(7.76\times10^{-3}\).
- One marked interior element of a rectangle mesh now adds 10 elements instead
  of 6, because closure also splits the longest edges of its neighbors. In the
  oblique shock runs above, red-green-blue meshes had between 17 percent fewer
  and 10 percent more elements than red-green meshes.
- The limiter loop adds nothing on square cells and cells sheared by up to 20°.
  On stretched and strongly sheared cells it adds 8 to 16 percent on average and
  at most 54 percent in a single refinement.
- Meshes refined by earlier versions are not reproduced, except for uniform
  refinement, which is unchanged. The verification cases of ADRs 0005 and 0011
  do not refine.
- Validation: unit tests in `tests/unit/test_refinement.py` for the children of
  each split pattern, conformity, orientation, areas, and boundary tags; exact
  transfer through green and blue children; five passes on stretched and
  sheared cells that are accepted by `EulerSolver` and keep at least half of the
  starting smallest angle; the same mesh for any starting vertex of the elements
  and for a shifted mesh; and an error when the limiter cannot be satisfied.
  `uv run pytest` must pass.

## References

- ADR 0007, ADR 0010, ADR 0011, ADR 0014, ADR 0017, ADR 0019.
- Carsten Carstensen, "An adaptive mesh-refining algorithm allowing for an
  \(H^1\) stable \(L^2\) projection onto Courant finite element spaces,"
  *Constructive Approximation* 20, 2004.
