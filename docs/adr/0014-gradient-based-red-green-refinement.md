# ADR 0014: Refine triangle meshes by density gradient with red-green closure

- Status: Accepted
- Date: 2026-11-30
- Approval: User, 2026-11-30 (red-green closure and relative-threshold marking, then the full decision with the implementation request)
- Amendment: 2026-11-30, limiter compatibility (see Decision). Approval: User, 2026-11-30 ("Fix in refinement": promote the parent of any limiter-rejected element to red and repeat). The additional step of splitting neighbors, for children that splitting their parent cannot fix, extends that decision and is confirmed by ADR 0018.
- Extended by [ADR 0016](0016-modal-decay-refinement-indicator.md), which adds an error-based modal-decay indicator that reuses the closure, limiter check, and transfer of this ADR unchanged.
- Extended by [ADR 0017](0017-element-gradient-refinement-indicator.md), which adds a gradient in element coordinates with an absolute tolerance, so that repeated refinement of a smooth feature stops.
- Amended by [ADR 0018](0018-longest-edge-red-green-blue-closure.md), which replaces the red-green closure below with red-green-blue closure along the longest edge, so that refinement can be repeated.

## Context

ADR 0007 defines immutable conforming triangle meshes and rejects hanging
nodes. ADR 0012 relaxed ADR 0007's "only a rectangle generator" restriction
for one affine case; no accepted ADR covers locally refining a mesh, choosing
which elements to refine, or moving a nodal DG solution (ADRs 0003 and 0008)
onto the refined mesh.

The requested operation takes a mesh and a solution, refines elements where the
solution gradient is large, and splits each refined element into four. Splitting
a triangle into four puts a midpoint on each of its edges. A neighbor that is
not split would then have a hanging node, which ADR 0007 forbids. Decision
drivers: stay conforming (ADR 0007), reuse the existing solver, boundary-tag,
and nodal-operator machinery unchanged, keep the operation host-side and
deterministic (ADR 0007), and conserve the solution integrals.

ADR 0010's limiter also constrains the mesh. For every face of an element it
needs the face midpoint to lie in the cone spanned by two neighbor-barycenter
offsets with nonnegative coefficients, and `EulerSolver` refuses a mesh where
some face has none. Conformity does not guarantee this: green elements next to
differently sized neighbors can violate it. Plain closure on random markings was
rejected in every case tried on 20 by 20 rectangle and sheared meshes, and
gradient-driven markings of an oblique shock front left one to three rejected
elements.

## Decision

- **Module and API:** Add `cfd_demo.refinement` (host-side NumPy, float64; no
  matplotlib) with `refine_by_gradient(mesh, state, *, threshold,
  min_edge_length=0.0)`. `state` is the nodal conserved state of shape
  `(Np, K, 4)` (ADR 0008). It returns an immutable `RefinementResult` with the
  new `mesh`, the transferred `state` `(Np, K_new, 4)`, `parent` (the old
  element containing each new element, `(K_new,)`), `indicator` and `marked`
  (per old element). The caller builds a new `EulerSolver` for the result; the
  boundary tags are preserved, so the same tag-to-condition mapping applies
  (ADR 0007). The same module exposes the three stages as separate functions:
  `gradient_indicator`, `refine_elements`, and `transfer_state`.
- **Indicator:** The indicator of element \(K\) is the maximum over its nodes
  of \(|\nabla\rho|\), where \(\rho\) is the nodal density (component 0).
  \(\nabla\rho\) is computed per element from the degree-four nodal
  differentiation matrices and constant geometric factors (ADR 0008):
  \(\rho_x=r_x D_r\rho+s_x D_s\rho\), \(\rho_y=r_y D_r\rho+s_y D_s\rho\).
- **Marking:** `threshold` is required, has no default, and lies in
  \((0,1]\). Element \(K\) is marked when its indicator is at least
  `threshold` times the largest indicator over the mesh. A solution whose
  largest indicator is at round-off level, at most
  \(10^{-10}\max|\rho|/h_{\min}\) with \(h_{\min}\) the shortest edge, marks
  nothing, so a uniform state is not refined. An element whose longest edge is
  at most `min_edge_length` is never marked, which bounds repeated refinement.
- **Refinement with red-green closure:** Mark edges for splitting from the
  marked elements, then iterate to a fixed point:
  - a *red* element has all three edges split and becomes four children: three
    corner triangles \((v_0,m_0,m_2)\), \((m_0,v_1,m_1)\), \((m_2,m_1,v_2)\)
    and the central triangle \((m_0,m_1,m_2)\), where \(m_i\) is the midpoint of
    the edge from local vertex \(i\) to \(i+1\);
  - an unmarked element with exactly one split edge is *green* and is bisected
    through that edge's midpoint into two children;
  - an unmarked element with two or three split edges is promoted to red.

  Promotion only adds split edges, so the iteration terminates. Each split
  edge gets one new vertex at its exact midpoint. Boundary edges that are split
  are replaced by their two halves with the same tag. All children are listed
  counterclockwise (ADR 0007); children of one parent are contiguous and
  parents keep their relative order, so the result is deterministic.
- **Limiter compatibility:** After closure, find the new elements for which
  ADR 0010 has no nonnegative coefficients (`rejected_elements` in
  `cfd_demo.limiting`, which uses the same computation as the solver). Elements
  whose parent is also rejected in the input mesh are ignored. Mark the parent
  of every rejected element for red refinement and close again, and repeat. A
  rejected element whose parent is already split into four cannot be improved
  that way, because its children are similar to it, so the parents of its
  neighbors are marked instead. Every round marks at least one more element, so
  the loop terminates. If a rejected element remains with nothing left to mark,
  `refine_elements` raises `ValueError` instead of returning a mesh the solver
  would refuse. `refine_elements(..., limiter_compatible=False)` gives the plain
  closure. The limiter itself is unchanged, so ADR 0010 and its verification
  results stand.
- **Solution transfer:** Each child node is mapped to the reference
  coordinates of its parent, and the child's nodal values are the parent's
  degree-four polynomial evaluated there (the orthonormal-basis Vandermonde
  matrix of ADR 0008). Because a child is a subset of its parent, the
  restriction is exact: the transferred field equals the parent field at every
  point, element integrals are preserved to round-off, and unrefined elements
  copy their values.
- **Amends ADR 0007:** Refinement derives unstructured conforming meshes from
  an existing mesh, beyond the generators of ADRs 0007 and 0012. ADR 0007 is
  annotated as also amended by this ADR, and keeps its text. Hanging nodes
  remain rejected.

## Alternatives considered

- **Hanging nodes (1-irregular, nonconforming):** Splits exactly the marked
  elements, but needs a nonconforming face treatment in the DG flux, the
  connectivity, face-node pairing, and the ADR 0010 limiter stencils. It
  supersedes ADR 0007's conformity rule, and was not selected.
- **Promote neighbors to red until nothing hangs (red only):** Conforming, but
  an element with one split edge cannot be conformingly red-refined without
  splitting all of its neighbors, so refinement spreads across the whole mesh.
- **Red-green-blue closure (three children for two split edges):** Keeps
  refinement tighter than promotion, but adds a third element shape and more
  cases, without changing the interface for callers.
- **Longest-edge (Rivara) bisection:** Better shape control, but it splits an
  element into two, not four.
- **Relative-threshold alternatives:** An absolute threshold depends on the
  units and strength of the flow; a fixed fraction of elements is not tied to
  the gradient. The relative threshold is scale free and simple to reason about.
- **Other indicators (\(h|\nabla\rho|\), pressure, modal decay):** Useful for
  smooth flow or when the density is flat, but add choices not needed for the
  shock and contact problems of ADRs 0005 and 0011.
- **Relax the limiter instead (clip negative coefficients or fall back to the
  element's own average on rejected faces):** Accepts every conforming mesh, but
  changes ADR 0010 and its verified results, and was not selected.
- **Track a refinement hierarchy to undo green triangles (Bank, Sherman, and
  Weiser):** Prevents quality loss under repeated adaptation, but requires
  parent and level data that `TriangleMesh` does not carry.

## Consequences

- The refined mesh stays conforming and tagged, so `EulerSolver`, the
  boundary conditions, and the limiters work on it unchanged.
- Closure adds elements beyond those marked: a single interior element marked
  yields 4 children plus up to three green neighbors (two children each). The
  limiter check adds a few more; random markings on 20 by 20 meshes grew by a
  mean of 2 to 3 % and at most 7 %.
- The result is accepted by `EulerSolver` unless refinement raises. Repeated
  adaptation makes that more likely: on 16 by 16 rectangle and sheared meshes
  with random markings, two successive refinements were accepted in every
  trial, but a third often was not, because splitting a green triangle again
  produces shapes for which the ADR 0010 cone condition cannot be met
  by splitting more elements. The error says so. Avoiding it needs the
  refinement hierarchy of the last alternative, or a change to the limiter.
- Green triangles have different shapes from their parents. Repeated adaptation
  can refine a green triangle again; without the hierarchy it is split as a red
  element, so a green's shape is inherited rather than recovered. Large
  numbers of passes can reduce element quality. `min_edge_length` limits the
  depth.
- The transferred state is the exact polynomial, so conservation holds, but
  the nodal values at the new nodes are not positivity-limited; extreme
  polynomial oscillation could give a non-positive nodal density or pressure
  that `EulerSolver.run` rejects (ADR 0010 limits after each stage).
- The rectangle element ordering that the Sod column diagnostics use (ADR 0005)
  does not survive refinement.
- Validation: conformity (`build_connectivity` succeeds) and counterclockwise
  orientation of the refined mesh; area, boundary length per tag, and element
  counts (4 per red, 2 per green); exact reproduction of a degree-four
  polynomial and conservation of its integral; only high-gradient elements are
  marked; the constant state gives a zero right-hand side on the refined mesh;
  a second refinement pass remains conforming; the refined meshes of random and
  gradient-driven markings on rectangle and sheared meshes, in one and two
  generations, are accepted by the limiter and build an `EulerSolver`, while
  plain closure is not; and refinement that cannot be made acceptable raises.

## References

- ADR 0003, ADR 0007, ADR 0008, ADR 0010, ADR 0012.
- Randolph E. Bank, Andrew H. Sherman, and Alan Weiser, "Refinement algorithms
  and data structures for regular local mesh refinement," in *Scientific
  Computing*, IMACS/North-Holland, 1983.
- Jan S. Hesthaven and Tim Warburton, *Nodal Discontinuous Galerkin Methods*,
  Springer, 2008.
