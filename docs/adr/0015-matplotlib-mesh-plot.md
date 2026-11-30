# ADR 0015: Plot a triangle mesh with a matplotlib function

- Status: Accepted
- Date: 2026-11-30
- Approval: User, 2026-11-30 (approved as written)

## Context

ADR 0013 adds `cfd_demo.plotting` with `plot_oblique_shock`, which draws a
solution field of one case. Its `show_mesh` option draws element edges only as
an overlay, and only for the oblique shock case. ADR 0014 produces refined
meshes (`refine_by_gradient`) whose quality a reader wants to inspect before
running a solver on them. Nothing in an accepted ADR covers plotting a mesh
without a solution or a case.

ADR 0013 kept the element triangulation private and noted that a case-agnostic
plot could be added by a later ADR. Decision drivers:

- The function must work for any `TriangleMesh` (ADR 0007), including meshes
  from `refine_by_gradient`, without a solver, a case, or a state.
- The plotting dependency stays optional (ADR 0013): `import cfd_demo` must not
  import matplotlib, and headless runs and tests must work.
- Keep it small; the request is to plot a mesh only.

## Decision

- **Function:** Add `plot_mesh(mesh, *, ax=None, color="0.2", linewidth=0.5)`
  to `cfd_demo.plotting`.
  - `mesh` is a `TriangleMesh`. `color` and `linewidth` style the element
    edges.
  - With `ax=None` the function creates a figure with
    `matplotlib.pyplot.subplots()`; otherwise it draws on the given axes. It
    returns the `Axes` and never calls `show()` or `savefig()`; the caller does,
    as in ADR 0013.
- **Rendering:** Draw the unique edges of the mesh once with
  `Axes.triplot` on a `matplotlib.tri.Triangulation` of the vertices and
  elements, so an edge shared by two elements is not drawn twice. Axes have
  equal aspect, labels `x` and `y`, and the title `Mesh: K elements`, which the
  caller can replace.
- **Scope:** The function draws element edges only. It does not draw boundary
  tags, vertex or element numbers, a solution, or the quality of the elements.
- **Existing code:** `plot_oblique_shock` and its `show_mesh` option are
  unchanged. `cfd_demo/__init__.py` still does not import the plotting module,
  and the dependency declaration of ADR 0013 does not change.
- **Tests:** Unit tests in `tests/unit/test_plotting.py` use the `Agg` backend
  and check that each unique edge of a rectangle mesh and of a refined mesh is
  drawn exactly once, the equal aspect and the axes limits, the title and the
  styling arguments, the `ax` argument, and that saving the figure produces a
  file.

## Alternatives considered

- **Colour the boundary edges by tag and add a legend:** Useful for checking
  boundary conditions (ADR 0007), but it is more than "plot a mesh", and the
  tag names vary between cases. A later ADR or an option can add it.
- **Number the vertices or elements:** Helpful on tiny meshes, but cluttered
  beyond a few dozen elements, such as the refined meshes of ADR 0014.
- **A `show_mesh` function that `plot_oblique_shock` also calls:** Avoids
  repeating one `triplot` call, but changes ADR 0013's behaviour (the title, the
  labels, and the aspect would be set twice) for little gain.
- **`PolyCollection` of filled elements:** Allows colouring each element, but
  draws shared edges twice and is not needed to show a mesh.
- **A case-agnostic `plot_field(mesh, state)`:** Broader than requested; it
  needs the reference element and the plotting nodes (ADR 0013's private
  `element_triangulation`).

## Consequences

- A mesh, including a refined one, can be plotted without a solver. The
  default install is unchanged.
- The plotting module gains a second public function; ADR 0013 is annotated as
  extended by this ADR on approval.
- The function is a visualisation aid and does not change solver results or any
  acceptance criteria.
- Validation: the new unit tests, `uv run pytest -m "not verification"`, and
  `uv run pytest`. A visual check of the unrefined and refined 8 by 8
  oblique shock meshes before reporting the change complete.

## References

- ADR 0007, ADR 0013, ADR 0014.
