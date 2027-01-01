# ADR 0021: Plot the solution of any case with a matplotlib function

- Status: Accepted
- Date: 2027-01-01
- Approval: User, 2027-01-01 (approved as written)

## Context

The user asked for a plotting function for the solution. ADR 0013 plots only an
`ObliqueShockCase`, because it draws the exact shock line, and ADR 0015 plots
only a mesh. The Sod shock tube and the ramp channel (ADR 0020) have no solution
plot. ADR 0013 deferred a case-agnostic plot to a later ADR.

## Decision

- **Function:** Add `plot_solution(solver, state, field="density", *, ax=None,
  show_mesh=False, cmap="viridis")` to `cfd_demo.plotting`.
  - `solver` is any `EulerSolver` and `state` a nodal solution of shape
    `solver.state_shape`. For the ramp channel these are `level.solver` and
    `level.result.state`.
  - Fields, errors, the `ax` argument, the colorbar, and the return value are as
    in ADR 0013.
- **Rendering:** As in ADR 0013, each element is drawn separately with Gouraud
  shading. Boundary edges with a `SlipWall` condition are drawn as solid black
  lines. The title names the field and the number of elements.
- **Existing code:** `plot_oblique_shock` and `plot_solution` share one private
  helper for drawing the field and the mesh. The output of
  `plot_oblique_shock` does not change.
- **Tests:** Unit tests with the `Agg` backend and no solver run: plotted values,
  wall edges, title, options, and errors.

## Alternatives considered

- **`plot_ramp_channel(levels)`:** Shows all levels in one figure, but serves
  one case only. With `ax=` the caller can arrange the levels.
- **Make the exact shock optional in `plot_oblique_shock` and accept any case:**
  Mixes a verification overlay with a general plot and needs a case type check.
- **Contour lines:** Rejected for the reason given in ADR 0013.

## Consequences

- Every case and refinement level can be plotted. Dependencies are unchanged
  (ADR 0013).
- On approval, ADR 0013 is annotated as extended by this ADR.
- Validation: `uv run pytest` and a visual check of the ramp channel plot.

## References

- ADR 0013, ADR 0015, ADR 0020.
