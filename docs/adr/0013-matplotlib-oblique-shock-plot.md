# ADR 0013: Plot the oblique shock case with an optional matplotlib function

- Status: Accepted; extended by [ADR 0015](0015-matplotlib-mesh-plot.md) and [ADR 0021](0021-matplotlib-solution-plot.md)
- Date: 2026-11-30
- Approval: User, 2026-11-30 (optional `plot` extra plus the dev group)

## Context

ADR 0011 defines the steady oblique shock case and `oblique_shock` returns a
solver, an initial state, and the exact solution. The user has asked for a
two-dimensional plot function for the case results using `matplotlib.pyplot`.

No accepted ADR covers plotting or dependencies beyond ADR 0006, which lists
`jax` and `numpy` as runtime dependencies and `pytest` as the only test
dependency. Decision drivers:

- The solution is a degree-four nodal DG field (ADR 0003, ADR 0008) that is
  discontinuous across element faces. The plot must not smooth across them,
  because limiter and shock behaviour is what a reader inspects.
- Installing and running the solver must not require a graphics stack, and
  headless runs must work.
- The plot must be testable without a display and without running the solver
  for minutes.

## Decision

- **Dependency:** Add `matplotlib>=3.10` as an optional dependency group
  `plot` (`[project.optional-dependencies]`) and also to the PEP 735 `dev`
  group, so `uv sync` installs it for tests and `uv sync --extra plot`
  serves users. `jax` and `numpy` remain the only required runtime
  dependencies. `pyproject.toml` and `uv.lock` change together (ADR 0006). On
  approval, ADR 0006 is annotated as amended by this ADR.
- **Module:** Add `cfd_demo.plotting`. It imports `matplotlib.pyplot` at module
  level, and `cfd_demo/__init__.py` does not import it, so `import cfd_demo`
  works without matplotlib. If matplotlib is missing, importing the module
  raises an `ImportError` that names the `plot` extra.
- **Function:**
  `plot_oblique_shock(case, state, field="density", *, ax=None,
  show_mesh=False, show_exact_shock=True, cmap="viridis")`.
  - `case` is an `ObliqueShockCase` and `state` is a nodal solution of shape
    `case.solver.state_shape`, such as `RunResult.state` or
    `case.initial_state`.
  - `field` is one of `density`, `pressure`, `mach`, `u`, or `v`, computed
    from the conserved state with the case's `gamma`. Any other name raises
    `ValueError` listing the valid names; a state of the wrong shape raises
    `ValueError`.
  - With `ax=None` the function creates a figure with
    `matplotlib.pyplot.subplots()`; otherwise it draws on the given axes.
    It adds a labelled colorbar and returns the `Axes`. It never calls
    `show()` or `savefig()`; the caller does.
- **Rendering:** Each element is drawn separately, so the field is
  discontinuous across faces as in the solution. The 15 nodes of the reference
  triangle are triangulated once, and the triangulation is replicated for every
  element with its own copy of the nodes (`K * 15` points). The field is drawn
  with `tripcolor` and Gouraud shading, which is the piecewise-linear
  interpolant of the nodal values. Axes have equal aspect, labels `x` and `y`,
  and a title naming the field, Mach number, and wall angle.
- **Overlays:** The inclined wall (the `bottom` boundary edges) is drawn as a
  solid black line. The exact shock line `y = x tan(shock_angle)` from the wall
  corner is drawn dashed and clipped to the mesh domain. `show_mesh=True` also
  draws the element edges in light grey.
- **Tests:** Unit tests in `tests/unit/test_plotting.py` use the `Agg` backend
  and a state sampled from the exact solution at the solver's nodes, so no
  solver run is needed. They check the triangle count, the plotted values
  against the field computed from the state, the discontinuity across the
  shock line, the equal aspect, the overlay endpoints, the `ax` argument, the
  error cases, and that saving a figure produces a file.

## Alternatives considered

- **matplotlib as a required runtime dependency:** Simplest to use, but adds
  nine packages (such as pillow and fonttools) for every solver user and every
  headless run that never plots.
- **Dev group only:** Tests would run, but package users could not install the
  dependency the function needs.
- **A script or example instead of a package function:** Not importable or
  testable as an API, and the user asked for a function.
- **Contour plots (`tricontourf`) or interpolation to finer plotting nodes:**
  Contours blur the discontinuities between elements; finer plotting nodes
  would render the degree-four polynomial more exactly but need extra
  operators for little visible benefit at the resolutions in ADR 0011.
- **Other libraries (plotly, PyVista):** The user named `matplotlib.pyplot`.
- **A case-agnostic `plot_field(mesh, state)`:** Reusable for the Sod case, but
  broader than requested. The element triangulation is a private helper that a
  later ADR can expose.

## Consequences

- Plotting is available through `uv sync --extra plot`, and the default
  install is unchanged. `uv.lock` gains matplotlib and its dependencies.
- Figures from `plot_oblique_shock` show the DG field as computed, including
  limiter effects, next to the exact shock location.
- The plot is a visualization aid, not a verification check. It does not change
  solver results or the ADR 0011 acceptance criteria.
- Validation: `uv run pytest` including the new unit tests, and a visual check
  of a real run (a 16 by 16 mesh finishes in about 30 s) before reporting the
  change complete.
- Interactive display depends on the user's matplotlib backend; tests and
  headless runs must select `Agg`.
