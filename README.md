# CFD-demo

This is a demo implementation to study agentic coding to build a CFD solver.

It solves the two-dimensional compressible Euler equations with a degree-four
nodal discontinuous Galerkin method on triangles, written in JAX. Every design
decision is recorded as an architecture decision record in [docs/adr](docs/adr/);
read those before changing the code, and see [AGENTS.md](AGENTS.md).

## Installation

The project uses [uv](https://docs.astral.sh/uv/) (ADR 0006) and needs Python
3.12 or newer:

```sh
uv sync
```

Plotting (ADR 0013) needs matplotlib, which is an optional extra. `uv sync`
installs it for development; users of the package can add it with
`uv sync --extra plot`.

## Tests

```sh
uv run pytest                      # unit tests and the ADR 0005 and ADR 0011 verification cases
uv run pytest -m "not verification"  # unit tests only, about 30 seconds
```

The full run takes roughly fourteen minutes because it solves the Sod shock
tube at both resolutions required by ADR 0005 and three steady oblique shock
runs required by ADR 0011. It prints a report of the measured errors, wave and
shock positions, and conservation defects in the terminal summary.

## Example

```python
from cfd_demo import sod_shock_tube

case = sod_shock_tube(100, 10, flux="rusanov", limiter="minmod")
result = case.solver.run(case.initial_state, case.final_time)
print(result.steps, result.min_density, result.min_pressure)
```

`flux` is one of `rusanov`, `roe`, or `hllc`, and `limiter` is one of `minmod`,
`mc`, `van_leer`, `superbee`, or `unlimited` (ADR 0004). Neither has a default:
ADR 0010 requires the choice to be explicit.

The steady oblique shock of ADR 0011 takes the inflow Mach number and the wall
angle in degrees. Only attached weak shocks, `0 < wall_angle <
maximum_deflection_angle(mach)`, are accepted:

```python
from cfd_demo import oblique_shock

case = oblique_shock(2.0, 10.0, 32, 32, flux="rusanov", limiter="minmod")
result = case.solver.run(case.initial_state, case.final_time)
print(case.exact.shock_angle, case.exact.downstream)  # 39.31 deg, (rho, u, v, p)
```

The domain is the unit square sheared so that its bottom follows the wall
(ADR 0012). The left boundary is a fixed supersonic inflow, the top and right
boundaries take the exact solution, and the default end time is long enough
for the flow to become steady.

`plot_oblique_shock` draws a field of the solution with matplotlib (ADR 0013).
`field` is one of `density`, `pressure`, `mach`, `u`, or `v`. It draws each
element separately, so the discontinuities across element faces stay visible,
and overlays the wall and the exact shock line. It returns the axes; showing or
saving the figure is up to the caller:

```python
import matplotlib.pyplot as plt

from cfd_demo.plotting import plot_oblique_shock

ax = plot_oblique_shock(case, result.state, "density")
plt.show()  # or ax.figure.savefig("density.png")
```

Pass `ax=` to draw on existing axes, `show_mesh=True` to add the element edges,
and `show_exact_shock=False` to hide the exact shock line.

`plot_solution` (ADR 0021) draws a field of any case's solution, with the slip
walls in black. It takes the solver that the state belongs to, and the same
fields, `ax=`, `show_mesh=` and `cmap=` as `plot_oblique_shock`:

```python
from cfd_demo.plotting import plot_solution

plot_solution(case.solver, result.state, "mach")
```

`plot_mesh` (ADR 0015) draws the element edges of any mesh, for example a
refined one, and also takes `ax=`, `color=`, and `linewidth=`:

```python
from cfd_demo.plotting import plot_mesh

plot_mesh(case.solver.mesh)
```

## Mesh refinement

`refine_by_gradient` (ADR 0014) splits the elements with the largest density
gradient into four triangles and transfers the solution to the new mesh.
An element is marked when its largest nodal density gradient is at least
`threshold` times the largest on the mesh; `threshold` has no default. To keep
the mesh conforming, neighbors of split elements are split across their longest
edge into two, three, or four triangles (ADR 0018). Elements are split further
where the ADR 0010 limiter would otherwise reject the mesh, so more elements
than the marked ones are refined. The boundary tags are kept, so the same
boundary conditions apply to the refined mesh:

```python
from cfd_demo import EulerSolver, refine_by_gradient

refined = refine_by_gradient(case.solver.mesh, result.state, threshold=0.3)
solver = EulerSolver(refined.mesh, case.solver.boundary_conditions, case.solver.config)
q = refined.state  # nodal state on the refined mesh, shape (Np, K_new, 4)
```

`refined.parent` gives the old element of every new element, and
`min_edge_length=` stops elements that are already small from being refined.
The transferred state is the exact parent polynomial, so integrals are
conserved, but it is not positivity-limited. A refined mesh can be refined
again. If no mesh is found that the limiter accepts, a `ValueError` is raised;
this did not happen in the tests of ADR 0018.

### Refining recursively

`refine_by_gradient` compares each element with the steepest one on the mesh,
so it always marks something and keeps splitting the finest cells at a front.
`refine_by_element_gradient` (ADRs 0017 and 0019) uses the density gradient in
element coordinates, which scales with the element size. It estimates the
largest density change along an edge of the element, as a fraction of the
density range of the whole mesh. `tolerance` is an absolute bound on that
dimensionless number and has no default. A smooth feature stops being refined
once its elements are small enough, so a loop that resamples or re-solves and
refines again can end by itself. A shock keeps its jump at every level, so no
tolerance resolves it, and `min_edge_length=` is what stops the loop:

```python
from cfd_demo import refine_by_element_gradient

mesh, q = case.solver.mesh, result.state
for _ in range(8):
    refined = refine_by_element_gradient(mesh, q, tolerance=0.2, min_edge_length=0.02)
    if not refined.marked.any():
        break
    mesh, q = refined.mesh, refined.state  # re-solve on `mesh` here in a real loop
```

Because the density range is taken over the whole mesh, a strong shock sets the
scale and weak waves beside it need a smaller `tolerance`.

### Error-based refinement

`refine_by_modal_decay` (ADR 0016) refines where the degree-four polynomial of
an element does not resolve the density. Its indicator
(`cfd_demo.refinement.modal_indicator`) is the fraction of the density's modal
energy in the highest-degree modes, a dimensionless number in [0, 1] that
falls by about 2⁻⁸ for each uniform split of a smooth field. `tolerance` is an
absolute bound on it and has no default:

```python
from cfd_demo import refine_by_modal_decay

refined = refine_by_modal_decay(mesh, q, tolerance=1e-6)
```

The indicator reads the stored, limited state. A cell that the ADR 0010 limiter
has made linear has an indicator of 0 even if it holds a shock, so this
criterion finds under-resolved smooth and unlimited regions, not limited
shocks. To refine both, mark with either criterion and pass the union to the
public `refine_elements` and `transfer_state`:

```python
from cfd_demo.refinement import gradient_indicator, modal_indicator, refine_elements, transfer_state

gradient = gradient_indicator(mesh, q)
marked = (gradient >= 0.3 * gradient.max()) | (modal_indicator(q) >= 1e-6)
new_mesh, parent = refine_elements(mesh, marked)
new_q = transfer_state(mesh, new_mesh, parent, q)
```

## Ramp channel

The ramp channel of ADR 0020 is Mach 2 flow in a channel of size 4 by 1. The
bottom wall rises at 10 degrees up to `x = 2` and is then horizontal, and the
top wall is horizontal. The oblique shock from the ramp reflects off the top
wall, and a terminal shock makes the outflow subsonic. `run_ramp_channel`
solves the coarse grid of 800 triangles, then refines it twice with
`refine_by_element_gradient`, continuing from the transferred solution each
time. It takes about nine minutes on two CPUs:

```python
from cfd_demo import ramp_channel, run_ramp_channel
from cfd_demo.plotting import plot_mesh, plot_solution

case = ramp_channel(flux="rusanov", limiter="minmod")
levels = run_ramp_channel(case)  # coarsest first
for level in levels:
    print(level.solver.mesh.num_elements, level.result.min_pressure)
    plot_solution(level.solver, level.result.state, "mach")
plot_mesh(levels[-1].solver.mesh)
```

The right boundary is a `PressureOutlet`: where the outflow is subsonic the
given static pressure is imposed, and where it is supersonic the interior state
is used. `back_pressure_ratio`, the outlet over the inflow pressure, places the
terminal shock. The domain has a flat part behind the ramp because a wall that
rises over the whole length gave no steady subsonic outflow. The case is not
verified against an exact solution.

## Layout

| Path | Contents |
| --- | --- |
| `src/cfd_demo/reference_element.py` | Warp-and-blend nodes and the reference operators (ADR 0003) |
| `src/cfd_demo/euler.py`, `fluxes.py`, `limiters.py` | Euler relations, interface fluxes, and limiter functions (ADR 0004) |
| `src/cfd_demo/mesh.py`, `boundary.py` | Conforming triangle meshes, connectivity, and tagged boundaries (ADRs 0007, 0012, 0020) |
| `src/cfd_demo/refinement.py` | Gradient, element-gradient, and modal-decay mesh refinement with red-green-blue closure, and solution transfer (ADRs 0014, 0016 to 0019) |
| `src/cfd_demo/dg.py` | Collocated strong-form DG operator (ADR 0008) |
| `src/cfd_demo/limiting.py` | Troubled-cell and positivity limiting (ADR 0010) |
| `src/cfd_demo/time_integration.py`, `solver.py` | SSP-RK3 integration and the solver driver (ADR 0009) |
| `src/cfd_demo/cases.py` | The Sod shock tube (ADR 0005), oblique shock (ADR 0011), and ramp channel (ADR 0020) setups |
| `src/cfd_demo/plotting.py` | The matplotlib mesh, solution, and oblique shock plots, an optional extra (ADRs 0013, 0015, 0021) |
| `tests/unit/` | Unit tests of the components above |
| `tests/verification/` | The ADR 0005 and ADR 0011 verification cases with independent exact solutions |
