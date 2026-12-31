# ADR 0020: Ramp channel case with a reflected shock and a pressure outlet

- Status: Accepted
- Date: 2026-12-31
- Approval: User, 2026-12-31 (approved as written; no solution plot function)

## Context

The user asked for a new case with a sloped wall on the bottom, a horizontal
wall on the top, a supersonic inlet on the left, a subsonic outlet on the
right, and a shock reflected from the top wall. It starts on a coarse grid and
is refined twice. No test against a theoretical solution is required.

The accepted ADRs do not cover all of this:

- ADR 0007 provides only `SlipWall` and `FixedState`, and `ExactState`
  (ADR 0012) is for verification only. There is no subsonic outlet.
- ADR 0010 defines no limiter ghost cell for an outlet.
- ADRs 0007 and 0012 provide rectangle and sheared rectangle generators. Neither
  gives a sloped bottom with a horizontal top.

A pilot run on a throwaway copy of the solver, with Mach 2 inflow and a 10°
wall, gave these results.

- **Sloped bottom over the whole length:** there was no steady subsonic outlet.
  With an outlet pressure of 4.93 times the inflow pressure the terminal shock
  moved steadily upstream (from x = 1.8 to 1.1 by t = 12, unstart). With 3.8
  the outlet stayed supersonic (Mach 1.24 to 1.30). This agrees with the
  quasi-one-dimensional result that a normal shock is unstable in a converging
  duct.
- **Ramp followed by a horizontal section:** the incident shock met the top
  wall near x = 1.22, the reflected shock reached the end of the ramp, and a
  terminal shock settled near x = 3.2. The outlet Mach number was 0.79 (theory
  for the three shocks: 0.794). Two refinements took the mesh from 800 to 1462
  and then 2643 triangles, in about 8 minutes on two CPUs.

## Decision

- **Geometry:** \(0\le x\le4\), top wall \(y=1\), bottom wall
  \(y=\min(x,2)\tan10^\circ\). The bottom is a ramp up to \(x=2\) and
  horizontal after it, so that the terminal shock has a constant-area section.
- **Mesh:** Add `ramp_channel_mesh`, which maps `rectangle_mesh` vertices
  \((x,\eta)\) to \((x,\;b(x)+\eta\,(H-b(x)))\), with \(b\) the bottom wall. The
  end of the ramp must lie on a grid line. Tags stay `left`, `right`, `bottom`,
  and `top`. The coarse mesh has 40 by 10 cells (800 triangles).
- **Outlet (amends ADR 0007):** Add `PressureOutlet(pressure)`. Where the
  outward normal velocity is below the sound speed, the exterior state has the
  interior density and momentum and the prescribed static pressure. Elsewhere it
  equals the interior state. It acts only through the numerical flux.
- **Limiter ghost cell (amends ADR 0010):** At an outlet face, apply the same
  rule to the element's own cell average.
- **Case:** Add `ramp_channel(*, flux, limiter, ...)`. Inflow is
  \((\rho,u,v,p)=(1,2,0,1/\gamma)\) as a `FixedState`, both walls are
  `SlipWall`, and the outlet pressure is 4.93 times the inflow pressure, the
  inviscid value for two oblique shocks and one normal shock. It is a parameter.
  Flux and limiter have no defaults (ADR 0010). The pilot used `rusanov` and
  `minmod`.
- **Initial state:** The inflow state for \(x<2.8\), and beyond it a subsonic
  state at the outlet pressure with \(\rho=2.9\) and Mach 0.75 along \(x\).
- **Run:** Add `run_ramp_channel(case)`: solve the coarse mesh to \(t=8\), then
  twice refine with `refine_by_element_gradient(tolerance=0.1)` (ADRs 0017 to
  0019), transfer the state, apply the limiter once, and solve 2 more time
  units. It returns the solver and result of all three levels.
- **Tests:** Unit tests only: mesh geometry, tags, and acceptance by the
  limiter; outlet states for subsonic and supersonic outflow; preservation of a
  uniform flow through the outlet; and two refinements in a short run on a small
  mesh.

## Alternatives considered

- **Slope the whole bottom:** The most literal reading of the request, but the
  pilot gave no steady subsonic outlet.
- **A diverging section behind the ramp:** Holds the terminal shock more firmly,
  but adds a second sloped wall that was not requested.
- **Characteristic (Riemann invariant) outlet:** Reflects fewer waves, with more
  code and more choices.
- **`FixedState` at the outlet:** Prescribes too much for subsonic outflow.
- **Gradient or modal-decay refinement (ADRs 0014 and 0016):** The first uses a
  threshold relative to the steepest element. The second reads zero in limited
  shock cells.
- **Gmsh or another mesh generator:** A new dependency for a simple mapping.

## Consequences

- The solver gains its first physical outlet. It reflects some waves, and for
  backflow it is only a crude condition.
- In a constant-area section inviscid theory does not fix the position of the
  terminal shock. It depends on the outlet pressure, the initial state, and
  numerical dissipation, so it is not a verification quantity. Too high a
  pressure unstarts the channel; too low a pressure removes the shock. The
  stable range has not been measured.
- The positivity limiter acts during the start-up: the minimum nodal pressure
  reaches its floor before \(t=2\), and is at least 0.64 once steady.
- The full run is too slow for the default test suite and is not part of it.
- Solver code changes, so `uv run pytest` must show that the ADR 0005 and
  ADR 0011 verification cases still pass.

## References

- ADR 0007, ADR 0010, ADR 0011, ADR 0012, ADR 0017, ADR 0019.
