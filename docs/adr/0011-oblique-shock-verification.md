# ADR 0011: Verify the solver with a steady oblique shock on an inclined wall

- Status: Accepted
- Date: 2026-11-02
- Approval: User, 2026-11-29

## Context

ADR 0005 provides a stationary Sod problem with reservoir ends, and states that
a separate throughflow test is needed to verify physical inflow and outflow
operation. A supersonic inflow over a compression corner is such a test: the
flow enters supersonically, is turned by an inclined slip wall, and a steady
attached oblique shock forms with an analytic post-shock state. The case
must be parameterized by inflow Mach number \(M_1\) and wall slope angle
\(\theta\).

The solver already applies slip-wall mirror states using the face normal
(`cfd_demo/dg.py`, `mirror_state`), so an inclined wall needs no change to the
DG operator. The other requirements depend on ADR 0007 and ADR 0012 (mesh
geometry and far-field boundaries), which this ADR does not decide.

## Decision

Use the following dimensionless, steady verification case.

- **Equations and gas:** Same as ADR 0005: calorically perfect gas with
  \(\gamma=1.4\), no source terms.
- **Parameters:** Inflow Mach number \(M_1>1\) and wall slope angle
  \(\theta\). The configuration accepts only the attached weak-shock regime,
  \(0<\theta<\theta_{\max}(M_1)\), where \(\theta_{\max}\) is the maximum
  deflection for an attached shock. Other inputs raise `ValueError`.
- **Upstream state:** \((\rho,u,v,p)=(1,\,M_1,\,0,\,1/\gamma)\), so the sound
  speed is 1 and \(u=M_1\). Inflow is parallel to the \(x\)-axis.
- **Exact reference:** The standard \(\theta\)-\(\beta\)-\(M\) relation with
  \(\beta\) the weak-shock angle. The post-shock state is uniform, moves
  parallel to the wall, and is obtained from the normal-shock jump relations
  applied to the normal Mach number \(M_1\sin\beta\). The shock is the line
  \(y=x\tan\beta\) from the corner at the origin. The exact solution is
  piecewise constant on either side of this line.
- **Domain:** Region \(0\le x\le L\), \(x\tan\theta\le y\le x\tan\theta+H\),
  with the wall on the lower boundary \(y=x\tan\theta\) and the corner at the
  origin, and \(L=H=1\). The steady solution has no length scale, so only the
  resolution relative to the domain matters. Geometry and tags are defined by
  ADR 0012.
- **Mesh:** The ADR 0012 sheared rectangle generator with \(n\times n\)
  cells, each split into two triangles. The baseline uses \(n=32\) (2048
  triangles), and the refinement comparison uses \(n=16\). Measured on the
  two-core development machine, \(n=32\) costs about 60 s of wall time per
  unit of simulated time and \(n=64\) about nine times more, which is too
  slow for the default test suite.
- **Boundary conditions:**
  - Left (\(x=0\), supersonic inflow): `FixedState` with the upstream state.
  - Bottom (wall): `SlipWall`, using the inclined face normal.
  - Top and right (far field): exact-solution exterior states from ADR 0012.
- **Initial condition:** Upstream state everywhere. Run to a final time
  \(T\), chosen from a pilot run and recorded in the case setup, at which
  the interior is steady to the check 7 tolerance.
- **Baseline numerics:** Rusanov interface flux with `minmod`, as in ADR 0005.
  Other fluxes and limiters are comparison options only.
- **Acceptance checks.** The thresholds are proposed and must be confirmed
  against a pilot run:
  1. Density and pressure remain finite and strictly positive at all solution
     nodes and in every limited Runge–Kutta stage.
  2. The domain-averaged \(L^1\) density error relative to the exact solution
     is at most 0.03 at \(n=32\). Integrate as in ADR 0005, splitting elements
     along the exact shock line.
  3. Shock angle: on vertical lines \(x=x_k\) evenly spaced in
     \([0.3,0.9]\), scan downward from the top boundary and record the first
     \(y\) where the numerical density reaches \((\rho_1+\rho_2)/2\). A
     least-squares line through these points has an angle within 1° of
     \(\beta\).
  4. Post-shock state: over the core of the post-shock region (between the
     wall and the shock, at least 0.1 from the exact shock line, with
     \(0.2\le x\le0.9\)), the mean density and pressure are within 1% of the
     exact values, and the mean flow direction is within 0.5° of \(\theta\).
  5. Conservation of mass, both momenta, and energy, measured as the net
     change in the domain integral plus the time-integrated boundary fluxes
     including wall pressure, at most \(10^{-8}\) per component.
  6. Refinement: the \(L^1\) density error at \(n=32\) is lower than at
     \(n=16\).
  7. Steadiness: the domain-averaged \(L^1\) density change between
     \(t=0.8T\) and \(T\) is at most 0.003, one tenth of the check 2 target.

  Report the \(L^1\) errors of density, pressure, and both velocity
  components, the measured shock angle, and the post-shock core means.
- **Test plan:** Add a `verification`-marked test with the baseline
  \((M_1,\theta)=(2.0,\,10^\circ)\) at \(n=16\) and \(n=32\), and the stronger
  shock \((3.0,\,20^\circ)\) at \(n=32\). Both pairs must pass checks 1–5 and
  7. Check 6 applies to the baseline. Implement the exact reference
  independently in test code (ADR 0006). Add unit tests for the exact relation
  (round-trip \(\theta\to\beta\to\theta\), small-\(\theta\) limit
  \(\beta\to\arcsin(1/M_1)\), \(\theta_{\max}\)) and for input validation.

## Alternatives considered

- **Supersonic extrapolation at the far field:** Simple, and the local
  velocity is supersonic in the upstream region. Not used as the default
  because the post-shock normal Mach number can be subsonic, which makes
  extrapolation ill-posed and introduces reflections at the far boundary.
- **Constant `FixedState` at the far field:** Only valid where the state is
  uniform. The shock crosses the top and right boundaries, so a single state
  is wrong.
- **Shock reflection (symmetric top wall):** Avoids far-field conditions, but
  it is a different problem with an interior reflected shock and a different
  reference solution.
- **Steady-state solver without time stepping:** Not part of the accepted
  architecture (ADR 0009 uses SSP-RK3).
- **Initialize with the exact solution:** Reaches a steady state sooner, but
  the shock is then imposed rather than formed by the wall.
- **Finer baseline mesh (\(n=64\)):** Sharper shock, but about nine times
  the cost of \(n=32\), adding many minutes to every full test run.

## Consequences

- The oblique case is the first verification with nonzero inflow and wall
  slope. It checks the boundary treatment, the inclined slip wall, and the
  shock-capturing machinery on a non-axis-aligned shock.
- The exact solution depends on \((M_1,\theta)\), so the reference must be
  implemented and tested independently of the solver.
- Targets are proposed, not validated. If the approved method misses them,
  the review follows ADR 0001's process before the targets are changed.
- Dependencies: ADR 0012 must be approved before implementation.

## References

- Anderson, J. D., *Modern Compressible Flow*, theta-beta-M relation and
  oblique shock jump conditions.
