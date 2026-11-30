"""ADR 0011 verification: the steady oblique shock on an inclined wall.

Runs the baseline numerics (`rusanov` with `minmod`) for the baseline pair
(M1, theta) = (2.0, 10 deg) at n = 16 and n = 32, and for the stronger shock
(3.0, 20 deg) at n = 32, and applies the seven ADR 0011 acceptance checks.
Each run is split at 0.8 T so that the steadiness of the last fifth can be
measured. The exact reference and all diagnostics are independent NumPy test
code (ADR 0006).

The runs are shared by every test in this module through a session fixture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from cfd_demo import oblique_shock
from cfd_demo.boundary import ExactState, FixedState, SlipWall
from cfd_demo.cases import OBLIQUE_GAMMA, OBLIQUE_HEIGHT, OBLIQUE_LENGTH

from . import diagnostics as dg
from .oblique_reference import ObliqueShockReference, oblique_shock_reference

pytestmark = pytest.mark.verification

# name: (mach, wall angle in degrees, cells per side)
RUNS = {
    "baseline coarse": (2.0, 10.0, 16),
    "baseline": (2.0, 10.0, 32),
    "strong": (3.0, 20.0, 32),
}
FLUX = "rusanov"
LIMITER = "minmod"
STEADY_FRACTION = 0.8

# ADR 0011 acceptance thresholds.
MAX_DENSITY_L1 = 0.03
MAX_SHOCK_ANGLE_ERROR = 1.0  # degrees
MAX_CORE_RELATIVE_ERROR = 0.01
MAX_CORE_DIRECTION_ERROR = 0.5  # degrees
MAX_CONSERVATION_DEFECT = 1e-8
MAX_STEADY_CHANGE = 0.003
SHOCK_STATIONS = np.linspace(0.3, 0.9, 13)
CORE_SHOCK_DISTANCE = 0.1
CORE_X_RANGE = (0.2, 0.9)
SCAN_POINTS = 4001


@dataclass(frozen=True, eq=False)
class ObliqueRun:
    """A completed two-segment oblique shock run with its diagnostics."""

    n: int
    case: object
    exact: ObliqueShockReference
    segments: tuple
    initial_integral: np.ndarray
    final_integral: np.ndarray
    l1_errors: dict[str, float]
    steady_change: float
    shock_points: np.ndarray
    shock_angle: float
    core_density: float
    core_pressure: float
    core_direction: float

    @property
    def final_state(self) -> np.ndarray:
        return self.segments[-1].state

    @property
    def conservation_defect(self) -> np.ndarray:
        boundary = sum(segment.boundary_flux_integral for segment in self.segments)
        return self.final_integral - self.initial_integral + boundary


def _shock_points(coefficients, mesh, exact: ObliqueShockReference, degree: int) -> np.ndarray:
    """ADR 0011 check 3: on each station, scan down from the top boundary to
    the first point where the density reaches the mean of both sides."""
    threshold = 0.5 * (exact.upstream[0] + exact.downstream[0])
    wall_slope = math.tan(exact.wall_angle)
    points = []
    for x in SHOCK_STATIONS:
        y = np.linspace(x * wall_slope + OBLIQUE_HEIGHT, x * wall_slope, SCAN_POINTS)
        rho = dg.sample_vertical_line(coefficients, mesh, x, y, degree)[:, 0]
        index = int(np.argmax(rho >= threshold))
        assert rho[index] >= threshold and index > 0, f"no shock found at x = {x}"
        fraction = (threshold - rho[index - 1]) / (rho[index] - rho[index - 1])
        points.append((x, y[index - 1] + fraction * (y[index] - y[index - 1])))
    return np.array(points)


def _analyse(mach: float, wall_angle: float, n: int) -> ObliqueRun:
    case = oblique_shock(mach, wall_angle, n, n, flux=FLUX, limiter=LIMITER)
    solver = case.solver
    reference = solver.reference
    exact = oblique_shock_reference(mach, wall_angle, OBLIQUE_GAMMA)

    first = solver.run(case.initial_state, STEADY_FRACTION * case.final_time)
    second = solver.run(first.state, case.final_time - STEADY_FRACTION * case.final_time)

    beta = exact.shock_angle
    shock_line = (math.sin(beta), -math.cos(beta), 0.0)
    core_line = (math.sin(beta), -math.cos(beta), CORE_SHOCK_DISTANCE)
    quadrature = dg.build_quadrature(solver.mesh, CORE_X_RANGE, lines=[shock_line, core_line])
    coefficients = dg.nodal_coefficients(second.state, reference.r, reference.s, reference.degree)
    rho, u, v, p = dg.to_primitive(dg.evaluate_state(coefficients, quadrature, reference.degree), OBLIQUE_GAMMA)
    exact_rho, exact_u, exact_v, exact_p = exact.sample(quadrature.x, quadrature.y)
    errors = dg.l1_errors(
        {"density": rho, "pressure": p, "x velocity": u, "y velocity": v},
        {"density": exact_rho, "pressure": exact_p, "x velocity": exact_u, "y velocity": exact_v},
        quadrature,
    )

    previous = dg.nodal_coefficients(first.state, reference.r, reference.s, reference.degree)
    change = dg.evaluate_state(coefficients - previous, quadrature, reference.degree)[..., 0]
    steady_change = float(np.sum(quadrature.weight * np.abs(change)) / quadrature.area)

    core = (
        (exact.shock_distance(quadrature.x, quadrature.y) >= CORE_SHOCK_DISTANCE)
        & (quadrature.x >= CORE_X_RANGE[0])
        & (quadrature.x <= CORE_X_RANGE[1])
    )
    core_weight = np.where(core, quadrature.weight, 0.0)

    def core_mean(values):
        return float(np.sum(core_weight * values) / np.sum(core_weight))

    shock_points = _shock_points(coefficients, solver.mesh, exact, reference.degree)
    slope = np.polyfit(shock_points[:, 0], shock_points[:, 1], 1)[0]
    return ObliqueRun(
        n=n,
        case=case,
        exact=exact,
        segments=(first, second),
        initial_integral=solver.integrate(case.initial_state),
        final_integral=solver.integrate(second.state),
        l1_errors=errors,
        steady_change=steady_change,
        shock_points=shock_points,
        shock_angle=math.degrees(math.atan(slope)),
        core_density=core_mean(rho),
        core_pressure=core_mean(p),
        core_direction=math.degrees(math.atan2(core_mean(v), core_mean(u))),
    )


@pytest.fixture(scope="session")
def oblique_runs(report) -> dict[str, ObliqueRun]:
    """Run every ADR 0011 configuration once and report the diagnostics."""
    runs = {name: _analyse(*parameters) for name, parameters in RUNS.items()}
    report(f"ADR 0011 oblique shock, flux {FLUX!r}, limiter {LIMITER!r}")
    for name, run in runs.items():
        exact = run.exact
        rho2, _, _, p2 = exact.downstream
        steps = sum(segment.steps for segment in run.segments)
        rejected = sum(segment.rejected_steps for segment in run.segments)
        troubled = max(segment.max_troubled_cells for segment in run.segments)
        wall_time = sum(segment.wall_time for segment in run.segments)
        errors = ", ".join(f"{field} {value:.3e}" for field, value in run.l1_errors.items())
        report(
            f"  {name}: M1 {exact.mach}, wall {math.degrees(exact.wall_angle):.1f} deg,"
            f" {run.n}x{run.n} ({run.case.solver.mesh.num_elements} elements), T = {run.case.final_time:.4f}"
        )
        report(f"    L1 errors: {errors}")
        report(
            f"    shock angle {run.shock_angle:.3f} deg (exact {math.degrees(exact.shock_angle):.3f}),"
            f" L1 density change over last {1.0 - STEADY_FRACTION:.0%} of T {run.steady_change:.2e}"
        )
        report(
            f"    core density {run.core_density:.5f} (exact {rho2:.5f}),"
            f" pressure {run.core_pressure:.5f} (exact {p2:.5f}),"
            f" direction {run.core_direction:.3f} deg (exact {math.degrees(exact.wall_angle):.3f})"
        )
        report(
            f"    steps {steps}, rejected {rejected}, max troubled cells {troubled},"
            f" wall time {wall_time:.1f} s, final time {sum(segment.time for segment in run.segments):.4f}"
        )
        report(
            f"    min density {min(s.min_density for s in run.segments):.3e},"
            f" min pressure {min(s.min_pressure for s in run.segments):.3e},"
            f" max conservation defect {np.abs(run.conservation_defect).max():.3e}"
        )
    return runs


def test_case_reference_matches_independent_reference():
    """The case setup's relations agree with the independent test reference
    (ADR 0006)."""
    for mach, wall_angle, _ in RUNS.values():
        case = oblique_shock(mach, wall_angle, 2, 2, flux=FLUX, limiter=LIMITER).exact
        exact = oblique_shock_reference(mach, wall_angle, OBLIQUE_GAMMA)
        assert math.radians(case.shock_angle) == pytest.approx(exact.shock_angle, abs=1e-12)
        assert case.upstream == pytest.approx(exact.upstream, rel=1e-13)
        assert case.downstream == pytest.approx(exact.downstream, rel=1e-12)


def test_case_matches_adr_0011_setup(oblique_runs):
    """The runs use the discretization and boundaries ADR 0011 prescribes."""
    for (mach, wall_angle, n), run in zip(RUNS.values(), oblique_runs.values()):
        solver = run.case.solver
        mesh = solver.mesh
        assert mesh.num_elements == 2 * n * n
        assert solver.reference.degree == 4
        assert solver.config.flux == FLUX and solver.config.limiter == LIMITER
        assert solver.config.gamma == OBLIQUE_GAMMA
        assert run.final_state.dtype == np.float64
        assert run.segments[-1].time == pytest.approx(run.case.final_time - run.segments[0].time, abs=1e-14)

        slope = math.tan(math.radians(wall_angle))
        x, y = mesh.vertices.T
        assert x.min() == 0.0 and x.max() == OBLIQUE_LENGTH
        assert np.allclose(y.min(), 0.0) and np.all(y >= slope * x - 1e-14)
        assert np.all(y <= slope * x + OBLIQUE_HEIGHT + 1e-14)

        conditions = solver.boundary_conditions
        assert isinstance(conditions["left"], FixedState)
        assert isinstance(conditions["bottom"], SlipWall)
        assert isinstance(conditions["top"], ExactState) and isinstance(conditions["right"], ExactState)
        rho1, u1, v1, p1 = run.exact.upstream
        upstream = np.array([rho1, rho1 * u1, rho1 * v1, p1 / (OBLIQUE_GAMMA - 1.0) + 0.5 * rho1 * u1 * u1])
        assert np.allclose(conditions["left"].state, upstream, rtol=1e-14)
        assert np.allclose(run.case.initial_state, upstream, rtol=1e-14)


@pytest.mark.parametrize("name", list(RUNS))
def test_density_and_pressure_stay_positive(oblique_runs, name):
    """ADR 0011 check 1, at the nodes of the final state and of every limited
    Runge-Kutta stage."""
    run = oblique_runs[name]
    assert np.isfinite(run.final_state).all()
    rho, _, _, p = dg.to_primitive(run.final_state, OBLIQUE_GAMMA)
    assert rho.min() > 0.0 and p.min() > 0.0
    for segment in run.segments:
        assert segment.min_density > 0.0 and segment.min_pressure > 0.0


@pytest.mark.parametrize("name", list(RUNS))
def test_density_error(oblique_runs, name):
    """ADR 0011 check 2, integrated with elements split along the shock."""
    run = oblique_runs[name]
    assert run.l1_errors["density"] <= MAX_DENSITY_L1


@pytest.mark.parametrize("name", list(RUNS))
def test_shock_angle(oblique_runs, name):
    """ADR 0011 check 3."""
    run = oblique_runs[name]
    error = abs(run.shock_angle - math.degrees(run.exact.shock_angle))
    assert error <= MAX_SHOCK_ANGLE_ERROR, f"shock angle {run.shock_angle:.3f} deg, error {error:.3f} deg"


@pytest.mark.parametrize("name", list(RUNS))
def test_post_shock_core_state(oblique_runs, name):
    """ADR 0011 check 4: mean density, pressure, and flow direction in the
    post-shock core."""
    run = oblique_runs[name]
    rho2, _, _, p2 = run.exact.downstream
    assert abs(run.core_density / rho2 - 1.0) <= MAX_CORE_RELATIVE_ERROR
    assert abs(run.core_pressure / p2 - 1.0) <= MAX_CORE_RELATIVE_ERROR
    assert abs(run.core_direction - math.degrees(run.exact.wall_angle)) <= MAX_CORE_DIRECTION_ERROR


@pytest.mark.parametrize("name", list(RUNS))
def test_conservation_against_boundary_fluxes(oblique_runs, name):
    """ADR 0011 check 5: the change of the domain integrals balances the
    time-integrated boundary fluxes of inflow, far field, and wall pressure."""
    run = oblique_runs[name]
    defect = run.conservation_defect
    assert np.abs(defect).max() <= MAX_CONSERVATION_DEFECT, f"conservation defect {defect}"
    # The shock forms by compressing the inflow, so the domain gains mass and
    # the net boundary fluxes are not trivially zero.
    assert run.final_integral[0] - run.initial_integral[0] > 0.1
    assert all(segment.rejected_steps == 0 for segment in run.segments)


def test_errors_decrease_under_refinement(oblique_runs):
    """ADR 0011 check 6, for the baseline pair."""
    coarse = oblique_runs["baseline coarse"].l1_errors["density"]
    fine = oblique_runs["baseline"].l1_errors["density"]
    assert fine < coarse, f"fine density L1 {fine:.3e} is not below coarse {coarse:.3e}"
    for run in oblique_runs.values():
        assert set(run.l1_errors) == {"density", "pressure", "x velocity", "y velocity"}
        assert all(np.isfinite(value) for value in run.l1_errors.values())


@pytest.mark.parametrize("name", list(RUNS))
def test_solution_is_steady(oblique_runs, name):
    """ADR 0011 check 7: the density changes little over the last fifth of
    the run."""
    run = oblique_runs[name]
    assert run.steady_change <= MAX_STEADY_CHANGE
