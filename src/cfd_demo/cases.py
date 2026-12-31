"""Case setups: the verification cases of ADRs 0005 and 0011, and the ramp
channel of ADR 0020."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .boundary import ExactState, FixedState, PressureOutlet, SlipWall
from .mesh import ramp_channel_mesh, rectangle_mesh, sheared_rectangle_mesh
from .refinement import refine_by_element_gradient
from .solver import EulerSolver, RunResult, SolverConfig
from .time_integration import DEFAULT_CFL

# Two-dimensional Sod shock tube (ADR 0005).
SOD_GAMMA = 1.4
SOD_LEFT = (1.0, 0.0, 0.0, 1.0)  # (rho, u, v, p) for x < 0.5
SOD_RIGHT = (0.125, 0.0, 0.0, 0.1)  # (rho, u, v, p) for x > 0.5
SOD_DISCONTINUITY = 0.5
SOD_X_RANGE = (0.0, 1.0)
SOD_Y_RANGE = (0.0, 0.1)
SOD_FINAL_TIME = 0.2


@dataclass(frozen=True, eq=False)
class SodShockTube:
    solver: EulerSolver
    initial_state: np.ndarray
    final_time: float


def sod_shock_tube(nx: int = 200, ny: int = 20, *, flux: str, limiter: str, cfl: float = DEFAULT_CFL) -> SodShockTube:
    """The ADR 0005 Sod shock tube on ``nx * ny`` rectangles split into
    triangles, with slip walls at the top and bottom and the initial left and
    right states as fixed exterior states at the ends."""
    mesh = rectangle_mesh(nx, ny, SOD_X_RANGE, SOD_Y_RANGE)
    left = FixedState.from_primitive(*SOD_LEFT, gamma=SOD_GAMMA)
    right = FixedState.from_primitive(*SOD_RIGHT, gamma=SOD_GAMMA)
    boundary_conditions = {"left": left, "right": right, "bottom": SlipWall(), "top": SlipWall()}
    config = SolverConfig(flux=flux, limiter=limiter, gamma=SOD_GAMMA, cfl=cfl)
    solver = EulerSolver(mesh, boundary_conditions, config)
    on_left = solver.geometry.centroid[:, 0] < SOD_DISCONTINUITY
    element_state = np.where(on_left[:, None], np.array(left.state), np.array(right.state))
    initial_state = np.broadcast_to(element_state[None], solver.state_shape).copy()
    return SodShockTube(solver=solver, initial_state=initial_state, final_time=SOD_FINAL_TIME)


# Steady oblique shock on an inclined wall (ADR 0011).
OBLIQUE_GAMMA = 1.4
OBLIQUE_LENGTH = 1.0
OBLIQUE_HEIGHT = 1.0
OBLIQUE_CROSSINGS = 4.0 / 3.0  # end time in slowest-signal crossings, from the pilot runs
_BISECTION_STEPS = 200


def _deflection_angle(shock_angle: float, mach: float, gamma: float) -> float:
    """Flow deflection (radians) of the theta-beta-M relation."""
    normal_mach_squared = (mach * math.sin(shock_angle)) ** 2
    numerator = 2.0 * (normal_mach_squared - 1.0) / math.tan(shock_angle)
    return math.atan(numerator / (mach * mach * (gamma + math.cos(2.0 * shock_angle)) + 2.0))


def _maximum_deflection_shock_angle(mach: float, gamma: float) -> float:
    """Shock angle (radians) of the maximum deflection, in closed form."""
    m2 = mach * mach
    root = math.sqrt((gamma + 1.0) * ((gamma + 1.0) * m2 * m2 + 8.0 * (gamma - 1.0) * m2 + 16.0))
    return math.asin(math.sqrt(((gamma + 1.0) * m2 - 4.0 + root) / (4.0 * gamma * m2)))


def _check_flow_parameters(mach: float, gamma: float) -> None:
    if not (math.isfinite(mach) and mach > 1.0):
        raise ValueError(f"The inflow Mach number must be finite and greater than one, got {mach}.")
    if not (math.isfinite(gamma) and gamma > 1.0):
        raise ValueError(f"gamma must be finite and greater than one, got {gamma}.")


def maximum_deflection_angle(mach: float, gamma: float = OBLIQUE_GAMMA) -> float:
    """Largest wall angle in degrees with an attached oblique shock."""
    _check_flow_parameters(mach, gamma)
    beta = _maximum_deflection_shock_angle(mach, gamma)
    return math.degrees(_deflection_angle(beta, mach, gamma))


@dataclass(frozen=True)
class ObliqueShock:
    """Exact steady weak oblique shock from a wall corner at the origin (ADR 0011).

    Upstream of the shock line ``y = x tan(shock_angle)`` the flow is uniform
    along x; between the shock and the wall ``y = x tan(wall_angle)`` it is
    uniform and parallel to the wall. Angles are in degrees; states are
    primitive ``(rho, u, v, p)``.
    """

    mach: float
    wall_angle: float
    shock_angle: float
    gamma: float
    upstream: tuple[float, float, float, float]
    downstream: tuple[float, float, float, float]

    @property
    def wall_slope(self) -> float:
        return math.tan(math.radians(self.wall_angle))

    @property
    def shock_slope(self) -> float:
        return math.tan(math.radians(self.shock_angle))

    def primitive_at(self, x, y) -> np.ndarray:
        """Exact primitive state at the points ``(x, y)``, shape ``x.shape + (4,)``.

        Points below the shock line are post-shock; points on it or above it
        are upstream.
        """
        x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        behind = (y < x * self.shock_slope)[..., None]
        return np.where(behind, np.array(self.downstream), np.array(self.upstream))

    def state_at(self, x, y) -> np.ndarray:
        """Exact conserved state at the points ``(x, y)``."""
        rho, u, v, p = np.moveaxis(self.primitive_at(x, y), -1, 0)
        energy = p / (self.gamma - 1.0) + 0.5 * rho * (u * u + v * v)
        return np.stack([rho, rho * u, rho * v, energy], axis=-1)


def oblique_shock_solution(mach: float, wall_angle: float, gamma: float = OBLIQUE_GAMMA) -> ObliqueShock:
    """Exact weak oblique shock for inflow Mach number ``mach`` and a wall
    inclined at ``wall_angle`` degrees (ADR 0011).

    The upstream state is ``(rho, u, v, p) = (1, mach, 0, 1/gamma)``, with unit
    sound speed. Only attached weak shocks, ``0 < wall_angle <
    maximum_deflection_angle(mach)``, are accepted.
    """
    _check_flow_parameters(mach, gamma)
    theta_max = maximum_deflection_angle(mach, gamma)
    if not (math.isfinite(wall_angle) and 0.0 < wall_angle < theta_max):
        raise ValueError(
            f"The wall angle must lie in (0, {theta_max:.4f}) degrees for an attached shock"
            f" at Mach {mach}, got {wall_angle}."
        )
    theta = math.radians(wall_angle)
    # The deflection increases monotonically from zero at the Mach angle to its
    # maximum, so bisection on that branch gives the weak-shock angle.
    low, high = math.asin(1.0 / mach), _maximum_deflection_shock_angle(mach, gamma)
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if _deflection_angle(middle, mach, gamma) < theta:
            low = middle
        else:
            high = middle
        if high - low <= 4.0 * math.ulp(high):
            break
    beta = 0.5 * (low + high)

    normal_mach_squared = (mach * math.sin(beta)) ** 2
    density_ratio = (gamma + 1.0) * normal_mach_squared / ((gamma - 1.0) * normal_mach_squared + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma / (gamma + 1.0) * (normal_mach_squared - 1.0)
    downstream_normal_mach_squared = (1.0 + 0.5 * (gamma - 1.0) * normal_mach_squared) / (
        gamma * normal_mach_squared - 0.5 * (gamma - 1.0)
    )
    downstream_mach = math.sqrt(downstream_normal_mach_squared) / math.sin(beta - theta)

    rho1, p1 = 1.0, 1.0 / gamma
    rho2, p2 = rho1 * density_ratio, p1 * pressure_ratio
    speed2 = downstream_mach * math.sqrt(gamma * p2 / rho2)
    return ObliqueShock(
        mach=float(mach),
        wall_angle=float(wall_angle),
        shock_angle=math.degrees(beta),
        gamma=float(gamma),
        upstream=(rho1, float(mach), 0.0, p1),
        downstream=(rho2, speed2 * math.cos(theta), speed2 * math.sin(theta), p2),
    )


def oblique_shock_final_time(exact: ObliqueShock) -> float:
    """Default end time of the ADR 0011 run.

    Start-up disturbances leave the domain at the slowest downstream signal
    speed ``u2 - c2`` along x. The pilot runs were steady after one crossing
    of the domain length at that speed; the end time allows
    ``OBLIQUE_CROSSINGS`` crossings so that the check 7 window of the last
    fifth is steady.

    Raises:
        ValueError: If ``u2 <= c2`` (close to shock detachment), where no
            default exists and ``final_time`` must be given explicitly.
    """
    rho2, u2, _, p2 = exact.downstream
    signal_speed = u2 - math.sqrt(exact.gamma * p2 / rho2)
    if signal_speed <= 0.0:
        raise ValueError(
            f"The post-shock x velocity does not exceed the sound speed at Mach {exact.mach} and wall"
            f" angle {exact.wall_angle} deg; pass final_time explicitly."
        )
    return OBLIQUE_CROSSINGS * OBLIQUE_LENGTH / signal_speed


@dataclass(frozen=True, eq=False)
class ObliqueShockCase:
    solver: EulerSolver
    initial_state: np.ndarray
    final_time: float
    exact: ObliqueShock


def oblique_shock(
    mach: float,
    wall_angle: float,
    nx: int = 32,
    ny: int = 32,
    *,
    flux: str,
    limiter: str,
    cfl: float = DEFAULT_CFL,
    final_time: float | None = None,
) -> ObliqueShockCase:
    """The ADR 0011 steady oblique shock: supersonic inflow at Mach ``mach``
    over a slip wall inclined at ``wall_angle`` degrees.

    The domain ``0 <= x <= 1``, ``x tan(wall_angle) <= y <= x tan(wall_angle) + 1``
    is meshed with ``nx * ny`` sheared cells (ADR 0012). The left boundary
    is a fixed supersonic inflow, the bottom is the inclined slip wall, and
    the top and right boundaries take exact exterior states. The flow starts
    from the upstream state everywhere.
    """
    exact = oblique_shock_solution(mach, wall_angle, OBLIQUE_GAMMA)
    mesh = sheared_rectangle_mesh(nx, ny, (0.0, OBLIQUE_LENGTH), (0.0, OBLIQUE_HEIGHT), exact.wall_slope)
    upstream = FixedState.from_primitive(*exact.upstream, gamma=OBLIQUE_GAMMA)
    far_field = ExactState(exact.state_at)
    boundary_conditions = {"left": upstream, "bottom": SlipWall(), "top": far_field, "right": far_field}
    config = SolverConfig(flux=flux, limiter=limiter, gamma=OBLIQUE_GAMMA, cfl=cfl)
    solver = EulerSolver(mesh, boundary_conditions, config)
    initial_state = np.broadcast_to(np.array(upstream.state), solver.state_shape).copy()
    if final_time is None:
        final_time = oblique_shock_final_time(exact)
    return ObliqueShockCase(solver=solver, initial_state=initial_state, final_time=final_time, exact=exact)


# Ramp channel with a shock reflected from the top wall and a subsonic outlet (ADR 0020).
RAMP_GAMMA = 1.4
RAMP_MACH = 2.0
RAMP_ANGLE = 10.0  # degrees
RAMP_LENGTH = 2.0
RAMP_CHANNEL_LENGTH = 4.0
RAMP_CHANNEL_HEIGHT = 1.0
# Outlet over inflow pressure: the inviscid value behind two oblique shocks and one normal shock.
RAMP_BACK_PRESSURE_RATIO = 4.93
# Initial state: inflow left of this position, a subsonic state at the outlet pressure beyond it.
RAMP_INITIAL_SHOCK = 2.8
RAMP_OUTLET_DENSITY = 2.9
RAMP_OUTLET_MACH = 0.75
RAMP_COARSE_TIME = 8.0
RAMP_REFINED_TIME = 2.0
RAMP_REFINEMENT_TOLERANCE = 0.1
RAMP_REFINEMENT_LEVELS = 2


@dataclass(frozen=True, eq=False)
class RampChannelCase:
    solver: EulerSolver
    initial_state: np.ndarray


@dataclass(frozen=True, eq=False)
class RampChannelLevel:
    """One grid level of :func:`run_ramp_channel`. ``result.time`` counts from
    the start of the level."""

    solver: EulerSolver
    result: RunResult


def ramp_channel(
    nx: int = 40,
    ny: int = 10,
    *,
    flux: str,
    limiter: str,
    back_pressure_ratio: float = RAMP_BACK_PRESSURE_RATIO,
    cfl: float = DEFAULT_CFL,
) -> RampChannelCase:
    """The ADR 0020 ramp channel on its coarse grid.

    Mach 2 flow enters on the left, the bottom wall rises at 10 degrees up to
    ``x = 2`` and is then horizontal, and the top wall is horizontal. The oblique
    shock from the ramp reflects off the top wall, and a terminal shock makes the
    outlet on the right subsonic.

    Args:
        nx, ny: Coarse grid cells, each split into two triangles. ``nx`` must be
            even, so that the ramp ends on a grid line.
        flux, limiter: ADR 0004 names, without defaults (ADR 0010).
        back_pressure_ratio: Outlet over inflow static pressure. It moves the
            terminal shock: too high a value pushes it out of the inlet
            (unstart), too low a value out of the outlet.
        cfl: CFL number (ADR 0009).
    """
    mesh = ramp_channel_mesh(
        nx,
        ny,
        length=RAMP_CHANNEL_LENGTH,
        height=RAMP_CHANNEL_HEIGHT,
        ramp_length=RAMP_LENGTH,
        slope=math.tan(math.radians(RAMP_ANGLE)),
    )
    inflow_pressure = 1.0 / RAMP_GAMMA
    outlet_pressure = back_pressure_ratio * inflow_pressure
    inflow = FixedState.from_primitive(1.0, RAMP_MACH, 0.0, inflow_pressure, gamma=RAMP_GAMMA)
    boundary_conditions = {
        "left": inflow,
        "bottom": SlipWall(),
        "top": SlipWall(),
        "right": PressureOutlet(outlet_pressure),
    }
    config = SolverConfig(flux=flux, limiter=limiter, gamma=RAMP_GAMMA, cfl=cfl)
    solver = EulerSolver(mesh, boundary_conditions, config)
    outlet_velocity = RAMP_OUTLET_MACH * math.sqrt(RAMP_GAMMA * outlet_pressure / RAMP_OUTLET_DENSITY)
    behind = FixedState.from_primitive(
        RAMP_OUTLET_DENSITY, outlet_velocity, 0.0, outlet_pressure, gamma=RAMP_GAMMA
    )
    on_inflow = solver.geometry.centroid[:, 0] < RAMP_INITIAL_SHOCK
    element_state = np.where(on_inflow[:, None], np.array(inflow.state), np.array(behind.state))
    initial_state = np.broadcast_to(element_state[None], solver.state_shape).copy()
    return RampChannelCase(solver=solver, initial_state=initial_state)


def run_ramp_channel(
    case: RampChannelCase,
    *,
    coarse_time: float = RAMP_COARSE_TIME,
    refined_time: float = RAMP_REFINED_TIME,
    tolerance: float = RAMP_REFINEMENT_TOLERANCE,
) -> tuple[RampChannelLevel, ...]:
    """Run the ramp channel on the coarse grid and two refined grids (ADR 0020).

    The coarse grid is solved for ``coarse_time``. Twice, the mesh is then
    refined with :func:`cfd_demo.refine_by_element_gradient` at ``tolerance``,
    and the transferred, limited solution is solved for ``refined_time``.

    Returns the three levels, coarsest first. The default run takes several
    minutes.
    """
    solver = case.solver
    levels = [RampChannelLevel(solver, solver.run(case.initial_state, coarse_time))]
    for _ in range(RAMP_REFINEMENT_LEVELS):
        refined = refine_by_element_gradient(solver.mesh, levels[-1].result.state, tolerance=tolerance)
        solver = EulerSolver(refined.mesh, solver.boundary_conditions, solver.config)
        levels.append(RampChannelLevel(solver, solver.run(solver.limit(refined.state), refined_time)))
    return tuple(levels)
