"""Unit tests for the oblique shock case setup (ADR 0011) and exact-state
boundaries in the solver (ADR 0012)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cfd_demo.boundary import EXACT_STATE, FIXED_STATE, SLIP_WALL, ExactState, FixedState, SlipWall
from cfd_demo.cases import (
    OBLIQUE_GAMMA,
    maximum_deflection_angle,
    oblique_shock,
    oblique_shock_final_time,
    oblique_shock_solution,
)
from cfd_demo.euler import primitive_to_conserved
from cfd_demo.limiting import ghost_averages
from cfd_demo.mesh import sheared_rectangle_mesh
from cfd_demo.solver import EulerSolver, SolverConfig

GAMMA = OBLIQUE_GAMMA


def deflection(mach, shock_angle_degrees, gamma=GAMMA):
    """theta-beta-M relation in degrees, written independently of the case."""
    beta = math.radians(shock_angle_degrees)
    m_n2 = (mach * math.sin(beta)) ** 2
    return math.degrees(
        math.atan(2.0 / math.tan(beta) * (m_n2 - 1.0) / (mach * mach * (gamma + math.cos(2.0 * beta)) + 2.0))
    )


@pytest.mark.parametrize("mach, wall_angle", [(2.0, 10.0), (3.0, 20.0), (1.5, 5.0), (5.0, 30.0), (2.0, 22.9)])
def test_shock_angle_round_trip(mach, wall_angle):
    """The weak-shock angle reproduces the wall angle through theta-beta-M and
    lies between the Mach angle and the maximum-deflection angle."""
    exact = oblique_shock_solution(mach, wall_angle)
    assert deflection(mach, exact.shock_angle) == pytest.approx(wall_angle, abs=1e-10)
    assert math.degrees(math.asin(1.0 / mach)) < exact.shock_angle < 90.0


def test_known_values():
    """Tabulated weak-shock solutions (NACA Report 1135) and maximum
    deflections."""
    exact = oblique_shock_solution(2.0, 10.0)
    assert exact.shock_angle == pytest.approx(39.31, abs=0.01)
    rho2, u2, v2, p2 = exact.downstream
    assert rho2 == pytest.approx(1.4584, abs=1e-4)
    assert p2 / exact.upstream[3] == pytest.approx(1.7066, abs=1e-4)
    mach2 = math.hypot(u2, v2) / math.sqrt(GAMMA * p2 / rho2)
    assert mach2 == pytest.approx(1.6405, abs=1e-4)
    assert maximum_deflection_angle(2.0) == pytest.approx(22.97, abs=0.01)
    assert maximum_deflection_angle(3.0) == pytest.approx(34.07, abs=0.01)


def test_small_wall_angle_gives_a_mach_wave():
    exact = oblique_shock_solution(2.0, 1e-6)
    assert exact.shock_angle == pytest.approx(30.0, abs=1e-5)
    assert exact.downstream == pytest.approx(exact.upstream, abs=1e-6)


def test_maximum_deflection_is_the_maximum():
    mach = 2.5
    theta_max = maximum_deflection_angle(mach)
    beta = oblique_shock_solution(mach, theta_max - 1e-9).shock_angle
    angles = np.linspace(math.degrees(math.asin(1.0 / mach)) + 1e-6, 89.999, 20001)
    sampled = max(deflection(mach, b) for b in angles)
    assert theta_max == pytest.approx(sampled, abs=1e-6)
    assert deflection(mach, beta) == pytest.approx(theta_max, abs=1e-6)


@pytest.mark.parametrize("mach, wall_angle", [(2.0, 10.0), (3.0, 20.0)])
def test_post_shock_state_satisfies_the_jump_conditions(mach, wall_angle):
    """Rankine-Hugoniot conditions across the shock line, and post-shock flow
    parallel to the wall."""
    exact = oblique_shock_solution(mach, wall_angle)
    beta = math.radians(exact.shock_angle)
    normal = np.array([math.sin(beta), -math.cos(beta)])
    tangent = np.array([math.cos(beta), math.sin(beta)])

    def normal_fluxes(state):
        rho, u, v, p = state
        velocity = np.array([u, v])
        w, t = velocity @ normal, velocity @ tangent
        enthalpy = GAMMA / (GAMMA - 1.0) * p / rho + 0.5 * (u * u + v * v)
        return np.array([rho * w, rho * w * w + p, rho * w * t, rho * w * enthalpy])

    assert normal_fluxes(exact.downstream) == pytest.approx(normal_fluxes(exact.upstream), rel=1e-13)
    _, u2, v2, _ = exact.downstream
    assert math.atan2(v2, u2) == pytest.approx(math.radians(wall_angle), abs=1e-13)
    assert exact.upstream == (1.0, mach, 0.0, 1.0 / GAMMA)


def test_exact_state_sides():
    exact = oblique_shock_solution(2.0, 10.0)
    x = np.array([0.5, 0.5, 0.5])
    y = np.array([0.5 * exact.wall_slope, 0.5 * exact.shock_slope - 1e-9, 0.9])
    primitive = exact.primitive_at(x, y)
    assert np.array_equal(primitive[0], exact.downstream)
    assert np.array_equal(primitive[1], exact.downstream)
    assert np.array_equal(primitive[2], exact.upstream)
    conserved = exact.state_at(x, y)
    assert np.allclose(conserved, np.asarray(primitive_to_conserved(*np.moveaxis(primitive, -1, 0), GAMMA)))


@pytest.mark.parametrize(
    "mach, wall_angle",
    [(1.0, 5.0), (0.8, 5.0), (math.nan, 5.0), (2.0, 0.0), (2.0, -5.0), (2.0, 23.0), (2.0, math.inf)],
)
def test_invalid_parameters_are_rejected(mach, wall_angle):
    with pytest.raises(ValueError):
        oblique_shock_solution(mach, wall_angle)


def test_case_setup():
    """ADR 0011 case: sheared mesh, boundary conditions, and upstream initial
    state."""
    case = oblique_shock(2.0, 10.0, 4, 3, flux="rusanov", limiter="minmod")
    solver = case.solver
    mesh = solver.mesh
    slope = math.tan(math.radians(10.0))
    assert mesh.num_elements == 2 * 4 * 3
    assert np.allclose(mesh.vertices[:, 1].min(), 0.0) and mesh.vertices[:, 0].max() == 1.0
    on_wall = mesh.vertices[np.unique(mesh.boundary_edges["bottom"])]
    assert np.allclose(on_wall[:, 1], slope * on_wall[:, 0])
    on_top = mesh.vertices[np.unique(mesh.boundary_edges["top"])]
    assert np.allclose(on_top[:, 1], slope * on_top[:, 0] + 1.0)

    conditions = solver.boundary_conditions
    assert isinstance(conditions["left"], FixedState)
    assert isinstance(conditions["bottom"], SlipWall)
    assert isinstance(conditions["top"], ExactState) and isinstance(conditions["right"], ExactState)
    assert conditions["left"].state == pytest.approx(tuple(case.exact.state_at(0.0, 0.5)))
    kinds = {
        tag: set(np.asarray(solver.limiter_operators.neighbor_kind).T[solver.connectivity.face_tag == index])
        for index, tag in enumerate(solver.connectivity.boundary_tags)
    }
    assert kinds == {"left": {FIXED_STATE}, "bottom": {SLIP_WALL}, "top": {EXACT_STATE}, "right": {EXACT_STATE}}

    assert np.allclose(case.initial_state, case.exact.state_at(0.0, 0.5))
    assert case.final_time == pytest.approx(oblique_shock_final_time(case.exact))
    assert oblique_shock(2.0, 10.0, 2, 2, flux="roe", limiter="mc", final_time=0.3).final_time == 0.3


def test_final_time_scales_with_the_slowest_signal():
    """The default end time is a fixed number of crossings of the slowest
    downstream signal, u - c of the post-shock flow (ADR 0011)."""
    weak = oblique_shock_solution(2.0, 10.0)
    strong = oblique_shock_solution(3.0, 20.0)
    assert oblique_shock_final_time(weak) > oblique_shock_final_time(strong) > 0.0
    near_detachment = oblique_shock_solution(2.0, 22.9)
    with pytest.raises(ValueError, match="final_time"):
        oblique_shock_final_time(near_detachment)


def test_wall_parallel_uniform_flow_is_steady():
    """A uniform flow parallel to the inclined wall is an exact solution: the
    slip wall, exact far field, and inflow add no residual (ADRs 0007, 0012)."""
    angle = math.radians(15.0)
    primitive = (1.1, 1.8 * math.cos(angle), 1.8 * math.sin(angle), 0.8)
    conserved = np.asarray(primitive_to_conserved(*primitive, GAMMA))

    def state_at(x, y):
        return np.broadcast_to(conserved, np.shape(x) + (4,))

    mesh = sheared_rectangle_mesh(5, 4, slope=math.tan(angle))
    conditions = {
        "left": FixedState(tuple(conserved)),
        "bottom": SlipWall(),
        "top": ExactState(state_at),
        "right": ExactState(state_at),
    }
    solver = EulerSolver(mesh, conditions, SolverConfig("rusanov", "minmod", GAMMA))
    q = np.broadcast_to(conserved, solver.state_shape).copy()
    rhs, _ = solver.rhs(q)
    assert np.abs(rhs).max() < 1e-11
    assert np.abs(solver.limit(q) - q).max() < 1e-13


def test_constant_exact_state_matches_fixed_state():
    """A constant ExactState gives the same operator and limiter as FixedState."""
    conserved = np.asarray(primitive_to_conserved(1.0, 0.6, -0.2, 0.9, GAMMA))
    mesh = sheared_rectangle_mesh(4, 3, slope=0.2)
    config = SolverConfig("hllc", "minmod", GAMMA)
    tags = ("left", "right", "top", "bottom")
    exact_state = ExactState(lambda x, y: np.broadcast_to(conserved, np.shape(x) + (4,)))
    fixed = EulerSolver(mesh, {tag: FixedState(tuple(conserved)) for tag in tags}, config)
    exact = EulerSolver(mesh, {tag: exact_state for tag in tags}, config)
    rng = np.random.default_rng(1)
    q = np.broadcast_to(conserved, fixed.state_shape) * (1.0 + 0.05 * rng.standard_normal(fixed.state_shape))
    rhs_fixed, flux_fixed = fixed.rhs(q)
    rhs_exact, flux_exact = exact.rhs(q)
    assert np.array_equal(rhs_fixed, rhs_exact)
    assert np.array_equal(flux_fixed, flux_exact)
    assert np.array_equal(fixed.limit(q), exact.limit(q))


def test_exact_state_ghost_average_uses_face_weights():
    """ADR 0012: the limiter ghost cell of an exact-state face is the
    weighted face average of its node states; fixed faces keep their state."""
    weights = np.array([[1.0, 4.0, 1.0]] * 3)
    states = np.zeros((1, 3, 3, 4))
    states[0, 0, :, 0] = [1.0, 2.0, 7.0]
    states[0, 1, :, 0] = [5.0, 5.0, 5.0]
    kind = np.array([[EXACT_STATE, FIXED_STATE, SLIP_WALL]])
    ghost = ghost_averages(kind, states, weights)
    assert ghost[0, 0, 0] == pytest.approx((1.0 + 8.0 + 7.0) / 6.0)
    assert ghost[0, 1, 0] == 5.0
