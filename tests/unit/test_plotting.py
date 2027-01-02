"""Unit tests for the plot functions (ADRs 0013, 0015, and 0021).

The oblique shock state is sampled from the exact solution at the solver's nodes,
so no solver run is needed.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cfd_demo.boundary import FixedState  # noqa: E402
from cfd_demo.cases import OBLIQUE_GAMMA, OBLIQUE_HEIGHT, OBLIQUE_LENGTH, oblique_shock, ramp_channel  # noqa: E402
from cfd_demo.euler import pressure  # noqa: E402
from cfd_demo.mesh import rectangle_mesh, sheared_rectangle_mesh  # noqa: E402
from cfd_demo.plotting import (  # noqa: E402
    PLOT_FIELDS,
    element_triangulation,
    plot_mesh,
    plot_oblique_shock,
    plot_solution,
)
from cfd_demo.refinement import refine_elements  # noqa: E402
from cfd_demo.solver import EulerSolver, SolverConfig  # noqa: E402

NX = NY = 8
DEGREE_FOUR_SUB_TRIANGLES = 16


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def case():
    return oblique_shock(2.0, 10.0, NX, NY, flux="rusanov", limiter="minmod")


@pytest.fixture(scope="module")
def exact_state(case):
    x, y = case.solver.node_coordinates()
    return case.exact.state_at(x, y)


def triangle_areas(triangulation):
    x, y = (coordinate[triangulation.triangles] for coordinate in (triangulation.x, triangulation.y))
    return 0.5 * np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))


def test_element_triangulation_tiles_each_element(case):
    """Every element has its own copy of the nodes and its sub-triangles tile it,
    so the plotted field can be discontinuous across faces."""
    solver = case.solver
    triangulation = element_triangulation(solver)
    num_nodes, num_elements = solver.state_shape[:2]
    assert len(triangulation.x) == num_nodes * num_elements
    assert len(triangulation.triangles) == DEGREE_FOUR_SUB_TRIANGLES * num_elements

    owner = triangulation.triangles // num_nodes
    assert np.all(owner == owner[:, :1])
    areas = triangle_areas(triangulation)
    assert np.all(areas > 0.0)
    assert areas.sum() == pytest.approx(OBLIQUE_LENGTH * OBLIQUE_HEIGHT, rel=1e-12)
    element_areas = np.bincount(owner[:, 0], weights=areas, minlength=num_elements)
    assert element_areas == pytest.approx(solver.geometry.area, rel=1e-12)


@pytest.mark.parametrize("field", PLOT_FIELDS)
def test_plotted_values_match_the_exact_field(case, exact_state, field):
    x, y = case.solver.node_coordinates()
    rho, u, v, p = np.moveaxis(case.exact.primitive_at(x, y), -1, 0)
    expected = {
        "density": rho,
        "pressure": p,
        "u": u,
        "v": v,
        "mach": np.hypot(u, v) / np.sqrt(OBLIQUE_GAMMA * p / rho),
    }[field]

    ax = plot_oblique_shock(case, exact_state, field)

    mesh_collection = ax.collections[0]
    assert np.asarray(mesh_collection.get_array()) == pytest.approx(expected.T.ravel(), rel=1e-12)
    assert ax.figure.axes[1].get_ylabel() != ""


def test_plot_shows_the_jump_across_the_shock(case, exact_state):
    ax = plot_oblique_shock(case, exact_state, "density")
    values = np.asarray(ax.collections[0].get_array())
    assert values.min() == pytest.approx(case.exact.upstream[0])
    assert values.max() == pytest.approx(case.exact.downstream[0])
    assert ax.get_aspect() == 1.0


@pytest.mark.parametrize("mach, wall_angle", [(2.0, 10.0), (1.2, 1.0)])
def test_exact_shock_line_is_clipped_to_the_domain(mach, wall_angle):
    """The shock leaves through the right boundary for M = 2 and through the top
    boundary for the nearly sonic case."""
    case = oblique_shock(mach, wall_angle, 4, 4, flux="rusanov", limiter="minmod")
    x, y = case.solver.node_coordinates()
    ax = plot_oblique_shock(case, case.exact.state_at(x, y))

    (line,) = [line for line in ax.lines if line.get_label() == "Exact shock"]
    (x0, x1), (y0, y1) = line.get_data()
    assert (x0, y0) == (0.0, 0.0)
    assert y1 == pytest.approx(x1 * case.exact.shock_slope)
    on_right = x1 == pytest.approx(OBLIQUE_LENGTH)
    on_top = y1 - x1 * case.exact.wall_slope == pytest.approx(OBLIQUE_HEIGHT)
    assert on_right != on_top
    assert 0.0 < x1 <= OBLIQUE_LENGTH


def test_wall_is_drawn_along_the_inclined_boundary(case, exact_state):
    ax = plot_oblique_shock(case, exact_state)
    (wall,) = [c for c in ax.collections if c.get_label() == "Wall"]
    points = np.concatenate(wall.get_segments())
    assert points[:, 0].min() == 0.0
    assert points[:, 0].max() == OBLIQUE_LENGTH
    assert points[:, 1] == pytest.approx(points[:, 0] * case.exact.wall_slope)


def test_overlay_options(case, exact_state):
    default = plot_oblique_shock(case, exact_state)
    labels = [text.get_text() for text in default.get_legend().get_texts()]
    assert labels == ["Wall", "Exact shock"]
    default_lines = len(default.lines)

    without_shock = plot_oblique_shock(case, exact_state, show_exact_shock=False)
    assert [text.get_text() for text in without_shock.get_legend().get_texts()] == ["Wall"]

    with_mesh = plot_oblique_shock(case, exact_state, show_mesh=True)
    assert len(with_mesh.lines) > default_lines


def test_draws_on_the_given_axes(case, exact_state):
    _, ax = plt.subplots()
    figures = plt.get_fignums()
    assert plot_oblique_shock(case, exact_state, ax=ax) is ax
    assert plt.get_fignums() == figures


def test_new_figure_is_created_without_axes(case, exact_state):
    assert plt.get_fignums() == []
    ax = plot_oblique_shock(case, exact_state)
    assert plt.get_fignums() == [ax.figure.number]


def test_figure_can_be_saved(case, exact_state, tmp_path):
    path = tmp_path / "oblique.png"
    plot_oblique_shock(case, exact_state).figure.savefig(path)
    assert path.stat().st_size > 0


def test_invalid_arguments(case, exact_state):
    with pytest.raises(ValueError, match="Unknown field 'entropy'.*density"):
        plot_oblique_shock(case, exact_state, "entropy")
    with pytest.raises(ValueError, match="Expected a state of shape"):
        plot_oblique_shock(case, exact_state[:, :-1])


def test_plot_solution_draws_the_field_and_the_slip_walls():
    """ADR 0021: any case can be plotted, with the walls taken from its boundary
    conditions."""
    case = ramp_channel(8, 4, flux="rusanov", limiter="minmod")
    ax = plot_solution(case.solver, case.initial_state, "pressure")

    expected = pressure(case.initial_state, case.solver.config.gamma)
    assert np.asarray(ax.collections[0].get_array()) == pytest.approx(np.asarray(expected).T.ravel())
    (wall,) = [c for c in ax.collections if c.get_label() == "Wall"]
    segments = np.array(wall.get_segments())
    x, y = segments[..., 0], segments[..., 1]
    on_top = np.isclose(y, 1.0).all(axis=1)
    on_bottom = np.isclose(y, np.tan(np.radians(10.0)) * np.minimum(x, 2.0)).all(axis=1)
    assert (len(segments), on_top.sum(), on_bottom.sum()) == (16, 8, 8)
    assert ax.get_title() == "Pressure (64 elements)"
    assert ax.get_aspect() == 1.0


def test_plot_solution_options_and_a_mesh_without_walls():
    far_field = FixedState.from_primitive(1.0, 0.0, 0.0, 1.0, 1.4)
    solver = EulerSolver(
        rectangle_mesh(2, 2),
        {tag: far_field for tag in ("left", "right", "bottom", "top")},
        SolverConfig(flux="rusanov", limiter="minmod", gamma=1.4),
    )
    state = np.broadcast_to(far_field.state, solver.state_shape)

    _, ax = plt.subplots()
    assert plot_solution(solver, state, ax=ax, show_mesh=True) is ax
    assert not [c for c in ax.collections if c.get_label() == "Wall"]
    assert len(ax.lines) > 0
    with pytest.raises(ValueError, match="Expected a state of shape"):
        plot_solution(solver, state[:, :-1])


def drawn_edges(ax):
    """Set of (point, point) pairs drawn by ``triplot``, whose line holds one
    NaN-terminated segment per edge."""
    line = ax.lines[0]  # triplot adds a second, empty line for markers
    points = np.stack(line.get_data(), axis=-1).reshape(-1, 3, 2)[:, :2]
    return [frozenset(map(tuple, edge)) for edge in points]


def mesh_edges(mesh):
    vertices = mesh.vertices
    return {
        frozenset((tuple(vertices[a]), tuple(vertices[b])))
        for element in mesh.elements
        for a, b in zip(element, np.roll(element, -1))
    }


@pytest.mark.parametrize("refined", [False, True])
def test_plot_mesh_draws_each_edge_once(refined):
    mesh = rectangle_mesh(3, 3)
    if refined:
        mesh, _ = refine_elements(mesh, np.arange(mesh.num_elements) == 4)
    edges = drawn_edges(plot_mesh(mesh))
    assert len(edges) == len(set(edges))
    assert set(edges) == mesh_edges(mesh)


def test_plot_mesh_labels_styling_and_limits():
    mesh = sheared_rectangle_mesh(4, 2, slope=0.5)
    ax = plot_mesh(mesh, color="red", linewidth=2.0)
    line = ax.lines[0]
    assert (line.get_color(), line.get_linewidth()) == ("red", 2.0)
    assert ax.get_aspect() == 1.0
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("x", "y", "Mesh: 16 elements")
    for limits, coordinate in ((ax.get_xlim(), mesh.vertices[:, 0]), (ax.get_ylim(), mesh.vertices[:, 1])):
        assert limits[0] <= coordinate.min() and limits[1] >= coordinate.max()


def test_plot_mesh_draws_on_the_given_axes_and_can_be_saved(tmp_path):
    assert plt.get_fignums() == []
    created = plot_mesh(rectangle_mesh(2, 2))
    assert plt.get_fignums() == [created.figure.number]

    _, ax = plt.subplots()
    figures = plt.get_fignums()
    assert plot_mesh(rectangle_mesh(2, 2), ax=ax) is ax
    assert plt.get_fignums() == figures
    path = tmp_path / "mesh.png"
    ax.figure.savefig(path)
    assert path.stat().st_size > 0


def run_python(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)


def test_package_import_does_not_require_matplotlib():
    """ADR 0013: importing cfd_demo must not import matplotlib."""
    result = run_python("import sys, cfd_demo; assert 'matplotlib' not in sys.modules")
    assert result.returncode == 0, result.stderr


def test_missing_matplotlib_names_the_extra():
    code = "import sys; sys.modules['matplotlib.pyplot'] = None; import cfd_demo.plotting"
    result = run_python(code)
    assert result.returncode != 0
    assert "'plot' extra" in result.stderr
