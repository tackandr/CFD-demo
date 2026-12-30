"""Unit tests for indicator-based red-green-blue mesh refinement (ADRs 0014, 0016 to 0019)."""

from __future__ import annotations

import numpy as np
import pytest

from cfd_demo.boundary import FixedState
from cfd_demo.euler import primitive_to_conserved
from cfd_demo import refinement
from cfd_demo.limiting import rejected_elements
from cfd_demo.mesh import (
    TriangleMesh,
    build_connectivity,
    element_geometry,
    node_coordinates,
    rectangle_mesh,
    sheared_rectangle_mesh,
    signed_areas,
)
from cfd_demo.reference_element import build_reference_triangle, mode_indices
from cfd_demo.refinement import (
    element_gradient_indicator,
    gradient_indicator,
    modal_indicator,
    refine_by_element_gradient,
    refine_by_gradient,
    refine_by_modal_decay,
    refine_elements,
    transfer_state,
)
from cfd_demo.solver import EulerSolver, SolverConfig

GAMMA = 1.4
TAGS = ("left", "right", "bottom", "top")


@pytest.fixture(scope="module")
def reference():
    return build_reference_triangle()


def nodal(mesh, reference, function):
    """Nodal state of shape (Np, K, 4) from a function of (x, y) returning
    four component arrays."""
    x, y = node_coordinates(mesh, reference.r, reference.s)
    return np.stack(function(x, y), axis=-1)


def marked_elements(mesh, indices):
    marked = np.zeros(mesh.num_elements, dtype=bool)
    marked[list(indices)] = True
    return marked


def boundary_length(mesh, tag):
    pairs = mesh.boundary_edges[tag]
    return np.linalg.norm(mesh.vertices[pairs[:, 0]] - mesh.vertices[pairs[:, 1]], axis=1).sum()


def physical_state(mesh, reference):
    """A smooth admissible conserved state."""

    def function(x, y):
        rho = 1.0 + 0.3 * np.sin(2.0 * x) * np.cos(y)
        u, v, p = 0.5 + 0.2 * y, -0.3 * x, 1.0 + 0.2 * x * y
        return tuple(np.moveaxis(np.asarray(primitive_to_conserved(rho, u, v, p, GAMMA)), -1, 0))

    return nodal(mesh, reference, function)


def test_gradient_indicator_of_a_linear_density_is_the_gradient_magnitude(reference):
    mesh = rectangle_mesh(3, 4, (0.0, 2.0), (0.0, 1.0))
    state = nodal(mesh, reference, lambda x, y: (1.0 + 0.3 * x - 0.4 * y, 0 * x, 0 * x, 0 * x))
    np.testing.assert_allclose(gradient_indicator(mesh, state, reference), 0.5, rtol=1e-11)


def test_uniform_state_marks_nothing(reference):
    mesh = rectangle_mesh(4, 4)
    state = nodal(mesh, reference, lambda x, y: (1.3 + 0 * x, 0.2 + 0 * x, 0 * x, 2.0 + 0 * x))
    result = refine_by_gradient(mesh, state, threshold=0.1)
    assert not result.marked.any()
    assert result.mesh.num_elements == mesh.num_elements
    np.testing.assert_array_equal(result.parent, np.arange(mesh.num_elements))
    np.testing.assert_array_equal(result.state, state)


def test_one_interior_element_is_closed_along_the_longest_edges():
    mesh = rectangle_mesh(4, 4)
    refined, parent = refine_elements(mesh, marked_elements(mesh, [10]))
    counts = np.bincount(parent, minlength=mesh.num_elements)
    assert counts[10] == 4
    # The neighbor on the longest edge is bisected. The other two are also split
    # across their own longest edges, which bisects one more element each.
    assert sorted(counts[counts != 1].tolist()) == [2, 2, 2, 3, 3, 4]
    assert np.all(np.diff(parent) >= 0)
    build_connectivity(refined)
    assert signed_areas(refined).sum() == pytest.approx(1.0)
    # Children partition the parent's area.
    np.testing.assert_allclose(
        np.bincount(parent, weights=signed_areas(refined)), signed_areas(mesh), rtol=1e-13
    )


@pytest.mark.parametrize("turn", [0, 1, 2])
@pytest.mark.parametrize(
    ("marked_neighbors", "children"),
    [
        (["ab"], ["a ab c", "ab b c"]),
        (["bc"], ["a ab c", "ab b bc", "ab bc c"]),
        (["ca"], ["a ab ca", "ca ab c", "ab b c"]),
        (["bc", "ca"], ["a ab ca", "ab b bc", "ca bc c", "ab bc ca"]),
    ],
)
def test_children_of_every_split_pattern(marked_neighbors, children, turn):
    # A triangle abc with its longest edge ab, listed from any vertex, and one neighbor per edge.
    vertices = np.array([(0, 0), (4, 0), (1, 2), (2, -1), (4, 2), (-1, 2)], dtype=float)
    a, b, c = vertices[:3]
    point = {"a": a, "b": b, "c": c, "ab": (a + b) / 2, "bc": (b + c) / 2, "ca": (c + a) / 2}
    mesh = TriangleMesh(
        vertices=vertices,
        elements=np.array([np.roll([0, 1, 2], turn), (1, 0, 3), (2, 1, 4), (0, 2, 5)]),
        boundary_edges={"wall": np.array([(0, 3), (3, 1), (1, 4), (4, 2), (2, 5), (5, 0)])},
    )
    marked = marked_elements(mesh, [1 + ["ab", "bc", "ca"].index(edge) for edge in marked_neighbors])
    refined, parent = refine_elements(mesh, marked, limiter_compatible=False)
    found = {frozenset(map(tuple, corners)) for corners in refined.vertices[refined.elements[parent == 0]]}
    assert found == {frozenset(tuple(point[name]) for name in child.split()) for child in children}
    assert np.count_nonzero(parent == 0) == len(children)
    assert np.all(signed_areas(refined) > 0.0)
    build_connectivity(refined)


def test_refining_everything_gives_four_children_each_and_keeps_boundaries():
    mesh = rectangle_mesh(3, 2, (0.0, 3.0), (0.0, 1.0))
    refined, parent = refine_elements(mesh, np.ones(mesh.num_elements, dtype=bool))
    assert refined.num_elements == 4 * mesh.num_elements
    assert np.all(np.bincount(parent) == 4)
    build_connectivity(refined)
    assert sorted(refined.boundary_edges) == sorted(mesh.boundary_edges)
    for tag in TAGS:
        assert len(refined.boundary_edges[tag]) == 2 * len(mesh.boundary_edges[tag])
        assert boundary_length(refined, tag) == pytest.approx(boundary_length(mesh, tag))


def test_splitting_a_boundary_element_splits_its_tagged_edge():
    mesh = rectangle_mesh(4, 4)
    refined, _ = refine_elements(mesh, marked_elements(mesh, [0]))  # bottom-left corner
    assert len(refined.boundary_edges["bottom"]) == len(mesh.boundary_edges["bottom"]) + 1
    assert len(refined.boundary_edges["left"]) == len(mesh.boundary_edges["left"])
    for tag in TAGS:
        assert boundary_length(refined, tag) == pytest.approx(boundary_length(mesh, tag))
    build_connectivity(refined)


def test_no_marks_returns_an_identical_mesh():
    mesh = rectangle_mesh(3, 3)
    refined, parent = refine_elements(mesh, np.zeros(mesh.num_elements, dtype=bool))
    np.testing.assert_array_equal(refined.elements, mesh.elements)
    np.testing.assert_array_equal(refined.vertices, mesh.vertices)
    np.testing.assert_array_equal(parent, np.arange(mesh.num_elements))


def test_transfer_reproduces_a_degree_four_polynomial_and_its_integral(reference):
    mesh = rectangle_mesh(4, 4)
    refined, parent = refine_elements(mesh, marked_elements(mesh, [10, 18, 3]))
    assert set(np.bincount(parent).tolist()) == {1, 2, 3, 4}

    def polynomial(x, y):
        return (
            1.0 + x**4 - 2.0 * x**2 * y**2 + 0.5 * x * y**3,
            x * y + 3.0 * y**4,
            0.3 * x**3 * y - y**2,
            2.0 + x - y,
        )

    state = nodal(mesh, reference, polynomial)
    transferred = transfer_state(mesh, refined, parent, state, reference)
    np.testing.assert_allclose(transferred, nodal(refined, reference, polynomial), atol=1e-12)

    def integral(m, q):
        weights = reference.cell_weights[:, None] * element_geometry(m).jacobian[None, :]
        return np.einsum("nk,nkv->v", weights, q)

    np.testing.assert_allclose(integral(refined, transferred), integral(mesh, state), rtol=1e-12)


def test_unsplit_elements_copy_their_values_exactly(reference):
    mesh = rectangle_mesh(4, 4)
    state = physical_state(mesh, reference)
    refined, parent = refine_elements(mesh, marked_elements(mesh, [10]))
    transferred = transfer_state(mesh, refined, parent, state, reference)
    unsplit = np.bincount(parent)[parent] == 1
    np.testing.assert_array_equal(transferred[:, unsplit], state[:, parent[unsplit]])


def test_only_elements_near_a_steep_density_front_are_marked(reference):
    mesh = rectangle_mesh(8, 8)
    state = nodal(
        mesh,
        reference,
        lambda x, y: (1.0 + 0.5 * np.tanh((x - 0.5) / 0.1), 0 * x, 0 * x, 2.0 + 0 * x),
    )
    result = refine_by_gradient(mesh, state, threshold=0.5)
    centroid_x = element_geometry(mesh).centroid[:, 0]
    assert result.marked.any()
    assert np.all(np.abs(centroid_x[result.marked] - 0.5) < 0.2)
    assert not result.marked[np.abs(centroid_x - 0.5) > 0.3].any()
    assert result.mesh.num_elements > mesh.num_elements
    # A lower threshold marks at least the same elements.
    wider = refine_by_gradient(mesh, state, threshold=0.05)
    assert np.all(wider.marked[result.marked])
    assert wider.marked.sum() > result.marked.sum()


def test_min_edge_length_prevents_marking_small_elements(reference):
    mesh = rectangle_mesh(4, 4)
    state = nodal(mesh, reference, lambda x, y: (1.0 + x, 0 * x, 0 * x, 2.0 + 0 * x))
    longest = element_geometry(mesh).edge_length.max()
    assert refine_by_gradient(mesh, state, threshold=0.9).marked.all()
    assert not refine_by_gradient(mesh, state, threshold=0.9, min_edge_length=longest).marked.any()


def test_later_passes_refine_split_elements_and_stay_conforming(reference):
    mesh = rectangle_mesh(6, 6)
    step = lambda x, y: (1.0 + 0.5 * np.tanh((x + 0.3 * y - 0.6) / 0.03), 0 * x, 0 * x, 2.0 + 0 * x)  # noqa: E731
    first = refine_by_gradient(mesh, nodal(mesh, reference, step), threshold=0.3)
    second = refine_by_gradient(first.mesh, nodal(first.mesh, reference, step), threshold=0.3)
    third = refine_by_gradient(second.mesh, second.state, threshold=0.3)
    for result in (first, second, third):
        build_connectivity(result.mesh)
        assert signed_areas(result.mesh).sum() == pytest.approx(1.0)
        assert result.state.shape == (reference.num_nodes, result.mesh.num_elements, 4)
    assert third.mesh.num_elements > second.mesh.num_elements > first.mesh.num_elements


def solver_for(mesh):
    condition = FixedState.from_primitive(1.2, 0.4, -0.3, 0.9, GAMMA)
    config = SolverConfig(flux="rusanov", limiter="minmod", gamma=GAMMA)
    return EulerSolver(mesh, {tag: condition for tag in TAGS}, config)


def test_refined_mesh_preserves_free_stream_and_conserves_the_solution(reference):
    mesh = rectangle_mesh(4, 4)
    refined, parent = refine_elements(mesh, marked_elements(mesh, [0, 10, 18, 31]))
    old_solver, new_solver = solver_for(mesh), solver_for(refined)

    uniform = np.broadcast_to(
        np.asarray(primitive_to_conserved(1.2, 0.4, -0.3, 0.9, GAMMA)), new_solver.state_shape
    ).copy()
    rhs, _ = new_solver.rhs(uniform)
    assert np.abs(rhs).max() < 1e-10

    state = physical_state(mesh, reference)
    transferred = transfer_state(mesh, refined, parent, state, reference)
    np.testing.assert_allclose(new_solver.integrate(transferred), old_solver.integrate(state), rtol=1e-12)
    assert np.all(np.isfinite(new_solver.rhs(transferred)[0]))


def rejected(mesh):
    return rejected_elements(build_connectivity(mesh), element_geometry(mesh))


def random_marks(mesh, rng, fraction):
    return rng.random(mesh.num_elements) < fraction


SHEAR = np.tan(np.radians(10.0))
STEEP_SHEAR = np.tan(np.radians(30.0))


def test_limiter_compatible_refinement_is_accepted_by_the_solver():
    # On strongly sheared cells, closure alone leaves elements that ADR 0010 rejects.
    mesh = sheared_rectangle_mesh(8, 8, slope=STEEP_SHEAR)
    marked = random_marks(mesh, np.random.default_rng(0), 0.15)
    plain, _ = refine_elements(mesh, marked, limiter_compatible=False)
    assert rejected(plain).any()
    with pytest.raises(ValueError, match="Cockburn-Shu"):
        solver_for(plain)

    refined, parent = refine_elements(mesh, marked)
    assert not rejected(refined).any()
    assert np.all(marked <= (np.bincount(parent, minlength=mesh.num_elements) == 4))
    assert plain.num_elements < refined.num_elements <= 1.2 * plain.num_elements
    assert signed_areas(refined).sum() == pytest.approx(signed_areas(mesh).sum())
    solver_for(refined)


def test_gradient_refinement_of_a_front_on_a_sheared_mesh_builds_a_solver(reference):
    # Like the README example, whose refined mesh EulerSolver once refused.
    mesh = sheared_rectangle_mesh(12, 12, slope=SHEAR)
    state = nodal(
        mesh,
        reference,
        lambda x, y: (1.0 + 0.5 * np.tanh((y - SHEAR * x - 0.4 - 0.2 * x) / 0.03), 0 * x, 0 * x, 2.0 + 0 * x),
    )
    result = refine_by_gradient(mesh, state, threshold=0.3)
    assert result.marked.any()
    assert not rejected(result.mesh).any()
    solver_for(result.mesh)


def test_a_second_refinement_splits_neighbors_of_children_that_cannot_be_fixed():
    # Children of a split element are similar to it, so splitting the parent
    # again does not help; its neighbors are split instead.
    base = rectangle_mesh(4, 16)
    rng = np.random.default_rng(0)
    mesh, _ = refine_elements(base, random_marks(base, rng, 0.15))
    marked = random_marks(mesh, rng, 0.15)
    assert rejected(refine_elements(mesh, marked, limiter_compatible=False)[0]).any()

    refined, _ = refine_elements(mesh, marked)
    assert not rejected(refined).any()
    solver_for(refined)


def smallest_angle(mesh):
    corners = mesh.vertices[mesh.elements]
    ahead, behind = np.roll(corners, -1, axis=1) - corners, np.roll(corners, 1, axis=1) - corners
    lengths = np.linalg.norm(ahead, axis=-1) * np.linalg.norm(behind, axis=-1)
    return np.degrees(np.arccos(np.sum(ahead * behind, axis=-1) / lengths)).min()


@pytest.mark.parametrize(
    "start",
    [rectangle_mesh(4, 4), rectangle_mesh(2, 8), sheared_rectangle_mesh(4, 4, slope=STEEP_SHEAR)],
    ids=["square cells", "4:1 cells", "sheared cells"],
)
def test_refinement_can_be_repeated_without_losing_the_angles_or_the_solver(start):
    # With the red-green closure of ADR 0014, all three raise by the fifth pass (ADR 0018).
    mesh, rng = start, np.random.default_rng(0)
    for _ in range(5):
        mesh, _ = refine_elements(mesh, random_marks(mesh, rng, 0.15))
        assert smallest_angle(mesh) >= 0.5 * smallest_angle(start)
    assert signed_areas(mesh).sum() == pytest.approx(signed_areas(start).sum())
    solver_for(mesh)


@pytest.mark.parametrize(("turn", "shift"), [(1, (0.0, 0.0)), (2, (0.0, 0.0)), (0, (0.1, 0.3))])
def test_refined_mesh_does_not_depend_on_the_starting_vertices_or_the_position(turn, shift):
    # Bisecting 4:1 cells gives isosceles triangles, so the next pass has to
    # choose between equally long edges. The shift changes their round-off.
    base = rectangle_mesh(16, 4)
    rng = np.random.default_rng(0)
    mesh, _ = refine_elements(base, random_marks(base, rng, 0.15))
    marked = random_marks(mesh, rng, 0.15)
    moved = TriangleMesh(
        vertices=mesh.vertices + shift,
        elements=np.roll(mesh.elements, turn, axis=1),
        boundary_edges=mesh.boundary_edges,
    )

    def triangles(mesh):
        refined, _ = refine_elements(mesh, marked)
        return np.unique(np.sort(refined.elements, axis=1), axis=0)

    np.testing.assert_array_equal(triangles(moved), triangles(mesh))


def test_failures_of_the_input_mesh_are_not_attributed_to_the_refinement():
    mesh = sheared_rectangle_mesh(8, 8, slope=STEEP_SHEAR)
    marked = random_marks(mesh, np.random.default_rng(0), 0.15)
    plain, _ = refine_elements(mesh, marked, limiter_compatible=False)
    assert rejected(plain).any()
    same, parent = refine_elements(plain, np.zeros(plain.num_elements, dtype=bool))
    assert same.num_elements == plain.num_elements
    np.testing.assert_array_equal(parent, np.arange(plain.num_elements))


def test_refinement_that_the_limiter_always_rejects_raises(monkeypatch):
    mesh = rectangle_mesh(4, 4)
    count = mesh.num_elements
    monkeypatch.setattr(
        refinement,
        "rejected_elements",
        lambda connectivity, geometry: np.full(len(geometry.centroid), len(geometry.centroid) != count),
    )
    with pytest.raises(ValueError, match="splitting more elements does not help"):
        refine_elements(mesh, marked_elements(mesh, [5]))


def test_refine_by_gradient_returns_read_only_results(reference):
    mesh = rectangle_mesh(4, 4)
    state = nodal(mesh, reference, lambda x, y: (1.0 + x, 0 * x, 0 * x, 2.0 + 0 * x))
    result = refine_by_gradient(mesh, state, threshold=0.5)
    for array in (result.state, result.parent, result.indicator, result.marked):
        assert not array.flags.writeable


def test_invalid_input_is_rejected(reference):
    mesh = rectangle_mesh(2, 2)
    state = physical_state(mesh, reference)
    for threshold in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            refine_by_gradient(mesh, state, threshold=threshold)
    with pytest.raises(ValueError, match="min_edge_length"):
        refine_by_gradient(mesh, state, threshold=0.5, min_edge_length=-1.0)
    with pytest.raises(ValueError, match="state must have shape"):
        refine_by_gradient(mesh, state[:, :-1], threshold=0.5)
    bad = state.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        refine_by_gradient(mesh, bad, threshold=0.5)
    with pytest.raises(ValueError, match="marked must have shape"):
        refine_elements(mesh, np.zeros(3, dtype=bool))
    stray = TriangleMesh(
        vertices=mesh.vertices, elements=mesh.elements, boundary_edges={"bogus": np.array([[0, 8]])}
    )
    with pytest.raises(ValueError, match="not edges of any element"):
        refine_elements(stray, np.zeros(stray.num_elements, dtype=bool))


# --- Modal-decay indicator (ADR 0016) ---------------------------------------


def modal_density(reference, weights):
    """Nodal density (Np, K) from per-element modal coefficients (Nmodes, K)."""
    return reference.vandermonde @ np.asarray(weights, dtype=float)


def with_density(rho):
    """Conserved-looking state (Np, K, 4) whose density is ``rho``."""
    return np.stack([rho, 0.2 * rho, 0 * rho, 2.0 + 0 * rho], axis=-1)


def smooth_wave(x, y):
    return (1.0 + 0.3 * np.sin(4.0 * x) * np.cos(3.0 * y), 0 * x, 0 * x, 2.0 + 0 * x)


def test_modal_indicator_measures_the_top_degree_share_of_the_density(reference):
    modes = mode_indices(reference.degree)
    top = [k for k, (i, j) in enumerate(modes) if i + j == reference.degree]
    lower = [k for k, (i, j) in enumerate(modes) if i + j < reference.degree]
    weights = np.zeros((len(modes), 4))
    weights[lower, 0] = np.linspace(1.0, -2.0, len(lower))  # degree at most three
    weights[top[2], 1] = 1.7  # one degree-four mode
    weights[0, 2], weights[top[0], 2] = 1.0, 0.5
    weights[lower[3], 3], weights[top[1], 3] = 2.0, 1.0
    weights[top[3], 3] = 1.0
    indicator = modal_indicator(with_density(modal_density(reference, weights)), reference)
    np.testing.assert_allclose(indicator, [0.0, 1.0, 0.25 / 1.25, 2.0 / 6.0], atol=1e-14)
    # Only the density is read, and the scale of the density does not matter.
    state = with_density(modal_density(reference, weights))
    state[..., 1:] = np.random.default_rng(0).normal(size=state[..., 1:].shape)
    np.testing.assert_allclose(modal_indicator(3.0 * state, reference), indicator, atol=1e-14)


def test_modal_indicator_of_a_uniform_or_zero_density_is_zero(reference):
    uniform = with_density(np.full((reference.num_nodes, 3), 1.3))
    np.testing.assert_array_equal(modal_indicator(uniform, reference) < 1e-28, True)
    np.testing.assert_array_equal(modal_indicator(with_density(np.zeros((reference.num_nodes, 3))), reference), 0.0)


def test_modal_indicator_of_a_smooth_field_falls_by_about_two_to_the_minus_eight_per_split(reference):
    mesh = rectangle_mesh(4, 4)
    refined, _ = refine_elements(mesh, np.ones(mesh.num_elements, dtype=bool))
    coarse = modal_indicator(nodal(mesh, reference, smooth_wave), reference).max()
    fine = modal_indicator(nodal(refined, reference, smooth_wave), reference).max()
    assert 1.0 / 400.0 < fine / coarse < 1.0 / 100.0


def modal_state(reference, top_coefficients):
    """Density 1 plus a degree-four mode of the given size on each element."""
    top = next(k for k, (i, j) in enumerate(mode_indices(reference.degree)) if i + j == reference.degree)
    weights = np.zeros((reference.num_nodes, len(top_coefficients)))
    weights[0], weights[top] = 1.0, top_coefficients
    return with_density(modal_density(reference, weights))


def test_modal_marking_follows_the_tolerance_and_the_minimum_edge_length(reference):
    mesh = rectangle_mesh(2, 2)
    amplitudes = np.array([0.0, 0.0, 0.1, 0.5, 0.0, 0.0, 0.0, 0.0])
    state = modal_state(reference, amplitudes)
    expected = amplitudes**2 / (1.0 + amplitudes**2)
    result = refine_by_modal_decay(mesh, state, tolerance=0.05)
    np.testing.assert_allclose(result.indicator, expected, atol=1e-14)
    np.testing.assert_array_equal(np.flatnonzero(result.marked), [3])
    np.testing.assert_array_equal(np.flatnonzero(refine_by_modal_decay(mesh, state, tolerance=0.005).marked), [2, 3])
    longest = element_geometry(mesh).edge_length.max()
    assert not refine_by_modal_decay(mesh, state, tolerance=0.005, min_edge_length=longest).marked.any()
    assert refine_by_modal_decay(mesh, state, tolerance=0.05).mesh.num_elements > mesh.num_elements


def test_modal_refinement_of_a_uniform_state_changes_nothing(reference):
    mesh = rectangle_mesh(3, 3)
    state = nodal(mesh, reference, lambda x, y: (1.3 + 0 * x, 0.2 + 0 * x, 0 * x, 2.0 + 0 * x))
    result = refine_by_modal_decay(mesh, state, tolerance=1e-12)
    assert not result.marked.any()
    assert result.mesh.num_elements == mesh.num_elements
    np.testing.assert_array_equal(result.state, state)


@pytest.mark.parametrize("slope", [0.0, SHEAR])
def test_modal_refinement_of_a_smooth_field_builds_a_solver(reference, slope):
    mesh = sheared_rectangle_mesh(4, 4, slope=slope)
    state = nodal(mesh, reference, smooth_wave)
    indicator = modal_indicator(state, reference)
    result = refine_by_modal_decay(mesh, state, tolerance=np.quantile(indicator, 0.75))
    assert 0 < result.marked.sum() < mesh.num_elements
    build_connectivity(result.mesh)
    assert not rejected(result.mesh).any()
    solver_for(result.mesh)
    assert signed_areas(result.mesh).sum() == pytest.approx(signed_areas(mesh).sum())
    # The error of the transferred field drops with the next uniform refinement.
    again = refine_by_modal_decay(result.mesh, nodal(result.mesh, reference, smooth_wave), tolerance=1.0)
    assert again.indicator.max() < indicator.max()


def test_modal_indicator_does_not_see_a_limited_element_and_gradient_marking_completes_it(reference):
    # A limited cell is linear, so its modal indicator is zero (ADR 0016).
    mesh = rectangle_mesh(4, 4)
    state = nodal(mesh, reference, smooth_wave)
    x, y = node_coordinates(mesh, reference.r, reference.s)
    limited = 5
    state[:, limited, 0] = 1.0 + 3.0 * x[:, limited] - 2.0 * y[:, limited]
    indicator = modal_indicator(state, reference)
    assert indicator[limited] < 1e-24
    tolerance = np.quantile(np.delete(indicator, limited), 0.75)
    modal = refine_by_modal_decay(mesh, state, tolerance=tolerance)
    assert not modal.marked[limited] and modal.marked.any()

    gradient = gradient_indicator(mesh, state, reference)
    assert gradient.argmax() == limited
    marked = (gradient >= 0.3 * gradient.max()) | (indicator >= tolerance)
    assert marked[limited] and np.all(marked[modal.marked])
    refined, parent = refine_elements(mesh, marked)
    solver_for(refined)
    transferred = transfer_state(mesh, refined, parent, state, reference)
    assert transferred.shape == (reference.num_nodes, refined.num_elements, 4)


def test_modal_results_are_read_only(reference):
    mesh = rectangle_mesh(2, 2)
    result = refine_by_modal_decay(mesh, modal_state(reference, np.full(8, 0.5)), tolerance=0.1)
    for array in (result.state, result.parent, result.indicator, result.marked):
        assert not array.flags.writeable


def test_invalid_modal_input_is_rejected(reference):
    mesh = rectangle_mesh(2, 2)
    state = physical_state(mesh, reference)
    for tolerance in (0.0, -0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance"):
            refine_by_modal_decay(mesh, state, tolerance=tolerance)
    with pytest.raises(ValueError, match="min_edge_length"):
        refine_by_modal_decay(mesh, state, tolerance=0.1, min_edge_length=float("nan"))
    with pytest.raises(ValueError, match="state must have shape"):
        refine_by_modal_decay(mesh, state[:, :-1], tolerance=0.1)
    with pytest.raises(ValueError, match="state must have shape"):
        modal_indicator(state[..., 0])
    bad = state.copy()
    bad[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        modal_indicator(bad)
    with pytest.raises(ValueError, match="finite"):
        refine_by_modal_decay(mesh, bad, tolerance=0.1)


# --- Gradient in element coordinates (ADRs 0017 and 0019) --------------------


def front(width):
    def function(x, y):
        rho = 1.0 + 0.5 * np.tanh((x + 0.3 * y - 0.6) / width)
        return rho, 0 * x, 0 * x, 2.0 + 0 * x

    return function


def linear_density(x, y):
    return 1.0 + 0.7 * x - 0.4 * y, 0 * x, 0 * x, 2.0 + 0 * x


def test_element_gradient_of_a_linear_density_is_the_largest_edge_difference_over_the_range(reference):
    mesh = sheared_rectangle_mesh(2, 2, slope=0.3)
    state = nodal(mesh, reference, linear_density)
    corner = mesh.vertices[mesh.elements]
    values = 0.7 * corner[..., 0] - 0.4 * corner[..., 1]
    largest = np.abs(np.roll(values, -1, axis=1) - values).max(axis=1)
    density_range = state[..., 0].max() - state[..., 0].min()
    np.testing.assert_allclose(element_gradient_indicator(state, reference), largest / density_range, rtol=1e-11)


def test_element_gradient_does_not_depend_on_the_starting_vertex(reference):
    mesh = sheared_rectangle_mesh(4, 4, slope=0.3)
    expected = element_gradient_indicator(nodal(mesh, reference, front(0.1)), reference)
    for turn in (1, 2):
        turned = TriangleMesh(
            vertices=mesh.vertices,
            elements=np.roll(mesh.elements, turn, axis=1),
            boundary_edges=mesh.boundary_edges,
        )
        indicator = element_gradient_indicator(nodal(turned, reference, front(0.1)), reference)
        np.testing.assert_allclose(indicator, expected, rtol=1e-10)


def test_element_gradient_is_zero_for_a_uniform_or_round_off_range_and_invariant_to_the_scale(reference):
    mesh = rectangle_mesh(3, 3)
    uniform = nodal(mesh, reference, lambda x, y: (1.3 + 0 * x, 0.2 + 0 * x, 0 * x, 2.0 + 0 * x))
    np.testing.assert_array_equal(element_gradient_indicator(uniform, reference), 0.0)
    noisy = uniform.copy()
    noisy[..., 0] += 1e-13 * np.random.default_rng(0).normal(size=noisy.shape[:2])
    np.testing.assert_array_equal(element_gradient_indicator(noisy, reference), 0.0)

    state = nodal(mesh, reference, smooth_wave)
    indicator = element_gradient_indicator(state, reference)
    other = state.copy()
    other[..., 0] = -2.5 * state[..., 0] + 3.0
    other[..., 1:] = np.random.default_rng(1).normal(size=state[..., 1:].shape)
    np.testing.assert_allclose(element_gradient_indicator(other, reference), indicator, rtol=1e-11)


def test_a_split_into_four_halves_the_element_gradient_of_a_linear_density(reference):
    mesh = sheared_rectangle_mesh(4, 4, slope=SHEAR)
    refined, parent = refine_elements(mesh, np.ones(mesh.num_elements, dtype=bool))
    coarse = element_gradient_indicator(nodal(mesh, reference, linear_density), reference)
    fine = element_gradient_indicator(nodal(refined, reference, linear_density), reference)
    np.testing.assert_allclose(fine, 0.5 * coarse[parent], rtol=1e-10)


def refine_repeatedly(function, tolerance, passes, min_edge_length=0.0):
    """Resample an analytic state and refine until nothing is marked."""
    reference = build_reference_triangle()
    mesh = rectangle_mesh(6, 6)
    counts = []
    for _ in range(passes):
        result = refine_by_element_gradient(
            mesh, nodal(mesh, reference, function), tolerance=tolerance, min_edge_length=min_edge_length
        )
        counts.append(int(result.marked.sum()))
        if not result.marked.any():
            break
        mesh = result.mesh
    return counts, mesh


def test_recursive_refinement_of_a_smooth_front_stops_by_itself():
    counts, mesh = refine_repeatedly(front(0.1), tolerance=0.2, passes=8)
    assert counts[0] > 0 and counts[-1] == 0
    build_connectivity(mesh)
    # The relative-to-maximum gradient of ADR 0014 still marks cells on that mesh.
    reference = build_reference_triangle()
    assert refine_by_gradient(mesh, nodal(mesh, reference, front(0.1)), threshold=0.5).marked.any()


def test_recursive_refinement_of_a_step_needs_min_edge_length():
    counts, _ = refine_repeatedly(front(1e-4), tolerance=0.2, passes=4)
    assert counts[-1] > 0 and len(counts) == 4
    counts, mesh = refine_repeatedly(front(1e-4), tolerance=0.2, passes=8, min_edge_length=0.06)
    assert counts[-1] == 0
    assert element_geometry(mesh).edge_length.max(axis=1).min() < 0.06


def test_element_gradient_marking_follows_the_tolerance_and_the_minimum_edge_length(reference):
    mesh = rectangle_mesh(4, 4)
    state = nodal(mesh, reference, lambda x, y: (1.0 + x**2, 0 * x, 0 * x, 2.0 + 0 * x))
    indicator = element_gradient_indicator(state, reference)
    low = refine_by_element_gradient(mesh, state, tolerance=0.2)
    high = refine_by_element_gradient(mesh, state, tolerance=0.4)
    np.testing.assert_allclose(low.indicator, indicator)
    np.testing.assert_array_equal(low.marked, indicator >= 0.2)
    assert 0 < high.marked.sum() < low.marked.sum() < mesh.num_elements
    assert np.all(low.marked[high.marked])
    longest = element_geometry(mesh).edge_length.max()
    assert not refine_by_element_gradient(mesh, state, tolerance=0.2, min_edge_length=longest).marked.any()


def test_element_gradient_sees_a_limited_linear_cell_that_the_modal_indicator_misses(reference):
    mesh = rectangle_mesh(4, 4)
    state = nodal(mesh, reference, smooth_wave)
    x, y = node_coordinates(mesh, reference.r, reference.s)
    limited = 5
    state[:, limited, 0] = 1.0 + 10.0 * x[:, limited] - 8.0 * y[:, limited]
    assert modal_indicator(state, reference)[limited] < 1e-24
    result = refine_by_element_gradient(mesh, state, tolerance=0.2)
    np.testing.assert_array_equal(np.flatnonzero(result.marked), [limited])


@pytest.mark.parametrize("slope", [0.0, SHEAR])
def test_element_gradient_refinement_builds_a_solver(reference, slope):
    mesh = sheared_rectangle_mesh(8, 8, slope=slope)
    result = refine_by_element_gradient(mesh, nodal(mesh, reference, front(0.05)), tolerance=0.2)
    assert 0 < result.marked.sum() < mesh.num_elements
    assert not rejected(result.mesh).any()
    assert signed_areas(result.mesh).sum() == pytest.approx(signed_areas(mesh).sum())
    solver_for(result.mesh)


def test_element_gradient_results_are_read_only(reference):
    mesh = rectangle_mesh(3, 3)
    result = refine_by_element_gradient(mesh, nodal(mesh, reference, front(0.1)), tolerance=0.3)
    assert result.marked.any()
    for array in (result.state, result.parent, result.indicator, result.marked):
        assert not array.flags.writeable


def test_invalid_element_gradient_input_is_rejected(reference):
    mesh = rectangle_mesh(2, 2)
    state = physical_state(mesh, reference)
    for tolerance in (0.0, -0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance"):
            refine_by_element_gradient(mesh, state, tolerance=tolerance)
    with pytest.raises(ValueError, match="min_edge_length"):
        refine_by_element_gradient(mesh, state, tolerance=0.1, min_edge_length=-1.0)
    with pytest.raises(ValueError, match="state must have shape"):
        refine_by_element_gradient(mesh, state[:, :-1], tolerance=0.1)
    with pytest.raises(ValueError, match="state must have shape"):
        element_gradient_indicator(state[..., 0])
    bad = state.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        element_gradient_indicator(bad)
    with pytest.raises(ValueError, match="finite"):
        refine_by_element_gradient(mesh, bad, tolerance=0.1)
