"""Unit tests for gradient-based red-green mesh refinement (ADR 0014)."""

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
from cfd_demo.reference_element import build_reference_triangle
from cfd_demo.refinement import (
    gradient_indicator,
    refine_by_gradient,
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


def test_one_interior_element_gives_one_red_and_three_green_neighbors():
    mesh = rectangle_mesh(4, 4)
    refined, parent = refine_elements(mesh, marked_elements(mesh, [10]))
    counts = np.bincount(parent, minlength=mesh.num_elements)
    assert counts[10] == 4
    assert sorted(counts[counts != 1].tolist()) == [2, 2, 2, 4]
    assert refined.num_elements == mesh.num_elements + 3 + 3
    assert np.all(np.diff(parent) >= 0)
    build_connectivity(refined)
    assert signed_areas(refined).sum() == pytest.approx(1.0)
    # Children partition the parent's area.
    np.testing.assert_allclose(
        np.bincount(parent, weights=signed_areas(refined)), signed_areas(mesh), rtol=1e-13
    )


def test_closure_promotes_an_element_with_two_split_edges_to_red():
    mesh = rectangle_mesh(4, 4)
    # Elements 10 and 18 both neighbor element 11 but not each other.
    refined, parent = refine_elements(mesh, marked_elements(mesh, [10, 18]))
    counts = np.bincount(parent, minlength=mesh.num_elements)
    assert counts[[10, 11, 18]].tolist() == [4, 4, 4]
    assert set(counts.tolist()) <= {1, 2, 4}
    build_connectivity(refined)
    assert signed_areas(refined).sum() == pytest.approx(1.0)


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


def test_second_pass_refines_green_elements_and_stays_conforming(reference):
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


@pytest.mark.parametrize("slope", [0.0, SHEAR])
def test_limiter_compatible_refinement_is_accepted_by_the_solver(slope):
    # Plain red-green closure leaves green elements that ADR 0010 rejects.
    mesh = sheared_rectangle_mesh(8, 8, slope=slope)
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
    # The README example's failure: a front along the shear with plain closure.
    mesh = sheared_rectangle_mesh(12, 12, slope=SHEAR)
    state = nodal(
        mesh,
        reference,
        lambda x, y: (1.0 + 0.5 * np.tanh((y - SHEAR * x - 0.4 - 0.2 * x) / 0.03), 0 * x, 0 * x, 2.0 + 0 * x),
    )
    result = refine_by_gradient(mesh, state, threshold=0.3)
    plain, _ = refine_elements(mesh, result.marked, limiter_compatible=False)
    assert rejected(plain).any()
    assert not rejected(result.mesh).any()
    solver_for(result.mesh)


def test_a_second_refinement_splits_neighbors_of_children_that_cannot_be_fixed():
    # Children of a split element are similar to it, so splitting the parent
    # again does not help; its neighbors are split instead.
    base = sheared_rectangle_mesh(8, 8, slope=SHEAR)
    rng = np.random.default_rng(0)
    mesh, _ = refine_elements(base, random_marks(base, rng, 0.15))
    marked = random_marks(mesh, rng, 0.15)
    assert rejected(refine_elements(mesh, marked, limiter_compatible=False)[0]).any()

    refined, parent = refine_elements(mesh, marked)
    assert not rejected(refined).any()
    solver_for(refined)


def test_failures_of_the_input_mesh_are_not_attributed_to_the_refinement():
    mesh = rectangle_mesh(8, 8)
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
