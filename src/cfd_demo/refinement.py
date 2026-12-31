"""Indicator-based local mesh refinement with red-green-blue closure (ADRs 0014, 0016 to 0019).

Elements with a large density gradient (ADR 0014), a large share of the
density in the highest-degree modes (ADR 0016), or a large density gradient in
element coordinates (ADRs 0017 and 0019) are split into four triangles (red
refinement). Neighbors are split as needed to keep the mesh conforming (ADR
0007). They are always split across their longest edge (ADR 0018), into two
(green), three (blue), or four elements for one, two, or three split edges. The
nodal solution is transferred by restricting each parent's degree-four
polynomial to its children.

Everything runs on the host in NumPy float64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .limiting import rejected_elements
from .mesh import NUM_FACES, TriangleMesh, build_connectivity, element_geometry, node_coordinates
from .reference_element import ReferenceTriangle, build_reference_triangle, mode_indices, vandermonde_2d

# Density changes of at most this fraction of max|rho| are round-off (ADRs 0014 and 0017).
ROUNDOFF_FACTOR = 1e-10
# Edges this close to an element's longest, relatively, are equally long (ADR 0018).
EDGE_TIE_TOLERANCE = 1e-10


def _read_only(array: np.ndarray) -> np.ndarray:
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class RefinementResult:
    """Outcome of a ``refine_by_*`` function of this module.

    Attributes:
        mesh: The refined conforming mesh, with the boundary tags of the input.
        state: Transferred nodal state, shape (Np, K_new, 4).
        parent: Index of the old element containing each new element, (K_new,).
        indicator: Indicator of the criterion that was used, per old element,
            (K,): the maximum nodal density-gradient magnitude for
            :func:`refine_by_gradient`, the modal-decay fraction for
            :func:`refine_by_modal_decay`, the element-coordinate gradient for
            :func:`refine_by_element_gradient`.
        marked: Old elements marked by the indicator, (K,) bool. Closure and
            the limiter check may split further elements.
    """

    mesh: TriangleMesh
    state: np.ndarray
    parent: np.ndarray
    indicator: np.ndarray
    marked: np.ndarray


def _check_state(mesh: TriangleMesh, reference: ReferenceTriangle, state) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64)
    if state.ndim != 3 or state.shape[:2] != (reference.num_nodes, mesh.num_elements):
        raise ValueError(f"state must have shape ({reference.num_nodes}, {mesh.num_elements}, nvar).")
    if not np.all(np.isfinite(state)):
        raise ValueError("state must be finite.")
    return state


def _check_marking_arguments(name: str, value: float, min_edge_length: float) -> None:
    if not (np.isfinite(value) and 0.0 < value <= 1.0):
        raise ValueError(f"{name} must be in (0, 1].")
    if not (np.isfinite(min_edge_length) and min_edge_length >= 0.0):
        raise ValueError("min_edge_length must be finite and nonnegative.")


def gradient_indicator(mesh: TriangleMesh, state, reference: ReferenceTriangle | None = None) -> np.ndarray:
    """Maximum over each element's nodes of the density gradient magnitude.

    ``state`` is the nodal conserved state of shape (Np, K, nvar) with density
    as component 0. The gradient is evaluated with the nodal differentiation
    matrices and the constant geometric factors of each element (ADR 0008).
    """
    reference = reference or build_reference_triangle()
    rho = _check_state(mesh, reference, state)[..., 0]
    geometry = element_geometry(mesh)
    rho_r, rho_s = reference.dr @ rho, reference.ds @ rho
    rho_x = geometry.rx * rho_r + geometry.sx * rho_s
    rho_y = geometry.ry * rho_r + geometry.sy * rho_s
    return np.hypot(rho_x, rho_y).max(axis=0)


def _nodal_density(state, reference: ReferenceTriangle) -> np.ndarray:
    """Finite nodal density (Np, K) of a state of shape (Np, K, nvar)."""
    state = np.asarray(state, dtype=np.float64)
    if state.ndim != 3 or state.shape[0] != reference.num_nodes:
        raise ValueError(f"state must have shape ({reference.num_nodes}, K, nvar).")
    if not np.all(np.isfinite(state)):
        raise ValueError("state must be finite.")
    return state[..., 0]


def element_gradient_indicator(state, reference: ReferenceTriangle | None = None) -> np.ndarray:
    """Density gradient in element coordinates relative to the mesh-wide density range.

    ``state`` is the nodal conserved state of shape (Np, K, nvar) with density
    as component 0. With ``rho_r`` and ``rho_s`` the nodal derivatives with
    respect to the reference coordinates (ADR 0008), the result is
    ``2 max_n max(|rho_r|, |rho_s|, |rho_s - rho_r|) / (max rho - min rho)``,
    where the range is taken over all nodes of the mesh (ADRs 0017 and 0019).
    The three terms are the derivatives along the element's three edges, so the
    result estimates the largest density change along an edge as a fraction of
    the total change and does not depend on the vertex order. It scales with
    the element size for a smooth field and stays near the jump for a
    discontinuity. It is 0 where the density is uniform, and for every element
    when the mesh-wide range is round-off.
    """
    reference = reference or build_reference_triangle()
    rho = _nodal_density(state, reference)
    density_range = rho.max() - rho.min()
    if density_range <= ROUNDOFF_FACTOR * np.abs(rho).max():
        return np.zeros(rho.shape[1])
    rho_r, rho_s = reference.dr @ rho, reference.ds @ rho
    along_edges = np.abs([rho_r, rho_s, rho_s - rho_r])  # (3, Np, K)
    return 2.0 * along_edges.max(axis=(0, 1)) / density_range


def modal_indicator(state, reference: ReferenceTriangle | None = None) -> np.ndarray:
    """Fraction of each element's density energy in its highest-degree modes.

    ``state`` is the nodal conserved state of shape (Np, K, nvar) with density
    as component 0. The result is the Persson-Peraire indicator
    ``sum(c_ij^2, i + j = p) / sum(c_ij^2)`` of the orthonormal modal
    coefficients ``c = V^-1 rho`` (ADR 0016). It lies in [0, 1], does not depend
    on the element size or shape, and is 0 for a polynomial of degree below
    ``p`` and for zero density.

    The stored state is the output of the ADR 0010 limiter, so a limited
    (linear) element has an indicator of 0 even where it contains a shock.
    """
    reference = reference or build_reference_triangle()
    rho = _nodal_density(state, reference)
    coefficients = np.linalg.solve(reference.vandermonde, rho)
    top = np.array([i + j == reference.degree for i, j in mode_indices(reference.degree)])
    energy = np.sum(coefficients**2, axis=0)
    top_energy = np.sum(coefficients[top] ** 2, axis=0)
    return np.divide(top_energy, energy, out=np.zeros_like(energy), where=energy > 0.0)


def _split_with_closure(mesh: TriangleMesh, marked: np.ndarray) -> tuple[TriangleMesh, np.ndarray]:
    """Red-green-blue closure of the ``marked`` elements, without the limiter check (ADR 0018)."""
    num_elements = mesh.num_elements
    elements = mesh.elements
    num_vertices = len(mesh.vertices)

    keys = np.sort(np.stack([elements, np.roll(elements, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
    edges, edge_of_face = np.unique(keys, axis=0, return_inverse=True)
    edge_of_face = edge_of_face.reshape(num_elements, NUM_FACES)

    # Of equally long edges, the one with the lowest number counts as the longest,
    # so that neither round-off nor an element's starting vertex decides.
    start, end = mesh.vertices[edges[:, 0]], mesh.vertices[edges[:, 1]]
    length = np.linalg.norm(end - start, axis=1)[edge_of_face]
    tied = length >= (1.0 - EDGE_TIE_TOLERANCE) * length.max(axis=1, keepdims=True)
    longest = np.argmin(np.where(tied, edge_of_face, len(edges)), axis=1)
    longest_edge = edge_of_face[np.arange(num_elements), longest]

    split = np.zeros(len(edges), dtype=bool)
    split[edge_of_face[marked]] = True
    while True:
        required = longest_edge[split[edge_of_face].any(axis=1)]
        if split[required].all():
            break
        split[required] = True

    midpoint_vertex = np.full(len(edges), -1, dtype=np.int64)
    midpoint_vertex[split] = num_vertices + np.arange(np.count_nonzero(split))
    vertices = np.concatenate([mesh.vertices, 0.5 * (start[split] + end[split])])

    # m[:, i] is the midpoint of the edge from local vertex i to i + 1, or -1 if
    # that edge is not split. a, b, c are the vertices from the longest edge a-b
    # on, and ab, bc, ca are the midpoints between them.
    m = midpoint_vertex[edge_of_face]
    v0, v1, v2 = elements.T
    m0, m1, m2 = m.T
    turn = (longest[:, None] + np.arange(NUM_FACES)) % NUM_FACES
    a, b, c = np.take_along_axis(elements, turn, axis=1).T
    ab, bc, ca = np.take_along_axis(m, turn, axis=1).T
    children = np.full((num_elements, 4, 3), -1, dtype=np.int64)
    children[:, 0] = elements
    for pattern, triangles in (
        ((ab >= 0) & (bc < 0) & (ca < 0), [(a, ab, c), (ab, b, c)]),
        ((ab >= 0) & (bc >= 0) & (ca < 0), [(a, ab, c), (ab, b, bc), (ab, bc, c)]),
        ((ab >= 0) & (bc < 0) & (ca >= 0), [(a, ab, ca), (ca, ab, c), (ab, b, c)]),
        ((ab >= 0) & (bc >= 0) & (ca >= 0), [(v0, m0, m2), (m0, v1, m1), (m2, m1, v2), (m0, m1, m2)]),
    ):
        children[pattern, : len(triangles)] = np.array(triangles)[..., pattern].transpose(2, 0, 1)
    present = children[..., 0] >= 0
    parent = np.nonzero(present)[0]

    edge_keys = edges[:, 0] * num_vertices + edges[:, 1]
    boundary_edges = {}
    for tag, pairs in mesh.boundary_edges.items():
        low, high = pairs.min(axis=1), pairs.max(axis=1)
        position = np.searchsorted(edge_keys, low * num_vertices + high)
        position = np.minimum(position, len(edge_keys) - 1)
        if len(pairs) and np.any(edge_keys[position] != low * num_vertices + high):
            raise ValueError(f"Boundary edges tagged {tag!r} are not edges of any element.")
        halves = split[position]
        mid = midpoint_vertex[position][halves]
        cut = pairs[halves]
        boundary_edges[tag] = np.concatenate(
            [
                pairs[~halves],
                np.stack([cut[:, 0], mid], axis=-1),
                np.stack([mid, cut[:, 1]], axis=-1),
            ]
        )
    return TriangleMesh(vertices=vertices, elements=children[present], boundary_edges=boundary_edges), parent


def refine_elements(
    mesh: TriangleMesh, marked, *, limiter_compatible: bool = True
) -> tuple[TriangleMesh, np.ndarray]:
    """Split the ``marked`` elements into four and close the mesh (ADRs 0014 and 0018).

    Neighbors are split across their longest edge, into two to four elements,
    as needed to keep the mesh conforming. With ``limiter_compatible`` (the
    default), the parent of every new element that the ADR 0010 limiter would
    reject is also split into four, and the check repeats, so that
    ``EulerSolver`` accepts the result. If that parent is already split into
    four, the parents of the element's neighbors are split instead. This needs
    a tagged mesh. Elements of ``mesh`` that the limiter already rejects are not
    treated as failures.

    Returns the refined mesh and ``parent``, the old element index of each new
    element. Children of one parent are contiguous, in the order of their
    parents. Split boundary edges keep their tag.
    """
    num_elements = mesh.num_elements
    marked = np.array(marked, dtype=bool)
    if marked.shape != (num_elements,):
        raise ValueError(f"marked must have shape ({num_elements},).")
    refined, parent = _split_with_closure(mesh, marked)
    if not limiter_compatible:
        return refined, parent

    inherited = None
    while True:
        connectivity = build_connectivity(refined)
        rejected = rejected_elements(connectivity, element_geometry(refined))
        if rejected.any() and inherited is None:
            inherited = rejected_elements(build_connectivity(mesh), element_geometry(mesh))
        if inherited is not None:
            rejected &= ~inherited[parent]
        if not rejected.any():
            return refined, parent
        # A rejected element whose parent is already split into four cannot be
        # helped by splitting that parent again; its differently sized
        # neighbors are split instead.
        is_red = np.bincount(parent, minlength=num_elements) == 4
        neighbors = connectivity.neighbor_element[rejected & is_red[parent]].ravel()
        candidates = np.unique(
            np.concatenate([parent[rejected], parent[neighbors[neighbors >= 0]]])
        )
        candidates = candidates[~is_red[candidates]]
        if candidates.size == 0:
            raise ValueError(
                f"{int(rejected.sum())} refined elements have no nonnegative Cockburn-Shu "
                "neighbor coefficients (ADR 0010) and splitting more elements does not help. "
                "Mark fewer elements, or start from a mesh with better-shaped elements."
            )
        marked[candidates] = True
        refined, parent = _split_with_closure(mesh, marked)


def transfer_state(
    mesh: TriangleMesh,
    refined: TriangleMesh,
    parent: np.ndarray,
    state,
    reference: ReferenceTriangle | None = None,
) -> np.ndarray:
    """Restrict a nodal state from ``mesh`` to its refinement ``refined``.

    Each child node takes the value of its parent's degree-four polynomial at
    the same physical point, which is exact because a child lies inside its
    parent. Elements that were not split copy their values (ADR 0014).
    """
    reference = reference or build_reference_triangle()
    state = _check_state(mesh, reference, state)
    parent = np.asarray(parent)
    x, y = node_coordinates(refined, reference.r, reference.s)  # (Np, K_new)

    corners = mesh.vertices[mesh.elements[parent]]  # (K_new, 3, 2)
    origin = corners[:, 0]
    jacobian = np.stack([corners[:, 1] - origin, corners[:, 2] - origin], axis=-1)  # (K_new, 2, 2)
    offset = np.stack([x, y], axis=-1) - origin[None]  # (Np, K_new, 2)
    local = np.linalg.solve(jacobian[None], offset[..., None])[..., 0]  # (Np, K_new, 2)
    r, s = 2.0 * local[..., 0] - 1.0, 2.0 * local[..., 1] - 1.0

    vandermonde = vandermonde_2d(reference.degree, r.ravel(), s.ravel())
    interpolation = (vandermonde @ np.linalg.inv(reference.vandermonde)).reshape(r.shape + (-1,))
    transferred = np.einsum("nkj,jkv->nkv", interpolation, state[:, parent])

    unsplit = np.bincount(parent, minlength=mesh.num_elements)[parent] == 1
    transferred[:, unsplit] = state[:, parent[unsplit]]
    return transferred


def refine_by_gradient(
    mesh: TriangleMesh,
    state,
    *,
    threshold: float,
    min_edge_length: float = 0.0,
) -> RefinementResult:
    """Refine the elements with the largest density gradient (ADR 0014).

    Args:
        mesh: The mesh to refine.
        state: Nodal conserved state, shape (Np, K, 4), density first.
        threshold: Relative threshold in (0, 1]. An element is marked when its
            gradient indicator is at least ``threshold`` times the largest
            indicator of the mesh. There is no default (ADR 0014).
        min_edge_length: Elements whose longest edge is at most this length
            are never marked.

    Returns:
        The refined mesh with the transferred state. Marked elements become
        four elements; neighbors are split as needed to keep the mesh
        conforming and acceptable to the ADR 0010 limiter, so more elements
        than the marked ones may be refined. The mesh must be tagged.
    """
    _check_marking_arguments("threshold", threshold, min_edge_length)
    reference = build_reference_triangle()
    state = _check_state(mesh, reference, state)

    indicator = gradient_indicator(mesh, state, reference)
    edge_length = element_geometry(mesh).edge_length
    noise = ROUNDOFF_FACTOR * np.abs(state[..., 0]).max() / edge_length.min()
    largest = indicator.max()
    marked = np.zeros(mesh.num_elements, dtype=bool)
    if largest > noise:
        marked = (indicator >= threshold * largest) & (edge_length.max(axis=1) > min_edge_length)

    return _refine_marked(mesh, state, reference, indicator, marked)


def _refine_marked(
    mesh: TriangleMesh, state: np.ndarray, reference: ReferenceTriangle, indicator: np.ndarray, marked: np.ndarray
) -> RefinementResult:
    refined, parent = refine_elements(mesh, marked)
    return RefinementResult(
        mesh=refined,
        state=_read_only(transfer_state(mesh, refined, parent, state, reference)),
        parent=_read_only(parent),
        indicator=_read_only(indicator),
        marked=_read_only(marked),
    )


def refine_by_modal_decay(
    mesh: TriangleMesh,
    state,
    *,
    tolerance: float,
    min_edge_length: float = 0.0,
) -> RefinementResult:
    """Refine the elements whose highest-degree modes carry too much density (ADR 0016).

    Args:
        mesh: The mesh to refine.
        state: Nodal conserved state, shape (Np, K, 4), density first.
        tolerance: Absolute bound in (0, 1] on :func:`modal_indicator`. An
            element is marked when its indicator is at least ``tolerance``. The
            indicator is dimensionless, so the same value means the same
            resolution on every mesh and flow. There is no default.
        min_edge_length: Elements whose longest edge is at most this length
            are never marked.

    Returns:
        The refined mesh with the transferred state, as for
        :func:`refine_by_gradient`. The indicator reads the limited state, so
        it is 0 in linear (limited) elements and does not find a shock that the
        ADR 0010 limiter has flattened; combine it with
        :func:`gradient_indicator` for such flows (ADR 0016).
    """
    _check_marking_arguments("tolerance", tolerance, min_edge_length)
    reference = build_reference_triangle()
    state = _check_state(mesh, reference, state)

    indicator = modal_indicator(state, reference)
    edge_length = element_geometry(mesh).edge_length
    marked = (indicator >= tolerance) & (edge_length.max(axis=1) > min_edge_length)
    return _refine_marked(mesh, state, reference, indicator, marked)


def refine_by_element_gradient(
    mesh: TriangleMesh,
    state,
    *,
    tolerance: float,
    min_edge_length: float = 0.0,
) -> RefinementResult:
    """Refine the elements whose density changes too much along an edge (ADRs 0017 and 0019).

    Args:
        mesh: The mesh to refine.
        state: Nodal conserved state, shape (Np, K, 4), density first.
        tolerance: Absolute bound in (0, 1] on :func:`element_gradient_indicator`.
            An element is marked when its indicator is at least ``tolerance``.
            The indicator scales with the element size for a smooth field, so
            repeated refinement of a smooth feature stops by itself. There is
            no default.
        min_edge_length: Elements whose longest edge is at most this length
            are never marked. A discontinuity is never resolved to a
            tolerance, so recursive refinement of a shock needs it.

    Returns:
        The refined mesh with the transferred state, as for
        :func:`refine_by_gradient`.
    """
    _check_marking_arguments("tolerance", tolerance, min_edge_length)
    reference = build_reference_triangle()
    state = _check_state(mesh, reference, state)

    indicator = element_gradient_indicator(state, reference)
    edge_length = element_geometry(mesh).edge_length
    marked = (indicator >= tolerance) & (edge_length.max(axis=1) > min_edge_length)
    return _refine_marked(mesh, state, reference, indicator, marked)
