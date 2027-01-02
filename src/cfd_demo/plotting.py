"""Two-dimensional matplotlib plots of meshes, solutions, and the oblique shock
case (ADRs 0013, 0015, and 0021).

This module requires matplotlib, which is an optional dependency
(``uv sync --extra plot``); ``import cfd_demo`` does not import it.
"""

from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.axes import Axes
    from matplotlib.collections import LineCollection
    from matplotlib.tri import Triangulation
except ImportError as error:
    raise ImportError(
        "cfd_demo.plotting requires matplotlib; install the 'plot' extra, for example with `uv sync --extra plot`."
    ) from error

from .boundary import SlipWall
from .cases import ObliqueShockCase
from .euler import conserved_to_primitive
from .mesh import TriangleMesh
from .solver import EulerSolver

_FIELDS = {
    "density": "Density",
    "pressure": "Pressure",
    "mach": "Mach number",
    "u": "Velocity u",
    "v": "Velocity v",
}
PLOT_FIELDS = tuple(_FIELDS)


def field_values(state: np.ndarray, field: str, gamma: float) -> np.ndarray:
    """Nodal values of ``field`` for the conserved ``state`` of shape (..., 4)."""
    if field not in _FIELDS:
        raise ValueError(f"Unknown field {field!r}; choose one of {', '.join(PLOT_FIELDS)}.")
    rho, u, v, p = conserved_to_primitive(np.asarray(state, dtype=np.float64), gamma)
    if field == "density":
        return rho
    if field == "pressure":
        return p
    if field == "u":
        return u
    if field == "v":
        return v
    return np.hypot(u, v) / np.sqrt(gamma * p / rho)


def element_triangulation(solver: EulerSolver) -> Triangulation:
    """Triangulation with a private copy of each element's nodes.

    The nodes of the reference triangle are triangulated once and replicated for
    every element, so the plotted field stays discontinuous across element
    faces. Point ``k * Np + i`` is node ``i`` of element ``k``.
    """
    reference = solver.reference
    sub_triangles = Triangulation(reference.r, reference.s).triangles
    x, y = solver.node_coordinates()
    num_nodes, num_elements = x.shape
    offsets = num_nodes * np.arange(num_elements)[:, None, None]
    triangles = (sub_triangles[None] + offsets).reshape(-1, 3)
    return Triangulation(x.T.ravel(), y.T.ravel(), triangles)


def _shock_segment(case: ObliqueShockCase) -> np.ndarray:
    """Exact shock line from the wall corner, clipped to the domain, shape (2, 2)."""
    exact = case.exact
    vertices = case.solver.mesh.vertices
    height = np.max(vertices[:, 1] - exact.wall_slope * vertices[:, 0])
    x_end = min(vertices[:, 0].max(), height / (exact.shock_slope - exact.wall_slope))
    return np.array([[0.0, 0.0], [x_end, x_end * exact.shock_slope]])


def plot_mesh(mesh: TriangleMesh, *, ax: Axes | None = None, color: str = "0.2", linewidth: float = 0.5) -> Axes:
    """Plot the element edges of a triangle mesh (ADR 0015).

    Args:
        mesh: Any conforming mesh, for example from :func:`cfd_demo.rectangle_mesh`
            or :func:`cfd_demo.refine_by_gradient`.
        ax: Axes to draw on; a new figure is created with
            ``matplotlib.pyplot.subplots`` if omitted.
        color: Matplotlib color of the edges.
        linewidth: Line width of the edges.

    Returns:
        The axes holding the plot. The caller shows or saves the figure.
    """
    if ax is None:
        _, ax = plt.subplots()
    ax.triplot(Triangulation(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.elements), color=color, linewidth=linewidth)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Mesh: {mesh.num_elements} elements")
    return ax


def _draw_field(
    solver: EulerSolver, state: np.ndarray, field: str, ax: Axes | None, show_mesh: bool, cmap: str
) -> Axes:
    """Draw ``field`` element by element, with its colorbar and optionally the mesh."""
    state = np.asarray(state, dtype=np.float64)
    if state.shape != solver.state_shape:
        raise ValueError(f"Expected a state of shape {solver.state_shape}, got {state.shape}.")
    values = field_values(state, field, solver.config.gamma)

    if ax is None:
        _, ax = plt.subplots()
    triangulation = element_triangulation(solver)
    image = ax.tripcolor(triangulation, values.T.ravel(), shading="gouraud", cmap=cmap)
    ax.figure.colorbar(image, ax=ax, label=_FIELDS[field])
    if show_mesh:
        mesh = solver.mesh
        edges = Triangulation(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.elements)
        ax.triplot(edges, color="0.7", linewidth=0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def _draw_walls(ax: Axes, mesh: TriangleMesh, edges: np.ndarray) -> None:
    ax.add_collection(LineCollection(mesh.vertices[edges], colors="black", linewidths=2.0, label="Wall"))


def plot_solution(
    solver: EulerSolver,
    state: np.ndarray,
    field: str = "density",
    *,
    ax: Axes | None = None,
    show_mesh: bool = False,
    cmap: str = "viridis",
) -> Axes:
    """Plot ``field`` of a nodal solution of any case (ADR 0021).

    Args:
        solver: The solver that ``state`` belongs to, for example
            ``case.solver`` or ``RampChannelLevel.solver``.
        state: Nodal conserved solution of shape ``solver.state_shape``.
        field: One of ``density``, ``pressure``, ``mach``, ``u``, or ``v``.
        ax: Axes to draw on; a new figure is created with
            ``matplotlib.pyplot.subplots`` if omitted.
        show_mesh: Also draw the element edges.
        cmap: Matplotlib colormap name.

    Returns:
        The axes holding the plot, with slip walls in black; the colorbar is
        added to its figure. The caller shows or saves the figure.

    Raises:
        ValueError: If ``field`` is unknown or ``state`` has the wrong shape.
    """
    ax = _draw_field(solver, state, field, ax, show_mesh, cmap)
    mesh = solver.mesh
    walls = [
        mesh.boundary_edges[tag]
        for tag, condition in solver.boundary_conditions.items()
        if isinstance(condition, SlipWall)
    ]
    if walls:
        _draw_walls(ax, mesh, np.concatenate(walls))
    ax.set_title(f"{_FIELDS[field]} ({mesh.num_elements} elements)")
    return ax


def plot_oblique_shock(
    case: ObliqueShockCase,
    state: np.ndarray,
    field: str = "density",
    *,
    ax: Axes | None = None,
    show_mesh: bool = False,
    show_exact_shock: bool = True,
    cmap: str = "viridis",
) -> Axes:
    """Plot ``field`` of the nodal solution ``state`` of an oblique shock case.

    Args:
        case: Case from :func:`cfd_demo.oblique_shock`.
        state: Nodal conserved solution of shape ``case.solver.state_shape``,
            for example ``RunResult.state`` or ``case.initial_state``.
        field: One of ``density``, ``pressure``, ``mach``, ``u``, or ``v``.
        ax: Axes to draw on; a new figure is created with
            ``matplotlib.pyplot.subplots`` if omitted.
        show_mesh: Also draw the element edges.
        show_exact_shock: Overlay the exact shock line (dashed). The inclined
            wall is always drawn.
        cmap: Matplotlib colormap name.

    Returns:
        The axes holding the plot; the colorbar is added to its figure. The
        caller shows or saves the figure.

    Raises:
        ValueError: If ``field`` is unknown or ``state`` has the wrong shape.
    """
    ax = _draw_field(case.solver, state, field, ax, show_mesh, cmap)
    mesh = case.solver.mesh
    _draw_walls(ax, mesh, mesh.boundary_edges["bottom"])
    if show_exact_shock:
        (x0, y0), (x1, y1) = _shock_segment(case)
        ax.plot(
            [x0, x1],
            [y0, y1],
            color="white",
            linestyle="--",
            linewidth=1.5,
            path_effects=[patheffects.withStroke(linewidth=3.0, foreground="black")],
            label="Exact shock",
        )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    ax.set_title(f"{_FIELDS[field]} (M = {case.exact.mach:g}, wall angle {case.exact.wall_angle:g} deg)")
    return ax
