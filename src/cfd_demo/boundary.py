"""Boundary conditions applied through the numerical flux (ADRs 0007, 0012).

A boundary condition only supplies the exterior state of the selected
interface flux; it never modifies interior values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SLIP_WALL = 1
FIXED_STATE = 2
EXACT_STATE = 3


@dataclass(frozen=True)
class SlipWall:
    """Inviscid wall: the exterior state mirrors the interior trace, with the
    same density, total energy, and tangential momentum and reversed normal
    momentum."""

    kind: int = SLIP_WALL


@dataclass(frozen=True)
class FixedState:
    """Prescribed constant exterior state in conserved variables
    ``(rho, rho*u, rho*v, E)``."""

    state: tuple[float, float, float, float]
    kind: int = FIXED_STATE

    def __post_init__(self) -> None:
        state = tuple(float(value) for value in self.state)
        if len(state) != 4 or not np.all(np.isfinite(state)):
            raise ValueError("FixedState needs four finite conserved values.")
        object.__setattr__(self, "state", state)

    @classmethod
    def from_primitive(cls, rho: float, u: float, v: float, p: float, gamma: float) -> FixedState:
        energy = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
        return cls((rho, rho * u, rho * v, energy))


@dataclass(frozen=True)
class ExactState:
    """Exterior states from a known exact solution (ADR 0012).

    ``state_at(x, y)`` maps coordinate arrays of equal shape to conserved
    states ``(rho, rho*u, rho*v, E)`` of shape ``x.shape + (4,)``. It is
    evaluated once at every boundary face node when the solver is built. This
    condition is intended for verification cases with an analytic solution.
    """

    state_at: Callable[[np.ndarray, np.ndarray], np.ndarray]
    kind: int = EXACT_STATE

    def __post_init__(self) -> None:
        if not callable(self.state_at):
            raise TypeError("ExactState needs a callable state_at(x, y).")

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Conserved exterior states at the points ``(x, y)``."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        values = np.asarray(self.state_at(x, y), dtype=np.float64)
        if values.shape != x.shape + (4,):
            raise ValueError(f"ExactState function returned shape {values.shape}, expected {x.shape + (4,)}.")
        if not np.all(np.isfinite(values)):
            raise ValueError("ExactState function returned non-finite states.")
        return values


BoundaryCondition = SlipWall | FixedState | ExactState
