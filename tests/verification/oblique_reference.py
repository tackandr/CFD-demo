"""Independent exact solution of the steady weak oblique shock (ADR 0011).

Test-side reference implemented with NumPy only (ADR 0006): it must not reuse
solver kernels or the case setup's relations. The weak-shock angle uses the
closed-form root of the theta-beta-M cubic (Thompson, *Compressible-Fluid
Dynamics*, 1972; see also Wolf, AIAA J. 31, 1993), and the post-shock state
uses the Prandtl relation for the normal velocity component, rather than the
bisection and Mach-number relations of the case setup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def weak_shock_angle(mach: float, wall_angle: float, gamma: float) -> float:
    """Weak oblique-shock angle in radians for a wall angle in radians."""
    m2 = mach * mach
    tan2 = np.tan(wall_angle) ** 2
    a = 1.0 + 0.5 * (gamma - 1.0) * m2
    lam = np.sqrt((m2 - 1.0) ** 2 - 3.0 * a * (1.0 + 0.5 * (gamma + 1.0) * m2) * tan2)
    chi = ((m2 - 1.0) ** 3 - 9.0 * a * (a + 0.25 * (gamma + 1.0) * m2 * m2) * tan2) / lam**3
    tan_beta = (m2 - 1.0 + 2.0 * lam * np.cos((4.0 * np.pi + np.arccos(chi)) / 3.0)) / (
        3.0 * a * np.tan(wall_angle)
    )
    return float(np.arctan(tan_beta))


def deflection_angle(mach: float, shock_angle: float, gamma: float) -> float:
    """Flow deflection in radians from the shock angle (theta-beta-M)."""
    sin2 = np.sin(shock_angle) ** 2
    ratio = (mach**2 * sin2 - 1.0) / (mach**2 * (gamma + np.cos(2.0 * shock_angle)) + 2.0)
    return float(np.arctan(2.0 / np.tan(shock_angle) * ratio))


@dataclass(frozen=True)
class ObliqueShockReference:
    """Piecewise-constant steady flow past a wall corner at the origin.

    Angles are in radians; states are primitive ``(rho, u, v, p)``.
    """

    mach: float
    wall_angle: float
    shock_angle: float
    gamma: float
    upstream: tuple[float, float, float, float]
    downstream: tuple[float, float, float, float]

    def sample(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
        """Exact ``(rho, u, v, p)`` at the points ``(x, y)``."""
        behind = y < x * np.tan(self.shock_angle)
        return tuple(np.where(behind, d, u) for u, d in zip(self.upstream, self.downstream))

    def shock_distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance from the shock line, positive on the post-shock side."""
        return x * np.sin(self.shock_angle) - y * np.cos(self.shock_angle)


def oblique_shock_reference(mach: float, wall_angle_degrees: float, gamma: float) -> ObliqueShockReference:
    """Exact weak oblique shock for the ADR 0011 upstream state
    ``(1, mach, 0, 1/gamma)``."""
    theta = np.radians(wall_angle_degrees)
    beta = weak_shock_angle(mach, theta, gamma)
    rho1, u1, p1 = 1.0, mach, 1.0 / gamma

    # Normal and tangential velocity components relative to the shock.
    w1 = u1 * np.sin(beta)
    tangential = u1 * np.cos(beta)
    # Prandtl relation w1 w2 = a*^2, with the critical speed from the
    # total enthalpy of the normal motion.
    normal_enthalpy = gamma / (gamma - 1.0) * p1 / rho1 + 0.5 * w1 * w1
    critical_speed_squared = 2.0 * (gamma - 1.0) / (gamma + 1.0) * normal_enthalpy
    w2 = critical_speed_squared / w1
    rho2 = rho1 * w1 / w2
    p2 = p1 + rho1 * w1 * (w1 - w2)
    # Tangent (cos beta, sin beta) and downstream normal (sin beta, -cos beta).
    u2 = tangential * np.cos(beta) + w2 * np.sin(beta)
    v2 = tangential * np.sin(beta) - w2 * np.cos(beta)
    return ObliqueShockReference(
        mach=float(mach),
        wall_angle=float(theta),
        shock_angle=beta,
        gamma=float(gamma),
        upstream=(rho1, u1, 0.0, p1),
        downstream=(float(rho2), float(u2), float(v2), float(p2)),
    )
