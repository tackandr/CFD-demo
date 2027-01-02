"""Two-dimensional compressible Euler solver using nodal DG methods in JAX.

Importing this package enables JAX 64-bit mode (ADR 0006).
"""

import jax

jax.config.update("jax_enable_x64", True)

from .boundary import ExactState, FixedState, PressureOutlet, SlipWall  # noqa: E402
from .cases import (  # noqa: E402
    ObliqueShock,
    ObliqueShockCase,
    RampChannelCase,
    RampChannelLevel,
    SodShockTube,
    maximum_deflection_angle,
    oblique_shock,
    oblique_shock_final_time,
    oblique_shock_solution,
    ramp_channel,
    run_ramp_channel,
    sod_shock_tube,
)
from .fluxes import INTERFACE_FLUXES, get_interface_flux  # noqa: E402
from .limiters import LIMITER_FUNCTIONS, get_limiter_function  # noqa: E402
from .mesh import TriangleMesh, ramp_channel_mesh, rectangle_mesh, sheared_rectangle_mesh  # noqa: E402
from .refinement import (  # noqa: E402
    RefinementResult,
    refine_by_element_gradient,
    refine_by_gradient,
    refine_by_modal_decay,
)
from .solver import EulerSolver, RunResult, SolverConfig, SolverError  # noqa: E402

__all__ = [
    "INTERFACE_FLUXES",
    "LIMITER_FUNCTIONS",
    "EulerSolver",
    "ExactState",
    "FixedState",
    "ObliqueShock",
    "ObliqueShockCase",
    "PressureOutlet",
    "RampChannelCase",
    "RampChannelLevel",
    "RefinementResult",
    "RunResult",
    "SlipWall",
    "SodShockTube",
    "SolverConfig",
    "SolverError",
    "TriangleMesh",
    "get_interface_flux",
    "get_limiter_function",
    "maximum_deflection_angle",
    "oblique_shock",
    "oblique_shock_final_time",
    "oblique_shock_solution",
    "ramp_channel",
    "ramp_channel_mesh",
    "rectangle_mesh",
    "refine_by_element_gradient",
    "refine_by_gradient",
    "refine_by_modal_decay",
    "run_ramp_channel",
    "sheared_rectangle_mesh",
    "sod_shock_tube",
]
