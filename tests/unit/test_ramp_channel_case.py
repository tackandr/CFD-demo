"""Unit tests for the ramp channel case and its staged refinement (ADR 0020)."""

from __future__ import annotations

import numpy as np

from cfd_demo.cases import ramp_channel, run_ramp_channel
from cfd_demo.euler import pressure


def test_ramp_channel_is_solved_on_three_successively_refined_grids():
    """ADR 0020: a coarse run followed by two refinements, each keeping the
    boundary conditions and starting from the transferred solution."""
    case = ramp_channel(8, 4, flux="rusanov", limiter="minmod")
    levels = run_ramp_channel(case, coarse_time=0.1, refined_time=0.05)

    assert [level.result.time for level in levels] == [0.1, 0.05, 0.05]
    assert levels[0].solver is case.solver
    counts = [level.solver.mesh.num_elements for level in levels]
    assert counts[0] < counts[1] < counts[2]
    for level in levels:
        assert level.solver.boundary_conditions == case.solver.boundary_conditions
        assert level.result.state.shape == level.solver.state_shape
        assert np.all(level.result.state[..., 0] > 0.0)
        assert np.all(pressure(level.result.state, level.solver.config.gamma) > 0.0)
