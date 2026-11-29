"""Tests of the verification diagnostics (ADRs 0005, 0006, 0011).

The L1 errors of the ADR 0005 and ADR 0011 checks are integrated with these
rules after splitting elements along the exact discontinuities, and the
ADR 0011 shock angle samples the solution on vertical lines. The tests need
no solver run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cfd_demo.mesh import node_coordinates, rectangle_mesh, sheared_rectangle_mesh
from cfd_demo.reference_element import build_reference_triangle

from . import diagnostics as dg

WALL_SLOPE = math.tan(math.radians(10.0))
SHOCK_ANGLE = math.radians(39.3)
# Line a x + b y = c through the corner; a x + b y - c > 0 on the post-shock side.
SHOCK_LINE = (math.sin(SHOCK_ANGLE), -math.cos(SHOCK_ANGLE), 0.0)
CORE_BOUNDS = [0.2, 0.9]


@pytest.mark.parametrize(
    "mesh, breakpoints, lines, area, moment",
    [
        (rectangle_mesh(20, 2, (0.0, 1.0), (0.0, 0.1)), [0.26336, 0.68549], [], 0.1, 1.0 / 600.0),
        (sheared_rectangle_mesh(8, 8, slope=WALL_SLOPE), CORE_BOUNDS, [SHOCK_LINE], 1.0, WALL_SLOPE / 4.0 + 1.0 / 6.0),
    ],
    ids=["sod", "oblique"],
)
def test_quadrature_integrates_polynomials(mesh, breakpoints, lines, area, moment):
    """The domain area and the integral of x**2 y, with and without splitting."""
    for quadrature in (dg.build_quadrature(mesh), dg.build_quadrature(mesh, breakpoints, lines=lines)):
        assert quadrature.area == pytest.approx(area, rel=1e-12)
        assert np.sum(quadrature.weight * quadrature.x**2 * quadrature.y) == pytest.approx(moment, rel=1e-12)


def test_split_elements_follow_the_lines():
    """Every sub-triangle has positive area and lies on one side of each cut,
    also where the shock line passes through the corner vertex, and the
    post-shock part has the exact wedge area (ADR 0011 check 2)."""
    mesh = sheared_rectangle_mesh(8, 8, slope=WALL_SLOPE)
    quadrature = dg.build_quadrature(mesh, CORE_BOUNDS, lines=[SHOCK_LINE])
    assert np.all(quadrature.weight.sum(axis=1) > 0.0)
    a, b, c = SHOCK_LINE
    shock_distance = a * quadrature.x + b * quadrature.y - c
    for distance in (shock_distance, quadrature.x - CORE_BOUNDS[0], quadrature.x - CORE_BOUNDS[1]):
        assert np.all((distance.min(axis=1) > 0.0) | (distance.max(axis=1) < 0.0))
    behind = shock_distance.mean(axis=1) > 0.0
    wedge = 0.5 * (math.tan(SHOCK_ANGLE) - WALL_SLOPE)
    assert np.sum(quadrature.weight[behind]) == pytest.approx(wedge, rel=1e-12)


def test_vertical_line_sampling_reproduces_polynomials():
    """The ADR 0011 shock scan evaluates the nodal solution on vertical lines,
    including element edges and the domain boundary."""
    reference = build_reference_triangle(4)
    mesh = sheared_rectangle_mesh(5, 4, slope=WALL_SLOPE)
    x, y = node_coordinates(mesh, reference.r, reference.s)

    def field(x, y):
        return np.stack([1.0 + x**4 - 2.0 * x * y**3, x**2 * y**2 + y], axis=-1)

    coefficients = dg.nodal_coefficients(field(x, y), reference.r, reference.s, reference.degree)
    for x0 in (0.0, 0.37, 0.4, 1.0):
        y0 = np.linspace(x0 * WALL_SLOPE, x0 * WALL_SLOPE + 1.0, 41)
        sampled = dg.sample_vertical_line(coefficients, mesh, x0, y0, reference.degree)
        assert np.allclose(sampled, field(np.full_like(y0, x0), y0), rtol=0.0, atol=1e-11)
    with pytest.raises(ValueError, match="outside"):
        dg.sample_vertical_line(coefficients, mesh, 0.5, np.array([-0.5]), reference.degree)
