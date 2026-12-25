import numpy as np
import pytest
import torch
from scipy.constants import milli
from scipy.integrate import quad
from shapely import LineString, Point

from surfboard.board import Board
from surfboard.cut import profile, section
from surfboard.infill import Infill, gyroid, inner

BOARD = Board()  # undeformed: an ellipsoid of axes W, H, L


def ellipse(a: float, b: float) -> float:
    """Area of an ellipse of full axes a and b, pi a b / 4 [9]."""
    return np.pi / 4 * a * b


def test_shell_area():
    """Mid-plane sections of the shell are elliptic rings of width w, (4) [9]."""
    shell = Infill(kind=None)
    W, H, L, w = BOARD.width, BOARD.height, BOARD.length, shell.wall
    areas = [section(BOARD, 0, infill=shell).area, profile(BOARD, infill=shell).area]
    expected = [
        ellipse(W, H) - ellipse(W - 2 * w, H - 2 * w),
        ellipse(L, H) - ellipse(L - 2 * w, H - 2 * w),
    ]
    np.testing.assert_allclose(areas, expected, rtol=2e-3, atol=0)


def test_wall_thickness():
    """Construction check of (4): deck, bottom and rails at mid-plane are w thick."""
    shell = Infill(kind=None)
    ring = section(BOARD, 0, infill=shell)
    x0, y0, x1, y1 = ring.bounds
    deck = ring.intersection(LineString([(0, y0), (0, y1)]))
    rail = ring.intersection(LineString([(x0, 0), (x1, 0)]))
    lengths = [g.length for part in (deck, rail) for g in part.geoms]
    np.testing.assert_allclose(lengths, shell.wall, rtol=0, atol=0.3 * milli)


def test_spines():
    """Spine webs bridge the cavity and carry a bore of radius r, (5) [3]."""
    infill = Infill(kind="spines")
    cavity = inner(BOARD, infill)
    Wi, Hi, d, r = cavity.width, cavity.height, infill.spine_width, infill.core_radius
    web = [
        quad(lambda x: Hi * np.sqrt(1 - (2 * x / Wi) ** 2), xk - d / 2, xk + d / 2)[0]
        for xk in infill.spines
    ]
    shell = ellipse(BOARD.width, BOARD.height) - ellipse(Wi, Hi)
    part = section(BOARD, 0, infill=infill)
    np.testing.assert_allclose(
        part.area, shell + sum(web) - len(web) * np.pi * r**2, rtol=2e-3, atol=0
    )
    xk = infill.spines[-1]
    assert not part.contains(Point(xk, 0))
    assert part.contains(Point(xk, r + 2 * milli))
    assert not part.contains(Point(xk + d / 2 + 3 * milli, 0))


def test_gyroid():
    """Over one period, mean g^2 = 3/4 and max |g| = 3/2, (6) [4]."""
    s = torch.arange(64, dtype=torch.float64) / 64
    g = gyroid(*torch.meshgrid(s, s, s, indexing="ij"), lam=1.0).numpy()
    np.testing.assert_allclose(
        [np.mean(g**2), np.max(np.abs(g))], [0.75, 1.5], rtol=0, atol=1e-12
    )
    fill = [np.mean(np.abs(g) > t) for t in np.linspace(0, 1.5 + 1e-9, 16)]
    assert fill[0] == pytest.approx(1, abs=1e-3)
    assert fill[-1] == 0
    assert np.all(np.diff(fill) <= 0)


def test_invalid():
    """A wall of half the height or more, or an unknown kind, is rejected."""
    with pytest.raises(ValueError, match="wall"):
        inner(BOARD, Infill(wall=BOARD.height / 2))
    with pytest.raises(ValueError, match="kind"):
        Infill(kind="honeycomb")
