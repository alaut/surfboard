import numpy as np
from scipy.constants import milli

from surfboard import stl
from surfboard.board import Board
from surfboard.slices import mesh


def test_ellipse():
    """Central mesh sections of the ellipsoid have areas pi W H / 4, pi L H / 4 [9]."""
    board = Board()
    surface = mesh(board, 4 * milli)
    areas = [
        stl.section(surface, "z", (0, 0, 0), (0, 1)).area,
        stl.section(surface, "x", (0, 0, 0), (2, 1)).area,
    ]
    expected = np.pi / 4 * board.height * np.array([board.width, board.length])
    np.testing.assert_allclose(areas, expected, rtol=1e-2, atol=0)
