import numpy as np

from surfboard.board import Board
from surfboard.cut import profile, section, span
from surfboard.templates import longboard


def test_dimensions():
    """Length, width and height of the longboard (p = 3) match its parameters, (3)."""
    board = longboard.board
    z0, _, z1, _ = profile(board).bounds
    x0, _, x1, _ = section(board, 0).bounds
    y0, y1 = span(profile(board), 0)
    expected = [board.length - board.tail_cut, board.width, board.height]
    np.testing.assert_allclose([z1 - z0, x1 - x0, y1 - y0], expected, rtol=1e-3, atol=0)


def test_convergence():
    """Section and profile areas of the ellipsoid converge at second order [10], [9]."""
    board = Board()
    W, H, L = board.width, board.height, board.length
    exact = np.pi / 4 * H * np.array([W, L])
    error = [
        np.abs([section(board, 0, n).area, profile(board, n).area] / exact - 1)
        for n in (200, 400)
    ]
    np.testing.assert_allclose(error[0] / error[1], 4, rtol=0.1, atol=0)
