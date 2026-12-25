import numpy as np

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
