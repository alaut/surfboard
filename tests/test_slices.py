import numpy as np
import pyvista as pv
from scipy.constants import inch, milli

from surfboard.board import Board
from surfboard.infill import Infill
from surfboard.slices import layers, mesh, stack

BOARD = Board()  # undeformed: an ellipsoid of axes W, H, L
W, H, L = BOARD.width, BOARD.height, BOARD.length


def enclosed(surface: pv.PolyData) -> float:
    """Volume inside the outermost closed surface less the volumes it encloses."""
    bodies = surface.split_bodies()
    v = sorted(b.extract_surface(algorithm=None).volume for b in bodies)
    return v[-1] - sum(v[:-1])


def test_layers():
    """Sheets of thickness t start t/2 past the tail cut and stop at the nose, (8)."""
    board = Board(tail_cut=4 * inch)
    t = 0.5 * inch
    z = layers(board, t)
    first = board.tail_cut - board.length / 2 + t / 2
    np.testing.assert_allclose([z[0], *np.diff(z)], [first, *[t] * (len(z) - 1)])
    assert len(z) == int(np.ceil((board.length - board.tail_cut) / t - 0.5))


def test_stack_areas():
    """Sections of the ellipsoid have area pi W H (1 - (2z/L)^2) / 4 [9]."""
    z, parts = stack(BOARD, 4 * inch)
    expected = np.pi / 4 * W * H * (1 - (2 * z / L) ** 2)
    np.testing.assert_allclose([p.area for p in parts], expected, rtol=1e-3, atol=0)


def test_volume():
    """Mesh volumes of the solid and of the shell match the ellipsoids [5], [9]."""
    w = Infill().wall
    solid = np.pi / 6 * W * H * L
    shell = solid - np.pi / 6 * (W - 2 * w) * (H - 2 * w) * (L - 2 * w)
    volumes = [
        mesh(BOARD, 2 * milli).volume,
        enclosed(mesh(BOARD, 2 * milli, Infill(kind=None))),
    ]
    np.testing.assert_allclose(volumes, [solid, shell], rtol=2e-3, atol=0)


def test_convergence():
    """Marching cubes volume error falls as h^2: halving h divides it by 4 [5]."""
    solid = np.pi / 6 * W * H * L
    error = [abs(mesh(BOARD, h).volume - solid) for h in (8 * milli, 4 * milli)]
    np.testing.assert_allclose(error[0] / error[1], 4, rtol=0.1, atol=0)
