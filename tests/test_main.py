import ezdxf
import numpy as np
import pyvista as pv
from scipy.constants import inch, milli

from surfboard.__main__ import main
from surfboard.slices import layers
from surfboard.templates import shorty


def test_main(tmp_path):
    """A headless run writes frame and slice sheets and an STL in mm, (8)."""
    layer, spacing = 2 * inch, 8 * milli
    sizes = ["--layer", str(layer / milli), "--spacing", str(spacing / milli)]
    main(["shorty", "--headless", "--slices", "--out", str(tmp_path), *sizes])
    frame = sorted(tmp_path.glob("shorty.frame.*.dxf"))
    slices = sorted(tmp_path.glob("shorty.slices.*.dxf"))
    labels = [
        len(ezdxf.readfile(f).modelspace().query('TEXT[layer=="ENGRAVE"]'))
        for f in slices
    ]
    assert frame
    assert sum(labels) == len(layers(shorty.board, layer))
    board = shorty.board
    z0, z1 = pv.read(tmp_path / "shorty.stl").bounds[4:]
    np.testing.assert_allclose(
        z1 - z0, (board.length - board.tail_cut) / milli, rtol=0, atol=spacing / milli
    )
    assert (tmp_path / "shorty.slices.vtp").exists()
