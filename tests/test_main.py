import ezdxf
import numpy as np
import pytest
import pyvista as pv
from scipy.constants import inch, milli

from surfboard import view
from surfboard.__main__ import main
from surfboard.slices import layers
from surfboard.templates import shorty


def run(tmp_path, layer: float, spacing: float) -> None:
    """Headless shorty build with slices into tmp_path; layer and spacing in m."""
    sizes = ["--layer", str(layer / milli), "--spacing", str(spacing / milli)]
    main(["shorty", "--headless", "--slices", "--out", str(tmp_path), *sizes])


def check(tmp_path, layer: float, spacing: float) -> None:
    """One label per sheet of (8); STL length L - tau of (3) within h."""
    slices = sorted(tmp_path.glob("shorty.slices.*.dxf"))
    labels = [
        len(ezdxf.readfile(f).modelspace().query('TEXT[layer=="ENGRAVE"]'))
        for f in slices
    ]
    assert sorted(tmp_path.glob("shorty.frame.*.dxf"))
    assert sum(labels) == len(layers(shorty.board, layer))
    board = shorty.board
    z0, z1 = pv.read(tmp_path / "shorty.stl").bounds[4:]
    np.testing.assert_allclose(
        z1 - z0, (board.length - board.tail_cut) / milli, rtol=0, atol=spacing / milli
    )
    assert (tmp_path / "shorty.slices.vtp").exists()


def test_main(tmp_path):
    """Integration check at coarse settings: frame, slices and STL in mm."""
    layer, spacing = 2 * inch, 8 * milli
    run(tmp_path, layer, spacing)
    check(tmp_path, layer, spacing)


@pytest.mark.slow
def test_default(tmp_path):
    """Integration check of the shorty at its design layer and spacing."""
    run(tmp_path, shorty.layer, shorty.spacing)
    check(tmp_path, shorty.layer, shorty.spacing)


def test_html(tmp_path):
    """The extra html writes a vtk.js page of the outer surface."""
    pytest.importorskip("trame_pyvista")
    view.scene(shorty.board, n=20).trame.export_html(tmp_path / "shorty.html")
    assert (tmp_path / "shorty.html").stat().st_size > 0
