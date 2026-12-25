import ezdxf
import numpy as np
import pytest
from scipy.constants import inch, milli

from surfboard.cut import dxf, frame, profile, section, span, split, stations, tile
from surfboard.templates import shorty

BOARD, BED, SKIN = shorty.board, shorty.bed, shorty.skin


def test_cross_lap():
    """Rib and stringer slots meet; both parts reach the inset deck and bottom [7]."""
    z = stations(BOARD, shorty.pitch)
    ribs = [section(BOARD, zk) for zk in z]
    spine, slotted = frame(profile(BOARD), ribs, z, shorty.slot, SKIN, shorty.web)
    inset = profile(BOARD).buffer(-SKIN)
    for rib, plain, zk in zip(slotted, ribs, z, strict=True):
        spine_bottom, spine_top = span(spine, zk)
        measured = [*span(rib, 0), spine_bottom]
        expected = [spine_top, span(inset, zk)[1], span(plain.buffer(-SKIN), 0)[0]]
        np.testing.assert_allclose(measured, expected, rtol=0, atol=0.5 * milli)


def test_split():
    """Pieces add up to the stringer, the key overhangs the cut, all fit the bed [8]."""
    cut, key = 5 * inch, 20 * milli
    spine = profile(BOARD)
    pieces = split(spine, [cut], key)
    measured = [sum(p.area for p in pieces) / spine.area, pieces[0].bounds[2]]
    np.testing.assert_allclose(measured, [1, cut + key / 2], rtol=1e-9, atol=0)

    sheets = tile({str(i): p for i, p in enumerate(pieces)}, BED)
    u0, v0, u1, v1 = np.array([p.bounds for s in sheets for p in s.values()]).T
    assert u0.min() >= 0
    assert v0.min() >= 0
    assert u1.max() <= BED[0]
    assert v1.max() <= BED[1]


def test_bed():
    """Guard: a part larger than the bed raises instead of landing off the sheet."""
    with pytest.raises(ValueError, match="does not fit"):
        tile({"S": profile(BOARD)}, BED)


def test_dxf(tmp_path):
    """Round trip: an outline reads back in mm, grown by the kerf."""
    kerf = shorty.kerf
    rib = section(BOARD, 0)
    dxf({"R": rib}, kerf).saveas(tmp_path / "rib.dxf")
    msp = ezdxf.readfile(tmp_path / "rib.dxf").modelspace()
    x = np.array(msp.query("LWPOLYLINE")[0].get_points("xy"))[:, 0]
    width = rib.bounds[2] - rib.bounds[0] + kerf
    np.testing.assert_allclose(np.ptp(x) * milli, width, rtol=1e-4, atol=0)
