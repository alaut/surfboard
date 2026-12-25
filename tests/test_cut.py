import ezdxf
import numpy as np
import pytest
from scipy.constants import inch, milli

from surfboard.cut import dxf, frame, profile, section, span, split, stations, tile
from surfboard.templates import shorty

board, bed, pitch = shorty.board, shorty.bed, shorty.pitch
fab = dict(slot=shorty.slot, skin=shorty.skin, web=shorty.web)


def test_cross_lap(board=board, pitch=pitch, fab=fab):
    """rib and stringer slots meet, and both parts reach the inset deck and bottom"""
    z = stations(board, pitch)
    ribs = [section(board, zk) for zk in z]
    spine, slotted = frame(profile(board), ribs, z, **fab)
    inset = profile(board).buffer(-fab["skin"])
    for rib, plain, zk in zip(slotted, ribs, z, strict=True):
        rib_bottom, rib_top = span(rib, 0)
        spine_bottom, spine_top = span(spine, zk)
        expected = [
            spine_top,
            span(inset, zk)[1],
            span(plain.buffer(-fab["skin"]), 0)[0],
        ]
        np.testing.assert_allclose(
            [rib_bottom, rib_top, spine_bottom], expected, atol=0.5 * milli
        )


def test_split(board=board, cut=5 * inch, key=20 * milli):
    """pieces add up to the stringer, the key overhangs the cut, and all fit on the bed"""
    spine = profile(board)
    pieces = split(spine, [cut], key)
    np.testing.assert_allclose(sum(p.area for p in pieces), spine.area, rtol=1e-9)
    np.testing.assert_allclose(pieces[0].bounds[2], cut + key / 2)

    sheets = tile({str(i): p for i, p in enumerate(pieces)}, bed)
    u0, v0, u1, v1 = np.array([p.bounds for sheet in sheets for p in sheet.values()]).T
    assert u0.min() >= 0 and v0.min() >= 0 and u1.max() <= bed[0] and v1.max() <= bed[1]


def test_dxf(tmp_path, board=board, kerf=0.15 * milli):
    """outline reads back in mm, grown by the kerf"""
    rib = section(board, 0)
    dxf({"R": rib}, tmp_path / "test_cut.dxf", kerf)
    x = np.array(
        ezdxf.readfile(tmp_path / "test_cut.dxf")
        .modelspace()
        .query("LWPOLYLINE")[0]
        .get_points("xy")
    )[:, 0]
    np.testing.assert_allclose(
        np.ptp(x) * milli, rib.bounds[2] - rib.bounds[0] + kerf, rtol=1e-4
    )


def test_bed():
    """A part larger than the bed raises instead of landing off the sheet."""
    with pytest.raises(ValueError, match="does not fit"):
        tile({"S": profile(board)}, bed)


if __name__ == "__main__":
    test_cross_lap()
    test_split()
    test_dxf()
