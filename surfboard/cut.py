"""Sections, frame joints, nesting and DXF output; [n] in docs/model.md."""

from collections.abc import Sequence
from functools import reduce

import ezdxf
import numpy as np
import pyvista as pv
import torch
from contourpy import contour_generator
from ezdxf.document import Drawing
from numpy.typing import NDArray
from scipy.constants import milli
from shapely import LineString, Polygon, box, get_parts
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry

from surfboard.board import Board, keel, samples, window
from surfboard.infill import Infill, solid


def polygon(lines: Sequence[NDArray]) -> BaseGeometry:
    """Region bounded by closed contour lines, nested rings filled even-odd [11].

    reduce replaces shapely.symmetric_difference_all, deprecated in shapely 2.2."""
    rings = [Polygon(line) for line in lines if len(line) > 3]
    return reduce(lambda a, b: a.symmetric_difference(b), rings, Polygon())


def span(part: BaseGeometry, u: float) -> tuple[float, float]:
    """Lowest and highest v of part on the line at first coordinate u."""
    _, v0, _, v1 = part.bounds
    _, lo, _, hi = part.intersection(LineString([(u, v0), (u, v1)])).bounds
    return lo, hi


def section(
    board: Board,
    z: float,
    n: int = 400,
    infill: Infill | None = None,
    device: torch.device | str | None = None,
) -> BaseGeometry:
    """Cross-section at z in (x, y) by marching squares [10], spacing W/n by 4H/n."""
    x0, y0, x1, y1 = window(board, z)
    x = samples(x0, x1, board.width / n)
    y = samples(y0, y1, 4 * board.height / n)
    F = solid(board, infill, pv.RectilinearGrid(x, y, [z]), device)["F"]
    return polygon(contour_generator(x, y, F.reshape(len(y), len(x))).lines(0))


def profile(
    board: Board,
    n: int = 400,
    infill: Infill | None = None,
    device: torch.device | str | None = None,
) -> BaseGeometry:
    """Stringer outline at x = 0 in (z, y) by marching squares [10], L/4n by 4H/n."""
    z0, y0, z1, y1 = keel(board)
    y = samples(y0, y1, 4 * board.height / n)
    z = samples(z0, z1, board.length / (4 * n))
    F = solid(board, infill, pv.RectilinearGrid([0.0], y, z), device)["F"]
    return polygon(contour_generator(z, y, F.reshape(len(z), len(y)).T).lines(0))


def stations(board: Board, pitch: float) -> NDArray:
    """Rib positions z at pitch from the tail cut toward the nose, tail cut excluded."""
    z = np.arange(board.tail_cut - board.length / 2, board.length / 2, pitch)
    return z[1:]


def frame(
    spine: BaseGeometry,
    ribs: Sequence[BaseGeometry],
    stations: Sequence[float],
    slot: float,
    skin: float,
    web: float,
) -> tuple[BaseGeometry, list[BaseGeometry]]:
    """Inset by skin, cross-lap ribs onto the stringer, lighten ribs [7].

    Ribs take the slot from below, the stringer from above."""
    spine = spine.buffer(-skin)
    out = []
    for rib, z in zip(ribs, stations, strict=True):
        rib = rib.buffer(-skin)
        _, bottom, _, top = rib.bounds
        ym = np.mean(span(rib, 0))
        holes = rib.buffer(-web).difference(box(-web, bottom, web, top))
        out.append(
            rib.difference(holes).difference(box(-slot / 2, bottom, slot / 2, ym))
        )
        top = spine.bounds[3]
        spine = spine.difference(box(z - slot / 2, ym, z + slot / 2, top))
    return spine, out


def split(
    part: BaseGeometry, cuts: Sequence[float], key: float = 20 * milli
) -> list[BaseGeometry]:
    """Cut part at first coordinates u = cuts, each with a dovetail key [8]."""
    pieces = []
    for u in cuts:
        v = np.mean(span(part, u))
        tail = Polygon(
            [
                (u, v - key / 4),
                (u + key / 2, v - key / 2),
                (u + key / 2, v + key / 2),
                (u, v + key / 4),
            ]
        )
        u0, v0, _, v1 = part.bounds
        pieces.append(part.intersection(box(u0, v0, u, v1).union(tail)))
        part = part.difference(pieces[-1])
    return [*pieces, part]


def tile(
    parts: dict[str, BaseGeometry], bed: tuple[float, float], gap: float = 5 * milli
) -> list[dict[str, BaseGeometry]]:
    """Shelf-pack parts tallest first onto sheets of size bed (NFDH) [6]."""
    for name, p in parts.items():
        u0, v0, u1, v1 = p.bounds
        if u1 - u0 + gap > bed[0] or v1 - v0 + gap > bed[1]:
            size = f"{u1 - u0:.3f} m x {v1 - v0:.3f} m"
            raise ValueError(f"part {name} ({size}) does not fit the bed {bed} m")
    sheets, u, v, row = [{}], gap, gap, 0
    for name, p in sorted(
        parts.items(), key=lambda kv: kv[1].bounds[1] - kv[1].bounds[3]
    ):
        u0, v0, u1, v1 = p.bounds
        if u + u1 - u0 > bed[0]:
            u, v, row = gap, v + row + gap, 0
        if v + v1 - v0 > bed[1]:
            sheets.append({})
            u, v, row = gap, gap, 0
        sheets[-1][name] = translate(p, u - u0, v - v0)
        u, row = u + u1 - u0 + gap, max(row, v1 - v0)
    return sheets


def dxf(
    parts: dict[str, BaseGeometry], kerf: float = 0.0, label: float = 5 * milli
) -> Drawing:
    """Drawing in mm: outlines grown by kerf/2 on layer CUT, names on ENGRAVE."""
    doc = ezdxf.new(units=ezdxf.units.MM)
    msp = doc.modelspace()
    for name, p in parts.items():
        for poly in get_parts(p.buffer(kerf / 2)):
            for ring in [poly.exterior, *poly.interiors]:
                msp.add_lwpolyline(
                    np.asarray(ring.coords) / milli,
                    close=True,
                    dxfattribs={"layer": "CUT"},
                )
        text = msp.add_text(name, height=label / milli, dxfattribs={"layer": "ENGRAVE"})
        text.set_placement(np.asarray(p.representative_point().coords[0]) / milli)
    return doc
