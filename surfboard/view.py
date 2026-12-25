from collections.abc import Sequence
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pyvista as pv
from scipy.constants import foot, inch
from shapely import get_parts
from shapely.geometry.base import BaseGeometry

from surfboard.board import Board, axes, field

RANGES = MappingProxyType(
    dict(
        length=(5 * foot, 10 * foot),
        width=(16 * inch, 24 * inch),
        height=(2 * inch, 3.5 * inch),
        head_rocker=(-1 / (10 * foot), 0),
        tail_rocker=(-1 / (10 * foot), 0),
        side_rocker=(0, 1 / (2 * foot)),
        squareness=(1.5, 4),
        eggness=(-0.5, 0.5),
        center_cut=(0, 8 * inch),
        tail_cut=(0, 8 * inch),
    )
)


def surface(board: Board, grid: pv.DataSet) -> pv.PolyData:
    """Outer surface F = 0 of the board on grid."""
    return field(board, grid).contour(
        [0], scalars="F", compute_scalars=False, compute_normals=True
    )


def preview(board: Board, n: int = 50) -> Board:
    """Show the surface with one slider per parameter; return the edited board."""
    widest = Board(**{k: max(r, key=abs) for k, r in RANGES.items()})
    grid = pv.RectilinearGrid(*axes(widest, n))
    plotter = pv.Plotter()
    state = {"board": board}

    def update(name: str, value: float) -> None:
        state["board"] = replace(state["board"], **{name: value})
        plotter.add_mesh(surface(state["board"], grid), name="board")

    for i, (name, rng) in enumerate(RANGES.items()):
        v = 0.95 - 0.09 * i
        plotter.add_slider_widget(
            lambda value, name=name: update(name, value),
            rng,
            value=getattr(board, name),
            title=name,
            pointa=(0.02, v),
            pointb=(0.25, v),
            fmt="%.3g",  # rocker curvatures are about 1e-2 per metre
        )
    plotter.show()
    return state["board"]


def export(board: Board, filename: str, n: int = 100) -> None:
    """Write the surface as a standalone vtk.js page; needs the extra html."""
    plotter = pv.Plotter()
    plotter.add_mesh(surface(board, pv.RectilinearGrid(*axes(board, n))))
    plotter.export_html(filename)


def embed(part: BaseGeometry, z: float | None = None) -> pv.PolyData:
    """3D outline of a section (x, y) at z, or of the stringer (z, y) at x = 0."""
    blocks = []
    for poly in get_parts(part):
        for ring in [poly.exterior, *poly.interiors]:
            u, v = np.asarray(ring.coords).T
            w = np.full_like(u, z) if z is not None else None
            points = np.c_[0 * u, v, u] if z is None else np.c_[u, v, w]
            blocks.append(pv.lines_from_points(points))
    return pv.merge(blocks)


def show(spine: BaseGeometry, ribs: Sequence, stations: Sequence) -> None:
    """Show the assembled frame."""
    parts = [embed(r, z) for r, z in zip(ribs, stations, strict=True)]
    plotter = pv.Plotter()
    plotter.add_mesh(pv.merge([embed(spine), *parts]))
    plotter.show()


def stack(parts: Sequence[BaseGeometry], stations: Sequence[float]) -> pv.PolyData:
    """3D outlines of stacked sections, each at its z."""
    return pv.merge([embed(p, z) for p, z in zip(parts, stations, strict=True)])
