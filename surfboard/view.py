"""PyVista scenes of the board; the caller shows or saves them."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pyvista as pv
import torch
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


def surface(
    board: Board, grid: pv.DataSet, device: torch.device | str | None = None
) -> pv.PolyData:
    """Outer surface F = 0 of the board on grid."""
    return field(board, grid, device).contour(
        [0], scalars="F", compute_scalars=False, compute_normals=True
    )


def sliders(board: Board, n: int = 50) -> tuple[pv.Plotter, Callable[[], Board]]:
    """Plotter with one slider per parameter, and a getter for the edited board."""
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
    return plotter, lambda: state["board"]


def scene(board: Board, n: int = 100) -> pv.Plotter:
    """Off-screen plotter of the outer surface, for plotter.trame.export_html."""
    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(surface(board, pv.RectilinearGrid(*axes(board, n))))
    return plotter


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


def assembly(
    spine: BaseGeometry, ribs: Sequence[BaseGeometry], stations: Sequence[float]
) -> pv.PolyData:
    """3D outlines of the assembled frame."""
    parts = [embed(r, z) for r, z in zip(ribs, stations, strict=True)]
    return pv.merge([embed(spine), *parts])


def stack(parts: Sequence[BaseGeometry], stations: Sequence[float]) -> pv.PolyData:
    """3D outlines of stacked sections, each at its z."""
    return pv.merge([embed(p, z) for p, z in zip(parts, stations, strict=True)])
