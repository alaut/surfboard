"""Stacked-slice build (8) and surface mesh; (n), [n] in docs/model.md."""

import numpy as np
import pyvista as pv
import torch
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from surfboard.board import Board, axes, field
from surfboard.cut import section
from surfboard.infill import Infill, solid


def layers(board: Board, thickness: float) -> NDArray:
    """Mid-planes z of stacked sheets from the tail cut to the nose, (8)."""
    z0 = board.tail_cut - board.length / 2
    return np.arange(z0 + thickness / 2, board.length / 2, thickness)


def stack(
    board: Board,
    thickness: float,
    infill: Infill | None = None,
    n: int = 400,
    device: torch.device | str | None = None,
) -> tuple[NDArray, list[BaseGeometry]]:
    """Mid-plane section of each sheet; empty sections at the nose drop out."""
    z = layers(board, thickness)
    parts = [section(board, zk, n, infill, device) for zk in z]
    keep = np.array([not p.is_empty for p in parts], dtype=bool)
    return z[keep], [p for p, k in zip(parts, keep, strict=True) if k]


def grid(
    board: Board, h: float, n: int = 50, device: torch.device | str | None = None
) -> pv.RectilinearGrid:
    """Grid of spacing h over the bounding box, located by a coarse pass at n."""
    x, y, z = axes(board, n)
    coarse = field(board, pv.RectilinearGrid(x, y, z), device).contour([0], scalars="F")
    lo, hi = np.reshape(coarse.bounds, (3, 2)).T
    pad = np.array([x[1] - x[0], y[1] - y[0], z[1] - z[0]]) + h
    edges = [np.arange(a, b + h, h) for a, b in zip(lo - pad, hi + pad, strict=True)]
    return pv.RectilinearGrid(*edges)


def mesh(
    board: Board,
    h: float,
    infill: Infill | None = None,
    device: torch.device | str | None = None,
) -> pv.PolyData:
    """Triangulated surface F = 0 of the built board on spacing h [5]."""
    probe = solid(board, infill, grid(board, h, device=device), device)
    return probe.contour([0], scalars="F", compute_scalars=False).triangulate()
