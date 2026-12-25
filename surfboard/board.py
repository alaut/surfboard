"""Outer shape (1)-(3); (n) and [n] refer to docs/model.md."""

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
import pyvista as pv
import torch
from numpy.typing import NDArray
from scipy.constants import foot, inch

from surfboard.device import distance, evaluate


@dataclass(frozen=True)
class Board:
    """Outer shape parameters, symbols in docs/notation.md."""

    length: float = 6 * foot + 4 * inch  # L, tip to tip before the tail cut
    width: float = 19.5 * inch  # W, at z = 0
    height: float = 2.5 * inch  # H, at x = z = 0
    head_rocker: float = 0  # curvature for z > 0, negative lifts the nose
    tail_rocker: float = 0  # curvature for z <= 0
    side_rocker: float = 0  # transverse curvature
    squareness: float = 2  # p
    eggness: float = 0  # e
    center_cut: float = 0  # x shift that forms a pointed nose
    tail_cut: float = 0  # length removed from the tail


def axes(board: Board, n: int = 400) -> tuple[NDArray, NDArray, NDArray]:
    """Sample axes x, y, z enclosing the board.

    y spans 1.2 (H/2 + rail droop + rocker sagitta L^2/8R)."""
    s = board.height / 2 + abs(board.side_rocker) * board.width**2 / 6
    s += max(abs(board.head_rocker), abs(board.tail_rocker)) * board.length**2 / 8
    return (
        np.linspace(-board.width, board.width, n),
        np.linspace(-1.2 * s, 1.2 * s, 2 * n),
        np.linspace(-0.55 * board.length, 0.55 * board.length, 4 * n),
    )


def window(board: Board, z: float) -> tuple[float, float, float, float]:
    """Box (x0, y0, x1, y1) enclosing the section at z.

    From (1) with |x'| <= W/2 and |y'| <= H/2."""
    xm = board.width / 2 / np.sqrt(1 + board.eggness * z / board.length)
    rocker = board.head_rocker if z > 0 else board.tail_rocker
    yc = -0.5 * rocker * z**2
    droop = -0.5 * board.side_rocker * xm**2
    H = board.height
    return -xm, yc - H / 2 + min(droop, 0), xm, yc + H / 2 + max(droop, 0)


def keel(board: Board) -> tuple[float, float, float, float]:
    """Box (z0, y0, z1, y1) enclosing the stringer outline at x = 0, from (1)."""
    L, H = board.length, board.height
    ends = [0, -0.5 * board.head_rocker * L**2 / 4, -0.5 * board.tail_rocker * L**2 / 4]
    return board.tail_cut - L / 2, min(ends) - H / 2, L / 2, max(ends) + H / 2


def samples(lo: float, hi: float, h: float, pad: int = 2) -> NDArray:
    """Points at spacing h covering [lo, hi] with pad extra points at each end."""
    return lo - pad * h + h * np.arange(int(np.ceil((hi - lo) / h)) + 2 * pad + 1)


def warp(
    board: Board, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Board-following coordinates: rocker removed from y, egg taper from x, (1)."""
    head = (z > 0).to(z.dtype)
    rocker = board.tail_rocker + (board.head_rocker - board.tail_rocker) * head
    y = y + 0.5 * rocker * z**2 + 0.5 * board.side_rocker * x**2
    x = x * torch.sqrt(1 + board.eggness * z / board.length)
    return x, y, z


def level(
    board: Board, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Level function F of the outer shape, negative inside, (2)-(3) [1], [2]."""
    x, y, z = warp(board, x, y, z)
    p, delta = board.squareness, board.center_cut
    dx = x + delta * (1 - 2 * (x < 0).to(x.dtype))
    a = board.width / 2 + delta
    # x = 0 sits at dx = delta, so b and c stretch to keep height and length
    s = 1 - (delta / a) ** p
    b = board.height / 2 / math.sqrt(s)
    c = board.length / 2 / s ** (1 / p)
    F = torch.abs(dx / a) ** p + (y / b) ** 2 + torch.abs(z / c) ** p - 1
    return torch.maximum(F, (board.tail_cut - board.length / 2 - z) / c)


def field(
    board: Board, probe: pv.DataSet, device: torch.device | str | None = None
) -> pv.DataSet:
    """Copy of probe (shallow) carrying the outer level scaled by (9) as array F."""
    out = probe.copy(deep=False)
    out["F"] = evaluate(partial(distance, partial(level, board)), probe.points, device)
    return out
