from dataclasses import dataclass

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from scipy.constants import foot, inch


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


def warp(
    board: Board, x: NDArray, y: NDArray, z: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Board-following coordinates: rocker removed from y, egg taper from x, (1)."""
    rocker = np.where(z > 0, board.head_rocker, board.tail_rocker)
    y = y + 0.5 * rocker * z**2 + 0.5 * board.side_rocker * x**2
    x = x * np.sqrt(1 + board.eggness * z / board.length)
    return x, y, z


def level(board: Board, x: NDArray, y: NDArray, z: NDArray) -> NDArray:
    """Level function F of the outer shape, negative inside, (2)-(3) [1], [2]."""
    x, y, z = warp(board, x, y, z)
    p, delta = board.squareness, board.center_cut
    dx = x + delta * np.where(x < 0, -1, 1)
    a = board.width / 2 + delta
    # x = 0 sits at dx = delta, so b and c stretch to keep height and length
    s = 1 - (delta / a) ** p
    b = board.height / 2 / np.sqrt(s)
    c = board.length / 2 / s ** (1 / p)
    F = np.abs(dx / a) ** p + (y / b) ** 2 + np.abs(z / c) ** p - 1
    return np.maximum(F, (board.tail_cut - board.length / 2 - z) / c)


def field(board: Board, probe: pv.DataSet) -> pv.DataSet:
    """Copy of probe (shallow) carrying F of the outer shape as array F."""
    out = probe.copy(deep=False)
    out["F"] = level(board, *probe.points.T)
    return out
