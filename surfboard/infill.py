from dataclasses import dataclass, replace

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from scipy.constants import inch, milli

from surfboard.board import Board, level, warp

KINDS = ("spines", "gyroid", None)


@dataclass(frozen=True)
class Infill:
    """Interior of a hollow board, symbols in docs/notation.md."""

    wall: float = 0.5 * inch  # w, shell thickness at deck, bottom, rails and ends
    kind: str | None = "spines"  # "spines", "gyroid" or None for an empty shell
    spines: tuple[float, ...] = (-6 * inch, 0.0, 6 * inch)  # x_k
    spine_width: float = 1 * inch  # d
    core_radius: float = 0.25 * inch  # r, bore for an alignment rod, 0 for none
    cell: float = 3 * inch  # lambda, gyroid period
    threshold: float = 0.95  # ell, gyroid material where |g| > ell

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind {self.kind!r} is not one of {KINDS}")


def inner(board: Board, infill: Infill) -> Board:
    """Cavity: the outer shape reduced by 2w in length, width and height, (4)."""
    w = infill.wall
    if not 0 < 2 * w < board.height:
        H = board.height
        raise ValueError(
            f"wall {w / milli:.1f} mm needs 0 < 2w < H = {H / milli:.1f} mm"
        )
    return replace(
        board,
        length=board.length - 2 * w,
        width=board.width - 2 * w,
        height=board.height - 2 * w,
    )


def gyroid(x: NDArray, y: NDArray, z: NDArray, lam: float) -> NDArray:
    """Schoen gyroid g of period lam, (6) [4]."""
    k = 2 * np.pi / lam
    sx, sy, sz = np.sin(k * x), np.sin(k * y), np.sin(k * z)
    cx, cy, cz = np.cos(k * x), np.cos(k * y), np.cos(k * z)
    return sx * cy + sy * cz + sz * cx


def structure(
    board: Board, infill: Infill, x: NDArray, y: NDArray, z: NDArray
) -> NDArray:
    """Level G of the interior structure, negative in material, (5)-(6)."""
    if infill.kind is None:
        return np.full_like(x, np.inf)
    u, v, w = warp(board, x, y, z)
    if infill.kind == "gyroid":
        ell, lam = infill.threshold, infill.cell
        return ell - np.abs(gyroid(u, v, w, lam))
    d, r = infill.spine_width, infill.core_radius
    spines = [
        np.maximum(np.abs(u - xk) - d / 2, r - np.hypot(u - xk, v))
        for xk in infill.spines
    ]
    return np.min(spines, axis=0)


def composite(
    board: Board, infill: Infill | None, x: NDArray, y: NDArray, z: NDArray
) -> NDArray:
    """Level F of the built board: outer shape less the cavity plus G, (7) [3]."""
    F = level(board, x, y, z)
    if infill is None:
        return F
    cavity = level(inner(board, infill), x, y, z)
    return np.maximum(F, np.minimum(-cavity, structure(board, infill, x, y, z)))


def solid(board: Board, infill: Infill | None, probe: pv.DataSet) -> pv.DataSet:
    """Copy of probe (shallow) carrying F of the built board as array F."""
    out = probe.copy(deep=False)
    out["F"] = composite(board, infill, *probe.points.T)
    return out
