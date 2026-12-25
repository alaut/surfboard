"""Cavity, interior structure and built board (4)-(7); (n), [n] in docs/model.md."""

import math
from dataclasses import dataclass, replace
from functools import partial

import pyvista as pv
import torch
from scipy.constants import inch, milli

from surfboard.board import Board, level, warp
from surfboard.device import distance, evaluate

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


def gyroid(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, lam: float
) -> torch.Tensor:
    """Schoen gyroid g of period lam, (6) [4]."""
    k = 2 * math.pi / lam
    sx, sy, sz = torch.sin(k * x), torch.sin(k * y), torch.sin(k * z)
    cx, cy, cz = torch.cos(k * x), torch.cos(k * y), torch.cos(k * z)
    return sx * cy + sy * cz + sz * cx


def structure(
    board: Board, infill: Infill, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Level G of the interior structure, negative in material, (5)-(6)."""
    u, v, w = warp(board, x, y, z)
    if infill.kind == "gyroid":
        ell, lam = infill.threshold, infill.cell
        return ell - torch.abs(gyroid(u, v, w, lam))
    d, r = infill.spine_width, infill.core_radius
    spines = [
        torch.maximum(torch.abs(u - xk) - d / 2, r - torch.hypot(u - xk, v))
        for xk in infill.spines
    ]
    return torch.stack(spines).amin(dim=0)


def composite(
    board: Board,
    infill: Infill | None,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Level F_s of the built board, (7) [3], each term scaled by (9)."""
    F = distance(partial(level, board), x, y, z)
    if infill is None:
        return F
    cavity = distance(partial(level, inner(board, infill)), x, y, z)
    if infill.kind is None:
        return torch.maximum(F, -cavity)
    G = distance(partial(structure, board, infill), x, y, z)
    return torch.maximum(F, torch.minimum(-cavity, G))


def solid(
    board: Board,
    infill: Infill | None,
    probe: pv.DataSet,
    device: torch.device | str | None = None,
) -> pv.DataSet:
    """Copy of probe (shallow) carrying F_s of the built board as array F."""
    out = probe.copy(deep=False)
    out["F"] = evaluate(partial(composite, board, infill), probe.points, device)
    return out
