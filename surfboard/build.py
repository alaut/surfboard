"""Frame and slice parts of a design; [n] refers to docs/model.md."""

import torch
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from surfboard.board import Board
from surfboard.cut import frame, profile, section, split, stations
from surfboard.slices import stack
from surfboard.templates import Design


def framework(
    design: Design, board: Board | None = None, device: torch.device | str | None = None
) -> tuple[NDArray, BaseGeometry, list[BaseGeometry]]:
    """Stations z, slotted stringer and slotted ribs of the cross-lap frame [7]."""
    board = board or design.board
    z = stations(board, design.pitch)
    ribs = [section(board, zk, device=device) for zk in z]
    spine = profile(board, device=device)
    spine, ribs = frame(spine, ribs, z, design.slot, design.skin, design.web)
    return z, spine, ribs


def frame_parts(
    design: Design, z: NDArray, spine: BaseGeometry, ribs: list[BaseGeometry]
) -> dict[str, BaseGeometry]:
    """Stringer pieces S<i>, split between ribs by dovetails [8], and ribs R<i>."""
    cuts = z[list(design.splits)] + design.pitch / 2
    parts = {f"S{i}": p for i, p in enumerate(split(spine, cuts))}
    return parts | {f"R{i}": r for i, r in enumerate(ribs)}


def slice_parts(
    design: Design, board: Board | None = None, device: torch.device | str | None = None
) -> tuple[NDArray, dict[str, BaseGeometry]]:
    """Mid-planes (8) and sections L<i> of the stacked-slice build."""
    board = board or design.board
    z, layers = stack(board, design.layer, design.infill, device=device)
    return z, {f"L{i}": p for i, p in enumerate(layers)}
