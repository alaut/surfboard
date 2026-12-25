"""Designs: board, infill and fabrication parameters in SI units."""

from dataclasses import dataclass, field
from types import MappingProxyType

from scipy.constants import foot, inch, milli

from surfboard.board import Board
from surfboard.infill import Infill


@dataclass(frozen=True)
class Design:
    """Shape, interior and fabrication parameters of one build."""

    board: Board
    infill: Infill = field(default_factory=Infill)
    pitch: float = 6 * inch  # rib spacing of the frame
    slot: float = 6 * milli  # cross-lap slot: measured sheet plus fit clearance
    skin: float = 3 * milli  # frame inset for the skin
    web: float = 12 * milli  # rib rim and centre web after lightening
    splits: tuple[int, ...] = ()  # ribs after which the stringer splits
    layer: float = 0.5 * inch  # t, sheet thickness of the stacked-slice build
    spacing: float = 3 * milli  # h, grid spacing of the STL export
    bed: tuple[float, float] = (44 * inch, 30 * inch)  # laser bed
    kerf: float = 0.15 * milli


shorty = Design(
    Board(
        length=6 * foot + 4 * inch,
        width=19.5 * inch,
        height=2.5 * inch,
        head_rocker=-1 / (20 * foot),
        tail_rocker=-1 / (37 * foot),
        side_rocker=1 / (4 * foot),
        squareness=2,
        eggness=-0.2,
        center_cut=2.5 * inch,
        tail_cut=4 * inch,
    ),
    splits=(5,),
)

longboard = Design(
    Board(
        length=8 * foot,
        width=22 * inch,
        height=2.75 * inch,
        head_rocker=-1 / (50 * foot),
        tail_rocker=-1 / (200 * foot),
        side_rocker=1 / (5 * foot),
        squareness=3,
        eggness=0.1,
        center_cut=6 * inch,
        tail_cut=1 * inch,
    ),
    splits=(4, 9),
)

DESIGNS = MappingProxyType({"shorty": shorty, "longboard": longboard})
