"""Sheets and time of tile (NFDH) against rectangle-packer [6], [15]."""

import time

import rpack
from scipy.constants import micro, milli

from surfboard.cut import tile
from surfboard.slices import stack
from surfboard.templates import DESIGNS

GAP = 5 * milli


def library(sizes: list[tuple[int, int]], bed: tuple[int, int]) -> int:
    """Sheets when rpack fills each with the longest fitting prefix, tallest first."""
    rest, sheets = sorted(sizes, key=lambda s: -s[1]), 0
    while rest:
        lo, hi = 1, len(rest)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                rpack.pack(rest[:mid], max_width=bed[0], max_height=bed[1])
                lo = mid
            except rpack.PackingImpossibleError:
                hi = mid - 1
        rest, sheets = rest[lo:], sheets + 1
    return sheets


def main() -> None:
    print("| design | parts | tile | rectangle-packer |")
    print("| --- | --- | --- | --- |")
    for name, design in DESIGNS.items():
        _, parts = stack(design.board, design.layer, design.infill)
        start = time.perf_counter()
        ours = len(tile({str(i): p for i, p in enumerate(parts)}, design.bed, GAP))
        mid = time.perf_counter()
        boxes = [p.bounds for p in parts]
        sizes = [
            (int((u1 - u0 + GAP) / micro) + 1, int((v1 - v0 + GAP) / micro) + 1)
            for u0, v0, u1, v1 in boxes
        ]
        bed = tuple(int((b - GAP) / micro) for b in design.bed)
        theirs = library(sizes, bed)
        end = time.perf_counter()
        print(
            f"| {name} | {len(parts)} | {ours} sheets, {mid - start:.3f} s "
            f"| {theirs} sheets, {end - mid:.3f} s |"
        )


if __name__ == "__main__":
    main()
