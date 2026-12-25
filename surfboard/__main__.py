"""Write the fabrication files of a design; python -m surfboard --help."""

import argparse
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from scipy.constants import milli
from shapely.geometry.base import BaseGeometry

from surfboard import view
from surfboard.build import frame_parts, framework, slice_parts
from surfboard.cut import dxf, tile
from surfboard.slices import mesh
from surfboard.templates import DESIGNS, Design

log = logging.getLogger("surfboard")


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments; lengths in mm."""
    p = argparse.ArgumentParser(prog="python -m surfboard", description=__doc__)
    p.add_argument("design", choices=sorted(DESIGNS))
    p.add_argument("--out", type=Path, default=Path(), help="output folder")
    p.add_argument(
        "--slices", action="store_true", help="stacked-slice DXF, STL and VTP"
    )
    p.add_argument("--html", action="store_true", help="vtk.js page, extra html")
    p.add_argument("--headless", action="store_true", help="open no windows")
    p.add_argument("--layer", type=float, help="sheet thickness t (mm)")
    p.add_argument("--spacing", type=float, help="STL grid spacing h (mm)")
    p.add_argument("--device", help="torch device, default cuda when present")
    return p.parse_args(argv)


def sheets(parts: dict[str, BaseGeometry], design: Design, stem: Path) -> None:
    """Nest parts onto beds and write one DXF per sheet."""
    for i, sheet in enumerate(tile(parts, design.bed)):
        dxf(sheet, design.kerf).saveas(f"{stem}.{i}.dxf")
        log.info("wrote %s.%d.dxf (%d parts)", stem, i, len(sheet))


def main(argv: Sequence[str] | None = None) -> None:
    """Frame DXF always; with --slices, stacked slices, STL (mm) and VTP."""
    args = parse(argv)
    logging.basicConfig(format="%(message)s")
    log.setLevel(logging.INFO)
    design = DESIGNS[args.design]
    if args.layer:
        design = replace(design, layer=args.layer * milli)
    if args.spacing:
        design = replace(design, spacing=args.spacing * milli)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / args.design
    board = design.board

    if args.html:
        view.scene(board).trame.export_html(f"{stem}.html")
        log.info("wrote %s.html", stem)
    if not args.headless:
        plotter, edited = view.sliders(board)
        plotter.show()
        board = edited()
        log.info("%s", board)

    z, spine, ribs = framework(design, board, args.device)
    if not args.headless:
        view.assembly(spine, ribs, z).plot()
    sheets(frame_parts(design, z, spine, ribs), design, Path(f"{stem}.frame"))

    if args.slices:
        z, layers = slice_parts(design, board, args.device)
        sheets(layers, design, Path(f"{stem}.slices"))
        outlines = view.stack(list(layers.values()), z)
        outlines.save(f"{stem}.slices.vtp")
        if not args.headless:
            outlines.plot()
        solid = mesh(board, design.spacing, design.infill, args.device)
        solid.scale(1 / milli, inplace=False).save(f"{stem}.stl")
        log.info("wrote %s.slices.vtp and %s.stl (mm)", stem, stem)


if __name__ == "__main__":
    main()
