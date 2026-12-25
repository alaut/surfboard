"""mkdocs hooks: generate the design views and sheet figures before each build."""

import logging
from pathlib import Path

from scipy.constants import milli
from shapely.geometry.base import BaseGeometry

from surfboard import view
from surfboard.build import frame_parts, framework, slice_parts
from surfboard.cut import tile
from surfboard.templates import DESIGNS, shorty

log = logging.getLogger("mkdocs.hooks")
STROKE = 1 * milli  # outline width
TOLERANCE = 0.2 * milli  # outline simplification, below the stroke width


def svg(sheet: dict[str, BaseGeometry], bed: tuple[float, float]) -> str:
    """SVG of one nested sheet in m, y up, outlines filled even-odd."""
    w, h = bed
    outlines = [p.simplify(TOLERANCE) for p in sheet.values()]
    paths = "".join(
        p.svg(scale_factor=STROKE / 2, fill_color="#d0d0d0") for p in outlines
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="100%"><rect width="{w}" height="{h}" fill="white" stroke="black" '
        f'stroke-width="{STROKE}"/>'
        f'<g transform="matrix(1 0 0 -1 0 {h})">{paths}</g></svg>'
    )


def on_pre_build(config) -> None:
    """Write docs/designs/*.html and docs/figures/*.svg."""
    docs = Path(config["docs_dir"])
    (docs / "designs").mkdir(exist_ok=True)
    (docs / "figures").mkdir(exist_ok=True)
    for name, design in DESIGNS.items():
        view.scene(design.board).trame.export_html(docs / "designs" / f"{name}.html")
    z, spine, ribs = framework(shorty)
    frame = tile(frame_parts(shorty, z, spine, ribs), shorty.bed)
    (docs / "figures" / "frame.svg").write_text(svg(frame[0], shorty.bed))
    _, layers = slice_parts(shorty)
    (docs / "figures" / "slices.svg").write_text(
        svg(tile(layers, shorty.bed)[0], shorty.bed)
    )
    log.info("generated design views and sheet figures")
