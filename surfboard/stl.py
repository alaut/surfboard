"""Planar sections of a mesh; [n] refers to docs/model.md."""

import pyvista as pv
from shapely import get_parts, linestrings, polygonize, union_all
from shapely.geometry.base import BaseGeometry


def section(
    mesh: pv.PolyData,
    normal: str | tuple[float, float, float],
    origin: tuple[float, float, float],
    uv: tuple[int, int],
) -> BaseGeometry:
    """Cross-section of a closed mesh as a polygon in coordinates uv [12].

    uv = (0, 1) for normal z, (2, 1) for normal x."""
    cut = mesh.slice(normal=normal, origin=origin)
    segments = cut.points[cut.lines.reshape(-1, 3)[:, 1:]][..., list(uv)]
    return union_all(get_parts(polygonize(linestrings(segments))))
