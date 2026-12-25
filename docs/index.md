# surfboard

The package `surfboard` defines a surfboard as the region $F < 0$ of an implicit level function, adds a hollow interior with spines or a gyroid lattice, and writes laser-cut DXF sheets (a cross-lap frame or stacked slices) and an STL of the built board. [Model](model.md) gives the equations (1)-(9) and their derivations, [notation](notation.md) the symbols, [API](api.md) the functions.

## Designs

`surfboard.templates` holds two designs; the 3D views show their outer surfaces: [shorty](designs/shorty.html), [longboard](designs/longboard.html).

Frame sheet of the shorty on a 44 in × 30 in bed, ribs R and stringer pieces S:

![Frame sheet of the shorty](figures/frame.svg)

First stacked-slice sheet of the shorty, spines with bores:

![Slice sheet of the shorty](figures/slices.svg)

The docs build generates the views and figures from the current code.
