# Notation

Coordinates: $x$ across the board, $y$ up, $z$ toward the nose, origin at the centre of the undeformed board. Equation numbers refer to [Model](model.md) and the README.

| symbol | code | meaning | unit |
| --- | --- | --- | --- |
| $x, y, z$ | `x, y, z` | position | m |
| $x', y'$ | `warp` | board-following coordinates, (1) | m |
| $L$ | `Board.length` | length tip to tip before the tail cut | m |
| $W$ | `Board.width` | width at $z = 0$ | m |
| $H$ | `Board.height` | thickness at $x = z = 0$ | m |
| $\kappa_h, \kappa_t$ | `Board.head_rocker`, `Board.tail_rocker` | rocker curvature for $z > 0$ and $z \le 0$; negative lifts the ends | 1/m |
| $\kappa_x$ | `Board.side_rocker` | transverse curvature | 1/m |
| $p$ | `Board.squareness` | superellipse exponent in $x$ and $z$ | 1 |
| $e$ | `Board.eggness` | egg taper | 1 |
| $\delta$ | `Board.center_cut` | $x$ shift that forms a pointed nose | m |
| $\tau$ | `Board.tail_cut` | length removed from the tail | m |
| $a, b, c$ | `level` | semi-axes after the center-cut stretch, (3) | m |
| $F$ | `level` | level function, negative inside | 1 |
| $F_i$ | `inner` | level function of the cavity, (4) | 1 |
| $\hat F$ | `distance`, array `F` | level function scaled to approximate distance, (9) | m |
| $F_s$ | `composite` | level function of the built board from scaled terms, (7) | m |
| $G$ | `structure` | level function of the interior structure, negative in material | m or 1 |
| $w$ | `Infill.wall` | shell thickness | m |
| $x_k$ | `Infill.spines` | spine positions | m |
| $d$ | `Infill.spine_width` | spine thickness | m |
| $r$ | `Infill.core_radius` | bore radius | m |
| $\lambda$ | `Infill.cell` | gyroid period | m |
| $\ell$ | `Infill.threshold` | gyroid threshold, material where $\lvert g \rvert > \ell$ | 1 |
| $g$ | `gyroid` | gyroid function, (6) | 1 |
| $t$ | `Design.layer` | sheet thickness of the stacked-slice build | m |
| $z_j$ | `layers` | sheet mid-planes, (8) | m |
| $h$ | `Design.spacing` | grid spacing of the STL export | m |
