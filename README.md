# surfboard

The package `surfboard` defines a surfboard as the region $F < 0$ of an implicit level function, adds a hollow interior with spines or a gyroid lattice, and writes laser-cut DXF sheets (a cross-lap frame or stacked slices) and an STL of the built board.

## Model

Coordinates: $x$ across the board, $y$ up, $z$ toward the nose; SI units; symbols in [docs/notation.md](docs/notation.md), derivations in [docs/model.md](docs/model.md). Rocker and egg taper act through board-following coordinates

$$
x' = x\sqrt{1 + e z / L}, \qquad
y' = y + \tfrac{1}{2}\kappa_z z^2 + \tfrac{1}{2}\kappa_x x^2, \qquad
\kappa_z = \kappa_h \ (z > 0), \ \kappa_t \ (z \le 0).
\tag{1}
$$

The outer shape is a superellipsoid [1] with a center cut $\delta$ and a tail cut $\tau$:

$$
F = \max\left(
\left|\frac{x' + \delta \operatorname{sgn} x'}{a}\right|^p
+ \left(\frac{y'}{b}\right)^2
+ \left|\frac{z}{c}\right|^p - 1,\
\frac{\tau - L/2 - z}{c}
\right),
\tag{2}
$$

$$
a = \frac{W}{2} + \delta, \qquad
s = 1 - \left(\frac{\delta}{a}\right)^p, \qquad
b = \frac{H}{2\sqrt{s}}, \qquad
c = \frac{L}{2 s^{1/p}},
\tag{3}
$$

where (3) makes the board $L - \tau$ long, $W$ wide at $z = 0$ and $H$ thick at $x = z = 0$; (1) follows the egg curves of [2]. The cavity $F_i$ is (2) with $(L, W, H)$ reduced to $(L - 2w, W - 2w, H - 2w)$; (4) leaves a wall $w$ at the deck, bottom, rails and ends on the axes:

$$
F_i = F\big|_{L - 2w,\ W - 2w,\ H - 2w}.
\tag{4}
$$

The interior holds longitudinal spines (5) of thickness $d$ at $x_k$ with a bore of radius $r$, or a skeletal gyroid [4] (6) of period $\lambda$ and threshold $\ell$:

$$
G_\text{spines} = \min_k \max\left(|x' - x_k| - \frac{d}{2},\ r - \sqrt{(x' - x_k)^2 + y'^2}\right),
\tag{5}
$$

$$
g = \sin kx' \cos ky' + \sin ky' \cos kz + \sin kz \cos kx', \qquad
k = \frac{2\pi}{\lambda}, \qquad
G_\text{gyroid} = \ell - |g|.
\tag{6}
$$

Minimum and maximum realize union and intersection [3]; the built board is the region $F_s < 0$ of

$$
F_s = \max\bigl(\hat F,\ \min(-\hat F_i,\ \hat G)\bigr),
\tag{7}
$$

with the hat of (9) below and $\hat G = +\infty$ for an empty shell. The stacked-slice build cuts one sheet of thickness $t$ per mid-plane (8):

$$
z_j = \tau - \frac{L}{2} + \left(j + \tfrac{1}{2}\right) t, \qquad z_j < \frac{L}{2}.
\tag{8}
$$

PyTorch [14] evaluates (1)-(7) on CPU or CUDA. Each term of (7) enters scaled by its gradient, from automatic differentiation, to a first-order distance [13]:

$$
\hat F = \frac{F}{\lVert \nabla F \rVert}.
\tag{9}
$$

The scaling (9) leaves each zero set unchanged and makes the minimum and maximum in (7) combine magnitudes of one scale, which removes the bias of linear interpolation at the cavity wall. contourpy [10] traces the sections of (7) at the $z_j$ of (8); marching cubes [5] on a grid of spacing $h$ gives the STL. The frame cuts ribs at a fixed pitch and a stringer at $x = 0$, joins them by cross laps [7], splits the stringer with dovetail keys [8] and nests all parts by next-fit decreasing height [6].

## Install

Python 3.12 or later. PyTorch first; CUDA 12.6 wheels run on Pascal GPUs (sm_61), the CPU wheels from `https://download.pytorch.org/whl/cpu` run without a GPU:

```
pip install "torch>=2.7,<2.15" --index-url https://download.pytorch.org/whl/cu126
pip install -e .              # ".[html]" adds the vtk.js page export
pip install -e . --group dev  # pytest and ruff, pip 25.1 or later
pip install -e . --group docs # mkdocs-material and mkdocstrings; mkdocs serve
```

## Example

```
python -m surfboard shorty                      # slider preview, frame view, frame sheets
python -m surfboard shorty --headless --slices  # no windows; adds slices and STL
python -m surfboard shorty --device cpu         # default: CUDA when present
python -m surfboard --help
```

| file | content | unit |
| --- | --- | --- |
| `<design>.frame.<i>.dxf` | ribs and stringer, layers `CUT` and `ENGRAVE`, kerf added | mm |
| `<design>.slices.<i>.dxf` | one section per sheet of thickness $t$ | mm |
| `<design>.stl` | surface of the built board (7) | mm |
| `<design>.slices.vtp` | 3D outlines of the stacked sections | m |
| `<design>.html` | vtk.js page of the outer surface (`--html`) | m |

```python
from surfboard.slices import mesh, stack
from surfboard.templates import shorty

z, sections = stack(shorty.board, shorty.layer, shorty.infill)  # shapely polygons, m
surface = mesh(shorty.board, shorty.spacing, shorty.infill)  # pyvista.PolyData, m
```

`surfboard.templates` holds the shorty and the longboard. The [documentation](https://alaut.github.io/surfboard/) shows their outer surfaces ([shorty](https://alaut.github.io/surfboard/designs/shorty.html), [longboard](https://alaut.github.io/surfboard/designs/longboard.html)) and the frame and slice sheets of the shorty; the docs build generates them from the current code.

The earlier parametric-surface version remains in the git history under `legacy/` and in [alaut/surboard](https://github.com/alaut/surboard).

## Test

```
pytest                       # fast tier; -m slow and -m gpu select the others
python benchmarks/field.py   # level evaluation per device
python benchmarks/nesting.py # sheets against rectangle-packer, --group bench
```

CI runs `ruff check`, `ruff format --check`, `pytest -m "not slow and not gpu"` on CPU torch, and builds the documentation; pushes to master deploy it to GitHub Pages.

## References

1. A. H. Barr, "Superquadrics and angle-preserving transformations," *IEEE Comput. Graph. Appl.*, vol. 1, no. 1, pp. 11-23, 1981.
2. J. Köller, "Egg curves and ovals," *Mathematische Basteleien*. [Online]. Available: https://www.mathematische-basteleien.de/eggcurves.htm
3. A. Ricci, "A constructive geometry for computer graphics," *Comput. J.*, vol. 16, no. 2, pp. 157-160, 1973.
4. A. H. Schoen, "Infinite periodic minimal surfaces without self-intersections," NASA, Washington, DC, USA, Tech. Note D-5541, 1970.
5. W. E. Lorensen and H. E. Cline, "Marching cubes: A high resolution 3D surface construction algorithm," *Comput. Graph.*, vol. 21, no. 4, pp. 163-169, 1987.
6. E. G. Coffman, Jr., M. R. Garey, D. S. Johnson, and R. E. Tarjan, "Performance bounds for level-oriented two-dimensional packing algorithms," *SIAM J. Comput.*, vol. 9, no. 4, pp. 808-826, 1980.
7. "Lap joint," *Wikipedia*. [Online]. Available: https://en.wikipedia.org/wiki/Lap_joint
8. "Dovetail joint," *Wikipedia*. [Online]. Available: https://en.wikipedia.org/wiki/Dovetail_joint
9. "Ellipsoid," *Wikipedia*. [Online]. Available: https://en.wikipedia.org/wiki/Ellipsoid
10. I. Thomas, "ContourPy." [Online]. Available: https://contourpy.readthedocs.io
11. J. D. Foley, A. van Dam, S. K. Feiner, and J. F. Hughes, *Computer Graphics: Principles and Practice*, 2nd ed. Reading, MA, USA: Addison-Wesley, 1990.
12. S. Gillies *et al.*, "Shapely." [Online]. Available: https://shapely.readthedocs.io
13. G. Taubin, "Distance approximations for rasterizing implicit curves," *ACM Trans. Graph.*, vol. 13, no. 1, pp. 3-42, 1994.
14. A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 32, 2019, pp. 8024-8035.
15. Penlect, "rectangle-packer." [Online]. Available: https://github.com/Penlect/rectangle-packer
