# Model

Coordinates: $x$ across the board, $y$ up, $z$ toward the nose, origin at the centre of the undeformed board; SI units; symbols in [notation](notation.md). The README states the same equations with the same numbers.

## Board-following coordinates

Rocker and egg taper act through

$$
x' = x\sqrt{1 + e z / L}, \qquad
y' = y + \tfrac{1}{2}\kappa_z z^2 + \tfrac{1}{2}\kappa_x x^2, \qquad
\kappa_z = \kappa_h \ (z > 0), \ \kappa_t \ (z \le 0).
\tag{1}
$$

The taper follows the egg curves of [2]; (1) requires $|e| < 2$ so that $1 + ez/L > 0$ for $|z| \le L/2$.

## Outer shape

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
c = \frac{L}{2 s^{1/p}}.
\tag{3}
$$

**Derivation of (3).** The code takes $\operatorname{sgn} 0 = +1$, so the first term of (2) is $(\delta/a)^p$ on the plane $x' = 0$.

| condition | (2) reduces to | solution |
| --- | --- | --- |
| width at $y' = z = 0$ | $(\lvert x' \rvert + \delta)/a = 1$ | $\lvert x' \rvert = a - \delta = W/2$ |
| height at $x' = z = 0$ | $(\delta/a)^p + (y'/b)^2 = 1$ | $\lvert y' \rvert = b\sqrt{s} = H/2$ |
| length at $x' = y' = 0$ | $(\delta/a)^p + \lvert z/c \rvert^p = 1$ | $\lvert z \rvert = c\, s^{1/p} = L/2$ |

The second argument of (2) is positive for $z < \tau - L/2$ and removes the tail, so the board measures $L - \tau$ long. Over the whole shape $|x'| \le W/2$ and $|y'| \le H/2$; `window` and `keel` invert (1) on these bounds to obtain the sampling boxes of the sections and the stringer outline.

## Cavity

The cavity is (2) with $(L, W, H)$ reduced by $2w$ and the same $\tau$, $\delta$, $p$, $e$ and curvatures:

$$
F_i = F\big|_{L - 2w,\ W - 2w,\ H - 2w}.
\tag{4}
$$

**Wall thickness.** On the axes of the mid-plane section the outer and inner boundaries lie at $\pm W/2$, $\pm(W - 2w)/2$ and $\pm H/2$, $\pm(H - 2w)/2$, so the deck, bottom and rails measure $w$. The inner tail plane sits at $z = \tau - (L - 2w)/2$, a distance $w$ inside the outer one. Away from the axes (4) is a scaled shape, not an offset surface, and the wall departs from $w$. An offset by the level set $\hat F = -w$ of (9) does not repair this: (9) approximates distance to first order, and the rail curvature radius $b^2/a$ of the mid-plane section (4.1 mm for the shorty, 4.4 mm for the longboard) is smaller than $w = 12.7$ mm.

## Interior structure

Longitudinal spines of thickness $d$ at $x_k$ with a bore of radius $r$, or a skeletal gyroid [4] of period $\lambda$ and threshold $\ell$:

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

Over one period the mean of $g^2$ is $3/4$ and the maximum of $|g|$ is $3/2$, so $\ell \in (0, 3/2)$.

## Built board

Minimum and maximum realize union and intersection [3]; the built board is the region $F_s < 0$ of

$$
F_s = \max\bigl(\hat F,\ \min(-\hat F_i,\ \hat G)\bigr),
\tag{7}
$$

with $\hat G = +\infty$ for an empty shell.

## Stacked slices

The stacked-slice build cuts one sheet of thickness $t$ per mid-plane

$$
z_j = \tau - \frac{L}{2} + \left(j + \tfrac{1}{2}\right) t, \qquad z_j < \frac{L}{2}.
\tag{8}
$$

contourpy [10] traces the sections of (7) at $z_j$ by marching squares; nested rings fill by the even-odd rule [11] in shapely [12]. Marching cubes [5] on a grid of spacing $h$ gives the STL.

## Distance scaling

Each term of (7) enters scaled by its gradient [13]:

$$
\hat F = \frac{F}{\lVert \nabla F \rVert}.
\tag{9}
$$

**Derivation.** Let $\mathbf{p}$ lie at distance $s$ from the zero set along the unit normal $\mathbf{n} = \nabla F / \lVert \nabla F \rVert$. Then $F(\mathbf{p}) = s \lVert \nabla F \rVert + O(s^2)$, so $\hat F = s + O(s^2)$. For a plane (9) is exact; for the sphere $F = r^2/R^2 - 1$ it gives $(r^2 - R^2)/2r = (r - R)(1 + (r - R)/2r)$.

**Purpose.** In (7) without (9), $F$ and $F_i$ are dimensionless and $G_\text{spines}$ is a length, and near the deck $\lVert \nabla F_i \rVert \approx 2/b_i$, about 100 m$^{-1}$. The minimum of $-F_i$ and $G$ then kinks at the cavity wall, and linear interpolation across the kink shifts the traced wall by up to one grid spacing. With (9) every term is a length with unit gradient near its zero set. On the test board the spine section at a $y$ spacing of 1.24 mm errs by 1.1 % in area without (9) and by 0.03 % with it.

PyTorch [14] evaluates (1)-(7) on CPU or CUDA in float64 and computes $\nabla F$ by automatic differentiation.

## Frame and nesting

The frame cuts ribs at a fixed pitch and a stringer at $x = 0$, joins them by cross laps [7], splits the stringer with dovetail keys [8] and nests all parts by next-fit decreasing height [6]. `benchmarks/nesting.py` compares the nesting with rectangle-packer [15].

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
