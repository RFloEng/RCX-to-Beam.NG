"""STJ terrain (spec §7.4) as numpy grids ready for a power-of-two engine terrain.

STJ heightmaps are vertex-registered over `extent`, image row 0 = north (+Y). Engines like
BeamNG want N = 2^k samples per side with square cells. When STJ already uses 2^k + 1 samples
(the recommended size) we **crop** one row and one column instead of resampling, so every kept
sample stays exactly where it was (spec §14.11: resampling moves the ground). Otherwise we
resample bilinearly and the report says so.

Grids returned here are row 0 = south (min y), column 0 = west (min x): the natural (i=x, j=y)
order. The BeamNG writer flips them if its file format needs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..vendor import stj_core as core


@dataclass
class TerrainGrid:
    size: int                      # samples per side (power of two)
    square_size: float             # m between samples
    origin: tuple                  # (x_min, y_min) of sample (0, 0)
    heights: np.ndarray            # (size, size) float64 metres, [row=y][col=x], row 0 = south
    layer_ids: list = field(default_factory=list)       # STJ terrain layer ids in palette order
    layer_surfaces: list = field(default_factory=list)  # surface id per layer
    layer_index: np.ndarray | None = None               # (size, size) uint8 dominant layer, 255 = hole
    resampled: bool = False

    @property
    def extent(self):
        x0, y0 = self.origin
        span = (self.size - 1) * self.square_size
        return (x0, y0, x0 + span, y0 + span)


def _read_png_array(path):
    """(H, W, C) array of a PNG, top row first, via PIL if available, else stj_core's pure-Python decoder."""
    try:
        from PIL import Image  # type: ignore
        img = Image.open(path)
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        maxval = 65535 if arr.dtype == np.uint16 or img.mode.startswith("I;16") or img.mode == "I" else 255
        return arr.astype(np.float64), maxval
    except ImportError:
        r = core.read_png(path)
        arr = np.asarray(r.data, dtype=np.float64).reshape(r.height, r.width, r.channels)
        return arr, r.maxval


def _heights_north_up(terrain, base_dir):
    hm = terrain["heightmap"]
    nx, ny = hm["size"]
    path = base_dir / hm["uri"]
    if hm.get("format", "png16") == "png16":
        arr, maxval = _read_png_array(path)
        lo, hi = hm.get("height_min", 0.0), hm.get("height_max", 0.0)
        h = lo + arr[:, :, 0] / maxval * (hi - lo)
    else:  # raw_f32
        h = np.fromfile(path, dtype="<f4").astype(np.float64).reshape(ny, nx)
    if h.shape != (ny, nx):
        raise core.StjLoadError(f"{path.name}: {h.shape[1]} x {h.shape[0]}, heightmap.size says {nx} x {ny}")
    return h


def _bilinear(grid_north_up, extent, xs, ys):
    """Sample a north-up vertex-registered grid at world (xs, ys) arrays."""
    ny, nx = grid_north_up.shape
    x0, y0, x1, y1 = extent
    fx = np.clip((xs - x0) / (x1 - x0) * (nx - 1), 0, nx - 1)
    fy = np.clip((y1 - ys) / (y1 - y0) * (ny - 1), 0, ny - 1)
    i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int)
    i1 = np.minimum(i0 + 1, nx - 1); j1 = np.minimum(j0 + 1, ny - 1)
    u = fx - i0; v = fy - j0
    g = grid_north_up
    return (g[j0, i0] * (1 - u) * (1 - v) + g[j0, i1] * u * (1 - v)
            + g[j1, i0] * (1 - u) * v + g[j1, i1] * u * v)


def _is_pow2(n):
    return n > 0 and n & (n - 1) == 0


def from_stj(terrain: dict, base_dir, force_size: int | None = None) -> TerrainGrid:
    h_north = _heights_north_up(terrain, base_dir)
    ny, nx = h_north.shape
    x0, y0, x1, y1 = terrain["heightmap"]["extent"]
    dx, dy = (x1 - x0) / (nx - 1), (y1 - y0) / (ny - 1)

    if force_size is None and nx == ny and _is_pow2(nx - 1) and abs(dx - dy) < 1e-6 * max(dx, dy):
        size, sq, resampled = nx - 1, dx, False
        # drop the north row (row 0) and the east column, then flip to south-first
        heights = h_north[1:, :-1][::-1, :].copy()
        origin = (x0, y0)
        xs = x0 + np.arange(size) * sq
        ys = y0 + np.arange(size) * sq
    else:
        span = max(x1 - x0, y1 - y0)
        size = force_size or 1 << int(np.ceil(np.log2(max(nx, ny) - 1)))
        if not _is_pow2(size):
            raise ValueError(f"terrain size must be a power of two, got {size}")
        sq = span / (size - 1)
        origin = (x0, y0)
        xs = x0 + np.arange(size) * sq
        ys = y0 + np.arange(size) * sq
        X, Y = np.meshgrid(xs, ys)
        heights = _bilinear(h_north, (x0, y0, x1, y1), X, Y)
        resampled = True

    grid = TerrainGrid(size=size, square_size=float(sq), origin=origin, heights=heights, resampled=resampled)

    # layers → dominant index per sample (spec §7.4: the base layer's weight is 1 − Σ others)
    layers = terrain.get("layers") or []
    if layers:
        X, Y = np.meshgrid(xs, ys)
        weights = []
        for layer in layers[1:]:
            wt = layer.get("weight")
            if not wt:
                weights.append(np.zeros_like(X))
                continue
            arr, maxval = _read_png_array(base_dir / wt["uri"])
            ch = wt.get("channel", "gray")
            c = 0 if ch == "gray" else "rgba".index(ch)
            c = min(c, arr.shape[2] - 1)
            ext = (x0, y0, x1, y1)
            weights.append(_bilinear(arr[:, :, c] / maxval, ext, X, Y))
        base = np.clip(1.0 - (np.sum(weights, axis=0) if weights else 0.0), 0.0, 1.0)
        stack = np.stack([base * np.ones_like(X)] + weights, axis=0)
        grid.layer_index = np.argmax(stack, axis=0).astype(np.uint8)
        grid.layer_ids = [l["id"] for l in layers]
        grid.layer_surfaces = [l.get("surface") for l in layers]
    else:
        grid.layer_index = np.zeros((size, size), dtype=np.uint8)

    holes = terrain.get("holes")
    if holes:
        arr, hmax = _read_png_array(base_dir / holes["uri"])
        X, Y = np.meshgrid(xs, ys)
        # normalised first: the raw 0..255 values made any blend above 0.5/255 a hole, so every hole grew by a pixel
        hole = _bilinear(arr[:, :, 0] / hmax, (x0, y0, x1, y1), X, Y) > 0.5
        grid.layer_index[hole] = 255
    return grid


def from_reference(line, half_width: float, extent_margin: float = 200.0, square_size: float = 2.0,
                   below: float = 0.15, max_size: int = 4096, follow: bool = True) -> TerrainGrid:
    """A terrain for a track that has none: heights follow the nearest reference-line point,
    `below` metres under it, so the run-off is drivable ground instead of the void."""
    pts = np.asarray(line.points, dtype=float)
    x0, y0 = pts[:, 0].min() - extent_margin, pts[:, 1].min() - extent_margin
    x1, y1 = pts[:, 0].max() + extent_margin, pts[:, 1].max() + extent_margin
    span = max(x1 - x0, y1 - y0)
    size = 1 << int(np.ceil(np.log2(span / square_size + 1)))
    size = min(max(size, 256), max_size)
    sq = span / (size - 1)
    xs = x0 + np.arange(size) * sq
    ys = y0 + np.arange(size) * sq
    if not follow:      # rcx2beamng: the caller overwrites every height (safety floor), so none are worked out
        return TerrainGrid(size=size, square_size=float(sq), origin=(x0, y0), heights=np.zeros((size, size)),
                           layer_index=np.zeros((size, size), dtype=np.uint8), resampled=True)
    # nearest reference-line elevation, computed on a coarse grid and interpolated up
    s_vals = np.arange(0.0, line.length, 2.0)
    dense = np.array([line.point(s) for s in s_vals])
    coarse_step = max(sq, 8.0)
    cx = np.arange(x0, x0 + span + coarse_step, coarse_step)
    cy = np.arange(y0, y0 + span + coarse_step, coarse_step)
    CX, CY = np.meshgrid(cx, cy)
    q = np.stack([CX.ravel(), CY.ravel()], axis=1)
    cz = np.empty(len(q))
    block = max(1, 20_000_000 // max(len(dense), 1))
    for k in range(0, len(q), block):
        d2 = ((q[k:k + block, None, :] - dense[None, :, :2]) ** 2).sum(axis=2)
        cz[k:k + block] = dense[np.argmin(d2, axis=1), 2]
    cz = cz.reshape(len(cy), len(cx))
    # coarse grid is south-first; _bilinear wants north-up
    X, Y = np.meshgrid(xs, ys)
    out = _bilinear(cz[::-1, :], (cx[0], cy[0], cx[-1], cy[-1]), X, Y)
    heights = out - below
    return TerrainGrid(size=size, square_size=float(sq), origin=(x0, y0), heights=heights,
                       layer_index=np.zeros((size, size), dtype=np.uint8), resampled=True)
