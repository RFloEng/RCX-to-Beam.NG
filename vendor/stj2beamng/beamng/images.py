"""PNG read / write / resize with numpy, Pillow when available.

Blender does not bundle Pillow, so everything here also works without it. PNG only; JPEG and
other formats need Pillow and otherwise return None (callers fall back to flat colours).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

try:  # optional
    from PIL import Image as _PIL  # type: ignore
except ImportError:  # pragma: no cover
    _PIL = None


def save_png(path, arr):
    """Write an (H, W) or (H, W, C) uint8 / uint16 array as PNG, row 0 at the top."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    if a.dtype == np.uint16:
        depth, raw = 16, a.astype(">u2")
    else:
        depth, raw = 8, a.astype(np.uint8)
    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    rows = raw.reshape(h, -1).view(np.uint8).reshape(h, -1)
    data = np.concatenate([np.zeros((h, 1), np.uint8), rows], axis=1).tobytes()

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def load_image(path):
    """(H, W, C) float array in 0..1, row 0 at the top, or None if it cannot be read."""
    path = Path(path)
    if not path.is_file():
        return None
    if _PIL is not None:
        try:
            img = _PIL.open(path)
            if img.mode in ("P", "LA", "PA", "CMYK", "YCbCr", "1"):
                img = img.convert("RGBA" if "A" in img.mode else "RGB")
            a = np.asarray(img)
            maxval = 65535.0 if a.dtype == np.uint16 or img.mode.startswith("I") else 255.0
            a = a.astype(np.float64) / maxval
            return a[:, :, None] if a.ndim == 2 else a
        except Exception:
            return None
    if path.suffix.lower() == ".dds":
        a = decode_dds(path)
        return None if a is None else a.astype(np.float64) / 255.0
    if path.suffix.lower() == ".dds":
        from .dds_decode import decode_dds
        a = decode_dds(path)
        return None if a is None else a.astype(np.float64) / 255.0
    if path.suffix.lower() != ".png":
        return None
    from ..vendor import stj_core as core
    try:
        r = core.read_png(path)
    except Exception:
        return None
    return np.asarray(r.data, dtype=np.float64).reshape(r.height, r.width, r.channels) / r.maxval


def resize(a, size):
    """Bilinear resize of (H, W, C) to (size, size, C)."""
    h, w = a.shape[:2]
    if (h, w) == (size, size):
        return a
    if _PIL is not None and a.shape[2] in (1, 3, 4):
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[a.shape[2]]
        img = _PIL.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).squeeze(), mode)
        out = np.asarray(img.resize((size, size), _PIL.BILINEAR), dtype=np.float64) / 255.0
        return out[:, :, None] if out.ndim == 2 else out
    ys = np.linspace(0, h - 1, size)
    xs = np.linspace(0, w - 1, size)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1); x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0)[:, None, None]; fx = (xs - x0)[None, :, None]
    return (a[y0][:, x0] * (1 - fy) * (1 - fx) + a[y0][:, x1] * (1 - fy) * fx
            + a[y1][:, x0] * fy * (1 - fx) + a[y1][:, x1] * fy * fx)


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def flat(size, rgb):
    """A flat (size, size, len(rgb)) uint8 image."""
    v = np.asarray([int(round(c * 255)) if isinstance(c, float) else int(c) for c in rgb], dtype=np.uint8)
    return np.broadcast_to(v, (size, size, len(v))).copy()

