"""Block-compressed DDS (BC1 / BC3) with a mip chain, for large textures. Needs the optional `etcpak` package;
without it callers keep the PNG."""

from __future__ import annotations

import struct

import numpy as np

try:  # optional
    import etcpak as _etc  # type: ignore
except ImportError:  # pragma: no cover
    _etc = None


def available() -> bool:
    return _etc is not None


def is_pot(n: int) -> bool:
    return n >= 4 and (n & (n - 1)) == 0


def _pad4(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    return np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge") if ph or pw else a


def _mips(a: np.ndarray):
    """The mip chain of an (H, W, 4) uint8 array (2x2 box filter), down to 1x1."""
    yield a
    while a.shape[0] > 1 or a.shape[1] > 1:
        h, w = a.shape[:2]
        h2, w2 = max(1, h // 2), max(1, w // 2)
        f = a.astype(np.float32)
        if h > 1:
            f = f[: h2 * 2].reshape(h2, 2, w, 4).mean(axis=1)
        if w > 1:
            f = f[:, : w2 * 2].reshape(h2, w2, 2, 4).mean(axis=2)
        a = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        yield a


def write_dds(path, rgba: np.ndarray, alpha: bool) -> bool:
    """Write (H, W, 4) uint8 RGBA as BC3 (alpha=True) or BC1. False if etcpak is missing or the size is unsuitable."""
    if _etc is None:
        return False
    h, w = rgba.shape[:2]
    if not (is_pot(w) and is_pot(h)):
        return False
    enc = _etc.compress_bc3 if alpha else _etc.compress_bc1
    blocks = []
    for m in _mips(np.ascontiguousarray(rgba)):
        p = _pad4(m)
        blocks.append(enc(np.ascontiguousarray(p).tobytes(), p.shape[1], p.shape[0]))
    n = len(blocks)
    fourcc = b"DXT5" if alpha else b"DXT1"
    linear = len(blocks[0])
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000       # caps, height, width, pixelformat, mipmapcount, linearsize
    header = b"DDS " + struct.pack("<7I", 124, flags, h, w, linear, 0, n) + b"\0" * 44
    header += struct.pack("<2I4s5I", 32, 0x4, fourcc, 0, 0, 0, 0, 0)
    header += struct.pack("<5I", 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(header)
        for b in blocks:
            f.write(b)
    return True
