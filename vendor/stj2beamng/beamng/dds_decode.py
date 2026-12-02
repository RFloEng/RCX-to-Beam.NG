"""Read DDS textures with numpy only: DXT1 / DXT3 / DXT5 and uncompressed 16 / 24 / 32 bit (what the RBR converters write).

BeamNG's own DDS reader refuses some of these headers, so the converter decodes them and writes PNG (or re-encodes DDS)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _rgb565(c):
    c = c.astype(np.int32)
    return np.stack([((c >> 11) & 31) * 255 // 31, ((c >> 5) & 63) * 255 // 63, (c & 31) * 255 // 31], axis=-1)


def decode_dds(path):
    """Top mip as an (H, W, 4) uint8 RGBA array, row 0 at the top; None for any other format."""
    try:
        b = Path(path).read_bytes()
    except OSError:
        return None
    if len(b) < 128 or b[:4] != b"DDS ":
        return None
    h, w = struct.unpack("<II", b[12:20])
    _flags, fourcc, bits, rm, gm, bm, am = struct.unpack("<I4sIIIII", b[80:108])
    body = memoryview(b)[128:]
    if fourcc in (b"DXT1", b"DXT3", b"DXT5"):
        return _decode_dxt(body, w, h, fourcc)
    if not fourcc.strip(b"\x00"):
        return _decode_raw(body, w, h, bits, (rm, gm, bm, am))
    return None


def _decode_dxt(body, w, h, fourcc):
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    size = 8 if fourcc == b"DXT1" else 16
    n = bw * bh
    if len(body) < n * size:
        return None
    blk = np.frombuffer(body[:n * size], dtype=np.uint8).reshape(n, size)
    col = blk[:, size - 8:]
    c0 = col[:, 0].astype(np.int32) | (col[:, 1].astype(np.int32) << 8)
    c1 = col[:, 2].astype(np.int32) | (col[:, 3].astype(np.int32) << 8)
    e0, e1 = _rgb565(c0), _rgb565(c1)
    four = (c0 > c1) | (fourcc != b"DXT1")
    pal = np.zeros((n, 4, 4), dtype=np.int32)
    pal[:, 0, :3], pal[:, 1, :3] = e0, e1
    pal[:, 2, :3] = np.where(four[:, None], (2 * e0 + e1) // 3, (e0 + e1) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (e0 + 2 * e1) // 3, 0)
    pal[:, :, 3] = 255
    if fourcc == b"DXT1":
        pal[~four, 3, 3] = 0
    bits32 = np.ascontiguousarray(col[:, 4:8]).view("<u4")[:, 0].astype(np.uint32)
    idx = ((bits32[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None, :]) & 3).astype(np.int64)
    rgba = np.take_along_axis(pal, idx[:, :, None].repeat(4, axis=2), axis=1).astype(np.uint8)
    if fourcc == b"DXT3":
        a = np.ascontiguousarray(blk[:, :8]).view("<u8")[:, 0]
        nib = (a[:, None] >> (np.uint64(4) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(15)
        rgba[:, :, 3] = (nib.astype(np.int32) * 17).astype(np.uint8)
    elif fourcc == b"DXT5":
        a0, a1 = blk[:, 0].astype(np.int32), blk[:, 1].astype(np.int32)
        tab = np.zeros((n, 8), dtype=np.int32)
        tab[:, 0], tab[:, 1] = a0, a1
        big = a0 > a1
        for i in range(1, 7):
            tab[:, i + 1] = np.where(big, ((7 - i) * a0 + i * a1) // 7, ((5 - i) * a0 + i * a1) // 5)
        tab[:, 6] = np.where(big, tab[:, 6], 0)
        tab[:, 7] = np.where(big, tab[:, 7], 255)
        ab = np.zeros(n, dtype=np.uint64)
        for k in range(6):
            ab |= blk[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
        ai = ((ab[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(7)).astype(np.int64)
        rgba[:, :, 3] = np.take_along_axis(tab, ai, axis=1).astype(np.uint8)
    img = rgba.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(img[:h, :w])


def _decode_raw(body, w, h, bits, masks):
    nb = bits // 8
    if nb not in (2, 3, 4) or len(body) < w * h * nb:
        return None
    raw = np.frombuffer(body[:w * h * nb], dtype=np.uint8).reshape(h * w, nb).astype(np.uint32)
    px = np.zeros(h * w, dtype=np.uint32)
    for k in range(nb):
        px |= raw[:, k] << np.uint32(8 * k)
    out = np.full((h * w, 4), 255, dtype=np.uint8)
    for c, m in enumerate(masks):
        if m:
            sh = (m & -m).bit_length() - 1
            out[:, c] = (((px & np.uint32(m)) >> np.uint32(sh)).astype(np.uint32) * 255 // (m >> sh)).astype(np.uint8)
        elif c == 3:
            out[:, 3] = 255
    return out.reshape(h, w, 4)


def to_pot(a, minimum=16):
    """Nearest-neighbour resize of an (H, W, C) array to power-of-two sides of at least `minimum` (BeamNG's cooker needs them)."""
    h, w = a.shape[:2]
    nh = max(minimum, 1 << (h - 1).bit_length())
    nw = max(minimum, 1 << (w - 1).bit_length())
    if (nh, nw) == (h, w):
        return a
    return a[np.arange(nh) * h // nh][:, np.arange(nw) * w // nw]
