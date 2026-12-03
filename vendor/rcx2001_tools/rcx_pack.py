"""Reader of the `.rcx` pack of the 2001 game on the user's disc image (docs/FORMATS_RCX_PACK.md).

This is not the format of the game the converters read (FILES/LEVELS/LEVELnn).
Usage: python tools/rcx_pack.py <file.rcx> [folder]     list the pack, or unpack it into the folder
"""
import os
import struct
import sys

MAGIC, VERSION, RECORD = 0xB00B5EC6, 4, 296


def entries(pack):
    """[(name, parent entry index, flags, unpacked size, packed size, offset, own index)]."""
    magic, version, count = struct.unpack_from('<3I', pack, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError('not an .rcx pack of version 4: %08x %d' % (magic, version))
    out = []
    for k in range(count):
        o = 12 + k * RECORD
        out.append((pack[o:o + 256].split(b'\0')[0].decode('cp1252'),) + struct.unpack_from('<6I', pack, o + 256))
    return out


def unpack(src, size):
    """Rally.exe FUN_00483230. Returns (data, bytes of src used)."""
    out = bytearray()
    i = 0

    def copy(dist, n):
        if not 0 < dist <= len(out):
            raise ValueError('bad distance')
        for _ in range(n):
            out.append(out[-dist])

    while True:
        c = src[i]
        if c < 0x80:                                    # 2 bytes
            lit, b1 = c & 3, src[i + 1]
            i += 2
            out += src[i:i + lit]
            i += lit
            copy((((c >> 5) << 8) | b1) + 1, ((c & 0x1c) >> 2) + 3)
        elif c < 0xc0:                                  # 3 bytes
            b1, b2 = src[i + 1], src[i + 2]
            i += 3
            out += src[i:i + (b1 >> 6)]
            i += b1 >> 6
            copy((((b1 & 0x3f) << 8) | b2) + 1, (c & 0x3f) + 4)
        elif c < 0xe0:                                  # 4 bytes
            b1, b2, b3 = src[i + 1], src[i + 2], src[i + 3]
            i += 4
            out += src[i:i + (c & 3)]
            i += c & 3
            copy((((c & 0x10) << 12) | (b1 << 8) | b2) + 1, ((((c >> 2) << 8) | b3) & 0x3ff) + 5)
        elif c < 0xfc:                                  # literals, a multiple of 4
            n = ((c & 0x1f) + 1) * 4
            out += src[i + 1:i + 1 + n]
            i += 1 + n
        else:                                           # last literals, then the end
            out += src[i + 1:i + 1 + (c & 3)]
            i += 1 + (c & 3)
            break
    if len(out) != size:
        raise ValueError('unpacked %d bytes, expected %d' % (len(out), size))
    return bytes(out), i


def content(pack, entry):
    """The bytes of an entry; unpacked size 0 = stored as is."""
    raw = pack[entry[5]:entry[5] + entry[4]]
    if entry[3] == 0:
        return raw
    data, used = unpack(raw, entry[3])
    if used != entry[4]:
        raise ValueError('packed bytes left over')
    return data


if __name__ == '__main__':
    blob = open(sys.argv[1], 'rb').read()
    for number, item in enumerate(entries(blob)):
        if not item[4]:
            continue
        print(item[0], item[3] or item[4])
        if len(sys.argv) > 2:
            parent = entries(blob)[item[1]][0] if item[1] else ''
            parts = [p for p in parent.replace(chr(92), '/').split('/') if p not in ('', '.', '..')]
            folder = os.path.join(sys.argv[2], *parts)
            os.makedirs(folder, exist_ok=True)
            open(os.path.join(folder, os.path.basename(item[0].replace(chr(92), '/'))), 'wb').write(content(blob, item))
