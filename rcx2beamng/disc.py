"""Get the game files out of the user's own disc image.

RCX's disc is ISO 9660 and the game itself sits in an InstallShield 6 cabinet set (DATA1.HDR + DATA1.CAB, DATA2.CAB).
Both are read here directly, so nothing has to be mounted or installed. The cabinet layout follows the public
description used by the `unshield` project.
"""
import os
import struct
import zlib

SECTOR = 2048


class DiscError(Exception):
    pass


class Iso:
    """Minimal ISO 9660 reader (primary volume, 2048-byte sectors or a raw 2352-byte BIN image)."""

    def __init__(self, path):
        self.f = open(path, 'rb')
        for self.stride, self.skip in ((SECTOR, 0), (2352, 16), (2352, 24)):
            pvd = self._sectors(16, SECTOR)
            if pvd[1:6] == b'CD001':
                break
        else:
            self.f.close()
            raise DiscError('not an ISO 9660 disc image: %s' % path)
        self.files = {}
        self._walk(*struct.unpack_from('<I4xI', pvd, 158), '')

    def _sectors(self, lba, size):
        if self.stride == SECTOR:
            self.f.seek(lba * SECTOR)
            return self.f.read(size)
        out = bytearray()
        for i in range((size + SECTOR - 1) // SECTOR):
            self.f.seek((lba + i) * self.stride + self.skip)
            out += self.f.read(SECTOR)
        return bytes(out[:size])

    def _walk(self, lba, size, prefix):
        data, i = self._sectors(lba, size), 0
        while i < len(data):
            n = data[i]
            if not n:
                i = (i // SECTOR + 1) * SECTOR
                continue
            rec, i = data[i:i + n], i + n
            name = rec[33:33 + rec[32]]
            if name in (b'\0', b'\1'):
                continue
            name = name.decode('latin1').split(';')[0].upper()
            ext, length = struct.unpack_from('<I4xI', rec, 2)
            if rec[25] & 2:
                self._walk(ext, length, prefix + name + '/')
            else:
                self.files[prefix + name] = (ext, length)

    def read(self, name, offset=0, size=None):
        lba, length = self.files[name.upper()]
        if size is None:
            size = length - offset
        first = offset // SECTOR
        pad = offset - first * SECTOR
        return self._sectors(lba + first, pad + size)[pad:]

    def close(self):
        self.f.close()


FILE_SPLIT, FILE_OBFUSCATED, FILE_COMPRESSED, FILE_INVALID = 1, 2, 4, 8
LINK_PREV = 1


class Cabinet:
    """InstallShield 6 cabinet set read through `reader(name, offset, size)`."""

    def __init__(self, reader, base='DATA'):
        self.reader, self.base = reader, base
        hdr = reader(base + '1.HDR', 0, None)
        sig, version, _vol, desc, _size = struct.unpack_from('<5I', hdr, 0)
        major = (version >> 12) & 0xF if version >> 24 == 1 else (version & 0xFFFF) // 100
        if sig != 0x28635349 or major != 6:
            raise DiscError('unsupported InstallShield cabinet (signature %08x, version %08x)' % (sig, version))
        d = hdr[desc:]
        table = struct.unpack_from('<I', d, 0x0C)[0]
        ndirs = struct.unpack_from('<I', d, 0x1C)[0]
        nfiles = struct.unpack_from('<I', d, 0x28)[0]
        table2 = struct.unpack_from('<I', d, 0x2C)[0]

        def text(off):
            at = table + off
            return d[at:d.index(b'\0', at)].decode('latin1')

        dirs = [text(struct.unpack_from('<I', d, table + 4 * i)[0]) for i in range(ndirs)]
        self.entries, self.files = [], {}
        for i in range(nfiles):
            o = table + table2 + i * 0x57
            flags, expanded, packed, offset = struct.unpack_from('<HQQQ', d, o)
            name_off, dir_index = struct.unpack_from('<IH', d, o + 58)
            link_prev, _next, link_flags, volume = struct.unpack_from('<IIBH', d, o + 76)
            e = dict(index=i, flags=flags, size=expanded, packed=packed, offset=offset, volume=volume,
                     link=link_prev if link_flags & LINK_PREV else None)
            self.entries.append(e)
            if flags & FILE_INVALID or not offset and e['link'] is None:
                continue
            folder = dirs[dir_index].replace('\\', '/').strip('/')
            path = (folder + '/' if folder else '') + text(name_off)
            self.files.setdefault(path.upper(), e)
        self._volumes = {}

    def _volume(self, number):
        if number not in self._volumes:
            h = self.reader('%s%d.CAB' % (self.base, number), 20, 64)
            first, last, first_off, _fe, first_packed, last_off, _le, last_packed = struct.unpack_from('<8x2I6Q', h, 0)
            self._volumes[number] = dict(first=first, last=last, first_off=first_off, first_packed=first_packed,
                                         last_off=last_off, last_packed=last_packed)
        return self._volumes[number]

    def _raw(self, e):
        """The stored bytes of a file, joined across volumes."""
        name = lambda v: '%s%d.CAB' % (self.base, v)
        if not e['flags'] & FILE_SPLIT:
            return self.reader(name(e['volume']), e['offset'], e['packed'])
        out, volume = bytearray(), e['volume']
        while len(out) < e['packed']:
            v = self._volume(volume)
            if e['index'] == v['last'] and v['last_off'] != 0x7FFFFFFF:
                off, n = v['last_off'], v['last_packed']
            elif e['index'] == v['first']:
                off, n = v['first_off'], v['first_packed']
            else:
                off, n = e['offset'], e['packed'] - len(out)
            if not n:
                raise DiscError('broken split file in the cabinet (entry %d)' % e['index'])
            out += self.reader(name(volume), off, n)
            volume += 1
        return bytes(out)

    def extract(self, path):
        e = self.files[path.upper()]
        while e['link'] is not None:
            e = self.entries[e['link']]
        raw = self._raw(e)
        if e['flags'] & FILE_OBFUSCATED:
            clear = bytearray(len(raw))
            for i, b in enumerate(raw):
                x = b ^ 0xD5
                clear[i] = (((x >> 2) | (x << 6)) - i % 0x47) & 0xFF
            raw = bytes(clear)
        if not e['flags'] & FILE_COMPRESSED:
            return raw
        out, at = bytearray(), 0
        while len(out) < e['size']:
            n = struct.unpack_from('<H', raw, at)[0]
            chunk = raw[at + 2:at + 2 + n]
            if len(chunk) != n or not n:
                raise DiscError('truncated compressed data in %s' % path)
            out += zlib.decompressobj(-15).decompress(chunk)
            at += 2 + n
        if len(out) != e['size']:
            raise DiscError('%s: got %d bytes, expected %d' % (path, len(out), e['size']))
        return bytes(out)
