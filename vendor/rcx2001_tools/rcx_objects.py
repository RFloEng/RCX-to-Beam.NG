"""Placed objects of the .rcx tracks of the 2001 game (docs/FORMATS_RCX_PACK.md): config.cfg and the .qto models.

config.cfg is a list of chunks; MESH names the object models, INSU places them, SPLN are the splines, STRT and CHKP the
start and the checkpoints.
.qto is object version 7, read in the order of Rally.exe 0x418330 (vertex sizes: table of 0x41dc30).
Usage: python tools/rcx_objects.py <file.rcx> [...]     read the objects of each pack and check them
"""
import collections
import struct
import sys

import numpy as np

import rcx_map
import rcx_pack

# the u32 that ends an INSU record is the object's type; names from the game's table (Rally.exe 0x4c27f8, 16 bytes)
TYPES = ('NONE', 'TREE', 'BUSH', 'FLAT', 'SLIDE', 'SOLID', 'ROCK', 'EASYBUSH', 'FLATBIG', 'HAYBAIL', 'POST', 'FLASH',
         'WATER', 'SKYREFLECTION', 'CAR', 'CONE', 'CONE')
REACTS = frozenset((1, 2, 3, 4, 7, 8, 9, 10, 15, 16))      # types in the tree the car is tested against (table word)
# type -> (force against the car's velocity, factor on its turning part), from the hit callback 0x429630; others: none
DRAG = {2: (5.0, 0.12), 3: (3.0, 0.12), 7: (2.5, 0.12), 10: (2.0, 0.5), 15: (4.0, 1.0), 16: (7.0, 1.0)}
# vertex format -> (size, offset of the first UV pair); 10 and 11 are the ones the six tracks tried use
FORMATS = {10: (52, 44), 11: (64, 48)}


def chunks(config):
    """[(tag, bytes)] of config.cfg. The whole file must be used."""
    magic, version, _count = struct.unpack_from('<4s2I', config)
    if magic != b'TCFG' or version != 4:
        raise ValueError('not a track config of version 4')
    pos, out = 12, []
    while pos < len(config):
        tag, size = struct.unpack_from('<4sI', config, pos)
        out.append((tag.decode('ascii'), config[pos + 8:pos + 8 + size]))
        pos += 8 + size
    if pos != len(config):
        raise ValueError('a chunk goes past the end of the config')
    return out


def text(raw):
    return raw.split(b'\0')[0].decode('cp1252')


def instances(chunk):
    """INSU, 588 bytes each: [{'name', 'master', 'matrix' (row vectors, translation in the last row), 'kind'}]."""
    if len(chunk) % 588:
        raise ValueError('INSU is not a whole number of records')
    return [{'name': text(chunk[o:o + 260]), 'master': text(chunk[o + 260:o + 520]),
             'matrix': np.array(struct.unpack_from('<16f', chunk, o + 520)).reshape(4, 4),
             'kind': struct.unpack_from('<I', chunk, o + 584)[0]}              # the object's type, see TYPES
            for o in range(0, len(chunk), 588)]


def spline(chunk):
    """One SPLN chunk: (name, knots (n, 3, 3)). Each knot is [handle in, point, handle out] (order inferred from the
    positions: at the first knot the handle in equals the point)."""
    count, rest = divmod(len(chunk) - 264, 80)
    if rest:
        raise ValueError('a spline is not a whole number of knots')
    knots = np.zeros((count, 3, 3))
    for k in range(count):
        o = 264 + 80 * k
        if struct.unpack_from('<I', chunk, o)[0] != 2:                          # meaning of the two words not studied
            raise ValueError('spline knot that does not start with 2')
        knots[k] = np.frombuffer(chunk, '<f4', 18, o + 8).reshape(3, 6)[:, :3]   # the other three floats: -1 seen
    return text(chunk[:260]), knots


def start(chunk):
    """STRT: name and a matrix like those of INSU."""
    if len(chunk) != 324:
        raise ValueError('STRT is not 324 bytes')
    return text(chunk[:260]), np.array(struct.unpack_from('<16f', chunk, 260)).reshape(4, 4)


def checkpoints(chunk):
    """CHKP, 284 bytes each: [(name, two points (2, 3))]."""
    if len(chunk) % 284:
        raise ValueError('CHKP is not a whole number of records')
    return [(text(chunk[o:o + 260]), np.frombuffer(chunk, '<f4', 6, o + 260).reshape(2, 3))
            for o in range(0, len(chunk), 284)]


def read_object(data):
    """A .qto: {'batches', 'names', 'format', 'xyz', 'uv', 'index'}. The whole file must be used."""
    version, _f00, n_batch, n_names, n_vertex, n_index, n_strip, form = struct.unpack_from('<8I', data)
    if version != 7:
        raise ValueError('object version %d, expected 7' % version)
    if form not in FORMATS:
        raise ValueError('vertex format %d not studied' % form)
    size, uv = FORMATS[form]
    pos = 32
    batches = [dict(zip(rcx_map.BATCH, struct.unpack_from('<4IB10I', data, pos + 57 * k))) for k in range(n_batch)]
    pos += 57 * n_batch
    names = []
    for _ in range(n_names):
        end = data.index(0, pos)
        names.append(data[pos:end].decode('cp1252'))
        pos = end + 1
    if pos + n_vertex * size + 2 * (n_index + n_strip) != len(data):
        raise ValueError('the object does not end where its counts say')
    raw = np.frombuffer(data, np.uint8, n_vertex * size, pos).reshape(n_vertex, size)
    return {'batches': batches, 'names': names, 'format': form,
            'xyz': raw[:, :12].copy().view('<f4'), 'uv': raw[:, uv:uv + 8].copy().view('<f4'),
            'index': np.frombuffer(data, '<u2', n_index, pos + n_vertex * size)}


def triangles(model):
    """Yield (texture file name or None, vertex numbers (n, 3)) for every batch."""
    for batch in model['batches']:
        index = model['index'][batch['first_index']:batch['first_index'] + batch['indices']].astype(np.int64)
        if len(index) != batch['indices'] or len(index) % 3 or index.max(initial=0) >= len(model['xyz']):
            raise ValueError('batch outside the model')
        texture = batch['texture']
        yield (None if texture == rcx_map.NO_TEXTURE else model['names'][texture]), index.reshape(-1, 3)


def read_track(pack):
    """(instances, {master: model}, {master: (box minimum, box maximum) from its .msh}, chunks) of a track pack."""
    entries = rcx_pack.entries(pack)
    files = {e[0].lower(): e for e in entries if e[4]}
    parts = chunks(rcx_pack.content(pack, files['config.cfg']))
    first = dict(parts)
    models, boxes = {}, {}
    meshes = first.get('MESH', b'')
    for o in range(0, len(meshes), 260):
        path = text(meshes[o:o + 260]).split(chr(92))       # <track>\<master>\<master>.msh
        master = path[-2]
        header = rcx_pack.content(pack, files[path[-1].lower()])
        boxes[master] = (np.array(struct.unpack_from('<3f', header, 44)), np.array(struct.unpack_from('<3f', header, 56)))
        model_name = text(header[8:40]).lower() + '.qto'
        models[master] = read_object(rcx_pack.content(pack, files[model_name]))
    return instances(first.get('INSU', b'')), models, boxes, parts


if __name__ == '__main__':
    for path in sys.argv[1:]:
        placed, models, boxes, parts = read_track(open(path, 'rb').read())
        used = collections.Counter(i['master'] for i in placed)
        bad = [m for m, model in models.items()
               if not (np.allclose(model['xyz'].min(0), boxes[m][0], atol=0.01)
                       and np.allclose(model['xyz'].max(0), boxes[m][1], atol=0.01))]
        for model in models.values():
            list(triangles(model))
        lines = [spline(d) for t, d in parts if t == 'SPLN']
        for tag, data in parts:
            if tag == 'STRT':
                start(data)
        gates = checkpoints(dict(parts).get('CHKP', b''))
        print('%-10s chunks %s' % (path.replace(chr(92), '/').split('/')[-1], ' '.join(t for t, _ in parts)))
        print('  splines %s' % ', '.join('%s (%d knots, %.0f)'
                                         % (name, len(k), np.linalg.norm(np.diff(k[:, 1], axis=0), axis=1).sum())
                                         for name, k in lines))
        print('  checkpoints %s' % ', '.join(name for name, _ in gates))
        print('  types %s' % ', '.join('%s %d' % (TYPES[k], n) for k, n in
                                       sorted(collections.Counter(i['kind'] for i in placed).items())))
        print('  models %d (formats %s), placed %d, without a model %d, box differs from .msh %d, kinds %s'
              % (len(models), sorted({m['format'] for m in models.values()}), len(placed),
                 sum(n for m, n in used.items() if m not in models), len(bad),
                 dict(collections.Counter(i['kind'] for i in placed))))
