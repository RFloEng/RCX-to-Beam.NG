"""<track>.map of the .rcx tracks of the 2001 game (docs/FORMATS_RCX_PACK.md): the terrain mesh, which of it
collides and the surface of each batch.

Quad tree version 11, read in the order of Rally.exe 0x41c920 (file), 0x41ca60 (node), 0x4186b0 (batch).
Usage: python tools/rcx_map.py <file.rcx> [...]     read the map of each pack and check it
"""
import collections
import struct
import sys

import numpy as np

import rcx_pack

NODE = ('f04', 'has_mesh', 'f204', 'first_index_end', 'f20c', 'triangles', 'first_batch', 'batches', 'f1c4', 'f1d8',
        'vertices', 'n_a', 'n_c')
BATCH = ('f00', 'texture', 'f04', 'f0c', 'surface', 'first_index', 'indices', 'triangles', 'f24', 'f28',
         'first_vertex', 'end_vertex', 'strip_first', 'strip_indices', 'strip_triangles')
NO_TEXTURE = 0xFFFFFFFF
# batch byte +0x14; the names are the game's own table (Rally.exe 0x4c3d48, 36 bytes a surface)
SURFACES = ('Unknown', 'No Drive', 'Tarmac', 'Gravel', 'Mud', 'Snow', 'Water', 'Dust', 'Grass', 'Rough', 'Ice',
            'Cattle Grid', 'THS', 'Soft grass', 'NO_COLLIDE', 'Rough grass', 'Rough gravel', 'Rough tarmac', 'Rock',
            'Fence', 'Forest', 'Bushy', 'Wood', 'Metal', 'Corona')
NO_COLLIDE = SURFACES.index('NO_COLLIDE')


def read_map(data):
    """{'nodes': [...], 'batches': [...], 'names': [texture file names], 'global': u32, 'tail': bytes}.
    The whole file must be used."""
    pos = 0

    def take(n):
        nonlocal pos
        if pos + n > len(data):
            raise ValueError('past the end of the map at %d' % pos)
        pos += n
        return data[pos - n:pos]

    def u32():
        return struct.unpack('<I', take(4))[0]

    version, count, extra = u32(), u32(), u32()
    if version != 11:
        raise ValueError('quad tree version %d, expected 11' % version)
    nodes = []
    for _ in range(count):
        node = dict(zip(NODE, struct.unpack('<13I', take(52))))
        node['min'] = struct.unpack('<3f', take(12))        # x, y (down), z
        node['max'] = struct.unpack('<3f', take(12))
        node['matrix'] = struct.unpack('<16f', take(64))
        node['f160'] = struct.unpack('<4I', take(16))
        if node['has_mesh']:
            node['a'] = np.frombuffer(take(2 * node['n_a']), '<u2')                   # triangle list
            raw = take(32 * node['vertices'])
            node['xyz'] = np.frombuffer(raw, '<f4').reshape(-1, 8)[:, :3]
            node['word3'] = np.frombuffer(raw, '<u4').reshape(-1, 8)[:, 3]            # not studied
            node['uv'] = np.frombuffer(raw, '<f4').reshape(-1, 8)[:, 4:6]
            node['uv2'] = np.frombuffer(raw, '<f4').reshape(-1, 8)[:, 6:8]            # role not studied
            node['c'] = np.frombuffer(take(2 * node['n_c']), '<u2')                   # the same as strips
            node['f638'] = u32()
            for key, size in (('list64c', 4), ('list63c', 4), ('list644', 8), ('list654', 2)):   # not studied
                items = u32()
                node[key] = take(size * items)
        nodes.append(node)
    batches = []
    for _ in range(u32()):                                  # 57 bytes each
        batches.append(dict(zip(BATCH, struct.unpack('<4IB10I', take(57)))))
    names = [take(260).split(b'\0')[0].decode('cp1252') for _ in range(u32())]
    tail = take(4 * nodes[0]['triangles'])                  # one u32 per triangle of the root; not studied
    if pos != len(data):
        raise ValueError('%d bytes left over' % (len(data) - pos))
    return {'global': extra, 'nodes': nodes, 'batches': batches, 'names': names, 'tail': tail}


def triangles(track_map):
    """Yield (texture index or NO_TEXTURE, batch, node, vertex numbers (n, 3)) for every batch of every mesh node."""
    for node in track_map['nodes']:
        if not node['has_mesh']:
            continue
        for batch in track_map['batches'][node['first_batch']:node['first_batch'] + node['batches']]:
            start = batch['first_index'] - node['f204']
            index = node['a'][start:start + batch['indices']].astype(np.int64)
            if len(index) != batch['indices'] or not len(index):
                raise ValueError('batch outside the index list')
            if index.min() < batch['first_vertex'] or index.max() >= batch['end_vertex'] or index.max() >= node['vertices']:
                raise ValueError('index outside the batch vertices')
            yield batch['texture'], batch, node, index.reshape(-1, 3)


def collision(track_map):
    """Yield (surface number, node, vertex numbers (n, 3)): the triangles in the nodes' collision lists, which is
    what the game tests the car against (Rally.exe 0x4674a0, 0x4685d0). Each grid cell (8 bytes: a run-time link, u16
    count, u16 first) names a run of (u16 triangle of the node, u16 batch) pairs."""
    for node in track_map['nodes']:
        if not node['has_mesh']:
            continue
        pairs = np.frombuffer(node['list63c'], '<u2').reshape(-1, 2).astype(np.int64)
        cells = np.frombuffer(node['list644'], '<u2').reshape(-1, 4).astype(np.int64)
        uses = np.zeros(len(pairs), np.int64)
        for _low, _high, count, first in cells:
            uses[first:first + count] += 1
        if (uses != 1).any() or cells[:, 2].sum() != len(pairs):
            raise ValueError('the grid cells do not cover the collision list once')
        tris = node['a'][:3 * node['triangles']].reshape(-1, 3).astype(np.int64)
        for number in np.unique(pairs[:, 1]):
            batch = track_map['batches'][number]
            chosen = pairs[pairs[:, 1] == number, 0]
            start = (batch['first_index'] - node['f204']) // 3
            if chosen.min() < start or chosen.max() >= start + batch['indices'] // 3:
                raise ValueError('a collision triangle is not in the batch it names')
            yield batch['surface'], node, tris[chosen]


def check_collision(track_map):
    """(listed triangles, triangles whose surface is not NO_COLLIDE, listed twice or NO_COLLIDE, wrong box corners).
    The u32 per triangle starts with six 2-bit corner numbers: smallest and largest x, y, z of the triangle."""
    listed = wrong = 0
    for surface, _node, tris in collision(track_map):
        listed += len(tris)
        wrong += len(tris) if surface == NO_COLLIDE else 0
    for node in track_map['nodes']:
        if node['has_mesh']:
            numbers = np.frombuffer(node['list63c'], '<u2')[::2]
            wrong += len(numbers) - len(np.unique(numbers))          # a triangle number listed twice
    solid = sum(b['indices'] // 3 for node in track_map['nodes'] if node['has_mesh']
                for b in track_map['batches'][node['first_batch']:node['first_batch'] + node['batches']]
                if b['surface'] != NO_COLLIDE)
    words = np.frombuffer(track_map['tail'], '<u4').astype(np.int64)
    corners = 0
    for node in track_map['nodes']:
        if not node['has_mesh']:
            continue
        points = node['xyz'][node['a'][:3 * node['triangles']].reshape(-1, 3).astype(np.int64)]
        own = words[node['f204'] // 3:node['f204'] // 3 + node['triangles']]
        for axis in range(3):
            for half, best in ((0, np.min), (2, np.max)):
                pick = (own >> (4 * axis + half)) & 3
                got = points[np.arange(len(own)), np.minimum(pick, 2), axis]
                corners += int(((pick > 2) | (got != best(points[:, :, axis], axis=1))).sum())
    return listed, solid, wrong, corners


if __name__ == '__main__':
    for path in sys.argv[1:]:
        pack = open(path, 'rb').read()
        files = {e[0].lower(): e for e in rcx_pack.entries(pack) if e[4]}
        name = path.replace(chr(92), '/').split('/')[-1].rsplit('.', 1)[0].lower()
        track = read_map(rcx_pack.content(pack, files[name + '.map']))
        total = outside = 0
        for _texture, _batch, node, tris in triangles(track):
            points = node['xyz'][tris]
            total += len(tris)
            outside += bool((points < np.array(node['min']) - 1).any() or (points > np.array(node['max']) + 1).any())
        missing = [t for t in track['names'] if t.lower() not in files]
        print('%-10s nodes %d, batches %d, textures %d (missing %d), triangles %d (root says %d), batches outside '
              'their node box %d' % (name, len(track['nodes']), len(track['batches']), len(track['names']),
                                     len(missing), total, track['nodes'][0]['triangles'], outside))
        print('%-10s collision: %d listed, %d not NO_COLLIDE, %d listed wrongly, %d wrong box corners'
              % ((name,) + check_collision(track)))
        count = collections.Counter()
        for surface, _node, tris in collision(track):
            count[SURFACES[surface]] += len(tris)
        print('%-10s surfaces: %s' % (name, ', '.join('%s %d' % kv for kv in count.most_common())))
