"""A .rcx track of the 2001 game (disc image) -> STJ 0.4 in OpenUSD, with the provenance of every value.
https://github.com/RFloEng/STJ-Standard-Track-Json     the game formats: docs/FORMATS_RCX_PACK.md

Usage: python tools/rcx_disc_to_stj.py <source folder> <out folder> <STJ repository> <track> [...]
  <source folder> holds <track>.rcx, Rally.exe, English.txt, CarStats/surface.bin and Pacenotes/*.pn.

Writes <out>/<track>/: <track>.usda (visual geometry, objects and the STJ document in customLayerData["stj"]),
<track>_collision.usdc, textures/*.dds (the game's own texel blocks, all mip levels), <track>.stj.json (the same
document), ledger.json (where each value comes from) and <track>.conversion.json (spec 3.12).

Follows the stj-conversion-rigurosa skill: a value that is not in the files is either one of the nine assumptions the
user approved on 2026-11-30 (APPROVED below) or it is left out. Anything unknown stops the script.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

import rcx_map
import rcx_objects
import rcx_pack

TOOL, TOOL_VERSION = 'rcx_disc_to_stj', '0.1'
AXES = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))      # assumptions 1 and 2

# ---- the approved assumptions ------------------------------------------------------------------------------------
APPROVED = {
    1: ('axes: STJ = (x, z, -y) of the game', '"Aprobar"'),
    2: ('one game unit is one metre', '"Aprobar"'),
    3: ('reference.centerline is the spline "driving line", reversed on kenya1', '"Aprobar"'),
    4: ('surface class chosen from the surface name', '"Aprobar"'),
    5: ('prototype class chosen from the object type', '"Aprobar"'),
    6: ('triangles without texture go to the collision only', '"Aprobar"'),
    7: ('a texture with a texel of alpha below 128 is a cut-out, threshold 0.5', '"Aprobar"'),
    8: ('checkpoint.obj01 is the start, the highest number the finish, the others split points', '"Aprobar"'),
    9: ('stage name by the order of the list in English.txt', '"Aprobar"'),
}
SURFACE_CLASS = {'Unknown': 'other', 'No Drive': 'other', 'Tarmac': 'asphalt', 'Gravel': 'gravel', 'Mud': 'mud',
                 'Snow': 'snow', 'Water': 'water', 'Dust': 'dirt', 'Grass': 'grass', 'Ice': 'ice',
                 'Cattle Grid': 'metal', 'THS': 'other', 'Soft grass': 'grass', 'Rough grass': 'grass',
                 'Rough gravel': 'gravel', 'Rough tarmac': 'asphalt', 'Rock': 'rock', 'Fence': 'wall',
                 'Forest': 'other', 'Bushy': 'other', 'Wood': 'wood', 'Metal': 'metal'}
PROTOTYPE_CLASS = {'BUSH': 'bush', 'EASYBUSH': 'bush', 'POST': 'pole', 'CONE': 'prop', 'FLAT': 'other',
                   'FLATBIG': 'other', 'WATER': 'other'}
REVERSED_LINE = {'kenya1'}
RALLIES = ('kenya', 'welsh', 'scottish', 'manx', 'arctic', 'usa')           # order of the names in English.txt
SURFACE_TABLE, SURFACE_RECORD = 0x4C3D48, 36


def approval(*numbers):
    return {'reason': '; '.join(APPROVED[n][0] for n in numbers),
            'approval': 'user, 2026-11-30, assumption%s %s: %s' % ('s' if len(numbers) > 1 else '',
                        ', '.join(map(str, numbers)), ', '.join(APPROVED[n][1] for n in numbers))}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def floats(array):
    """Plain floats for JSON, without rounding."""
    return np.asarray(array, float).tolist()


def point(v):
    return floats(np.asarray(v, float) @ AXES + 0.0)        # + 0.0: no -0.0


# ---- sources ------------------------------------------------------------------------------------------------------
def exe_surface_table(path):
    """{surface number: {'name', 'floats', 'ints'}} read from Rally.exe."""
    data = open(path, 'rb').read()
    pe = struct.unpack_from('<I', data, 0x3C)[0]
    count, optional = struct.unpack_from('<H', data, pe + 6)[0], struct.unpack_from('<H', data, pe + 20)[0]
    base = struct.unpack_from('<I', data, pe + 24 + 28)[0]
    sections = [struct.unpack_from('<8sIIII', data, pe + 24 + optional + 40 * i) for i in range(count)]

    def offset(va):
        for _name, size, address, raw_size, raw in sections:
            if address <= va - base < address + max(size, raw_size):
                return raw + va - base - address
        raise ValueError('address outside the image: %x' % va)

    table = {}
    for number in range(len(rcx_map.SURFACES)):
        o = offset(SURFACE_TABLE + SURFACE_RECORD * number)
        name_at = offset(struct.unpack_from('<I', data, o)[0])
        name = data[name_at:data.index(0, name_at)].decode('ascii')
        if name != rcx_map.SURFACES[number]:
            raise ValueError('surface %d is %r in the executable, %r in rcx_map' % (number, name,
                             rcx_map.SURFACES[number]))
        table[number] = {'name': name, 'floats': list(struct.unpack_from('<4f', data, o + 4)),
                         'ints': list(struct.unpack_from('<4i', data, o + 20))}
    return table


def stage_name(path, track):
    """(name, 1-based line of English.txt)."""
    lines = open(path, 'rb').read().decode('cp1252').splitlines()
    start = next(i for i, text in enumerate(lines) if 'Stage Names (KENYA' in text)
    names = []
    for i in range(start + 1, len(lines)):
        if 'Rally Descriptions' in lines[i]:
            break
        if lines[i].strip().startswith('"'):
            names.append((lines[i].split('"')[1], i + 1))
    if len(names) != 6 * len(RALLIES):
        raise ValueError('%d stage names, expected 36' % len(names))
    rally = track.rstrip('0123456789')
    return names[6 * RALLIES.index(rally) + int(track[len(rally):]) - 1]


def pace_notes(path):
    data = open(path, 'rb').read()
    count, second = struct.unpack_from('<2I', data)
    if len(data) != 16 + 16 * count:
        raise ValueError('pace note file does not close: %s' % path)
    return {'header_second_word': second,
            'records': [{'position': struct.unpack_from('<f', data, 16 + 16 * i)[0],
                         'rest': data[20 + 16 * i:32 + 16 * i].hex()} for i in range(count)]}


# ---- textures: the game's blocks in a DDS container -----------------------------------------------------------------
def dds(tex):
    """(dds bytes, True when the top level has a texel with alpha below 128)."""
    from PIL import Image
    import io
    magic, _version, width, height, fourcc, mips = struct.unpack_from('<4I4sI', tex)
    if magic != 0x0DA7ADDE:
        raise ValueError('not a texture')
    flags, caps = 0x1007, 0x1000
    if mips > 1:
        flags, caps = flags | 0x20000, caps | 0x400008
    payload = tex[24:]
    if fourcc == struct.pack('<I', 22):
        pixel_format = struct.pack('<2I4s5I', 32, 0x40, bytes(4), 32, 0xFF0000, 0xFF00, 0xFF, 0)
        flags, pitch = flags | 0x8, 4 * width
    elif fourcc in (b'DXT1', b'DXT3'):
        pixel_format = struct.pack('<2I4s5I', 32, 0x4, fourcc, 0, 0, 0, 0, 0)
        flags, pitch = flags | 0x80000, ((width + 3) // 4) * ((height + 3) // 4) * (8 if fourcc == b'DXT1' else 16)
    else:
        raise ValueError('texture format %r is not handled' % fourcc)
    head = struct.pack('<4s7I44x', b'DDS ', 124, flags, height, width, pitch, 0, mips)
    out = head + pixel_format + struct.pack('<5I', caps, 0, 0, 0, 0) + payload
    holes = False
    if fourcc != struct.pack('<I', 22):
        holes = Image.open(io.BytesIO(out)).convert('RGBA').getchannel('A').getextrema()[0] < 128
    return out, holes


class Textures:
    def __init__(self, stage, pack, files, folder, report):
        self.stage, self.pack, self.files, self.folder, self.report = stage, pack, files, folder, report
        self.materials, self.cut_outs = {}, 0

    def bind(self, mesh, texture):
        key = texture.replace(chr(92), '/').split('/')[-1].lower()
        if key not in self.materials:
            self.materials[key] = self.make(key)
        material, cut_out = self.materials[key]
        if cut_out:
            mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def make(self, key):
        data = rcx_pack.content(self.pack, self.files[key])
        if struct.unpack_from('<I', data)[0] == 0xD1C7A7ED:         # animated: names its frames
            frame = data[24:284].split(bytes(1))[0].decode().replace(chr(92), '/').split('/')[-1].lower()
            data = rcx_pack.content(self.pack, self.files[frame])
            self.report.add('approximated', key, 'animated texture (.tan): only the first frame (%s)' % frame)
        image, holes = dds(data)
        name = label(os.path.splitext(key)[0]) + '.dds'
        with open(os.path.join(self.folder, name), 'wb') as f:
            f.write(image)
        stage = self.stage
        material = UsdShade.Material.Define(stage, '/track/materials/m_' + label(os.path.splitext(key)[0]))
        material.GetPrim().SetCustomDataByKey('x_rcx', {'texture': key})
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('uv'))
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.String).Set('st')
        sampler = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('texture'))
        sampler.CreateIdAttr('UsdUVTexture')
        sampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./textures/' + name)
        sampler.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        for wrap in ('wrapS', 'wrapT'):
            sampler.CreateInput(wrap, Sdf.ValueTypeNames.Token).Set('repeat')
        sampler.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(sampler.ConnectableAPI(), 'rgb')
        if holes:                                                   # assumption 7
            self.cut_outs += 1
            shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(sampler.ConnectableAPI(), 'a')
            shader.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.5)
        return material, holes


def label(text):
    return ''.join(c if c.isalnum() and c.isascii() else '_' for c in text)


def surface_id(name):
    return label(name).lower()


# ---- geometry -------------------------------------------------------------------------------------------------------
def new_stage(path):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/track').GetPrim())
    UsdGeom.Scope.Define(stage, '/track/materials')
    return stage


def gather(parts):
    """parts: [(source dict with arrays per vertex, vertex numbers (n, 3))]. The source vertices that are used, kept
    one to one (nothing welded or moved), and the triangles re-numbered."""
    sources, wanted = [], {}
    for source, tris in parts:
        if id(source) not in wanted:
            wanted[id(source)] = len(sources)
            sources.append((source, []))
        sources[wanted[id(source)]][1].append(tris)
    arrays, faces, base = {}, [], 0
    for source, lists in sources:
        tris = np.concatenate(lists)
        used, inverse = np.unique(tris, return_inverse=True)
        faces.append(inverse.reshape(-1, 3) + base)
        base += len(used)
        for key in ('xyz', 'uv', 'uv2', 'word3'):
            if key in source:
                arrays.setdefault(key, []).append(source[key][used])
    return {k: np.concatenate(v) for k, v in arrays.items()}, np.concatenate(faces)


def write_mesh(stage, path, data, faces, textured):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((data['xyz'].astype(float) @ AXES).astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if textured:
        api = UsdGeom.PrimvarsAPI(mesh)
        uv = data['uv'].astype(np.float32)
        api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray.FromNumpy(np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1)))
        if 'uv2' in data:       # kept as stored; what they are for is not known
            api.CreatePrimvar('stj_uv2', Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.vertex).Set(
                Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(data['uv2'], np.float32)))
            api.CreatePrimvar('stj_word3', Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.vertex).Set(
                Vt.IntArray.FromNumpy(np.ascontiguousarray(data['word3']).view(np.int32)))
    return mesh


# ---- the track ------------------------------------------------------------------------------------------------------
def convert(track, source, out_root, report_class, surfaces_exe):
    out = os.path.join(out_root, track)
    os.makedirs(os.path.join(out, 'textures'), exist_ok=True)
    pack_path = os.path.join(source, track + '.rcx')
    pack = open(pack_path, 'rb').read()
    files = {e[0].lower(): e for e in rcx_pack.entries(pack) if e[4]}
    the_map = rcx_map.read_map(rcx_pack.content(pack, files[track + '.map']))
    placed, models, _boxes, chunk_list = rcx_objects.read_track(pack)
    chunks = {}
    for tag, data in chunk_list:
        chunks.setdefault(tag, []).append(data)
    report = report_class(TOOL, track + '.rcx', track + '.stj.json', TOOL_VERSION)
    for number, (text, _quote) in sorted(APPROVED.items()):
        report.add('assumed', '', 'assumption %d: %s' % (number, text))

    ledger, sources = [], []

    def source_entry(key, relative):
        full = os.path.join(source, relative)
        sources.append({'id': key, 'file': os.path.relpath(full, out).replace(chr(92), '/'), 'sha256': sha256(full)})

    source_entry('pack', track + '.rcx')
    source_entry('exe', 'Rally.exe')
    source_entry('text', 'English.txt')
    source_entry('surfbin', 'CarStats/surface.bin')

    def extracted(pointer, key, locator):
        ledger.append({'pointer': pointer, 'origin': 'extracted', 'source': key, 'locator': locator})

    def derived(pointer, origin, formula):
        ledger.append({'pointer': pointer, 'origin': 'derived', 'from': origin, 'formula': formula})

    def assumed(pointer, *numbers):
        ledger.append(dict({'pointer': pointer, 'origin': 'assumed'}, **approval(*numbers)))

    def tool(pointer, reason):
        ledger.append({'pointer': pointer, 'origin': 'tool', 'reason': reason})

    # ---- visual geometry --------------------------------------------------------------------------------------------
    stage = new_stage(os.path.join(out, track + '.usda'))
    textures = Textures(stage, pack, files, os.path.join(out, 'textures'), report)
    by_texture, hidden = {}, 0
    for texture, _batch, node, tris in rcx_map.triangles(the_map):
        if texture == rcx_map.NO_TEXTURE:
            hidden += len(tris)                                     # assumption 6
        else:
            by_texture.setdefault(texture, []).append((node, tris))
    UsdGeom.Scope.Define(stage, '/track/visual')
    visual_triangles = 0
    for texture, parts in sorted(by_texture.items()):
        name = the_map['names'][texture]
        data, faces = gather(parts)
        mesh = write_mesh(stage, '/track/visual/t%03d_%s' % (texture, label(os.path.splitext(name)[0])), data, faces,
                          True)
        textures.bind(mesh, name)
        visual_triangles += len(faces)

    # ---- collision --------------------------------------------------------------------------------------------------
    solid = new_stage(os.path.join(out, track + '_collision.usdc'))
    group = UsdGeom.Scope.Define(solid, '/track/collision')
    group.GetPrim().CreateAttribute('stj:collision', Sdf.ValueTypeNames.Bool, custom=True).Set(True)
    by_surface = {}
    for surface, node, tris in rcx_map.collision(the_map):
        by_surface.setdefault(surface, []).append((node, tris))
    collision_triangles, library = 0, {}
    for surface, parts in sorted(by_surface.items()):
        name = rcx_map.SURFACES[surface]
        sid = surface_id(name)
        data, faces = gather(parts)
        mesh = write_mesh(solid, '/track/collision/%s' % sid, data, faces, False)
        mesh.CreateDoubleSidedAttr(True)                    # the sphere query 0x4674a0 takes both sides
        material = UsdShade.Material.Define(solid, '/track/materials/STJ__surface__%s' % sid)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        collision_triangles += len(faces)
        record = surfaces_exe[surface]
        library[sid] = {'name': name, 'class': SURFACE_CLASS[name],
                        'x_rcx': {'number': surface, 'table_floats': record['floats'], 'table_ints': record['ints']}}
        extracted('/surfaces/library/%s/name' % sid, 'exe', 'VA 0x%x: char* of record %d, 36 bytes each'
                  % (SURFACE_TABLE + SURFACE_RECORD * surface, surface))
        extracted('/surfaces/library/%s/x_rcx' % sid, 'exe', 'VA 0x%x: 4 float32 + 4 int32 after the name pointer; '
                  'number = byte +16 of the batches of the .map' % (SURFACE_TABLE + SURFACE_RECORD * surface))
    assumed('/surfaces/library/*/class', 4)

    # ---- objects ----------------------------------------------------------------------------------------------------
    stage.CreateClassPrim('/_models')
    prototypes, kind_of = {}, {}
    for item in placed:
        if kind_of.setdefault(item['master'], item['kind']) != item['kind']:
            raise ValueError('model %s is placed with two types' % item['master'])
    untextured_parts = 0
    for master, model in sorted(models.items()):
        UsdGeom.Xform.Define(stage, '/_models/m%s' % master)
        for number, (name, tris) in enumerate(rcx_objects.triangles(model)):
            if name is None:
                untextured_parts += len(tris)
                continue
            data, faces = gather([(model, tris)])
            textures.bind(write_mesh(stage, '/_models/m%s/part%02d' % (master, number), data, faces, True), name)
        if master not in kind_of:
            report.add('dropped', 'model %s' % master, 'object model that is never placed')
            continue
        kind = kind_of[master]
        type_name = rcx_objects.TYPES[kind]
        info = {'model': str(master), 'type': kind, 'type_name': type_name, 'reacts': kind in rcx_objects.REACTS}
        if kind in rcx_objects.DRAG:
            info['hit_force'], info['hit_turn_factor'] = rcx_objects.DRAG[kind]
        prototypes['m%s' % master] = {'class': PROTOTYPE_CLASS[type_name],
                                      'mesh': {'mesh_ref': 'visual', 'prim': '/_models/m%s' % master},
                                      'x_rcx': info}
    UsdGeom.Scope.Define(stage, '/track/objects')
    sets = {}
    for number, item in enumerate(placed):
        pid = 'm%s' % item['master']
        if pid not in sets:
            sets[pid] = '/track/objects/' + pid
            UsdGeom.Xform.Define(stage, sets[pid])
        node = UsdGeom.Xform.Define(stage, '%s/o%04d' % (sets[pid], number))
        node.GetPrim().GetReferences().AddInternalReference('/_models/' + pid)
        node.GetPrim().SetInstanceable(True)
        matrix = np.eye(4)
        matrix[:3, :3] = AXES.T @ item['matrix'][:3, :3] @ AXES
        matrix[3, :3] = item['matrix'][3, :3] @ AXES
        node.AddTransformOp().Set(Gf.Matrix4d(*[float(v) for v in matrix.ravel()]))
        node.GetPrim().SetCustomDataByKey('x_rcx', {'name': item['name']})

    # ---- reference line ---------------------------------------------------------------------------------------------
    splines = [rcx_objects.spline(d) for d in chunks['SPLN']]
    line = [k for name, k in splines if name == 'driving line']
    if len(line) != 1:
        raise ValueError('expected one driving line')
    knots = line[0].astype(float)                       # (n, 3, 3): handle in, point, handle out
    if track in REVERSED_LINE:
        knots = knots[::-1, ::-1]
    points = knots[:, 1] @ AXES + 0.0
    tangents_out = 3.0 * (knots[:, 2] - knots[:, 1]) @ AXES + 0.0     # dP/du at the start of segment i
    tangents_in = 3.0 * (knots[:, 1] - knots[:, 0]) @ AXES + 0.0      # dP/du at the end of segment i - 1
    if np.allclose(points[0], points[-1]):
        raise ValueError('the driving line is closed')

    # ---- timing -----------------------------------------------------------------------------------------------------
    gates = rcx_objects.checkpoints(chunks['CHKP'][0])
    numbered = sorted((int(name.split('checkpoint.obj')[1][:2]), name, ends) for name, ends in gates)
    if [n for n, _name, _ends in numbered] != list(range(1, len(numbered) + 1)):
        raise ValueError('checkpoint numbers are not 1..n')

    def gate(ends):
        return [point(ends[0]), point(ends[1])]

    # the gates must come in this order along the line that is written
    ts = np.linspace(0.0, 1.0, 33)[1:, None]
    path = [knots[0, 1][None]]
    for a, b in zip(knots, knots[1:]):
        path.append((1 - ts) ** 3 * a[1] + 3 * (1 - ts) ** 2 * ts * a[2] + 3 * (1 - ts) * ts ** 2 * b[0]
                    + ts ** 3 * b[1])
    path = np.concatenate(path)
    along = [int(np.linalg.norm(path[:, [0, 2]] - ends.mean(0)[[0, 2]], axis=1).argmin()) for _n, _m, ends in numbered]
    if along != sorted(along):
        raise ValueError('the gates are not in order along the reference line')
    timing = {'start': {'points': gate(numbered[0][2])}, 'finish': {'points': gate(numbered[-1][2])}}
    splits = [{'id': 'cp%02d' % n, 'name': name, 'points': gate(ends)} for n, name, ends in numbered[1:-1]]
    if splits:
        timing['split_points'] = splits

    # ---- raw data kept ----------------------------------------------------------------------------------------------
    start_name, start_matrix = rcx_objects.start(chunks['STRT'][0])
    raw = {'axes': 'blocks under x_rcx keep the game\'s own axes (x, y down, z)',
           'start': {'name': start_name, 'matrix': floats(start_matrix)},
           'checkpoints': [{'name': name, 'ends': floats(ends)} for name, ends in gates],
           'splines': [{'name': name, 'knots': floats(k)} for name, k in splines if name != 'driving line'],
           'surface_bin': list(struct.unpack('<76f', open(os.path.join(source, 'CarStats', 'surface.bin'),
                                                          'rb').read()))}
    for field in ('name', 'knots'):
        extracted('/x_rcx/splines/*/' + field, 'pack', 'config.cfg, SPLN chunks: char[260], u32, 80-byte knots '
                  '(u32, u32, 3 x 6 float32; the first 3 of each 6)')
    for field in ('name', 'matrix'):
        extracted('/x_rcx/start/' + field, 'pack', 'config.cfg, STRT chunk: char[260], 16 float32')
    for field in ('name', 'ends'):
        extracted('/x_rcx/checkpoints/*/' + field, 'pack', 'config.cfg, CHKP chunk: 284-byte records')
    extracted('/x_rcx/surface_bin', 'surfbin', '76 float32 from offset 0')
    derived('/x_rcx/axes', ['pack:config.cfg'], 'statement about the blocks beside it: values unchanged')
    for suffix, key in (('', 'pace_notes'), ('_ARCADE', 'pace_notes_arcade')):
        relative = 'Pacenotes/%s%s.pn' % (track, suffix)
        if os.path.isfile(os.path.join(source, relative)):
            raw[key] = pace_notes(os.path.join(source, relative))
            source_entry(key, relative)
            for field in ('header_second_word', 'records/*/position', 'records/*/rest'):
                extracted('/x_rcx/%s/%s' % (key, field), key,
                          'header u32 count, u32; 16-byte records from offset 16: float32, 12 bytes')

    # ---- report -----------------------------------------------------------------------------------------------------
    for kind, path_, message in (
            ('approximated', '/geometry/meshes/0', 'materials are a UsdPreviewSurface with the first texture and '
             'roughness 1: the game\'s blend and lighting states were not traced'),
            ('dropped', '/geometry/meshes/0', 'lighting: nothing is declared as baked; the second UV pair and the 4th '
             'vertex word are kept as primvars stj_uv2 and stj_word3, their use unknown'),
            ('dropped', '/_models', 'object model vertex bytes other than position and the first UV pair (normals and '
             'colours by the Direct3D layout, not verified)'),
            ('dropped', '/geometry/meshes/1', 'bits 12 and up of the collision word of each triangle'),
            ('unsupported', '/scenery', 'object collision: no shape was found, so nothing collides with an object; in '
             'the game bushes, flags, posts and cones slow the car (numbers in the prototypes\' x_rcx)'),
            ('unsupported', '/surfaces', 'grip and rolling resistance: the numbers of the executable table and of '
             'surface.bin have no known meaning (kept raw); no mf_scaling is given'),
            ('dropped', '/reference', 'road width: the driving limit splines have no proven meaning (kept raw)'),
            ('dropped', '/x_rcx/pace_notes', 'pace notes are kept raw: codes and the unit of the position not decoded'),
            ('dropped', 'config.cfg', 'chunks SUN, ENVO, LITE, CAMP, SNDT, TANM not read: no environment, lights, '
             'cameras or sound'),
            ('approximated', '/timing', 'the 30 s bonus in checkpoint names is not a timing rule here (name kept)')):
        report.add(kind, path_, message)
    if untextured_parts:
        report.add('dropped', '/_models', '%d untextured triangles of object models' % untextured_parts)

    # ---- the document -----------------------------------------------------------------------------------------------
    name, line_number = stage_name(os.path.join(source, 'English.txt'), track)
    doc = {
        '_metadata': {
            'specification': 'STJ', 'version': '0.4', 'coordinate_system': 'OpenDRIVE', 'units': 'SI',
            'description': 'Track %s of the 2001 Rally Championship game, converted from the user\'s disc' % track,
            'source_format': '.rcx pack (%s.rcx)' % track,
            'licence': {'redistributable': False, 'holder': 'original game content',
                        'notes': 'Converted from commercial game files; do not redistribute.'},
            'provenance': {'type': 'converted', 'converted_from': [{
                'format': '.rcx track pack', 'tool': TOOL, 'tool_version': TOOL_VERSION, 'source': track + '.rcx',
                'lost': report.lost()}]}},
        'track_info': {'name': name, 'type': 'point_to_point'},
        'reference': {'centerline': {'points': floats(points), 'tangents_out': floats(tangents_out),
                                     'tangents_in': floats(tangents_in), 'closed': False}},
        'geometry': {'meshes': [{'id': 'visual', 'uri': track + '.usda', 'roles': ['visual']},
                                {'id': 'collision', 'uri': track + '_collision.usdc', 'roles': ['collision']}]},
        'surfaces': {'library': library},
        'timing': timing,
        'scenery': {'prototypes': prototypes,
                    'instances': [{'prototype': pid, 'usd': {'mesh_ref': 'visual', 'prim': prim}}
                                  for pid, prim in sorted(sets.items())]},
        'x_rcx': raw,
    }
    for pointer in ('description', 'source_format', 'licence/redistributable', 'licence/holder', 'licence/notes',
                    'provenance/type', 'provenance/converted_from/*/format', 'provenance/converted_from/*/tool',
                    'provenance/converted_from/*/tool_version', 'provenance/converted_from/*/source',
                    'provenance/converted_from/*/lost/*'):
        tool('/_metadata/' + pointer, 'metadata of this conversion')
    assumed('/track_info/name', 9)
    ledger[-1]['reason'] += ' (text read from English.txt line %d)' % line_number
    derived('/track_info/type', ['pack:SPLN driving line', 'pack:CHKP'],
            'open line with the first and last gates at its two ends -> point_to_point')
    for pointer in ('points', 'tangents_out', 'tangents_in'):
        assumed('/reference/centerline/' + pointer, 1, 2, 3)
    derived('/reference/centerline/closed', ['pack:SPLN driving line'], 'first and last knots differ')
    for pointer in ('*/id', '*/uri', '*/roles/*'):
        tool('/geometry/meshes/' + pointer, 'files this tool writes')
    if prototypes:
        assumed('/scenery/prototypes/*/class', 5)
        for pointer in ('*/mesh/mesh_ref', '*/mesh/prim'):
            tool('/scenery/prototypes/' + pointer, 'prim names this tool writes')
        extracted('/scenery/prototypes/*/x_rcx', 'pack', 'INSU record: char[260] model, u32 type at +584; type name, '
                  'reaction flag and hit numbers from Rally.exe (table 0x4c27f8, callback 0x429630)')
        derived('/scenery/instances/*/prototype', ['pack:INSU model'], '"m" + model folder number')
        for pointer in ('*/usd/mesh_ref', '*/usd/prim'):
            tool('/scenery/instances/' + pointer, 'prim names this tool writes')
    assumed('/timing/start/points', 1, 2, 8)
    assumed('/timing/finish/points', 1, 2, 8)
    if splits:
        assumed('/timing/split_points/*/points', 1, 2, 8)
        derived('/timing/split_points/*/id', ['pack:CHKP name'], '"cp" + number in the name')
        extracted('/timing/split_points/*/name', 'pack', 'CHKP record, char[260]')

    solid.GetRootLayer().Save()
    stage.GetRootLayer().customLayerData = {'stj': json.dumps(doc, separators=(',', ':'))}
    stage.GetRootLayer().Save()
    for file_name, content in ((track + '.stj.json', doc), ('ledger.json', {'sources': sources, 'entries': ledger}),
                               (track + '.conversion.json', report.to_dict())):
        with open(os.path.join(out, file_name), 'w', encoding='utf-8') as f:
            json.dump(content, f, indent=1)
    counts = {'visual_triangles': visual_triangles, 'untextured_not_drawn': hidden,
              'map_triangles': the_map['nodes'][0]['triangles'], 'collision_triangles': collision_triangles,
              'surfaces': len(library), 'prototypes': len(prototypes), 'objects': len(placed),
              'line_points': len(points), 'gates': len(gates), 'textures': len(textures.materials),
              'cut_outs': textures.cut_outs}
    if visual_triangles + hidden != counts['map_triangles']:
        raise ValueError('visual triangles do not add up')
    with open(os.path.join(out, 'counts.json'), 'w') as f:
        json.dump(counts, f, indent=1)
    print(track, repr(name), counts)


if __name__ == '__main__':
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    source_folder, out_folder, repository = sys.argv[1:4]
    sys.path.insert(0, os.path.join(repository, 'tools'))
    from stj_core import ConversionReport
    table = exe_surface_table(os.path.join(source_folder, 'Rally.exe'))
    for track_name in sys.argv[4:]:
        convert(track_name, source_folder, out_folder, ConversionReport, table)
