"""One stage from the game files to a BeamNG mod zip."""
import json
import shutil
import tempfile
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import beamng_install, flatten, ground, textures, tint, vegetation
from .game import Game, GameError

TEXTURES = ('original', 'upscaled', 'beamng')
TREES = ('original', 'beamng')
VEGETATION = ('none', 'light', 'medium', 'dense')


@dataclass
class Settings:
    textures: str = 'original'       # original | upscaled (made from the game's) | beamng (BeamNG ground textures)
    upscale: int = 2                 # 2 or 4, for textures = upscaled
    esrgan: str = ''                 # optional path of realesrgan-ncnn-vulkan.exe
    relief: bool = True              # ground normal maps, with textures = upscaled
    trees: str = 'original'          # original | beamng
    vegetation: str = 'none'         # extra plants: none | light | medium | dense
    grass: bool = True
    shrubs: bool = True
    more_trees: bool = True
    remove_shadows: bool = False     # leave out the painted-on shadow layers (an inference); enhanced always does
    beamng_path: str = ''
    seed: int = 1

    def __post_init__(self):
        for value, allowed, what in ((self.textures, TEXTURES, 'textures'), (self.trees, TREES, 'trees'),
                                     (self.vegetation, VEGETATION, 'vegetation')):
            if value not in allowed:
                raise ValueError('%s must be one of %s' % (what, ', '.join(allowed)))
        if self.upscale not in (2, 4):
            raise ValueError('upscale must be 2 or 4')
        if self.enhanced:                # BeamNG casts the shadows: an enhanced stage never keeps the painted ones
            self.remove_shadows = True

    @property
    def enhanced(self) -> bool:
        return self.textures != 'original' or self.trees != 'original' or self.vegetation != 'none'

    @property
    def needs_beamng(self) -> bool:
        return self.textures == 'beamng' or self.trees == 'beamng' or self.vegetation != 'none'

    @classmethod
    def preset_enhanced(cls, **over):
        return cls(**{'textures': 'upscaled', 'trees': 'beamng', 'vegetation': 'medium', **over})


@dataclass
class Result:
    level_name: str
    title: str
    zip_path: Path
    notes: list


def _check_replaceable(zip_path: Path):
    """A mods folder holds other people's work: only a zip this program wrote may be replaced."""
    if not zip_path.exists():
        return
    try:
        with zipfile.ZipFile(zip_path) as z:
            ours = any(n.endswith('/rcx2beamng.json') for n in z.namelist())
    except (OSError, zipfile.BadZipFile):
        ours = False
    if not ours:
        raise GameError('%s already exists and was not made by this program; move it away first.' % zip_path)


def variant(settings):
    """(level name suffix, title tag): each kind of mod has its own name, so they install side by side."""
    if not settings.enhanced:
        return ('_noshadows', ' (no painted shadows)') if settings.remove_shadows else ('', '')
    if settings.textures == 'beamng':
        return '_plus_beamng', ' (enhanced, BeamNG textures)'
    if settings.textures == 'upscaled' and settings.esrgan:
        return '_plus_ai', ' (enhanced, AI textures)'
    return '_plus', ' (enhanced)'


def level_name(stage, settings) -> str:
    import re
    base = re.sub(r'[^a-z0-9]+', '_', stage['name'].lower()).strip('_')
    if 'track' in stage:                 # the 2001 game: named after its track file
        return 'rcx2001_%s_%s%s' % (stage['track'], base, variant(settings)[0])
    return 'rcx_%02d_%s%s' % (stage['number'], base, variant(settings)[0])


def convert_stage(game: Game, stage: dict, settings: Settings, out_dir, say=lambda m: None) -> Result:
    """Convert one stage into <out_dir>/<level>.zip."""
    if settings.needs_beamng and not beamng_install.is_install(settings.beamng_path):
        raise GameError('These improvements use BeamNG\'s own trees or textures: choose the BeamNG.drive folder.')
    from stj2beamng.convert.pipeline import convert
    from stj2beamng.options import ExportOptions

    notes = []
    xtreme = game.year == 2001
    if xtreme:
        if settings.enhanced:
            raise GameError('The enhanced version is not available for Xtreme (2001) stages yet: convert them as in the '
                            'game.')
        if settings.remove_shadows:              # nothing in this game's files is known to be a painted shadow
            settings = replace(settings, remove_shadows=False)
            notes.append('no painted shadows are marked in this game\'s files: nothing removed')
        notes += ['no timed rally or co-driver: the pace notes are not decoded',
                  'the start comes from the game; which checkpoint is start and finish, the axes, the scale and the '
                  'surface and object types are the reader\'s assumptions',
                  'bushes, posts, flags, cones and hay bales are not solid (the game only slows the car for them)',
                  'tunnel walls and roofs got an outer face so that BeamNG casts their shadow',
                  'not compared with the running game']
    name = level_name(stage, settings)
    title = '%s %s - %s%s' % ('RCX 2001' if xtreme else 'RCX', stage['rally'], stage['name'], variant(settings)[1])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_replaceable(out_dir / (name + '.zip'))          # before the slow work
    with tempfile.TemporaryDirectory(prefix='rcx2beamng_') as tmp:
        tmp = Path(tmp)
        say('reading the stage from the game files')
        usda = game.to_stj(stage, tmp / 'stage')
        mapping, colours = {'prototypes': {}, 'materials': {}}, {}
        if settings.remove_shadows:
            say('removing the painted shadows')
            notes.append('painted shadows removed from %d terrain materials' % remove_painted_shadows(usda))
        if settings.needs_beamng:
            colours = _improve(usda, stage, settings, mapping, notes, say)
        if settings.textures != 'original':             # both kinds of improved textures: nothing is mixed or baked
            say('terrain: one of the game\'s pictures per face, no mixing')
            # with the game's own pictures kept (not BeamNG's), their colour is shifted per corner to follow the
            # game's fades; the plan needs both layers, so it comes before they are dropped
            shifts = tint.plan(usda) if settings.textures == 'upscaled' else None
            on_a, on_b = flatten.single_layer(usda)
            notes.append('two-layer terrain not mixed: %d triangles show the first picture, %d the second'
                         % (on_a, on_b))
            if shifts:
                notes.append('%d ground triangles take a colour per corner that follows the game\'s fades'
                             % tint.apply(usda, shifts))
        ai = settings.textures == 'upscaled' and bool(settings.esrgan)
        if ai:
            n = textures.upscale_sources(usda.parent / 'textures', settings.upscale, settings.esrgan, say)
            notes.append('%d game textures upscaled %dx by AI (Real-ESRGAN)'
                         % (n, settings.upscale))

        opts = ExportOptions(level_name=name, title=title, beamng_path=settings.beamng_path or None, zip_mod=False,
                             zip_non_redistributable=True, mapping=mapping, seed=settings.seed,
                             grass_distance=0.0,                # the planter already limits grass to the roadside
                             max_scatter_items=500000)
        result = convert(str(usda), tmp / 'out', opts, progress=lambda m: say('building the level: ' + m))
        level = result.level

        if settings.textures == 'upscaled':
            if not ai:
                n = textures.upscale(level.dir, settings.upscale, say=say)
                notes.append('%d textures upscaled %dx (built-in filter)' % (n, settings.upscale))
            if settings.relief:
                textures.add_ground_normals(level, say)

        if colours:
            ground.tint(level, colours, settings.beamng_path, say)

        source = 'Rally Championship Xtreme (2001)' if xtreme else 'Rally Championship (Magnetic Fields, 1999)'
        level.info['description'] = ('%s stage "%s" from %s, converted from the user\'s own copy of the game. '
                                     'For personal use.' % (stage['rally'], stage['name'], source))
        level.info['title'] = title
        level.info['authors'] = 'Converted with rcx2beamng'
        level.write_json('info.json', level.info)
        level.write_json('rcx2beamng.json', {'stage': stage['id'], 'name': stage['name'],
                                             'settings': {**asdict(settings), 'esrgan': bool(settings.esrgan),
                                                          'beamng_path': bool(settings.beamng_path)}, 'notes': notes})
        say('packing the mod')
        zip_tmp = level.write_zip(tmp / 'out' / (name + '.zip'))
        zip_path = out_dir / (name + '.zip')
        _check_replaceable(zip_path)
        shutil.move(str(zip_tmp), str(zip_path))
    return Result(name, title, zip_path, notes)


def _doc_path(usda: Path) -> Path:
    if usda.name.endswith('.stj.usda'):
        return usda.with_suffix('').with_suffix('.stj.json')
    return usda.parent / (usda.stem + '.stj.json')


def remove_painted_shadows(usda: Path) -> int:
    """Set the strength of every layer the reader marked as a baked shadow to 0, in each geometry file that lists one.
    Returns the number of materials changed."""
    from pxr import Usd, UsdShade
    doc = json.loads(_doc_path(usda).read_text())
    changed = 0
    for entry in doc['geometry']['meshes']:
        baked = entry.get('baked') or {}                    # STJ 0.4; older reader output had it under x_rcx
        marked = baked.get('material_layers') or (baked.get('x_rcx') or {}).get('material_layers') or []
        wanted = {m['material']: m['input'] for m in marked if m.get('kind') == 'shadow'}
        if not wanted:
            continue
        stage = Usd.Stage.Open(str(usda.parent / entry['uri']))
        found = set()
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material) and prim.GetName() in wanted:
                knob = UsdShade.Material(prim).GetInput(wanted[prim.GetName()])
                if knob:
                    knob.Set(0.0)
                    found.add(prim.GetName())
        if set(wanted) - found:
            raise GameError('painted shadows: %d marked materials not found in %s'
                            % (len(set(wanted) - found), entry['uri']))
        stage.GetRootLayer().Save()
        changed += len(found)
    return changed


def _improve(usda: Path, stage: dict, settings: Settings, mapping: dict, notes: list, say):
    """Apply the improvements that change the stage before the level is built."""
    from pxr import Sdf, Usd
    doc_path = _doc_path(usda)
    doc = json.loads(doc_path.read_text())
    usd = Usd.Stage.Open(str(usda))
    rng = np.random.default_rng(settings.seed * 1000 + stage['number'])

    if settings.trees == 'beamng' or settings.vegetation != 'none':
        heights = vegetation.ShapeHeights(settings.beamng_path)
        try:
            planter = vegetation.Planter(doc, heights)
            share = vegetation.conifer_share(doc, usd)      # before the game's trees are taken out of the list
            if settings.vegetation != 'none':               # before replacing: footprints come from the game's objects
                say('planting extra vegetation')
                got = vegetation.add_plants(usd, planter, settings.vegetation, rng, share, settings.grass,
                                            settings.shrubs, settings.more_trees,
                                            vegetation.panel_obstacles(usda, doc, rng))
                if got.pop('snow_stage', False):
                    notes.append('snow stage: only conifers were added')
                notes.append('added %s' % (', '.join('%d %s' % (v, k) for k, v in got.items()) or 'nothing'))
            if settings.trees == 'beamng':
                say('replacing the game\'s trees with BeamNG trees')
                notes.append('%d RCX trees and bushes replaced by BeamNG ones'
                             % vegetation.replace_trees(usd, planter, rng))
                cards = vegetation.replace_cards(usda, planter, rng, share)
                if cards['removed']:
                    notes.append('see-through cards without collision (types inferred): %s taken out, %d BeamNG '
                                 'plants put at their foot'
                                 % (', '.join('%d %s triangles' % (v, k) for k, v in cards['removed'].items()),
                                    cards['planted']))
            planter.finish()
            mapping['prototypes'].update(planter.mapping)
        finally:
            heights.close()

    colours = {}
    if settings.textures == 'beamng':
        say('laying BeamNG ground textures')
        materials, meshes, colours = ground.apply(usd, usda.parent)
        mapping['materials'].update(materials)
        notes.append('%d ground meshes use BeamNG textures' % meshes)

    layer = usd.GetRootLayer()
    data = dict(layer.customLayerData)
    data['stj'] = json.dumps(doc, separators=(',', ':'))
    layer.customLayerData = data
    layer.Save()
    doc_path.write_text(json.dumps(doc))
    return colours

