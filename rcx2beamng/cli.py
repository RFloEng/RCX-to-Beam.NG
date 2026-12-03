"""Command line.

  python -m rcx2beamng --game <folder or disc image> --list
  python -m rcx2beamng --game <folder or disc image> --stages 75,61 --version both
  python -m rcx2beamng                       (no arguments: opens the window)
"""
import argparse
import sys
import traceback

from . import beamng_install, pipeline
from .game import GameError, open_game


def parse_stages(text, stages):
    """'all', or numbers and names separated by commas: '75,Chirdonhead'."""
    if text.strip().lower() == 'all':
        return stages
    out = []
    for item in (t.strip().lower() for t in text.split(',') if t.strip()):
        hit = [s for s in stages if item in (str(s['number']), '%02d' % s['number'], s['name'].lower(), s['id'].lower())]
        if not hit:
            raise GameError('no stage called %r (see --list)' % item)
        out += [s for s in hit if s not in out]
    return out


def build_parser():
    ap = argparse.ArgumentParser(prog='rcx2beamng', description='Rally Championship (1999 and Xtreme 2001) stages to BeamNG.drive.')
    ap.add_argument('--game', help='folder with FILES and RAL.EXE (1999), or a disc image of the 1999 game or of Xtreme (2001)')
    ap.add_argument('--list', action='store_true', help='list the stages')
    ap.add_argument('--stages', help="'all', or stage numbers / names separated by commas")
    ap.add_argument('--arcade', action='store_true', help='also offer the small arcade layouts (levels 01-16)')
    ap.add_argument('--version', choices=('original', 'enhanced', 'both'), default='original',
                    help='original = as in the game; enhanced = with the improvements below')
    ap.add_argument('--textures', choices=pipeline.TEXTURES, help='enhanced: default upscaled')
    ap.add_argument('--upscale', type=int, choices=(2, 4), default=2)
    ap.add_argument('--esrgan', default='', help='path of realesrgan-ncnn-vulkan.exe (AI upscaling, optional)')
    ap.add_argument('--no-relief', action='store_true', help='no ground normal maps')
    ap.add_argument('--trees', choices=pipeline.TREES, help='enhanced: default beamng')
    ap.add_argument('--vegetation', choices=pipeline.VEGETATION, help='extra plants; enhanced: default medium')
    ap.add_argument('--no-grass', action='store_true')
    ap.add_argument('--no-shrubs', action='store_true')
    ap.add_argument('--no-more-trees', action='store_true')
    ap.add_argument('--remove-shadows', action='store_true',
                    help='as in the game, but without the painted-on shadows (an inference); '
                         'the enhanced version never has them')
    ap.add_argument('--seed', type=int, default=1, help='another number = another arrangement of the added plants')
    ap.add_argument('--beamng', help='BeamNG.drive install folder (found automatically if possible)')
    ap.add_argument('--out', help="where the mod zips go (default: BeamNG's mods folder)")
    return ap


def settings_for(a, enhanced, beamng):
    if not enhanced:
        return pipeline.Settings(beamng_path=beamng, seed=a.seed, remove_shadows=a.remove_shadows)
    over = dict(beamng_path=beamng, remove_shadows=a.remove_shadows, seed=a.seed, upscale=a.upscale, esrgan=a.esrgan, relief=not a.no_relief,
                grass=not a.no_grass, shrubs=not a.no_shrubs, more_trees=not a.no_more_trees)
    for key in ('textures', 'trees', 'vegetation'):
        if getattr(a, key):
            over[key] = getattr(a, key)
    return pipeline.Settings.preset_enhanced(**over)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from .gui import run
        return run()
    a = build_parser().parse_args(argv)
    if not a.game:
        print('error: --game is required', file=sys.stderr)
        return 2
    try:
        game = open_game(a.game, say=print)
        stages = game.stages(arcade=a.arcade)
        if a.list or not a.stages:
            for s in stages:
                print('%02d  %-8s %s' % (s['number'], s['rally'], s['name']))
            return 0
        chosen = parse_stages(a.stages, stages)
    except GameError as e:
        print('error: %s' % e, file=sys.stderr)
        return 2
    beamng = a.beamng or beamng_install.find_install()
    out = a.out or beamng_install.find_mods_folder()
    versions = {'original': (False,), 'enhanced': (True,), 'both': (False, True)}[a.version]
    failed = 0
    for stage in chosen:
        for enhanced in versions:
            print('== %s (%s)' % (stage['name'], 'enhanced' if enhanced else 'as in the game'))
            try:
                r = pipeline.convert_stage(game, stage, settings_for(a, enhanced, beamng), out,
                                           say=lambda m: print('   ' + m, flush=True))
                for n in r.notes:
                    print('   * ' + n)
                print('   written: %s' % r.zip_path)
            except Exception as e:                      # one bad stage must not stop the rest
                failed += 1
                if not isinstance(e, GameError):
                    traceback.print_exc()
                print('   FAILED: %s' % e, file=sys.stderr)
    return 1 if failed else 0
