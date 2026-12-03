"""The user's copy of the game: an installed / copied folder or a disc image of the 1999 game, or a disc image of
the 2001 one (game2001.py)."""
import os
import struct
import sys
from pathlib import Path

from .disc import DiscError, Iso

VENDOR = Path(__file__).resolve().parent.parent / 'vendor'
for _p in (VENDOR, VENDOR / 'rcx_tools'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RALLY_NAMES = {2: 'Manx', 3: 'Scotland', 4: 'Wales', 5: 'Ulster', 6: 'Kielder', 7: 'Borders'}


class GameError(Exception):
    pass


def cache_root() -> Path:
    base = os.environ.get('LOCALAPPDATA') or str(Path.home() / '.cache')
    return Path(base) / 'rcx2beamng'


def _is_game_folder(p: Path) -> bool:
    return (p / 'FILES' / 'LEVELS').is_dir() and (p / 'FILES' / 'A' / 'TEXTINFO').is_file()


def _extract_iso(path: Path, say):
    """The cache folder with the 1999 game's files, or the 2001 game when that is the disc."""
    try:
        iso = Iso(str(path))
    except (DiscError, OSError) as e:
        raise GameError(str(e)) from e
    try:
        names = list(iso.files)
        marker = next((n for n in names if n.endswith('FILES/A/TEXTINFO')), None)
        if marker is None:
            from . import game2001
            if game2001.is_2001_disc(iso):
                return game2001.extract(iso, path, say)
            raise GameError('No FILES/A/TEXTINFO on this disc image: it is not the 1999 Rally Championship.')
        prefix = marker[:-len('FILES/A/TEXTINFO')]
        st = path.stat()
        dest = cache_root() / ('disc_%x_%x' % (st.st_size, int(st.st_mtime)))
        done = dest / '.complete'
        if not done.exists():
            wanted = [n for n in names if n.startswith(prefix + 'FILES/') and
                      n[len(prefix):].split('/')[1] in ('A', 'B', 'LEVELS', 'LOCALE')]
            wanted += [n for n in (prefix + 'RAL.EXE',) if n in iso.files]
            for i, n in enumerate(wanted):
                if i % 200 == 0:
                    say('reading the disc image: %d of %d files' % (i, len(wanted)))
                rel = n[len(prefix):]
                out = (dest / rel).resolve()
                if dest.resolve() not in out.parents:       # a disc image is untrusted: stay inside the cache
                    raise GameError('unsafe file name on the disc image: %r' % n)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(iso.read(n))
            done.write_text('ok')
        return dest
    finally:
        iso.close()


def open_game(path, say=lambda m: None):
    """A Game (1999) or a game2001.Game2001."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() in ('.iso', '.bin', '.img'):
        found = _extract_iso(p, say)
        return Game(found) if isinstance(found, Path) else found
    if p.is_dir():
        for cand in (p, p.parent, p.parent.parent):
            if _is_game_folder(cand):
                return Game(cand)
    raise GameError('Not found: choose the folder that holds FILES (and RAL.EXE) of the 1999 game, or a disc image '
                    'of the 1999 game or of Rally Championship Xtreme (2001).')


class Game:
    year = 1999

    def __init__(self, root: Path):
        if not _is_game_folder(root):
            raise GameError('%s has no FILES\\LEVELS and FILES\\A\\TEXTINFO' % root)
        self.root = Path(root)
        self.files = self.root / 'FILES'

    def stages(self, arcade=False):
        """[{'id': 'LEVEL75', 'number': 75, 'name': 'Langton', 'rally': 'Borders', 'sq': path}, ...]"""
        from track_to_stj import STAGE_NAMES
        out = []
        for d in sorted((self.files / 'LEVELS').iterdir()):
            num = d.name[5:]
            sq = d / 'CDAT00C.SQ'
            if not (d.name.upper().startswith('LEVEL') and num.isdigit() and sq.is_file()
                    and (d / 'LOCALDAT').is_file()):
                continue
            n = int(num)
            named = n in STAGE_NAMES
            if not named and not arcade:
                continue
            out.append({'id': d.name.upper(), 'number': n, 'sq': sq,
                        'name': STAGE_NAMES.get(n, 'Arcade layout %02d' % n),
                        'rally': RALLY_NAMES.get(n // 10, 'Arcade') if named else 'Arcade'})
        return out

    def use(self):
        """Point the RCX readers at this copy of the game (they keep the FILES folder in module globals)."""
        import object_contacts
        import track_to_glb
        import track_to_stj
        if track_to_glb.FILES != str(self.files):
            track_to_glb.FILES = track_to_stj.FILES = str(self.files)
            track_to_glb._PAGE_SIZE.clear()
            object_contacts._records.clear()

    def to_stj(self, stage, out_dir) -> Path:
        """Run the RCX reader for one stage (the intermediate files are the input of the level writer)."""
        import track_to_stj
        self.use()
        track_to_stj.convert(str(stage['sq']), str(out_dir))
        return Path(out_dir) / os.path.basename(os.path.dirname(stage['sq'])) / (stage['id'] + '.usda')
