"""Find the user's BeamNG.drive install and mods folder."""
import os
import re
from pathlib import Path


def _local() -> Path:
    return Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')


def find_install() -> str:
    ini = _local() / 'BeamNG' / 'BeamNG.drive.ini'
    if ini.is_file():
        m = re.search(r'^installPath\s*=\s*(.+?)\s*$', ini.read_text(errors='ignore'), re.M)
        if m and is_install(m.group(1)):
            return m.group(1).rstrip('\\/')
    for drive in 'CDEFG':
        for tail in (r'Program Files (x86)\Steam', 'Steam', 'SteamLibrary'):
            p = r'%s:\%s\steamapps\common\BeamNG.drive' % (drive, tail)
            if is_install(p):
                return p
    return ''


def is_install(path) -> bool:
    return bool(path) and (Path(path) / 'content' / 'levels').is_dir()


def find_mods_folder() -> str:
    root = _local() / 'BeamNG' / 'BeamNG.drive'
    current = root / 'current'
    if current.is_dir():
        return str(current / 'mods')
    versions = sorted((p for p in root.glob('0.*') if p.is_dir()),
                      key=lambda p: [int(x) for x in p.name.split('.') if x.isdigit()])
    return str((versions[-1] if versions else current) / 'mods')
