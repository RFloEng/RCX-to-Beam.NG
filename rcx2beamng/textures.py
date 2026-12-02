"""Better versions of the game's own textures, made from the originals, on a finished level folder.

Two upscalers:
  * built in: Lanczos resize plus a mild sharpening. Needs only Pillow. Smoother and less blocky, but it cannot
    invent detail.
  * Real-ESRGAN (optional): if the user gives the path of `realesrgan-ncnn-vulkan.exe`, an AI upscaler runs on the
    graphics card and does add detail. The program does not download it.
Normal maps for the ground are derived from the brightness of the colour picture (an approximation of relief).
"""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

MAX_SIDE = 2048
# The game's pictures are 512 or smaller. Anything this large is a terrain blend the writer baked at 1024: enlarging
# it adds no detail and made a long stage's mod about 1 GB.
LARGE_SIDE = 1024
ROUGH_GROUND = {'GRAVEL': 1.0, 'GRAVEL_WET': 1.0, 'ASPHALT': 0.35, 'DIRT': 0.8, 'DIRT_DUSTY': 0.8, 'MUD': 0.7,
                'GRASS': 0.8, 'SNOW': 0.4, 'COBBLESTONE': 1.0, 'ROCK': 1.0}


def find_color_maps(level_dir: Path):
    return sorted(p for p in (level_dir / 'art' / 'shapes').rglob('*.color.png'))


def bleed(rgba: np.ndarray, rounds=6) -> np.ndarray:
    """Give see-through texels the colour of their opaque neighbours, so resizing leaves no coloured fringe."""
    rgb = rgba[:, :, :3].astype(np.float32)
    known = rgba[:, :, 3] >= 128
    if known.all() or not known.any():
        return rgba
    for _ in range(rounds):
        total, count = np.zeros_like(rgb), np.zeros(known.shape, np.float32)
        for shift, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            k = np.roll(known, shift, ax)
            total += np.roll(rgb, shift, ax) * k[:, :, None]
            count += k
        grow = ~known & (count > 0)
        if not grow.any():
            break
        rgb[grow] = total[grow] / count[grow, None]
        known |= grow
    if not known.all():
        rgb[~known] = rgb[known].mean(axis=0)
    out = rgba.copy()
    out[:, :, :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    return out


def _target(size, factor):
    f = min(factor, MAX_SIDE / max(size))
    return (max(1, round(size[0] * f)), max(1, round(size[1] * f)))


def _prepare(path):
    im = Image.open(path)
    has_alpha = im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)
    rgba = np.array(im.convert('RGBA'))
    if has_alpha:
        rgba = bleed(rgba)
    return Image.fromarray(rgba[:, :, :3]), (Image.fromarray(rgba[:, :, 3]) if has_alpha else None)


def _save(path, rgb, alpha, size):
    if alpha is not None:
        rgb = rgb.convert('RGBA')
        rgb.putalpha(alpha.resize(size, Image.BICUBIC))
    rgb.save(path)


def _wants_upscale(path):
    with Image.open(path) as im:
        return min(im.size) >= 16 and max(im.size) < LARGE_SIDE


def upscale(level_dir: Path, factor: int, say=lambda m: None) -> int:
    """The built-in filter, on a finished level folder."""
    paths = [p for p in find_color_maps(level_dir) if _wants_upscale(p)]
    if not paths:
        return 0
    for i, p in enumerate(paths):
        if i % 25 == 0:
            say('upscaling textures: %d of %d' % (i, len(paths)))
        rgb, alpha = _prepare(p)
        size = _target(rgb.size, factor)
        big = rgb.resize(size, Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=1.6, percent=70, threshold=2))
        _save(p, big, alpha, size)
    return len(paths)


def upscale_sources(folder: Path, factor: int, esrgan: str, say=lambda m: None) -> int:
    """AI-upscale the game's own pictures BEFORE the level is built, so that the terrain layers the writer mixes are
    mixed from the enlarged pictures too. (Enlarging only the finished level would leave the mixed ground as it was.)"""
    paths = [p for p in sorted(folder.rglob('*.png')) if _wants_upscale(p)]
    if paths:
        _upscale_esrgan(paths, factor, esrgan, say)
    return len(paths)


def _upscale_esrgan(paths, factor, exe, say):
    exe = Path(exe)
    if not exe.is_file():
        raise FileNotFoundError('Real-ESRGAN program not found: %s' % exe)
    with tempfile.TemporaryDirectory(prefix='rcx2beamng_esr_') as tmp:
        src, dst = Path(tmp) / 'in', Path(tmp) / 'out'
        src.mkdir()
        dst.mkdir()
        alphas, sizes = {}, {}
        for i, p in enumerate(paths):
            rgb, alpha = _prepare(p)
            rgb.save(src / ('%05d.png' % i))
            alphas[i], sizes[i] = alpha, rgb.size
        say('Real-ESRGAN: %d textures on the graphics card' % len(paths))
        run = subprocess.run([str(exe), '-i', str(src), '-o', str(dst), '-n', 'realesrgan-x4plus', '-s', '4',
                              '-f', 'png'], capture_output=True, text=True, cwd=str(exe.parent))
        if run.returncode:
            raise RuntimeError('Real-ESRGAN failed: %s' % run.stderr[-600:])
        for i, p in enumerate(paths):
            out = dst / ('%05d.png' % i)
            if not out.is_file():
                raise RuntimeError('Real-ESRGAN wrote no picture for %s' % p.name)
            size = _target(sizes[i], factor)
            with Image.open(src / ('%05d.png' % i)) as before:
                big = keep_colour(before.convert('RGB'), Image.open(out).convert('RGB').resize(size, Image.LANCZOS))
            _save(p, big, alphas[i], size)


def keep_colour(original: Image.Image, enlarged: Image.Image, span=16) -> Image.Image:
    """The AI shifts colours, differently from picture to picture. Give the enlarged picture back the original's colour
    over areas of about `span` original pixels; finer detail stays as the AI made it."""
    coarse = (max(1, original.width // span), max(1, original.height // span))

    def low(im):
        return np.asarray(im.resize(coarse, Image.BOX), np.float32)

    shift = low(original) - low(enlarged)
    channels = [np.asarray(Image.fromarray(shift[:, :, c], mode='F').resize(enlarged.size, Image.BICUBIC))
                for c in range(3)]
    out = np.asarray(enlarged, np.float32) + np.dstack(channels)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def normal_from_color(path: Path, strength: float) -> Image.Image:
    grey = Image.open(path).convert('L')
    if min(grey.size) >= 512:                          # half size: relief needs less detail, and noise packs badly
        grey = grey.resize((grey.width // 2, grey.height // 2), Image.LANCZOS)
    soft = np.asarray(grey.filter(ImageFilter.GaussianBlur(1.0)), np.float32) / 255.0
    wide = np.asarray(grey.filter(ImageFilter.GaussianBlur(12.0)), np.float32) / 255.0
    h = soft - wide                                   # fine relief only: baked shading must not become slopes
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    k = 6.0 * strength
    n = np.dstack([-dx * k, dy * k, np.ones_like(h)])        # OpenGL convention (+Y up), as BeamNG reads it
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return Image.fromarray(((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8))


def add_ground_normals(level, say=lambda m: None) -> int:
    """Give each ground material a normal map made from its colour picture. `level` is the writer's Level."""
    count, made = 0, {}
    for path in sorted((level.dir / 'art' / 'shapes').rglob('*.materials.json')):
        defs = json.loads(path.read_text(encoding='utf-8'))
        changed = False
        for name, d in defs.items():
            strength = ROUGH_GROUND.get(d.get('groundType'))
            stages = d.get('Stages') or [{}]
            colour = stages[0].get('baseColorMap') or ''
            prefix = '/levels/%s/' % level.name
            if strength is None or stages[0].get('normalMap') or not colour.startswith(prefix):
                continue
            src = level.dir / colour[len(prefix):]
            if not src.is_file():
                continue
            key = (src, strength)
            if key not in made:
                out = src.with_name(src.name.replace('.color.png', '') + '_g%02d.normal.png' % int(strength * 20))
                normal_from_color(src, strength).save(out)
                level.track(out)
                made[key] = prefix + out.relative_to(level.dir).as_posix()
                if len(made) % 25 == 1:
                    say('ground relief maps: %d' % len(made))
            stages[0]['normalMap'] = made[key]
            changed = True
            count += 1
        if changed:
            path.write_text(json.dumps(defs, indent=2), encoding='utf-8', newline='\n')
    return count
