<p align="center">
  <img src="docs/logo.svg" alt="RCX to BeamNG" width="240">
</p>

<h1 align="center">RCX to BeamNG</h1>

<p align="center">
  <b>Drive the stages of the 1999 <i>Rally Championship</i> in BeamNG.drive.</b><br>
  Converted from your own copy of the game, as it was or enhanced.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Windows" src="https://img.shields.io/badge/platform-Windows-lightgrey.svg">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-lightgrey.svg">
  <img alt="BeamNG.drive 0.37+" src="https://img.shields.io/badge/BeamNG.drive-0.37%2B-lightgrey.svg">
  <img alt="Version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-orange.svg">
</p>

---

Point the program at your game, tick the stages you want and press **Convert**. It writes BeamNG mods straight into
your `mods` folder. No Blender, and no intermediate files to handle.

It covers the **36 stages** of the six rallies (Manx, Scotland, Wales, Ulster, Kielder and Borders) and, if you ask,
the small arcade layouts.

> **Which game?** *Rally Championship* by Magnetic Fields, 1999 (the Mobil 1 British game, `RAL.EXE`): everything
> below is about it. There is also early, more limited support for the 2001
> [*Rally Championship Xtreme*](#rally-championship-xtreme-2001) disc.

**This is an early release.** See [Status](#status) for what has and has not been tried.

## What you get

Every converted stage has:

* the stage geometry with collision, and grip per surface type
* the placed objects: signs, buildings, trees
* the start line, splits and finish
* co-driver notes and a rally mission

You choose how it looks. Both kinds can be installed side by side.

| | As in the game | Enhanced |
|---|---|---|
| Textures | the game's own, drawn as the game does | upscaled (built-in filter or AI), or BeamNG's ground textures |
| Trees | the game's models | optionally BeamNG trees in the same places |
| Plants | the game's | optionally extra grass, shrubs and trees |
| Painted shadows | kept (can be removed) | removed: BeamNG casts the shadows |

## Rally Championship Xtreme (2001)

**Early: only one stage (Wales 1) has been driven.** Point the program at a disc image of Xtreme; it reads the files it needs from
the disc's cabinets (an installed folder is not supported). It offers **21 stages**, *as in the game* only.

You get the track with its textures, collision with the game's surface
types, the placed objects and the start. The game's tunnel walls and roofs face inward only, so they get an outer
face for BeamNG to cast their shadow with; no shadow is painted onto anything.

You do **not** get:

* a timed rally or co-driver: the pace notes are not decoded
* the enhanced version
* solid objects: bushes, posts, flags, cones and hay bales only slow the car in the game, and no collision shape for
  them was found
* the game's lighting, sky, sounds or grip values

Three tracks are not offered, because their checkpoints do not read as expected: Scotland 4, USA 4 and Wales 2
(`scottish4`, `usa4`, `welsh2`).

Some things are **assumptions**, not data from the files: the axes and the scale (1 unit = 1 m), the line used as the
route, which checkpoint is the start and the finish, the class given to each surface and object type, and see-through
textures being cut-outs. The surface the game calls `Rough` is treated as unclassified.

Mods are named like `rcx2001_welsh1_mountain_decent`.

## Install

You need:

* Windows
* your own copy of the 1999 game: the installed folder or a disc image
* BeamNG.drive 0.37 or later (checked against the files of 0.40)
* Python (tried with 3.12)

Steps:

1. Install Python from [python.org](https://www.python.org/downloads/windows/) and tick "Add python.exe to PATH".
2. Download this project (green **Code** button, "Download ZIP", then unpack it) or clone it:

```powershell
git clone https://github.com/RFloEng/RCX-to-Beam.NG.git
```

3. Open a terminal in the project folder and run:

```powershell
python -m pip install -r requirements.txt
```

**AI textures (optional).** Download the Windows build of `realesrgan-ncnn-vulkan` from the
[Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases) and unpack it anywhere. The program asks for
the path of `realesrgan-ncnn-vulkan.exe`. It needs a graphics card with Vulkan.

## Use

Double-click **`RCX to BeamNG.bat`**, or run:

```powershell
python -m rcx2beamng
```

1. **Point to the game**: the folder that holds `FILES\` and `RAL.EXE`, or a disc image.
2. **Tick stages.** Click a rally name to tick all of its stages.
3. **Choose** *As in the game*, *Enhanced version*, or both.
4. **Convert.** Then restart BeamNG.drive or reload its mods.

| Mod name | What it is |
|---|---|
| `rcx_75_langton` | as in the game |
| `rcx_75_langton_noshadows` | as in the game, without the painted shadows |
| `rcx_75_langton_plus` | enhanced |
| `rcx_75_langton_plus_ai` | enhanced, AI textures |
| `rcx_75_langton_plus_beamng` | enhanced, BeamNG textures |

The program never replaces a mod it did not make itself.

### Command line

```powershell
python -m rcx2beamng --game "D:\path\to\game" --stages 75,Chirdonhead --version both
```

`--list` shows the stages and `--help` all the options.

### Time and size

A stage takes from about a minute and a half to many minutes, depending on the stage and the options; AI textures are
the slowest. Mods can be large: Chirdonhead is about 280 MB "as in the game", nearly all of it pictures, and about
40 MB enhanced with the built-in filter. Dense vegetation and 4x textures cost frame rate, memory and loading time.

## The enhancements

### Textures

* **Upscaled** (built-in filter). Enlarges the game's textures 2x or 4x. The pictures get smoother and crisper, but
  the filter **adds no new detail**. "Ground relief" adds normal maps estimated from each picture's brightness.
* **AI** (Real-ESRGAN). Your graphics card upscales the game's own pictures. It works at 4x natively, so choose 4x to
  keep all it makes. The AI shifts colours, so each enlarged picture gets the original's colour back over small areas.
  It invents plausible detail; it is not detail the game had.
* **BeamNG textures.** Ground with a clear type (tarmac, gravel, mud, grass, dirt, snow) uses BeamNG's textures, 4 m
  per repeat, tinted with the average colour of the stage's own ground. Road markings and painted details on those
  faces are lost, and borders between types become hard edges. Walls, fences and hedges keep the game's pictures.
  BeamNG has no snow texture, so snow is plain white.

**With any improved texture the two terrain layers are not mixed**, and nothing is baked: each face shows the layer
that covers most of it. With the game's own pictures (upscaled or AI), each ground corner also carries a vertex colour
that shifts the picture towards the colour the game's mix has there, to avoid hard patches. The fine detail of the
weaker layer is still lost.

### BeamNG trees

The game's tree and bush models become BeamNG oaks, beeches, Douglas firs, Scots pines and shrubs, at the same places
and heights. Which model is which kind was judged by eye (`MODEL_KIND` in `rcx2beamng/vegetation.py`). The blossom
tree, a small ornamental tree, the potted conifer and the snow bush stay as they are.

The flat see-through panels are sorted by what they show (**inferred** from their pictures). Panels the car cannot hit
are taken out if they are loose branches, or swapped for BeamNG shrubs and trees if they are undergrowth or single
trees. Panels with collision, tree walls, fences, signs and cables stay.

### Extra vegetation

Grass tufts, shrubs and trees, in light, medium or dense amounts. **They were never in the game.**

* Only on ground the game marks as grass or rough.
* Kept away from the road line (grass 3.5 m, shrubs 6.5 m, trees 10 m or more), road surfaces and the game's objects.
* Trees follow each stage's own conifer / broadleaf mix. Snow stages get conifers only.
* A sparser outer band of trees without collision fills the wide ground beyond 65 m.
* Added trees are solid; grass and shrubs are not.

## Estimates and inferences

Even "as in the game" depends on a few things that had to be worked out:

* **Trunk collision.** Trees and poles collide by a cylinder. Its 0.25 m radius is an estimate; the game tests a point
  against the car.
* **Port Soderick's sea** is an estimated body of water, not game data.
* **Darkening terrain layers** look like baked shadows. That is an inference; the game does not call them shadows.
  *As in the game* draws them as the game does. The *enhanced version never has them*, so a painted shadow with no
  matching object disappears. Darkening faces without a first layer are not marked and stay. To get the original
  without them, tick the box under "What to make" (`--remove-shadows`).

## Status

* **Checked in game:** early builds of a few stages "as in the game", and Chirdonhead enhanced. The code has changed
  since; after the last texture changes only the AI-textures build of Chirdonhead has been judged in game.
* **Not yet checked in game:** most stages with the current code, the latest "as in the game" and BeamNG-textures
  builds of Chirdonhead, and the swapping of see-through panels on other stages.
* **Install:** tried in a new, empty Python 3.12 environment on the development PC (numpy 2.5.5, Pillow 13.0.0,
  usd-core 26.11, SciPy 1.18.1): the window converted Chirdonhead "as in the game" and enhanced.
* **Not yet tried:** another computer, other Python versions, and a disc image in that clean install.

Known limits:

* With improved textures the ground shows one picture per face, and some colour steps remain.
* Langton (stage 75) takes much longer to build than the other stages.

**Reports are welcome.** Say which stage and which options, and attach the `stj_conversion_report.json` from inside the
mod zip. **Do not attach the mod itself:** it contains game data.

## How it works

`vendor/` holds two converters, run one after the other in a temporary folder:

```text
your game  ──▶  vendor/rcx_tools  ──▶  STJ + OpenUSD  ──▶  vendor/stj2beamng  ──▶  BeamNG mod
                 reads the stage        (temporary)         writes the level
```

* **`vendor/rcx_tools/`** is the reader from [RCX-STJ-SVJ](https://github.com/RFloEng/RCX-STJ-SVJ). It produces the
  stage in [STJ](https://github.com/RFloEng/STJ-Standard-Track-Json) (Standard Track JSON) with OpenUSD geometry.
  The types it gives to see-through panels are inferred, not data the game states.
* **`vendor/stj2beamng/`** is a copy of stj2beamng, by the same author, which writes the BeamNG level.

For Xtreme, **`vendor/rcx2001_tools/`** takes the place of `vendor/rcx_tools/`: it reads the disc's `.rcx` track packs
into the same kind of STJ.

`rcx2beamng/` is the program itself: the window, the command line and the enhancements.

<details>
<summary>Changes made to the stj2beamng copy (marked <code>rcx2beamng</code> in the code)</summary>

* `source/usd_mesh.py`: an object template inside a hidden library can be read when asked for by path.
* `convert/scenery.py`: a parent of USD native instances counts as an instance set.
* `convert/roads.py`, `options.py`: instance sets are placed as BeamNG objects, not merged into the level mesh.
* `source/two_layer.py`: a marked shadow layer's strength is honoured (0 = first layer alone).
* `convert/scenery.py`: the collision the game declares for its objects is kept. A tree declared `none` is not made
  solid, and every `trunk` object (poles too) collides by a cylinder.
* `convert/roads.py`: a mesh with the primvar `rcx_tint` gets vertex colours, stored sRGB encoded as BeamNG reads them.
* `convert/terrain.py`, `source/terrain_grid.py`: when the terrain is only a flat safety floor, heights that would be
  overwritten are no longer worked out. That took most of the build time.
* `beamng/shapes.py`: where the two sides of a face share their points (the RCX trees) the normals cancelled out and the
  shape rendered black. Those points now get an upward normal.
* `beamng/shapes.py`, `convert/scenery.py`: where an object stores a face once for each side and BeamNG already draws
  the material from both, only one copy is drawn. Faces whose back has its own texture mapping keep both, and so does
  the collision. Where the two sides differ (a banner readable from both), both are kept and drawn from the front only
  (`beamng/materials.py`). The same is done for drawn-only track meshes (`convert/roads.py`).
* `source/usd_mesh.py`: a template under a `class` prim (the 2001 object models) can be read when asked for by path.

</details>

## License

**MIT** (see [`LICENSE`](LICENSE)). Copyright (c) 2026 RFloEng.

| Part | Licence |
|---|---|
| The program, `rcx2beamng/` | MIT |
| `vendor/rcx_tools/` | MIT, see [`vendor/licenses/LICENSE-RCX-tools`](vendor/licenses/LICENSE-RCX-tools) |
| `vendor/stj2beamng/` (the copy included here) | MIT |
| `vendor/rcx2001_tools/` (by the same author) | MIT |
| `vendor/stj2beamng/vendor/stj_core.py` (STJ reference library) | Apache-2.0, see [`LICENSE-STJ`](vendor/stj2beamng/vendor/LICENSE-STJ) |

## Legal

This repository holds **no game data and no BeamNG content**: BeamNG assets are referenced from your own install.
Converted mods contain the commercial game's data, so **they are for your own use: do not share them.**

BeamNG and BeamNG.drive are trademarks of BeamNG GmbH. Rally Championship belongs to its respective owners. This
project is not affiliated with or endorsed by any of them.
