"""Object materials (Material, version 1.5) and texture files.

Every *.materials.json under the level folder is loaded by the engine; names must be globally
unique, so callers prefix them with the level name. Textures follow the Texture Cooker naming:
*.color.png (sRGB base colour), *.normal.png (OpenGL / Y+), *.data.png (linear data).
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import uuid
from pathlib import Path

import numpy as np

from . import dds, dds_decode, images

SUFFIX = {"base_color": ".color", "normal": ".normal", "roughness": ".data", "metallic": ".data",
          "occlusion": ".data", "opacity": ".data"}
STAGE_KEY = {"base_color": "baseColorMap", "normal": "normalMap", "roughness": "roughnessMap",
             "metallic": "metallicMap", "occlusion": "ambientOcclusionMap", "opacity": "opacityMap"}


_DXGI_FOURCC = {70: b"DXT1", 71: b"DXT1", 72: b"DXT1", 73: b"DXT3", 74: b"DXT3", 75: b"DXT3", 76: b"DXT5", 77: b"DXT5", 78: b"DXT5"}


def _legacy_dds(src: Path, dst: Path) -> bool:
    """Copy a DDS with a DX10 extension header (BC1-BC3 only) as a plain DXT1/3/5 file: BeamNG's reader is fussy
    about the DX10 header and falls back to a flat colour. Same block data, 20 bytes less. False = not applicable."""
    with open(src, "rb") as f:
        head = f.read(148)
        if len(head) < 148 or head[:4] != b"DDS " or head[84:88] != b"DX10":
            return False
        fourcc = _DXGI_FOURCC.get(struct.unpack("<I", head[128:132])[0])
        if fourcc is None:
            return False
        out = bytearray(head[:128])
        out[84:88] = fourcc
        with open(dst, "wb") as g:
            g.write(bytes(out))
            shutil.copyfileobj(f, g, 1 << 24)
    return True


class MaterialLibrary:
    """Collects Material definitions and writes one main.materials.json per folder."""

    def __init__(self, level, rel_dir: str = "art/shapes/stj"):
        self.level = level
        self.rel_dir = rel_dir.strip("/")
        self.defs: dict[str, dict] = {}
        self._copied: dict[Path, str] = {}
        self._dst_owner: dict[Path, Path] = {}
        self.dds_min_bytes: int | None = None     # PNGs at least this big become BC1/BC3 DDS (None = never)

    def pid(self, name):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"stj2beamng/{self.level.name}/material/{name}"))

    def texture_for(self, tex, slot: str) -> str | None:
        """Virtual path for a TexRef: an opacity slot fed by a colour image's alpha becomes a grey map."""
        if slot == "opacity" and str(getattr(tex, "channel", "")).lower() in ("a", "alpha"):
            return self.alpha_texture(tex.path)
        return self.copy_texture(tex.path, slot)

    def alpha_texture(self, src: Path) -> str | None:
        """The alpha channel of a colour image as a grey `_o.data.png`, which is what BeamNG's opacityMap reads
        (it never takes alpha from baseColorMap). None when the image has no alpha or cannot be read."""
        src = Path(src)
        key = ("alpha", src)
        if key in self._copied:
            return self._copied[key]
        a = images.load_image(src)
        vp = None
        if a is not None and a.shape[2] in (2, 4):
            alpha = a[:, :, -1:]
            h, w = alpha.shape[:2]
            if w < 16 or h < 16:      # BeamNG's texture cooker rejects anything under 16 px
                alpha = np.repeat(np.repeat(alpha, -(-16 // h), axis=0), -(-16 // w), axis=1)
            alpha = alpha[:, :, 0]
            rel = f"{self.rel_dir}/textures/{src.stem.split('.')[0]}_o.data.png"
            dst = self.level.path(rel)
            owner = self._dst_owner.get(dst)
            if owner is not None and owner != ("alpha", src):
                h = hashlib.md5(str(src).encode()).hexdigest()[:6]
                rel = f"{self.rel_dir}/textures/{src.stem.split('.')[0]}_{h}_o.data.png"
                dst = self.level.path(rel)
            self._dst_owner[dst] = ("alpha", src)
            if not dst.exists():
                images.save_png(dst, np.repeat(images.to_u8(alpha)[:, :, None], 3, axis=2))  # 8-bit RGB: BeamNG's PNG reader rejected some gray ones
            self.level.track(dst)
            vp = self.level.vpath(rel)
        self._copied[key] = vp
        return vp

    def copy_texture(self, src: Path, slot: str) -> str | None:
        """Copy a texture into the level with Texture Cooker naming; returns its virtual path.

        Two different source files with the same stem (different folders) get different names; PNGs smaller
        than 16 px (DiRT's 4x4 'no texture' placeholders) are enlarged, the cooker rejects them."""
        src = Path(src)
        if not src.is_file():
            return None
        key = src
        if key in self._copied:
            return self._copied[key]
        stem = src.stem.split(".")[0]
        ext = SUFFIX.get(slot, ".data")
        if src.suffix.lower() == ".dds":
            # BeamNG's DDS reader refuses some of the STJ's DDS headers ("only RGB formats are supported"): decode and write PNG
            arr = dds_decode.decode_dds(src)
            if arr is not None:
                arr = dds_decode.to_pot(arr)
                rel = f"{self.rel_dir}/textures/{stem}{ext}.png"
                dst = self.level.path(rel)
                owner = self._dst_owner.get(dst)
                if owner is not None and owner != src:
                    rel = f"{self.rel_dir}/textures/{stem}_{hashlib.md5(str(src).encode()).hexdigest()[:6]}{ext}.png"
                    dst = self.level.path(rel)
                self._dst_owner[dst] = src
                if not dst.exists():
                    has_alpha = bool((arr[:, :, 3] < 255).any())
                    images.save_png(dst, arr if has_alpha else arr[:, :, :3])
                self.level.track(dst)
                self._copied[key] = self.level.vpath(rel)
                return self._copied[key]
        as_dds = self._wants_dds(src)
        suffix = ".dds" if as_dds else src.suffix.lower()
        rel = f"{self.rel_dir}/textures/{stem}{ext}{suffix}"
        dst = self.level.path(rel)
        owner = self._dst_owner.get(dst)
        if owner is not None and owner != src:
            h = hashlib.md5(str(src).encode()).hexdigest()[:6]
            rel = f"{self.rel_dir}/textures/{stem}_{h}{ext}{suffix}"
            dst = self.level.path(rel)
        self._dst_owner[dst] = src
        if not dst.exists():
            if not (as_dds and self._write_dds(src, dst)):
                if as_dds:                      # encoder refused it: keep the PNG under its own name
                    rel = rel[:-4] + src.suffix.lower()
                    dst = self.level.path(rel)
                self._write_copy(src, dst)
        self.level.track(dst)
        self._copied[key] = self.level.vpath(rel)
        return self._copied[key]

    def _wants_dds(self, src: Path) -> bool:
        return (self.dds_min_bytes is not None and dds.available() and src.suffix.lower() == ".png"
                and src.stat().st_size >= self.dds_min_bytes)

    @staticmethod
    def _write_dds(src: Path, dst: Path) -> bool:
        a = images.load_image(src)
        if a is None or a.shape[0] < 4 or a.shape[1] < 4:
            return False
        a = images.to_u8(a)
        c = a.shape[2]
        if c == 1:
            a = np.repeat(a, 3, axis=2)
        elif c == 2:
            a = np.concatenate([np.repeat(a[:, :, :1], 3, axis=2), a[:, :, 1:]], axis=2)
        rgba = np.concatenate([a[:, :, :3], a[:, :, 3:4] if a.shape[2] == 4 else np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
        return dds.write_dds(dst, rgba, alpha=bool(a.shape[2] == 4 and (rgba[:, :, 3] < 255).any()))

    @staticmethod
    def _write_copy(src: Path, dst: Path):
        if src.suffix.lower() == ".png":
            with open(src, "rb") as f:
                head = f.read(24)
            if len(head) == 24 and head[1:4] == b"PNG":
                w, h = struct.unpack(">II", head[16:24])
                if w < 16 or h < 16:
                    a = images.load_image(src)
                    if a is not None:
                        out = np.repeat(np.repeat(a, -(-16 // h), axis=0), -(-16 // w), axis=1)
                        images.save_png(dst, images.to_u8(out))
                        return
        if src.suffix.lower() == ".dds" and _legacy_dds(src, dst):
            return
        shutil.copyfile(src, dst)

    def normal_texture(self, src: Path, flip_green: bool = False) -> str | None:
        """A normal map as BeamNG wants it (OpenGL, green up): decoded to PNG, green inverted for DirectX maps."""
        src = Path(src)
        key = ("normal", src, flip_green)
        if key in self._copied:
            return self._copied[key]
        a = images.load_image(src)
        if a is None:
            return self.copy_texture(src, "normal")
        a = np.array(a[:, :, :3] if a.shape[2] >= 3 else np.repeat(a[:, :, :1], 3, axis=2), copy=True)
        if flip_green:
            a[:, :, 1] = 1.0 - a[:, :, 1]
        tag = "_gl" if flip_green else ""
        vp = self.write_texture(f"{src.stem.split('.')[0]}{tag}.normal.png", images.to_u8(a))
        self._copied[key] = vp
        return vp

    def write_texture(self, rel_name: str, arr) -> str:
        rel = f"{self.rel_dir}/textures/{rel_name}"
        p = self.level.path(rel)
        images.save_png(p, arr)
        self.level.track(p)
        return self.level.vpath(rel)

    def add(self, name: str, *, ground_type: str | None = None, base_color=(0.8, 0.8, 0.8, 1.0),
            roughness: float = 0.8, metallic: float = 0.0, maps: dict | None = None, double_sided=False,
            alpha_test: float | None = None, cast_shadows=True, extra: dict | None = None,
            layer2: dict | None = None, lightmap: str | None = None, vert_color: float | None = None,
            cutout: bool = False) -> dict:
        """Add a Material whose mapTo is `name` (the Collada material name). `maps`: slot → virtual path."""
        if name in self.defs:
            return self.defs[name]
        maps = dict(maps or {})
        # DR2 AO maps are baked on a separate non-overlapping UV set; BeamNG would sample them with UV0
        # (the texture atlas layout), which blackens props. Drop them until a second UV set is exported.
        maps.pop("occlusion", None)
        if maps.get("opacity") and maps.get("opacity") == maps.get("base_color"):
            # opacity comes from the colour map's alpha: BeamNG alphaTest reads that itself; an opacityMap
            # pointing at the colour image would be sampled as a grey level and kill the cut-out.
            del maps["opacity"]
        stage = {"baseColorFactor": [round(float(c), 4) for c in base_color],
                 "roughnessFactor": round(float(roughness), 4), "metallicFactor": round(float(metallic), 4)}
        for slot, vp in (maps or {}).items():
            if vp:
                stage[STAGE_KEY[slot]] = vp
        if "base_color" in (maps or {}):
            stage["baseColorFactor"] = [1, 1, 1, round(float(base_color[3]), 4)]
        if "roughness" in (maps or {}):
            stage["roughnessFactor"] = 1
        m = {"name": name, "class": "Material", "mapTo": name, "persistentId": self.pid(name), "version": 1.5,
             "Stages": [stage, {}, {}, {}], "castShadows": cast_shadows, "materialTag0": "beamng",
             "materialTag1": "stj"}
        if layer2:
            # second layer blended over the first by a mask on the SECOND UV set; its colour and normal tile on UV0
            st2 = {"baseColorMap": layer2["base_color"], "opacityMap": layer2["opacity"], "opacityFactor": 1}
            if layer2.get("uv", 1) == 1:
                st2["opacityMapUseUV"] = 1
            if layer2.get("normal"):
                st2["normalMap"] = layer2["normal"]
            m["Stages"][1] = st2
            m["activeLayers"] = 2
        if lightmap:
            # DR2's baked lightmap, laid out on the second UV set
            for st_ in m["Stages"][: 2 if layer2 else 1]:
                st_["ambientOcclusionMap"] = lightmap
                st_["ambientOcclusionMapUseUV"] = 1
        if vert_color:
            # the mesh's vertex colours (DR2 ground tint) multiply the colour; `vert_color` > 1 is the headroom a colour
            # cannot carry (vertex colours stop at 1) and moves into the factor
            for st_ in m["Stages"][: 2 if layer2 else 1]:
                st_["vertColor"] = True
            if vert_color > 1.0 and "base_color" in maps:
                m["Stages"][0]["baseColorFactor"][:3] = [round(float(vert_color), 3)] * 3
                if layer2:
                    m["Stages"][1]["baseColorFactor"] = [round(float(vert_color), 3)] * 3 + [1.0]
        if ground_type:
            m["groundType"] = ground_type
            m["annotation"] = ground_type
        if double_sided or alpha_test is not None:     # cut-out cards (foliage) are one-sided in RBR: seen from behind they vanish
            m["doubleSided"] = True
        if alpha_test is None and cutout:
            # a deferred (alphaTest) decal receives sun shadows; the translucent forward pass does not
            m["alphaTest"] = True
            m["alphaRef"] = 150
            m["doubleSided"] = True
        elif alpha_test is None and maps.get("opacity"):
            # a soft-alpha decal (worn road lines, dirt, tyre marks): without a blend mode BeamNG ignores opacityMap and
            # draws the whole quad opaque, so the transparent part shows as solid black
            m["translucent"] = True
            m["translucentBlendOp"] = "LerpAlpha"
            m["translucentZWrite"] = True       # as BeamNG's own decal materials
        if alpha_test is not None:
            m["alphaTest"] = True
            m["alphaRef"] = int(max(1, min(255, alpha_test * 255)))
        if extra:
            m.update(extra)
        self.defs[name] = m
        return m

    def one_sided(self, name: str) -> str:
        """rcx2beamng: the name of a copy of `name` drawn from the front only (made once)."""
        twin = f"{name}_front"
        if twin not in self.defs:
            d = {k: v for k, v in self.defs[name].items() if k != "doubleSided"}
            d.update(name=twin, mapTo=twin, persistentId=self.pid(twin))
            self.defs[twin] = d
        return twin

    def add_raw(self, name: str, definition: dict):
        """A Material copied verbatim (e.g. a vanilla definition read from the user's install)."""
        self.defs.setdefault(name, definition)

    def write(self):
        if self.defs:
            self.level.write_json(f"{self.rel_dir}/main.materials.json", self.defs)
