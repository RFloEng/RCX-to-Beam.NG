"""Desktop window to choose assets and convert:  python -m stj2beamng.gui [track]

Open a track (.stj.json / .usda / .usdz / .blend), press Scan, pick the source per category, per scenery prototype
(its STJ mesh, a named BeamNG asset, or leave it out) and per terrain layer, then Convert.
"""

from __future__ import annotations

import math
from dataclasses import replace
import queue
import shutil
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import chooser
from .options import ASSET_CATEGORIES, ASSET_SOURCES, ExportOptions

CHOICES = ("auto", "stj", "beamng", "skip")


class App(ttk.Frame):
    def __init__(self, root, track=""):
        super().__init__(root, padding=8)
        self.root = root
        self.scan_data = None
        self.protos = {}          # id -> {"source", "shape"}
        self.layers = {}          # id -> {"source", "family"}
        self.assets = {"p": [], "t": []}
        self.q = queue.Queue()
        self.pack(fill="both", expand=True)
        self._build(track)
        root.after(150, self._poll)

    # ── layout ──
    def _build(self, track):
        top = ttk.Frame(self)
        top.pack(fill="x")
        self.track = tk.StringVar(value=track)
        self.out = tk.StringVar(value=str(Path.home() / "stj2beamng_out"))
        self.name = tk.StringVar()
        self.beamng = tk.StringVar()
        rows = (("Track", self.track, self._pick_track), ("Output folder", self.out, self._pick_out),
                ("BeamNG.drive folder (optional)", self.beamng, self._pick_beamng))
        for r, (label, var, pick) in enumerate(rows):
            ttk.Label(top, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(top, textvariable=var, width=70).grid(row=r, column=1, sticky="we", padx=4)
            ttk.Button(top, text="...", width=3, command=pick).grid(row=r, column=2)
        ttk.Label(top, text="Level name").grid(row=3, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.name, width=30).grid(row=3, column=1, sticky="w", padx=4)
        top.columnconfigure(1, weight=1)

        cat = ttk.LabelFrame(self, text="Where each kind of asset comes from", padding=6)
        cat.pack(fill="x", pady=6)
        self.cat_vars = {}
        for i, c in enumerate(ASSET_CATEGORIES):
            ttk.Label(cat, text=c).grid(row=0, column=i * 2, padx=(8, 2))
            v = tk.StringVar(value="auto")
            self.cat_vars[c] = v
            ttk.Combobox(cat, textvariable=v, values=ASSET_SOURCES, state="readonly", width=9).grid(row=0, column=i * 2 + 1)
            v.trace_add("write", lambda *_: self._refresh_auto())
        self.scan_btn = ttk.Button(cat, text="Scan track", command=self.scan)
        self.scan_btn.grid(row=0, column=9, padx=12)
        self.cache_btn = ttk.Button(cat, text="Scan BeamNG assets", command=self.scan_beamng)
        self.cache_btn.grid(row=0, column=10)

        side = ttk.LabelFrame(self, text="BeamNG assets", padding=6)
        side.pack(side="right", fill="y", padx=(8, 0))
        self.search = tk.StringVar()
        self.flt_kind, self.flt_level = tk.StringVar(value="all kinds"), tk.StringVar(value="all levels")
        ttk.Label(side, text="Search (words)").pack(anchor="w")
        ttk.Entry(side, textvariable=self.search, width=44).pack(fill="x")
        self.kind_box = ttk.Combobox(side, textvariable=self.flt_kind, values=["all kinds"], state="readonly", width=40)
        self.kind_box.pack(fill="x", pady=(4, 0))
        self.level_box = ttk.Combobox(side, textvariable=self.flt_level, values=["all levels"], state="readonly", width=40)
        self.level_box.pack(fill="x", pady=(4, 0))
        self.count_lbl = ttk.Label(side, text="")
        self.count_lbl.pack(anchor="w", pady=(4, 0))
        lf = ttk.Frame(side)
        lf.pack(fill="both", expand=True)
        self.alist = tk.Listbox(lf, width=48, height=20, exportselection=False, activestyle="none")
        sbar = ttk.Scrollbar(lf, orient="vertical", command=self.alist.yview)
        self.alist.configure(yscrollcommand=sbar.set)
        self.alist.pack(side="left", fill="both", expand=True)
        sbar.pack(side="right", fill="y")
        self.alist.bind("<<ListboxSelect>>", self._pick_from_list)
        self.alist.bind("<Double-Button-1>", lambda _e: self.set_choice())
        for b in (self.kind_box, self.level_box):
            b.bind("<<ComboboxSelected>>", lambda _e: self._filter_assets())
        self.search.trace_add("write", lambda *_: self._filter_assets())
        ttk.Label(side, text="Pick one, then Set (or double-click).", foreground="#666").pack(anchor="w", pady=(4, 0))

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.p_tree = self._table("Scenery prototypes", ("id", "class", "instances", "STJ mesh", "choice", "BeamNG asset", "turn", "scale", "dz"))
        self.t_tree = self._table("Terrain layers", ("id", "surface", "choice", "BeamNG family"))
        self.s_tree = self._table("Ground types", ("id", "class", "STJ friction", "BeamNG ground", "friction"))
        self.surfaces = {}        # surface id -> {"groundmodel", "friction"}

        ed = ttk.LabelFrame(self, text="Choice for the selected rows", padding=6)
        ed.pack(fill="x", pady=6)
        self.sel_source = tk.StringVar(value="auto")
        self.sel_asset = tk.StringVar()
        for i, s in enumerate(CHOICES):
            ttk.Radiobutton(ed, text={"stj": "STJ", "beamng": "BeamNG", "skip": "leave out"}.get(s, s),
                            variable=self.sel_source, value=s).grid(row=0, column=i, padx=4)
        ttk.Button(ed, text="Set", width=8, command=self.set_choice).grid(row=0, column=4, padx=(12, 4))
        ttk.Label(ed, text="BeamNG asset").grid(row=0, column=5, padx=(16, 2))
        self.asset_box = ttk.Entry(ed, textvariable=self.sel_asset, width=34)
        self.asset_box.grid(row=0, column=6)
        self.sel_yaw, self.sel_scale, self.sel_dz = tk.StringVar(value="0"), tk.StringVar(value="1"), tk.StringVar(value="0")
        adj = ttk.Frame(ed)
        adj.grid(row=1, column=0, columnspan=7, sticky="w", pady=(6, 0))
        for i, (label, var) in enumerate((("Turn (deg)", self.sel_yaw), ("Scale", self.sel_scale), ("Height (m)", self.sel_dz))):
            ttk.Label(adj, text=label).grid(row=0, column=i * 2, padx=(8 if i else 0, 2))
            ttk.Entry(adj, textvariable=var, width=7).grid(row=0, column=i * 2 + 1)
            var.trace_add("write", lambda *_: self._draw_preview())
        self.sel_asset.trace_add("write", lambda *_: self._draw_preview())
        self.sel_source.trace_add("write", lambda *_: self._draw_preview())
        ttk.Label(adj, text="Blue: the STJ asset. Orange: the BeamNG asset, with the turn, scale and height above.").grid(
            row=0, column=6, padx=12)
        gr = ttk.Frame(ed)
        gr.grid(row=3, column=0, columnspan=7, sticky="w", pady=(6, 0))
        self.sel_ground, self.sel_fric = tk.StringVar(value="auto"), tk.StringVar(value="stj")
        ttk.Label(gr, text="Ground types tab: BeamNG ground").pack(side="left")
        self.ground_box = ttk.Combobox(gr, textvariable=self.sel_ground, values=["auto"], width=16)
        self.ground_box.pack(side="left", padx=4)
        ttk.Label(gr, text="friction (stj, vanilla or a factor over dry asphalt)").pack(side="left", padx=(8, 2))
        ttk.Entry(gr, textvariable=self.sel_fric, width=8).pack(side="left")
        ttk.Button(gr, text="Set ground", command=self.set_ground).pack(side="left", padx=8)
        self.preview = tk.Canvas(ed, width=520, height=270, bg="#f4f4f4", highlightthickness=1, highlightbackground="#aaa")
        self.preview.grid(row=2, column=0, columnspan=7, pady=(6, 0), sticky="w")
        self._vanilla_pts = {}
        self._catalog_n = 0
        self.assets = {"p": [], "t": []}
        self.proto_info = {}

        bottom = ttk.Frame(self)
        bottom.pack(fill="x")
        self.convert_btn = ttk.Button(bottom, text="Convert", command=self.convert)
        self.convert_btn.pack(side="left")
        self.busy = ttk.Progressbar(bottom, mode="indeterminate", length=140)
        self.busy.pack(side="right", padx=6)
        self.launch_btn = ttk.Button(bottom, text="Start BeamNG on this map", command=self.launch)
        self.launch_btn.pack(side="left", padx=10)
        self.last_level = None
        self.install = tk.BooleanVar(value=False)
        ttk.Checkbutton(bottom, text="Install into BeamNG mods folder", variable=self.install).pack(side="left", padx=10)
        self.status = tk.StringVar(value="Open a track and press Scan.")
        ttk.Label(bottom, textvariable=self.status).pack(side="left", padx=10)
        self.log = tk.Text(self, height=7)
        self.log.pack(fill="x", pady=(6, 0))
        self.nb.bind("<<NotebookTabChanged>>", lambda _e: self._fill_assets())
        self.p_tree.bind("<<TreeviewSelect>>", lambda _e: (self._fill_assets(), self._load_fields()))

    def _table(self, title, cols):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text=title)
        tree = ttk.Treeview(f, columns=cols, show="headings", height=12, selectmode="extended")
        for c in cols:
            tree.heading(c, text=c, command=lambda c=c, tree=tree: self._sort_by(tree, c))
            tree.column(c, width=240 if c == "id" else 120, anchor="w")
        tree.tag_configure("changed", background="#ffe9a8")
        sb = ttk.Scrollbar(f, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        return tree

    def _auto_source(self, p):
        """What an 'auto' row will use, given the category choice above (the scan's own pick when that is auto too)."""
        from .convert.scenery import category
        c = self.cat_vars[category(p)].get() if hasattr(self, "cat_vars") else "auto"
        if c == "beamng":
            return "beamng"
        if c == "stj":
            return "stj" if p.get("has_stj_mesh") else "beamng"
        s = p.get("source") or "auto"
        return "beamng" if s == "vanilla" else s

    def _refresh_auto(self):
        """A category changed: the rows still on 'auto' show what they will now use."""
        for iid, info in self.proto_info.items():
            if self.protos.get(iid, {}).get("source", "auto") == "auto" and self.p_tree.exists(iid):
                self.p_tree.set(iid, "choice", f"auto ({self._auto_source(info)})")

    def _sort_by(self, tree, col):
        """Click a column header to sort by it (numbers high to low, text A to Z; click again to reverse)."""
        rows = [(tree.set(i, col), i) for i in tree.get_children("")]
        try:
            keyed = [(float(v), i) for v, i in rows]
            rev = col in ("instances",)
        except ValueError:
            keyed = [(v.lower(), i) for v, i in rows]
            rev = False
        last = getattr(tree, "_sorted", None)
        if last == (col, rev):
            rev = not rev
        tree._sorted = (col, rev)
        for n, (_, i) in enumerate(sorted(keyed, key=lambda t: t[0], reverse=rev)):
            tree.move(i, "", n)

    # ── pickers ──
    def _pick_track(self):
        p = filedialog.askopenfilename(filetypes=[("STJ track", "*.json *.usda *.usdc *.usdz *.blend"), ("All", "*.*")])
        if p:
            self.track.set(p)

    def _pick_out(self):
        p = filedialog.askdirectory()
        if p:
            self.out.set(p)

    def _pick_beamng(self):
        p = filedialog.askdirectory()
        if p:
            self.beamng.set(p)

    # ── work in a thread, results back on the Tk thread ──
    def _export_options(self):
        return ExportOptions(level_name=self.name.get().strip(), beamng_path=self.beamng.get().strip() or None)

    def _log(self, msg):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    @staticmethod
    def _track_path(p, holder):
        if p.lower().endswith(".blend"):
            from .blend_input import export_blend
            tmp = tempfile.mkdtemp(prefix="stj_blend_")
            holder.append(tmp)
            return str(export_blend(p, tmp))
        return p

    def _work(self, fn, done):
        self.busy.start(12)
        def run():
            try:
                self.q.put(("ok", done, fn()))
            except Exception as e:  # shown in the window
                self.q.put(("err", done, e))
        threading.Thread(target=run, daemon=True).start()

    def _progress(self, msg):
        self.q.put(("msg", None, msg))

    def _poll(self):
        try:
            while True:
                kind, done, val = self.q.get_nowait()
                if kind == "msg":
                    self.status.set(str(val))
                    continue
                self.busy.stop()
                self.root.bell()
                self.scan_btn.state(["!disabled"])
                self.cache_btn.state(["!disabled"])
                self.convert_btn.state(["!disabled"])
                if kind == "err":
                    self.status.set("Failed")
                    self._log(f"error: {val}")
                    messagebox.showerror("stj2beamng", str(val))
                else:
                    done(val)
        except queue.Empty:
            pass
        self.root.after(150, self._poll)

    # ── scan ──
    def scan(self):
        if not self.track.get().strip():
            return self._pick_track()
        self.status.set("Scanning (converts once, 20 to 60 s)...")
        self.scan_btn.state(["disabled"])
        track, opts = self.track.get().strip(), self._export_options()      # Tk variables are read on the Tk thread

        def fn():
            holder = []
            try:
                return chooser.scan(self._track_path(track, holder), opts, self._progress)
            finally:
                for t in holder:
                    shutil.rmtree(t, ignore_errors=True)
        self._work(fn, self._scanned)

    def _scanned(self, data):
        self.scan_data = data
        self.protos = {p["id"]: {"source": "auto", "shape": "", "yaw": 0.0, "scale": 1.0, "dz": 0.0} for p in data["prototypes"]}
        self.proto_info = {p["id"]: p for p in data["prototypes"]}
        self.layers = {l["id"]: {"source": "auto", "family": ""} for l in data["terrain_layers"]}
        if not self.name.get().strip():
            self.name.set("".join(ch if ch.isalnum() else "_" for ch in data["track"].lower()))
        self.p_tree.delete(*self.p_tree.get_children())
        for p in sorted(data["prototypes"], key=lambda p: (str(p["class"] or ""), -(p["instances"] or 0), str(p["id"]))):
            self.p_tree.insert("", "end", iid=p["id"], values=(
                p["id"], p["class"], p["instances"], "yes" if p["has_stj_mesh"] else "no", f"auto ({self._auto_source(p)})", p["shape"] or "", "0", "1", "0"))
        self.t_tree.delete(*self.t_tree.get_children())
        for l in data["terrain_layers"]:
            self.t_tree.insert("", "end", iid=l["id"], values=(l["id"], l["surface"], "auto", ""))
        self.surfaces = {x["id"]: {"groundmodel": "auto", "friction": "stj"} for x in data.get("surfaces", [])}
        self.s_tree.delete(*self.s_tree.get_children())
        for x in data.get("surfaces", []):
            f = x.get("stj_friction_factor")
            self.s_tree.insert("", "end", iid=x["id"], values=(x["id"], x.get("class") or "", "" if f is None else f"{f:.2f}",
                                                                f"auto ({x['groundmodel']})", "stj"))
        self.ground_box["values"] = ["auto"] + chooser.ground_types(self.beamng.get().strip() or None)
        v = data["vanilla"]
        cat_names = sorted(v["trees"] + v["rocks"] + v["props"])
        self._catalog_n = len(cat_names)
        self.assets = {"p": cat_names + v.get("installed", []), "t": v["terrain_families"]}
        self._fill_filters()
        self._fill_assets()
        self.status.set(f"{len(data['prototypes'])} prototypes, {len(data['terrain_layers'])} terrain layers")

    # ── choices ──
    def _active_tree(self):
        return (self.p_tree, self.t_tree, self.s_tree)[self.nb.index(self.nb.select())]

    def _fill_assets(self):
        self._filter_assets()

    def _pick_from_list(self, _e=None):
        sel = self.alist.curselection()
        if sel:
            self.sel_asset.set(self.alist.get(sel[0]))
            self.sel_source.set("beamng")

    def _filter_assets(self, *_):
        """The side list: every BeamNG asset that matches the search words, the kind and the level."""
        proto = self._active_tree() is self.p_tree
        allv = self.assets["p" if proto else "t"]
        words = self.search.get().lower().split()
        kind, level = self.flt_kind.get(), self.flt_level.get()
        if proto and (kind != "all kinds" or level != "all levels"):
            allv = [a for a in allv if "/" in a and (kind == "all kinds" or self._kind_of(a) == kind)
                    and (level == "all levels" or self._level_of(a) == level)]
        hit = [a for a in allv if all(w in a.lower() for w in words)]
        self.alist.delete(0, "end")
        for a in hit[:3000]:
            self.alist.insert("end", a)
        self.count_lbl.configure(text=f"{len(hit)} match" + ("" if len(hit) == 1 else "es") + (" (first 3000 shown)" if len(hit) > 3000 else ""))

    @staticmethod
    def _kind_of(path):
        parts = path.lower().split("/")
        return parts[parts.index("shapes") + 1] if "shapes" in parts and parts.index("shapes") + 2 < len(parts) else "other"

    @staticmethod
    def _level_of(path):
        parts = path.split("/")
        return parts[2] if len(parts) > 2 and parts[1].lower() == "levels" else "common"

    def _fill_filters(self):
        paths = [a for a in self.assets["p"] if "/" in a]
        self.kind_box["values"] = ["all kinds"] + sorted({self._kind_of(a) for a in paths})
        self.level_box["values"] = ["all levels"] + sorted({self._level_of(a) for a in paths}, key=str.lower)

    def scan_beamng(self):
        """Read the shape list of the BeamNG install once and keep it in a local cache (see beamng/asset_cache.py)."""
        path = self.beamng.get().strip()
        if not path:
            return self._pick_beamng()
        from .beamng import asset_cache
        self.cache_btn.state(["disabled"])

        def fn():
            data = asset_cache.scan_install(path, self._progress)
            asset_cache.save(data)
            return data

        def done(data):
            self.cache_btn.state(["!disabled"])
            self.assets["p"] = self.assets["p"][: self._catalog_n] + data["shapes"]
            self._fill_filters()
            self._fill_assets()
            self.status.set(f"{len(data['shapes'])} BeamNG shapes found and saved to the local cache")
        self._work(fn, done)

    def set_choice(self):
        if not self.scan_data:
            return
        tree = self._active_tree()
        if tree is self.s_tree:
            return self.set_ground()
        src, asset = self.sel_source.get(), self.sel_asset.get().strip()
        for iid in tree.selection():
            if tree is self.p_tree:
                yaw, scale, dz = self._adjust()
                self.protos[iid] = {"source": src, "shape": asset if src == "beamng" else "", "yaw": yaw, "scale": scale, "dz": dz}
                tree.set(iid, "choice", src)
                tree.set(iid, "turn", f"{yaw:g}")
                tree.set(iid, "scale", f"{scale:g}")
                tree.set(iid, "dz", f"{dz:g}")
                if src == "beamng":
                    tree.set(iid, "BeamNG asset", asset)
                changed = src != "auto" or yaw != 0.0 or scale != 1.0 or dz != 0.0
                tree.item(iid, tags=("changed",) if changed else ())
            elif src != "skip":
                self.layers[iid] = {"source": src, "family": asset if src == "beamng" else ""}
                tree.set(iid, "choice", src)
                tree.set(iid, "BeamNG family", asset if src == "beamng" else "")
                tree.item(iid, tags=("changed",) if src != "auto" else ())

    def set_ground(self):
        """Ground types tab: the BeamNG ground type and friction chosen for the selected STJ surfaces."""
        g, f = self.sel_ground.get().strip() or "auto", self.sel_fric.get().strip().replace(",", ".") or "stj"
        if f.lower() not in ("stj", "vanilla"):
            try:
                f = float(f)
            except ValueError:
                return messagebox.showinfo("stj2beamng", "Friction: stj, vanilla or a number (1.0 = dry asphalt).")
        for iid in self.s_tree.selection():
            self.surfaces[iid] = {"groundmodel": g, "friction": f}
            self.s_tree.set(iid, "BeamNG ground", g if g != "auto" else "auto")
            self.s_tree.set(iid, "friction", str(f))
            self.s_tree.item(iid, tags=("changed",) if g != "auto" or f != "stj" else ())

    # ── turn / scale / height and the preview ──
    def _adjust(self):
        def num(var, default):
            try:
                return float(var.get().replace(",", "."))
            except ValueError:
                return default
        return num(self.sel_yaw, 0.0), num(self.sel_scale, 1.0) or 1.0, num(self.sel_dz, 0.0)

    def _load_fields(self):
        """Show the stored turn / scale / height of the selected prototype and its preview."""
        sel = self.p_tree.selection()
        if len(sel) == 1 and sel[0] in self.protos:
            p = self.protos[sel[0]]
            self.sel_yaw.set(f"{p.get('yaw', 0.0):g}")
            self.sel_scale.set(f"{p.get('scale', 1.0):g}")
            self.sel_dz.set(f"{p.get('dz', 0.0):g}")
        self._draw_preview()

    def _vanilla_points(self, name):
        if name not in self._vanilla_pts:
            try:
                self._vanilla_pts[name] = chooser.vanilla_outline(self.beamng.get().strip() or None, name)
            except Exception:       # a shape the reader cannot parse: no preview
                self._vanilla_pts[name] = None
        return self._vanilla_pts[name]

    def _draw_preview(self):
        cv = self.preview
        cv.delete("all")
        sel = self.p_tree.selection() if hasattr(self, "p_tree") else ()
        if len(sel) != 1 or sel[0] not in self.proto_info:
            cv.create_text(260, 135, text="Select one scenery prototype to compare its assets.", fill="#666")
            return
        info = self.proto_info[sel[0]]
        stj = [tuple(p) for p in (info.get("outline") or [])]
        name = self.sel_asset.get().strip() if self.sel_source.get() == "beamng" else ""
        if not name and info.get("source") == "beamng" and self.sel_source.get() in ("auto", "beamng"):
            name = info.get("shape") or ""
        van = []
        if name:
            pts = self._vanilla_points(name)
            if pts is None:
                cv.create_text(260, 262, text=f"no preview for {name} (set the BeamNG.drive folder above)", fill="#a33")
            else:
                yaw, scale, dz = self._adjust()
                a = math.radians((info.get("auto_yaw") or 0.0) + yaw)
                k = (info.get("auto_scale") or 1.0) * scale
                c, s = math.cos(a), math.sin(a)
                van = [((c * x - s * y) * k, (s * x + c * y) * k, z * k + dz) for x, y, z in pts]
        allp = stj + van
        if not allp:
            cv.create_text(260, 135, text="nothing to draw for this prototype", fill="#666")
            return
        ext = max(max(abs(p[0]) for p in allp), max(abs(p[1]) for p in allp), max(p[2] for p in allp), 0.5) * 1.15
        zmin = min(0.0, min(p[2] for p in allp))
        box, top = 240, 18
        for ox, title, side in ((10, "Top view (x right, y up)", False), (270, "Side view (x right, z up)", True)):
            cv.create_rectangle(ox, top, ox + box, top + box, outline="#ccc")
            cv.create_text(ox + box / 2, 2, text=title, fill="#666", font=("TkDefaultFont", 8), anchor="n")
            span = max(ext, -zmin) * 2 if side else ext * 2
            sc = box / span

            def px(p, ox=ox, side=side, sc=sc):
                if side:
                    return ox + box / 2 + p[0] * sc, top + box - 12 - (p[2] - zmin) * sc
                return ox + box / 2 + p[0] * sc, top + box / 2 - p[1] * sc
            if side:
                gy = top + box - 12 + zmin * sc
                cv.create_line(ox, gy, ox + box, gy, fill="#8a8")
            else:
                cv.create_line(ox, top + box / 2, ox + box, top + box / 2, fill="#ddd")
                cv.create_line(ox + box / 2, top, ox + box / 2, top + box, fill="#ddd")
                cv.create_text(ox + box - 8, top + box / 2 - 8, text="+x", fill="#888", font=("TkDefaultFont", 8))
                cv.create_text(ox + box / 2 + 10, top + 8, text="+y", fill="#888", font=("TkDefaultFont", 8))
            m = 1.0 / sc * 60                      # about 60 px in metres, rounded to 1 / 2 / 5 x 10^n
            e10 = 10 ** math.floor(math.log10(m))
            step = next(k * e10 for k in (1, 2, 5, 10) if k * e10 >= m * 0.7)
            bx, by = ox + 8, top + box - 6
            cv.create_line(bx, by, bx + step * sc, by, fill="#333", width=2)
            cv.create_line(bx, by - 4, bx, by + 4, fill="#333")
            cv.create_line(bx + step * sc, by - 4, bx + step * sc, by + 4, fill="#333")
            cv.create_text(bx + step * sc + 6, by, text=f"{step:g} m", anchor="w", fill="#333", font=("TkDefaultFont", 8))
            if side:       # height ruler on the left edge
                k = 1
                while k * step <= (span - 12 / sc) + zmin:
                    y = top + box - 12 - (k * step - zmin) * sc
                    cv.create_line(ox, y, ox + 6, y, fill="#555")
                    cv.create_text(ox + 9, y, text=f"{k * step:g}", anchor="w", fill="#555", font=("TkDefaultFont", 7))
                    k += 1
            for pts, col in ((stj, "#2a5fd0"), (van, "#e07010")):
                for p in pts:
                    x, y = px(p)
                    cv.create_rectangle(x, y, x + 1.5, y + 1.5, outline=col, fill=col)

    # ── convert ──
    def launch(self):
        """Install the last converted mod into BeamNG's mods folder and start the game on that level."""
        if not self.last_level:
            return messagebox.showinfo("stj2beamng", "Convert a track first.")
        beamng = self.beamng.get().strip()
        if not beamng:
            return messagebox.showinfo("stj2beamng", "Set the BeamNG.drive folder at the top first.")
        name, zip_path = self.last_level
        try:
            from .beamng.launch import launch_level
            from .convert.pipeline import install_mod
            if zip_path:
                self._log(f"installed into {install_mod(zip_path)}")
            else:
                return messagebox.showinfo("stj2beamng", "No mod zip was written. Tick 'Install into BeamNG mods folder' and convert again.")
            launch_level(beamng, name)
            self.status.set(f"BeamNG.drive started on {name}")
        except Exception as e:
            messagebox.showerror("stj2beamng", str(e))

    def convert(self):
        if not self.track.get().strip():
            return self._pick_track()
        opts = chooser.options_from(self._export_options(), {c: v.get() for c, v in self.cat_vars.items()}, self.protos, self.layers, self.surfaces)
        if self.install.get():          # installing into this machine's BeamNG: a zip is needed even for non-redistributable tracks
            opts = replace(opts, zip_non_redistributable=True)
        out, track = self.out.get().strip(), self.track.get().strip()
        self.status.set("Converting...")
        self.convert_btn.state(["disabled"])

        def fn():
            from .convert.pipeline import convert
            holder = []
            try:
                return convert(self._track_path(track, holder), out, opts, self._progress)
            finally:
                for t in holder:
                    shutil.rmtree(t, ignore_errors=True)

        def done(res):
            self.last_level = (Path(res.level_dir).name, res.zip_path)
            self.status.set(f"Done: {res.zip_path or res.level_dir}")
            messagebox.showinfo("stj2beamng", f"Conversion finished.\n\n{res.zip_path or res.level_dir}")
            if self.install.get() and res.zip_path:
                from .convert.pipeline import install_mod
                self._log(f"installed into {install_mod(res.zip_path)}")
            self._log(res.report.summary())
        self._work(fn, done)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = tk.Tk()
    root.title("STJ to BeamNG")
    root.geometry("1380x760")
    App(root, argv[0] if argv else "")
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
