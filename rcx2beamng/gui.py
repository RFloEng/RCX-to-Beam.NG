"""The desktop window (Tkinter)."""
import json
import queue
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import beamng_install, pipeline
from .game import GameError, cache_root, open_game

TEXTURE_CHOICES = [('The game\'s own', 'original'), ('Upscaled from the game\'s', 'upscaled'),
                   ('BeamNG ground textures', 'beamng')]
CHECK_ON, CHECK_OFF = '☑', '☐'


class App:
    def __init__(self, root):
        self.root = root
        self.game = None
        self.stages = {}
        self.checked = set()
        self.queue = queue.Queue()
        self.busy = False
        self.stop = threading.Event()
        saved = self._load()

        self.game_path = tk.StringVar(value=saved.get('game', ''))
        self.beamng = tk.StringVar(value=saved.get('beamng') or beamng_install.find_install())
        self.mods = tk.StringVar(value=saved.get('mods') or beamng_install.find_mods_folder())
        self.arcade = tk.BooleanVar(value=False)
        self.make_original = tk.BooleanVar(value=saved.get('make_original', True))
        self.make_enhanced = tk.BooleanVar(value=saved.get('make_enhanced', False))
        self.textures = tk.StringVar(value=saved.get('textures', TEXTURE_CHOICES[1][0]))
        self.upscale = tk.StringVar(value=saved.get('upscale', '2'))
        self.esrgan = tk.StringVar(value=saved.get('esrgan', ''))
        self.relief = tk.BooleanVar(value=saved.get('relief', True))
        self.trees = tk.BooleanVar(value=saved.get('trees', True))
        self.vegetation = tk.StringVar(value=saved.get('vegetation', 'medium'))
        self.grass = tk.BooleanVar(value=saved.get('grass', True))
        self.shrubs = tk.BooleanVar(value=saved.get('shrubs', True))
        self.more_trees = tk.BooleanVar(value=saved.get('more_trees', True))
        self.remove_shadows = tk.BooleanVar(value=saved.get('remove_shadows', False))

        root.title('RCX to BeamNG')
        root.minsize(860, 640)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self._build_paths()
        self._build_middle()
        self._build_bottom()
        self._sync()
        self.root.after(100, self._poll)
        if self.game_path.get() and Path(self.game_path.get()).exists():
            self.root.after(200, self.load_game)

    # ── layout ──
    def _build_paths(self):
        f = ttk.LabelFrame(self.root, text='Folders', padding=8)
        f.grid(row=0, column=0, sticky='ew', padx=10, pady=(10, 4))
        f.columnconfigure(1, weight=1)

        def row(i, label, var, buttons):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky='w', padx=(0, 8), pady=2)
            ttk.Entry(f, textvariable=var).grid(row=i, column=1, sticky='ew', pady=2)
            box = ttk.Frame(f)
            box.grid(row=i, column=2, sticky='w', padx=(6, 0))
            for text, cmd in buttons:
                ttk.Button(box, text=text, command=cmd).pack(side='left', padx=2)

        row(0, 'Game (1999 or Xtreme)', self.game_path,
            [('ISO...', self.pick_iso), ('Folder...', self.pick_folder), ('Load stages', self.load_game)])
        row(1, 'BeamNG.drive', self.beamng, [('Browse...', lambda: self._pick_dir(self.beamng))])
        row(2, 'Put the mods in', self.mods, [('Browse...', lambda: self._pick_dir(self.mods))])

    def _build_middle(self):
        mid = ttk.Frame(self.root)
        mid.grid(row=1, column=0, sticky='nsew', padx=10, pady=4)
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(0, weight=1)

        s = ttk.LabelFrame(mid, text='Stages (click to tick)', padding=8)
        s.grid(row=0, column=0, sticky='nsew', padx=(0, 6))
        s.columnconfigure(0, weight=1)
        s.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(s, show='tree', selectmode='none')
        self.tree.grid(row=0, column=0, sticky='nsew')
        bar = ttk.Scrollbar(s, command=self.tree.yview)
        bar.grid(row=0, column=1, sticky='ns')
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.bind('<ButtonRelease-1>', self.on_click)
        b = ttk.Frame(s)
        b.grid(row=1, column=0, sticky='w', pady=(6, 0))
        ttk.Button(b, text='All', command=lambda: self.tick_all(True)).pack(side='left')
        ttk.Button(b, text='None', command=lambda: self.tick_all(False)).pack(side='left', padx=4)
        ttk.Checkbutton(b, text='show arcade layouts', variable=self.arcade, command=self.fill).pack(side='left', padx=8)

        o = ttk.LabelFrame(mid, text='What to make', padding=8)
        o.grid(row=0, column=1, sticky='ns')
        ttk.Checkbutton(o, text='"As in the game" without painted shadows',
                        variable=self.remove_shadows).pack(side='bottom', anchor='w', pady=(10, 0))
        ttk.Label(o, text='The enhanced version never has them.').pack(side='bottom', anchor='w')
        ttk.Checkbutton(o, text='As in the game', variable=self.make_original, command=self._sync).pack(anchor='w')
        ttk.Checkbutton(o, text='Enhanced version', variable=self.make_enhanced, command=self._sync).pack(anchor='w')
        e = self.enhance = ttk.Frame(o, padding=(18, 6, 0, 0))
        e.pack(anchor='w', fill='x')

        def label(text):
            ttk.Label(e, text=text, font=('Segoe UI', 9, 'bold')).pack(anchor='w', pady=(8, 2))

        label('Textures')
        c = ttk.Combobox(e, textvariable=self.textures, values=[t for t, _ in TEXTURE_CHOICES], state='readonly',
                         width=30)
        c.pack(anchor='w')
        c.bind('<<ComboboxSelected>>', lambda _e: self._sync())
        u = ttk.Frame(e)
        u.pack(anchor='w', pady=3)
        ttk.Label(u, text='Upscale').pack(side='left')
        self.upscale_box = ttk.Combobox(u, textvariable=self.upscale, values=['2', '4'], state='readonly', width=3)
        self.upscale_box.pack(side='left', padx=4)
        self.relief_box = ttk.Checkbutton(u, text='ground relief', variable=self.relief)
        self.relief_box.pack(side='left')
        ttk.Label(e, text='Real-ESRGAN program (optional, AI upscaling)').pack(anchor='w')
        r = ttk.Frame(e)
        r.pack(anchor='w', fill='x')
        self.esrgan_entry = ttk.Entry(r, textvariable=self.esrgan, width=26)
        self.esrgan_entry.pack(side='left')
        self.esrgan_button = ttk.Button(r, text='...', width=3, command=self.pick_esrgan)
        self.esrgan_button.pack(side='left', padx=3)

        label('Trees')
        ttk.Checkbutton(e, text='Replace RCX trees with BeamNG trees', variable=self.trees).pack(anchor='w')

        label('Extra vegetation')
        v = ttk.Frame(e)
        v.pack(anchor='w')
        ttk.Label(v, text='Amount').pack(side='left')
        a = ttk.Combobox(v, textvariable=self.vegetation, values=list(pipeline.VEGETATION), state='readonly', width=9)
        a.pack(side='left', padx=4)
        a.bind('<<ComboboxSelected>>', lambda _e: self._sync())
        self.plant_boxes = [ttk.Checkbutton(e, text=t, variable=var) for t, var in
                            (('grass', self.grass), ('shrubs', self.shrubs), ('trees', self.more_trees))]
        for box in self.plant_boxes:
            box.pack(anchor='w')

    def _build_bottom(self):
        f = ttk.Frame(self.root)
        f.grid(row=2, column=0, sticky='nsew', padx=10, pady=(4, 10))
        f.columnconfigure(0, weight=1)
        self.log = tk.Text(f, height=9, state='disabled', wrap='word', font=('Consolas', 9))
        self.log.grid(row=0, column=0, columnspan=3, sticky='ew')
        self.progress = ttk.Progressbar(f)
        self.progress.grid(row=1, column=0, sticky='ew', pady=(6, 0))
        self.stop_button = ttk.Button(f, text='Stop after this one', command=self.stop.set, state='disabled')
        self.stop_button.grid(row=1, column=1, padx=6, pady=(6, 0))
        self.go = ttk.Button(f, text='Convert', command=self.convert)
        self.go.grid(row=1, column=2, pady=(6, 0))

    def _sync(self):
        """Grey out what the current choices do not use."""
        on = self.make_enhanced.get()

        def walk(w):
            for child in w.winfo_children():
                if isinstance(child, (ttk.Checkbutton, ttk.Button, ttk.Entry, ttk.Combobox)):
                    if isinstance(child, ttk.Combobox):
                        child.configure(state='readonly' if on else 'disabled')
                    else:
                        child.configure(state='normal' if on else 'disabled')
                walk(child)
        walk(self.enhance)
        if on:
            up = dict(TEXTURE_CHOICES).get(self.textures.get()) == 'upscaled'
            self.upscale_box.configure(state='readonly' if up else 'disabled')
            for w in (self.relief_box, self.esrgan_entry, self.esrgan_button):
                w.configure(state='normal' if up else 'disabled')
            for w in self.plant_boxes:
                w.configure(state='normal' if self.vegetation.get() != 'none' else 'disabled')

    # ── actions ──
    def pick_iso(self):
        p = filedialog.askopenfilename(title='Disc image of the game', filetypes=[('Disc image', '*.iso *.bin *.img'),
                                                                                  ('All files', '*.*')])
        if p:
            self.game_path.set(p)
            self.load_game()

    def pick_folder(self):
        p = filedialog.askdirectory(title='Folder that holds FILES and RAL.EXE')
        if p:
            self.game_path.set(p)
            self.load_game()

    def pick_esrgan(self):
        p = filedialog.askopenfilename(title='realesrgan-ncnn-vulkan.exe', filetypes=[('Program', '*.exe')])
        if p:
            self.esrgan.set(p)

    def _pick_dir(self, var):
        p = filedialog.askdirectory(initialdir=var.get() or None)
        if p:
            var.set(p)

    def load_game(self):
        if self.busy:
            return
        path = self.game_path.get().strip().strip('"')
        self._start(lambda: self.queue.put(('game', open_game(path, say=self.say))), 'reading the game')

    def fill(self):
        self.tree.delete(*self.tree.get_children())
        self.stages = {}
        if not self.game:
            return
        for s in self.game.stages(arcade=self.arcade.get()):
            group = 'rally:' + s['rally']
            if not self.tree.exists(group):
                self.tree.insert('', 'end', group, text='', open=True)
            self.stages[s['id']] = s
            self.tree.insert(group, 'end', s['id'], text='')
        self.checked &= set(self.stages)
        self._labels()

    def _labels(self):
        for group in self.tree.get_children():
            kids = self.tree.get_children(group)
            mark = CHECK_ON if all(k in self.checked for k in kids) else CHECK_OFF
            self.tree.item(group, text='%s  %s' % (mark, group[6:]))
            for k in kids:
                s = self.stages[k]
                self.tree.item(k, text='%s  %02d  %s' % (CHECK_ON if k in self.checked else CHECK_OFF,
                                                        s['number'], s['name']))

    def on_click(self, event):
        if self.tree.identify_element(event.x, event.y).endswith('indicator'):
            return                                              # the open / close arrow
        item = self.tree.identify_row(event.y)
        if not item:
            return
        kids = self.tree.get_children(item) or (item,)
        if all(k in self.checked for k in kids):
            self.checked -= set(kids)
        else:
            self.checked |= set(kids)
        self._labels()

    def tick_all(self, on):
        self.checked = set(self.stages) if on else set()
        self._labels()

    def settings(self, enhanced):
        beamng = self.beamng.get().strip()
        if not enhanced:
            return pipeline.Settings(beamng_path=beamng, remove_shadows=self.remove_shadows.get())
        textures = dict(TEXTURE_CHOICES)[self.textures.get()]
        return pipeline.Settings(
            textures=textures, upscale=int(self.upscale.get()), relief=self.relief.get(),
            esrgan=self.esrgan.get().strip().strip('"') if textures == 'upscaled' else '',
            trees='beamng' if self.trees.get() else 'original', vegetation=self.vegetation.get(),
            grass=self.grass.get(), shrubs=self.shrubs.get(), more_trees=self.more_trees.get(), beamng_path=beamng,
            remove_shadows=self.remove_shadows.get())

    def convert(self):
        if self.busy:
            return
        chosen = [self.stages[k] for k in self.stages if k in self.checked]
        versions = [e for e, var in ((False, self.make_original), (True, self.make_enhanced)) if var.get()]
        problem = None
        if not self.game:
            problem = 'Load the game first.'
        elif not chosen:
            problem = 'Tick at least one stage.'
        elif not versions:
            problem = 'Tick "As in the game", "Enhanced version", or both.'
        elif not self.mods.get().strip():
            problem = 'Choose the folder for the mods.'
        elif True in versions and self.game.year == 2001:
            problem = 'Xtreme (2001) stages can only be made as in the game for now: untick Enhanced version.'
        elif True in versions:
            s = self.settings(True)
            if not s.enhanced:
                problem = 'The enhanced version has no improvement switched on.'
            elif s.needs_beamng and not beamng_install.is_install(s.beamng_path):
                problem = 'Choose the BeamNG.drive folder: these improvements use its trees or textures.'
            elif s.esrgan and not Path(s.esrgan).is_file():
                problem = 'The Real-ESRGAN program was not found.'
        if problem:
            messagebox.showwarning('RCX to BeamNG', problem)
            return
        self._save()
        jobs = [(st, self.settings(e)) for st in chosen for e in versions]
        mods = self.mods.get().strip()
        game = self.game
        self.stop.clear()
        self.progress.configure(maximum=len(jobs), value=0)

        def work():
            done = failed = 0
            for stage, settings in jobs:
                if self.stop.is_set():
                    self.say('stopped')
                    break
                self.say('== %s (%s)' % (stage['name'], 'enhanced' if settings.enhanced else 'as in the game'))
                try:
                    r = pipeline.convert_stage(game, stage, settings, mods, say=lambda m: self.say('   ' + m))
                    for n in r.notes:
                        self.say('   * ' + n)
                    self.say('   written: %s' % r.zip_path)
                    done += 1
                except Exception as e:                  # one bad stage must not stop the rest
                    failed += 1
                    self.say('   FAILED: %s' % e)
                    if not isinstance(e, GameError):
                        self.say(traceback.format_exc())
                self.queue.put(('step', done + failed))
            self.say('finished: %d mods written, %d failed. Restart BeamNG.drive (or reload mods) to see them.'
                     % (done, failed))

        self._start(work, None)

    # ── plumbing ──
    def _start(self, work, message):
        self.busy = True
        self.go.configure(state='disabled')
        self.stop_button.configure(state='normal')
        if message:
            self.say(message)

        def run():
            try:
                work()
            except GameError as e:
                self.queue.put(('error', str(e)))
            except Exception as e:
                self.say(traceback.format_exc())
                self.queue.put(('error', str(e)))
            finally:
                self.queue.put(('idle', None))
        threading.Thread(target=run, daemon=True).start()

    def say(self, message):
        self.queue.put(('log', message))

    def _poll(self):
        try:
            while True:
                kind, value = self.queue.get_nowait()
                if kind == 'log':
                    self.log.configure(state='normal')
                    self.log.insert('end', value + '\n')
                    self.log.see('end')
                    self.log.configure(state='disabled')
                elif kind == 'game':
                    self.game = value
                    self.fill()
                    self._save()
                    self.say('%d stages found' % len(self.stages))
                elif kind == 'step':
                    self.progress.configure(value=value)
                elif kind == 'error':
                    messagebox.showerror('RCX to BeamNG', value)
                elif kind == 'idle':
                    self.busy = False
                    self.go.configure(state='normal')
                    self.stop_button.configure(state='disabled')
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    _KEYS = ('beamng', 'mods', 'make_original', 'make_enhanced', 'textures', 'upscale', 'esrgan', 'relief', 'trees',
             'vegetation', 'grass', 'shrubs', 'more_trees', 'remove_shadows')

    def _load(self):
        try:
            return json.loads((cache_root() / 'settings.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def _save(self):
        data = {k: getattr(self, k).get() for k in self._KEYS}
        data['game'] = self.game_path.get()
        try:
            cache_root().mkdir(parents=True, exist_ok=True)
            (cache_root() / 'settings.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
        except OSError:
            pass


def run():
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0
