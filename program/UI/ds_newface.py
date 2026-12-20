# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""New dataset › Find a person (logic in Data/facefind.py): 1 pick the person's face in a reference picture (more
pictures make it surer), 2 scan a folder and its subfolders, 3 the suggestion: pictures with a face alike enough are
ticked, a click changes one, the slider moves the line. The page's own name, repeats and "Make the dataset" card
then copies the ticked pictures into a new dataset (dsflow.create(pictures=…)) and opens Gather › Setup as usual."""
from __future__ import annotations
__version__ = "1.221226b"  # LoRA Studio version, see version.py

import html
from pathlib import Path

from nicegui import run, ui

import facefind as FF
from widgets import note, pic_url, stream

SHOW_KEPT = 800              # pictures drawn at once (the rest are counted)
SHOW_LEFT = 300

TOGGLE_JS = """
window.ffTog = function(el){
  var c = el.closest('.ds-cell'); if (!c) return;
  c.classList.toggle('ds-off');
  lsSend('ds_box', 'fftog|' + c.dataset.p);
};
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


class FaceFinder:
    def __init__(self, page):
        self.page = page                                 # pg_datasets.Datasets: its name / repeats / tree card
        self.refs: list[dict] = []
        self.pics: list = []                             # scanned picture paths
        self.rows: list[dict] = []                       # facefind.score(...)
        self.flip: set[str] = set()                      # pictures changed by hand
        self.folder = ""
        self.busy = False

    # ------------------------------------------------------------------ what is chosen
    def suggested(self, r) -> bool:
        return r["score"] is not None and r["score"] >= self.line.value

    def kept(self, r) -> bool:
        return self.suggested(r) != (r["path"] in self.flip)

    def chosen(self) -> list[str]:
        return [r["path"] for r in self.rows if self.kept(r)]

    # ------------------------------------------------------------------ build
    def build(self):
        ui.add_head_html("<script>" + TOGGLE_JS + "</script>")
        with ui.card().props("flat bordered").classes("ls-card grow basis-3/5 gap-2") as self.card:
            ui.label("Find a person in many pictures").classes("text-lg font-semibold")
            note("Pick the person's face in a reference picture, then scan a folder with its subfolders. Pictures "
                 "with a face alike enough are suggested; you decide. The chosen pictures are copied into the new "
                 "dataset, the folder you scan stays as it is.")
            self.warn = ui.markdown("")

            ui.label("1 · The person").classes("font-semibold mt-2")
            with ui.row().classes("w-full items-end no-wrap gap-2"):
                self.ref_in = ui.input("Reference picture", placeholder="~/Pictures/…/her.jpg") \
                    .props("outlined dense").classes("grow")
                self.ref_btn = ui.button("Load", on_click=self.load_ref).props("unelevated dense no-caps color=primary")
            self.ref_in.on("keydown.enter", self.load_ref)
            note("Two to four pictures from other angles, light or years make the suggestion surer: load them one "
                 "after the other.")
            self.cands = ui.row().classes("w-full gap-3 items-end")
            self.chosen_row = ui.row().classes("w-full gap-3 items-end")

            ui.label("2 · Where to look").classes("font-semibold mt-2")
            with ui.row().classes("w-full items-end no-wrap gap-2"):
                self.dir_in = ui.input("Folder to scan", placeholder="~/Pictures/…") \
                    .props("outlined dense").classes("grow")
                self.sub = ui.switch("Subfolders too", value=True)
            with ui.row().classes("items-center gap-2"):
                self.scan_btn = ui.button("Scan", on_click=self.scan).props("unelevated dense no-caps color=primary")
                self.stop_btn = ui.button("Stop", on_click=lambda: FF.STATE.update(stop=True)) \
                    .props("flat dense no-caps color=negative")
                self.stop_btn.set_visibility(False)
            self.progress = note("")

            with ui.column().classes("w-full gap-2") as self.res:
                ui.label("3 · The suggestion").classes("font-semibold mt-2")
                with ui.row().classes("w-full items-center no-wrap gap-3"):
                    ui.label("Looser").classes("text-xs")
                    self.line = ui.slider(min=0.25, max=0.70, step=0.01, value=FF.THRESHOLD).classes("grow")
                    ui.label("Stricter").classes("text-xs")
                    self.line_lbl = ui.label("").classes("font-mono text-sm w-10")
                self.line.on("change", lambda: self.draw_grid())
                self.line.on_value_change(lambda: self.line_lbl.set_text(f"{self.line.value:.2f}"))
                note("The number under each picture says how alike its closest face is (1 = the same picture). The "
                     "same person usually scores 0.45 or more, other people below 0.3. The small round picture is "
                     "the face that was compared. Click a picture to change it by hand.")
                with ui.row().classes("items-center gap-2"):
                    self.count = ui.label("").classes("font-semibold")
                    ui.button("Undo my clicks", on_click=self.reset).props("flat dense no-caps")
                self.grid = ui.html("", sanitize=False).classes("w-full")
            self.res.set_visibility(False)
        self.line_lbl.text = f"{self.line.value:.2f}"
        self.draw_refs()
        return self.card

    # ------------------------------------------------------------------ 1 the person
    def check(self) -> bool:
        if not FF.has_runtime():
            self.warn.content = "⚠ " + FF.missing_text()
            return False
        self.warn.content = ""
        return True

    async def load_ref(self):
        if not self.check():
            return
        p = Path((self.ref_in.value or "").strip().strip("'\"").removeprefix("file://")).expanduser()
        if not p.is_file():
            ui.notify(f"{p} is not a picture file", type="warning")
            return
        self.ref_btn.props("loading")
        try:
            if not FF.models_present():
                await stream(FF.download(), lambda t: self.progress.set_text(t))
            faces = await run.io_bound(FF.reference_faces, str(p))
        except Exception as e:                           # noqa: BLE001
            ui.notify(f"Could not read the faces: {e}", type="negative", multi_line=True)
            return
        finally:
            self.ref_btn.props(remove="loading")
        self.progress.set_text("")
        self.cands.clear()
        if not faces:
            ui.notify("No face found in that picture (or every face is very small).", type="warning")
            return
        if len(faces) == 1:
            return self.add_ref(faces[0])
        with self.cands:
            ui.label(f"{len(faces)} faces in {p.name}: click the person you want").classes("w-full text-sm font-semibold")
            for f in faces:
                with ui.column().classes("items-center gap-0 cursor-pointer").on("click", lambda f=f: self.add_ref(f)):
                    ui.image(pic_url(f["crop"], 160)).classes("w-24 h-24 rounded-lg")
                    ui.label(f"{f['size']} px").classes("text-xs ls-note")

    def add_ref(self, face):
        self.refs.append(face)
        self.cands.clear()
        self.ref_in.value = ""
        self.draw_refs()
        self.rescore()

    def remove_ref(self, i):
        self.refs.pop(i)
        self.draw_refs()
        self.rescore()

    def draw_refs(self):
        self.chosen_row.clear()
        with self.chosen_row:
            ui.label("Chosen:" if self.refs else "No face chosen yet.").classes("text-sm font-semibold")
            for i, r in enumerate(self.refs):
                with ui.column().classes("items-center gap-0"):
                    ui.image(pic_url(r["crop"], 160)).classes("w-20 h-20 rounded-lg")
                    with ui.row().classes("items-center gap-0 no-wrap"):
                        ui.label(Path(r["path"]).name).classes("text-xs w-20 truncate")
                        ui.button(icon="close", on_click=lambda i=i: self.remove_ref(i)) \
                            .props("flat dense round size=xs").tooltip("Take this face out")

    # ------------------------------------------------------------------ 2 scan
    async def scan(self):
        if self.busy or not self.check():
            return
        if not self.refs:
            ui.notify("Pick the person's face first (1).", type="warning")
            return
        folder = (self.dir_in.value or "").strip().strip("'\"").removeprefix("file://")
        if not Path(folder).expanduser().is_dir():
            ui.notify(f"{folder or 'That'} is not a folder", type="warning")
            return
        if folder != self.folder:
            await run.io_bound(FF.clear_crops)
            self.flip.clear()
        self.folder = folder
        self.busy = True
        self.scan_btn.props("loading")
        self.stop_btn.set_visibility(True)
        try:
            self.pics = await stream(FF.scan(folder, bool(self.sub.value)), lambda t: self.progress.set_text(t)) or []
            if self.pics and not FF.STATE["stop"]:
                self.progress.set_text(f"✔ Scan done: {len(self.pics)} pictures.")
        except Exception as e:                           # noqa: BLE001
            ui.notify(f"The scan stopped: {e}", type="negative", multi_line=True)
        finally:
            self.busy = False
            self.scan_btn.props(remove="loading")
            self.stop_btn.set_visibility(False)
        self.rescore()

    def rescore(self):
        if not self.pics:
            return
        self.rows = FF.score(self.pics, self.refs)
        self.draw_grid()

    # ------------------------------------------------------------------ 3 suggestion
    def toggle(self, path: str):
        self.flip ^= {path}
        self.draw_count()

    def reset(self):
        self.flip.clear()
        self.draw_grid()

    def draw_count(self):
        n = len(self.chosen())
        noface = sum(r["score"] is None for r in self.rows)
        self.count.text = (f"{n} of {len(self.rows)} pictures chosen" + (f" · {len(self.flip)} by hand" if self.flip else "")
                           + (f" · {noface} without a face" if noface else ""))
        self.page.draw_tree()

    def cell(self, r, base: Path) -> str:
        p = r["path"]
        try:
            where = str(Path(p).parent.relative_to(base))
        except ValueError:
            where = ""
        sc = "no face" if r["score"] is None else f"{r['score']:.2f}"
        why = sc + (f" · {r['faces']} faces" if r["faces"] > 1 else "") + ("" if where in ("", ".") else f" · {where}/")
        face = f'<img class="ff-face" src="{pic_url(r["crop"], 96)}" alt="">' if r.get("crop") else ""
        return (f'<div class="ds-cell ff-cell{"" if self.kept(r) else " ds-off"}" data-p="{esc(p)}">'
                f'<button class="ds-img ff-img" onclick="ffTog(this)" title="Click to change">'
                f'<img src="{pic_url(p, 300)}" loading="lazy" alt="">{face}</button>'
                f'<div class="ds-name">{esc(Path(p).name)}</div><div class="ds-why">{esc(why)}</div></div>')

    def draw_grid(self):
        self.res.set_visibility(bool(self.rows))
        if not self.rows:
            return
        base = Path(self.folder).expanduser()
        kept = [r for r in self.rows if self.kept(r)]
        left = [r for r in self.rows if not self.kept(r) and r["score"] is not None]
        parts = [f'<p class="ls-note"><b>Chosen ({len(kept)})</b></p>',
                 '<div class="ds-grid">' + "".join(self.cell(r, base) for r in kept[:SHOW_KEPT]) + "</div>"]
        if len(kept) > SHOW_KEPT:
            parts.append(f'<p class="ls-note">… and {len(kept) - SHOW_KEPT} more chosen.</p>')
        parts += [f'<p class="ls-note"><b>Left out ({len(left)})</b>: the closest first; a picture of the person '
                  'that scores low here usually has the face turned away, small or hidden.</p>',
                  '<div class="ds-grid">' + "".join(self.cell(r, base) for r in left[:SHOW_LEFT]) + "</div>"]
        if len(left) > SHOW_LEFT:
            parts.append(f'<p class="ls-note">… and {len(left) - SHOW_LEFT} more that are not alike.</p>')
        self.grid.content = "".join(parts)
        self.draw_count()

    def done(self):
        """After the dataset is made: an empty form, the models' memory freed."""
        self.refs, self.pics, self.rows, self.folder = [], [], [], ""
        self.flip.clear()
        self.dir_in.value = ""
        self.progress.set_text("")
        self.grid.content = ""
        self.res.set_visibility(False)
        self.draw_refs()
        FF.unload()
