# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The dataset page's steps, one builder per step (attach() registers them on the Datasets page). Each builder draws
the open step's controls into the page's box from the dataset as it is now; what a step does to the folder is in
dsflow.py, the HTML parts (grids, lists) come from datasets_ui."""
from __future__ import annotations
__version__ = "1.010127b"  # LoRA Studio version, see version.py

import json
import re
import time
from pathlib import Path

from nicegui import run, ui

import datacheck as DC
import datasets_ui as V
import detailscan as DSC
import dsflow as F
import dsworn
import dscaptions
import dsresize
import dssort
import features as FT
import sdgui as S
import sd_script
import sd_prepare
from widgets import CropPanel, PaintPanel, note, pic_url, stream


def attach(page):
    import ds_results
    import ds_review
    import ds_train
    for n, fn in ((2, step2), (3, step3), (4, step4), (5, step5), (6, step6), (7, step7), (8, step8),
                  (9, ds_train.step9), (10, ds_results.step10), (11, step11), (12, ds_review.step12)):
        page.steps[n] = (lambda fn=fn: fn(page))


def head(title: str, sub: str = ""):
    ui.label(title).classes("text-lg font-semibold")
    if sub:
        note(sub)


# --------------------------------------------------------------------------- 2 Setup
def save_setup(ds, types, purpose, wm, trig, words, worn, cls, caps) -> str:
    """Save Gather › Setup's choices; returns '' when it may go on, else what is missing."""
    m = F.meta(ds)
    if types:
        m["types"] = list(types)
    m.update(purpose=purpose or "character", wm_removed=bool(wm), trigger=(trig or ds).strip(),
             concept_words=(words or "").strip())
    m["caption_choice"] = caps or "auto"
    if DC.base_purpose(purpose or "character") == "character":
        m["class_word"] = re.sub(r"^(an?|the)\s+", "", (cls or "").strip(), flags=re.I)
    if purpose == "worn":
        m["worn_kind"] = worn or "jewelry"
    if not types:
        F.meta_save(ds, m)
        return "Pick at least one LoRA type, then press Continue again."
    if purpose in F.CONCEPT_KINDS and purpose != "worn" and not (words or "").strip():
        F.meta_save(ds, m)
        return ("Write the words for it in the field under Purpose (for example katana, sword), then press Continue "
                "again: the captions leave these words out, so the LoRA learns them.")
    m["steps"]["setup"] = {"at": time.strftime("%Y-%m-%d %H:%M")}
    F.meta_save(ds, m)
    return ""


def step2(page):
    ds = page.s["ds"]
    m = F.meta(ds)
    types = dict((v, lab) for lab, v in sd_script.shown_choices(keep=m["types"]))   # hidden types left out
    head("Set up the dataset")
    with ui.row().classes("w-full no-wrap items-start gap-4"):
        with ui.card().props("flat bordered").classes("ls-card grow basis-3/5 gap-2"):
            t = ui.select(types, value=[x for x in m["types"] if x in types], multiple=True,
                          label="LoRA types (one or more)").props("outlined dense use-chips").classes("w-full")
            note("Several types: sorting uses the strictest size, Prepare › Captions writes one caption set per caption style, "
                 "Train & review › Train one launch script per type.")
            caps = ui.radio(dict((v, lab) for lab, v in dscaptions.CAPTION_CHOICES), value=m.get("caption_choice") or "auto") \
                .props("inline dense")
            caps_l = note("Captions for Anima, FLUX and Chroma: these read both tags and sentences. Both: Prepare › Captions writes "
                          "a tag set and a sentence set, and Train & review › Train lets you pick which one a launch script trains on.")
            ui.label("Purpose").classes("ls-note mt-2")
            pu = ui.radio(dict((v, lab) for lab, v in F.PURPOSES), value=m["purpose"]).props("inline dense")
            words = ui.input(F.CONCEPT_ASK.get(m["purpose"], F.CONCEPT_ASK["object"]),
                             value=m.get("concept_words") or "").props("outlined dense").classes("w-full")
            worn = ui.radio(dict((v, lab) for lab, v in F.WORN_KINDS), value=m.get("worn_kind") or "jewelry") \
                .props("inline dense")
            wm = ui.checkbox("Watermarks are already removed (unticked: the detailed sort also looks for them and Prepare › Watermarks and size "
                             "offers a crop)", value=m["wm_removed"])
            trig = ui.input("Trigger word (first word of every caption)", value=m["trigger"] or ds) \
                .props("outlined dense").classes("w-full")
            cls = ui.input("Class word (sentence captions)", value=m.get("class_word", "person"), placeholder="person") \
                .props("outlined dense").classes("w-full")
            cls_l = note("For a character: what the trigger word is (person, woman, man, robot, cat …). Sentence "
                         "captions begin \"trigger, a class word, …\". Tag captions are not changed.")
            msg = ui.markdown("")

            def shown():
                p = pu.value or "character"
                words.set_visibility(p in F.CONCEPT_KINDS)
                words.props(f'label="{F.CONCEPT_ASK.get(p, F.CONCEPT_ASK["object"])}"')
                worn.set_visibility(p == "worn")
                ch = DC.base_purpose(p) == "character"
                cls.set_visibility(ch)
                cls_l.set_visibility(ch)
                both = any(dscaptions.can_both(x) for x in t.value or [])
                caps.set_visibility(both)
                caps_l.set_visibility(both)
                card_html, missing = V.setup_card(t.value or [], p)
                ready.content = card_html
                dl.set_visibility(missing)

            def go_on():
                import fixedfeat as FX
                FX.save(ds, fixed.rows())
                why = save_setup(ds, t.value or [], pu.value, wm.value, trig.value, words.value, worn.value, cls.value,
                                 caps.value)
                if why:
                    msg.content = why
                else:
                    page.go(step=3, tkey=(t.value or [""])[0])
            ui.button("Continue →", on_click=go_on).props("unelevated no-caps color=primary")
        with ui.column().classes("grow basis-2/5 gap-2"):
            ready = ui.html("", sanitize=False).classes("w-full")
            dlmsg = ui.markdown("")

            def download():
                import hfdownload
                dlmsg.content = hfdownload.start_background(t.value or [])
            dl = ui.button("⬇ Download the missing model files", on_click=download).props("outline dense no-caps")
            imgs = F.images(ds)
            strip = "".join(f'<img src="{V.thumb(p, 110)}" alt="">' for p in imgs[:24])
            ui.html(f'<div class="ls-card"><b>All {len(imgs)} pictures</b><div class="ds-strip">{strip}</div>'
                    + (f'<div class="ls-note">… {len(imgs) - 24} more</div>' if len(imgs) > 24 else "") + "</div>",
                    sanitize=False).classes("w-full")
    fixed = FixedCard(ds, lambda: trig.value or ds, lambda: cls.value)
    for w in (t, pu):
        w.on_value_change(lambda: shown())
    shown()


class FixedCard:
    """Gather › Setup: Fixed features (fixedfeat.py): your word, the wrong words the tagger or the LLM use, part of the
    trigger. LoRA Studio suggests none; Fill … from the tags lists the dataset's tags for you to tick."""

    def __init__(self, ds, trigger, cls):
        import fixedfeat as FX
        self.ds, self.trigger, self.cls = ds, trigger, cls
        self.items: list = []
        with ui.card().props("flat bordered").classes("ls-card w-full gap-2"):
            ui.label("Fixed features: what must stay right").classes("font-semibold")
            note("Features that belong to the subject (an outfit, an object, a colour, a style) or the gender, in your "
                 "own words; LoRA Studio suggests none. Each is part of the trigger: the word and its wrong words are "
                 "left out of every caption (tags and sentences), so the trigger word learns them. The WD tagger's and "
                 "the LLM's words for them are taken out when the captions are written (Prepare › Captions), the LLM is told not to "
                 "name them, and Prepare › Review lists captions that still do.")
            self.box = ui.column().classes("w-full gap-1")
            with ui.row().classes("items-center gap-2"):
                ui.button("＋ Add a feature", on_click=lambda: self.add("", "")).props("outline dense no-caps")
                ui.button("Save", on_click=self.save).props("flat dense no-caps")
            self.cls_note = note("")
            self.msg = ui.markdown("")
        for r in FX.rows(ds) or [{"word": "", "wrong": ""}]:
            self.add(r["word"], r["wrong"])
        self.draw_note()

    def add(self, word, wrong):
        with self.box:
            with ui.row().classes("w-full items-center gap-2 no-wrap") as row:
                w = ui.input("Your word", value=word, placeholder="orange visor").props("outlined dense").classes("w-64")
                x = ui.input("Wrong words the tagger or the LLM use", value=wrong, placeholder="goggles, visor") \
                    .props("outlined dense").classes("grow")
                ui.label("part of the trigger").classes("ls-chip warn flex-none")
                item = {"row": row, "w": w, "x": x}
                ui.button("from the tags…", on_click=lambda it=item: self.pick_tags(it)).props("flat dense no-caps")
                ui.button(icon="close", on_click=lambda it=item: self.remove(it)).props("flat dense round size=sm")
        self.items.append(item)

    def remove(self, it):
        it["row"].delete()
        self.items.remove(it)

    def rows(self) -> list[dict]:
        return [{"word": it["w"].value or "", "wrong": it["x"].value or ""} for it in self.items]

    def save(self):
        import fixedfeat as FX
        self.msg.content = FX.save(self.ds, self.rows())
        self.draw_note()

    def draw_note(self):
        import fixedfeat as FX
        cls = (self.cls() or "").strip()
        self.cls_note.text = (f"The gender is a fixed feature: the class word ({cls}) goes too, so sentence captions "
                              f"begin \"{self.trigger()}, …\".") if FX.drops_class(self.ds) and cls else ""

    def pick_tags(self, it):
        """The dataset's tags (from its captions), for you to tick the wrong words of this feature."""
        sets = dscaptions.caption_sets(self.ds)
        ext = next((x["ext"] for x in sets if x["style"] == "tags"), sets[0]["ext"] if sets else ".txt")
        counts, n = dscaptions.tag_counts(self.ds, ext, self.trigger())
        have = [t.strip().lower() for t in (it["x"].value or "").split(",") if t.strip()]
        with ui.dialog() as d, ui.card().classes("w-[44rem] max-w-[95vw] gap-2"):
            ui.label(f"Wrong words for “{it['w'].value or 'this feature'}”").classes("font-semibold")
            if not counts:
                note("No tags yet: write the captions in Prepare › Captions first, then come back.")
            else:
                note(f"The tags in the captions of {n} pictures, most used first. Tick the ones that name this feature "
                     "wrongly.")
            boxes = []
            with ui.row().classes("w-full gap-x-4 gap-y-0 max-h-[60vh] overflow-y-auto"):
                for tag_, k in counts[:150]:
                    boxes.append((tag_, ui.checkbox(f"{tag_} ({k})", value=tag_ in have).props("dense")))

            def use():
                picked = [t for t, b in boxes if b.value]
                keep = [t for t in have if t not in {x for x, _ in boxes}]
                it["x"].value = ", ".join(dict.fromkeys(keep + picked))
                d.close()
            with ui.row().classes("gap-2"):
                ui.button("Use the ticked", on_click=use).props("unelevated dense no-caps color=primary")
                ui.button("Cancel", on_click=d.close).props("flat dense no-caps")
        d.open()


# --------------------------------------------------------------------------- 3 Usable scan
def step3(page):
    ds = page.s["ds"]
    head("Scan for usable pictures (optional)")
    n_extra = len(F.extra_pictures(ds))
    extra = ui.checkbox((f"Also look at the {n_extra} picture{'s' if n_extra != 1 else ''} outside the repeat folder "
                         "(_reserve/, _extra/ and other folders)") if n_extra else
                        "Also look at pictures outside the repeat folder (there are none)",
                        value=F.include_extra(ds))
    extra.set_enabled(bool(n_extra) or F.include_extra(ds))
    note("Off: only the repeat folder (<N>_<dataset name>) is the dataset. On: the scan, the sort and the selection also "
         "see those pictures, and the ones you keep in Pick › Select join the repeat folder. It switches off again when a "
         "launch script is saved.")
    md = ui.html("", sanitize=False).classes("w-full")
    with ui.row().classes("items-center gap-2"):
        ui.button("Skip", on_click=lambda: page.go(step=4)).props("flat dense no-caps")
        scan_b = ui.button("Scan the pictures").props("unelevated dense no-caps color=primary")
        show = ui.toggle(["Not usable first", "All"], value="Not usable first").props("dense no-caps unelevated")
    g = ui.html("", sanitize=False).classes("w-full")
    with ui.row().classes("items-center gap-2"):
        move_b = ui.button("Move not usable to _reserve").props("outline dense no-caps")
        ui.button("Continue →", on_click=lambda: page.go(step=4)).props("unelevated dense no-caps color=primary")
    msg = ui.markdown("")

    def draw(sc=None):
        sc = sc or F._load(ds, "scan.json")
        if not sc:
            md.content = (f"<p><b>{len(F.candidates(ds))} pictures.</b> Size, sharpness, compression and broken files; "
                          "no AI, about a second per 10 pictures. Skip it when you know the pictures are fine.</p>")
            g.content = ""
            return
        md.content, g.content = V.s3_render(ds, sc, show.value)

    async def scan():
        md.content = "<p class='ls-note'>Scanning …</p>"
        sc = await run.io_bound(dssort.usable_scan, ds, F.meta(ds)["types"])
        draw(sc)

    def move():
        sc = F._load(ds, "scan.json")
        if not sc:
            msg.content = "Scan first."
            return
        main = {str(p) for p in F.images(ds)}
        bad = [p for p, e in sc["pics"].items() if e["bad"] and p in main and __import__("os").path.exists(p)]
        if not bad:
            msg.content = "Nothing to move (only pictures in the repeat folder are moved)."
            return
        n, err = dssort.move_to_reserve(ds, bad)
        msg.content = f"✔ {n} moved to _reserve/." + (f" {'; '.join(err[:3])}" if err else "")
        draw()

    def set_extra(e):
        F.set_include_extra(ds, e.value)
        draw()
        if e.value and F._load(ds, "scan.json"):
            msg.content = "Scan again to check the pictures from outside the repeat folder."
    scan_b.on_click(scan)
    move_b.on_click(move)
    show.on_value_change(lambda: draw())
    extra.on_value_change(set_extra)
    draw()


def checklist(page, step: int):
    """Prepare's checklist on top of its three tabs (dsflow.prepare_checklist): what is done, what needs a look."""
    box = ui.html(V.checklist_html(page.s["ds"], step), sanitize=False).classes("w-full")
    page.refresh_checklist = lambda: setattr(box, "content", V.checklist_html(page.s["ds"], step))


# --------------------------------------------------------------------------- 4 Sort
def step4(page):
    ds = page.s["ds"]
    m = F.meta(ds)
    ol = FT.have("ollama")
    head("Sort with the LLM" if ol else "Sort",
         "Pass 1 is quick (no AI): too blurry, too small for your LoRA types, duplicates. Pass 2 looks at each picture "
         "with the LLM model: one clear subject, framing, outfit, place, quality, watermarks and how much it shows of "
         "the subject. Pictures that hide the subject or show almost nothing of it are left out; a part with a feature "
         "(tail, horns, a tattoo) is kept as a detail shot. Pick › Select lets you overrule any of it with pins.")
    if not ol:
        note("Pass 2 · detailed (LLM missing): only the quick pass runs, so framing, outfits, places and watermarks "
             "are not known (Pick › Select then picks by quality only).")
    if ol and DC.base_purpose(m["purpose"]) == "character":
        ui.checkbox("Detailed scan (characters): after the sort, look at the dataset as a whole (framings, angles, "
                    "poses, expressions, outfits, places and light) and suggest pictures to add, upscale, sharpen or crop "
                    "in Pick › Select. About twice the time of the sort.", value=bool(m.get("detailed_scan")),
                    on_change=lambda e: DSC.set_enabled(ds, e.value))
    status = ui.label("").classes("ls-note")
    rough = rough_card(ds, lambda: sort(rough_n=rough.keep.value), lambda: sort(rough_n=rough.keep.value, only=True))
    box = ui.html(V.s4_html(ds), sanitize=False).classes("w-full")

    async def sort(rough_n=0, only=False):
        mm = F.meta(ds)
        if not mm["types"]:
            status.text = "Set the LoRA type first (Gather › Setup, Setup)."
            return
        url, model = sd_prepare.oc_settings()

        def lines():
            yield from dssort.sort_all(ds, url, model, int(rough_n or 0), only)
        await stream(lines(), lambda line: setattr(status, "text", line) if line else None)
        box.content = V.s4_html(ds)
        rough.draw()
        page.bar.content = V.bar_html(page.s)
        page.draw_menu()
    with ui.row().classes("items-center gap-2"):
        ui.button("Sort" if ol else "Sort (quick pass only)", on_click=sort).props("unelevated dense no-caps color=primary")
        ui.button("Stop", on_click=F.STOP.set).props("flat dense no-caps color=negative")
    ui.button("Continue to Select →", on_click=lambda: page.go(step=5)).props("unelevated no-caps color=primary")


class rough_card:
    """Pick › Sort, big datasets (more than dssort.ROUGH_FROM pictures): the rough sort first, without the LLM."""

    def __init__(self, ds, run_both, run_rough):
        self.ds = ds
        self.card = ui.card().props("flat bordered").classes("ls-card w-full gap-2")
        with self.card:
            self.title = ui.label("").classes("font-semibold")
            self.text = note("")
            with ui.row().classes("items-center gap-2") as self.ask:
                self.keep = ui.number("Keep", value=dssort.rough_target(ds), min=10, precision=0) \
                    .props("outlined dense").classes("w-28")
                ui.button("Rough sort, then the full sort", on_click=run_both) \
                    .props("unelevated dense no-caps color=primary")
                ui.button("Rough sort only", on_click=run_rough).props("outline dense no-caps")
            with ui.row().classes("items-center gap-2") as self.done:
                ui.button("Put them back", on_click=self.undo).props("outline dense no-caps")
            self.msg = note("")
        self.draw()

    def draw(self):
        info = dssort.rough_info(self.ds)
        n = len(F.candidates(self.ds))
        self.card.set_visibility(bool(info) or n > dssort.ROUGH_FROM)
        self.ask.set_visibility(not info)
        self.done.set_visibility(bool(info))
        if info:
            self.title.text = f"Rough sort: kept {info['kept']} of {info['from']} pictures ({info['at']})"
            self.text.text = (f"The other {len(info.get('moved') or [])} are in _reserve/. Put them back to sort all of "
                              "them (the full sort then asks the LLM about every picture).")
        else:
            self.title.text = f"A big dataset: {n} pictures"
            self.text.text = ("The full sort asks the LLM about every picture, which takes hours at this size. The rough "
                              "sort first keeps the best pictures by quality and variety without the LLM (sharp, big "
                              "enough, no duplicates, the picture tools' quality score, not many alike) and moves the "
                              "rest to _reserve/; your pins win. Keep: about twice what Select picks for this LoRA "
                              "type and purpose, so Select still has a choice.")

    def undo(self):
        self.msg.text = dssort.rough_undo(self.ds)
        self.draw()


# --------------------------------------------------------------------------- 5 Select
def step5(page):
    ds = page.s["ds"]
    head("Select the best pictures",
         "📌 Always keeps a picture whatever the rules say (a unique detail the sort missed); ⛔ Never leaves one out "
         "(useless content the sort kept). Your pins are saved at once and stay after a new sort.")
    n, rng, why = dssort.suggest_size(ds)
    mode0 = F.meta(ds).get("select_mode") or "safe"
    top = ui.column().classes("w-full gap-0")           # Pick the best (filled below, when draw() exists)
    with ui.row().classes("w-full no-wrap items-start gap-4"):
        with ui.card().props("flat bordered").classes("ls-card grow basis-0 gap-2"):
            ui.html(V.s5_suggest_html(ds, n, rng, why), sanitize=False)
            with ui.row().classes("items-center gap-2"):
                keep = ui.number("Keep", value=n, min=1, precision=0).props("outlined dense").classes("w-28")
                async def use_suggestion():
                    keep.set_value(dssort.suggest_size(ds)[0])
                    await draw()
                ui.button("Use the suggestion", on_click=use_suggestion).props("outline dense no-caps")
            mode = ui.radio({"safe": "Safe: the cleanest pictures first",
                             "varied": "Varied: more close-ups, angles, outfits and details"}, value=mode0)
        with ui.card().props("flat bordered").classes("ls-card grow basis-0"):
            mix = ui.html("", sanitize=False)
    r = DSC.result(ds)
    helpers = ui.expansion("Helpers: detailed scan suggestions, fill the gaps, your own pictures made with the LoRA") \
        .classes("w-full ls-card")
    if r and DSC.enabled(ds):
        with helpers, ui.card().props("flat bordered").classes("ls-card w-full gap-2"):
            dhtml = ui.html('<p class="ls-note">Loading the suggestions …</p>', sanitize=False)
            dpick = ui.select({i["id"]: i["label"] for i in r["items"]}, multiple=True,
                              label="Tick what to do (nothing happens until you press the button)") \
                .props("outlined dense use-chips").classes("w-full")
            dmsg = ui.label("").classes("ls-note")

            async def do_ticked():
                ids = list(dpick.value or [])
                await stream(DSC.apply(ds, ids), lambda line: setattr(dmsg, "text", line))
                rr = DSC.result(ds) or {}
                dhtml.content = await run.io_bound(V.detail_html, ds, rr)
                dpick.options = {i["id"]: i["label"] for i in rr.get("items") or []}
                dpick.value = []
                dpick.update()
                await draw()
            with ui.row().classes("items-center gap-2"):
                ui.button("Tick all suggestions", on_click=lambda: dpick.set_value(list(dpick.options))) \
                    .props("flat dense no-caps")
                ui.button("Do the ticked", on_click=do_ticked).props("unelevated dense no-caps color=primary")
                ui.button("Stop", on_click=F.STOP.set).props("flat dense no-caps color=negative")
        with helpers:
            import ds_gapfill
            ds_gapfill.card(ds, lambda: draw())
    import ds_gapfill
    with helpers:
        ds_gapfill.own_card(ds, lambda: draw())
    with ui.row().classes("items-center gap-2"):
        ui.button("Tick all", on_click=lambda: ui.run_javascript("dsTickAll(true)")).props("flat dense no-caps")
        ui.button("Untick all", on_click=lambda: ui.run_javascript("dsTickAll(false)")).props("flat dense no-caps")
    g = ui.html('<p class="ls-note">Loading the pictures …</p>', sanitize=False).classes("w-full").props('id="ds_s5"')
    msg = ui.markdown("")

    async def draw():
        """The grid and the mix are made in a thread: thumbnails of big pictures take seconds, and the page must keep
        its connection meanwhile."""
        mix.content, g.content = await run.io_bound(V.s5_grid, ds, keep.value)

    async def set_mode(e):
        mm = F.meta(ds)
        mm["select_mode"] = e.value
        F.meta_save(ds, mm)
        await draw()

    async def confirm():
        sel = await ui.run_javascript("Array.from(document.querySelectorAll('#ds_s5 .ds-cell input:checked'))"
                                      ".map(e => e.closest('.ds-cell').dataset.p)")
        if not sel:
            msg.content = "Nothing is ticked."
            return
        msg.content = await run.io_bound(dssort.apply_select, ds, sel)
        page.go(step=6)

    async def back():
        msg.content = f"✔ {(await run.io_bound(dssort.back_from_reserve, ds))[0]} pictures put back."
        await draw()
    mode.on_value_change(set_mode)
    keep.on("keydown.enter", draw)
    keep.on("blur", draw)
    with ui.row().classes("items-center gap-2"):
        ui.button("Confirm selection →", on_click=confirm).props("unelevated no-caps color=primary")
        ui.button("Move all back from _reserve", on_click=back).props("outline no-caps")

    with top:
        pick_card(page, ds, keep, draw)
        filter_card(page, ds, draw)

    async def first():
        await draw()
        if r and DSC.enabled(ds):
            dhtml.content = await run.io_bound(V.detail_html, ds, r)
    ui.timer(0, first, once=True)


def pick_card(page, ds, keep, draw):
    """Pick › Select, on top: Pick the best = the rough sort (big datasets), the sort and the detailed scan in one go
    (dssort.sort_all); the pictures below then show what it suggests. Scan and Sort keep their own tabs for doing it
    by hand."""
    m = F.meta(ds)
    ol = FT.have("ollama")
    rng = dssort.suggest_size(ds)[1]
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2").style("border-color:#4a3a1a;background:#1b1812"):
        ui.label("Pick for me").classes("ls-mh").style("margin:0;color:#f0a92a")
        n = len(F.candidates(ds))
        big = n > dssort.ROUGH_FROM and not dssort.rough_info(ds)
        note(f"Sorts the {n} pictures and suggests the best {rng} for this LoRA type "
             "and purpose: " + ("a quick rough pass first (a big dataset), then " if big else "") +
             ("the sort with the LLM (one clear subject, framing, outfit, place, quality, watermarks)" if ol else
              "the quick sort (the LLM is not installed: quality only)") + ". Your pins always win; nothing is moved "
             "until you press Confirm selection.")
        if ol and DC.base_purpose(m["purpose"]) == "character":
            ui.checkbox("Also the detailed scan (angles, poses, expressions, outfits; suggestions in Helpers). About "
                        "twice the time.", value=bool(m.get("detailed_scan")),
                        on_change=lambda e: DSC.set_enabled(ds, e.value)).props("dense")
        with ui.row().classes("items-center gap-2"):
            go_b = ui.button("Pick the best").props("unelevated no-caps color=primary")
            ui.button("Stop", on_click=F.STOP.set).props("flat dense no-caps color=negative")
            status = ui.label("").classes("ls-note")

    async def pick():
        if not F.meta(ds)["types"]:
            status.text = "Set the LoRA type first (Gather › Setup)."
            return
        url, model = sd_prepare.oc_settings()
        rough_n = dssort.rough_target(ds) if len(F.candidates(ds)) > dssort.ROUGH_FROM and not dssort.rough_info(ds) else 0
        go_b.disable()
        try:
            await stream(dssort.sort_all(ds, url, model, rough_n), lambda line: setattr(status, "text", line) if line else None)
        finally:
            go_b.enable()
        if not F.STOP.is_set():
            status.text = "✔ Sorted. The suggestion is ticked below: look it over, then Confirm selection."
        keep.set_value(dssort.suggest_size(ds)[0])
        await draw()
        page.bar.content = V.bar_html(page.s)
        page.draw_menu()
    go_b.on_click(pick)


def filter_card(page, ds, draw):
    """Pick › Select: set aside every picture showing something you never want here (dsfilter)."""
    import dsfilter
    ol = FT.have("ollama")
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2"):
        ui.label("Set aside pictures with …").classes("ls-mh").style("margin:0")
        note("Every picture showing what you tick goes to _reserve (pinned 📌 Always ones stay). Several people are "
             "counted by the LLM (the sort's answers are used where it has them); black and white is read from the "
             "picture itself, in seconds.")
        boxes = {}
        with ui.row().classes("items-center gap-4"):
            for k, (label, llm) in dsfilter.CHOICES.items():
                boxes[k] = ui.checkbox(label + ("" if ol or not llm else " (needs the LLM)"), value=False).props("dense")
                if llm and not ol:
                    boxes[k].disable()
        with ui.row().classes("items-center gap-2"):
            go_b = ui.button("Find and set aside").props("unelevated dense no-caps color=primary")
            ui.button("Stop", on_click=F.STOP.set).props("flat dense no-caps color=negative")
            back_b = ui.button("Put them back").props("outline dense no-caps")
            status = ui.label("").classes("ls-note")

    def show_back():
        i = dsfilter.info(ds)
        back_b.set_visibility(bool(i.get("moved")))
        if i.get("moved"):
            back_b.text = f"Put back the {len(i['moved'])} set aside here"
    show_back()

    async def find():
        url, model = sd_prepare.oc_settings()
        go_b.disable()
        try:
            await stream(dsfilter.run(ds, [k for k, b in boxes.items() if b.value], url, model),
                         lambda line: setattr(status, "text", line) if line else None)
        finally:
            go_b.enable()
        show_back()
        await draw()
        page.bar.content = V.bar_html(page.s)
        page.draw_menu()

    async def back():
        status.text = await run.io_bound(dsfilter.undo, ds)
        show_back()
        await draw()
    go_b.on_click(find)
    back_b.on_click(back)


# --------------------------------------------------------------------------- 6 Watermarks and size
def step6(page):
    import sd_prepare as SP
    ds = page.s["ds"]
    head("Watermarks and size")
    checklist(page, 6)
    saved = (F._load(ds, "resize.json", {}) or {}).get("max_side")
    with ui.expansion("Watermarks", value=True).classes("w-full ls-card"):
        note("Pictures where the sort found marks added on top of the picture (watermarks, site names, logo stamps, "
             "signatures, date stamps): remove them (your ComfyUI inpaint workflow while ComfyUI runs, else the "
             "picture tools), crop them off, set the picture aside, or keep it "
             "(it may be learned). Text that belongs to the scene (signs, shirts) is left alone.")
        wm_sum = ui.markdown("")
        wm_html = ui.html("", sanitize=False).classes("w-full").props('id="wm_html"')
        wm_msg = ui.label("").classes("ls-note")
        with ui.card().props("flat bordered").classes("ls-card w-full gap-2") as tool:
            tool_title = ui.label("").classes("font-semibold")
            with ui.column().classes("w-full") as paint_col:
                note("Paint over the mark with the brush (a little over its edges is fine). Your ComfyUI inpaint "
                     "workflow (or the picture tools) fills in what is under it; the rest of the picture stays as it is.")
                paint = PaintPanel()
            with ui.column().classes("w-full max-w-2xl") as crop_col:
                note("Move the edges until the mark is outside; the shaded part is cut off.")
                tool_rp = {"rp": ""}

                def wm_crop_change(l, t, r, b, aspect):
                    return SP.wm_crop_show(ds, tool_rp["rp"], l * 100, r * 100, t * 100, b * 100, aspect)
                wm_crop = CropPanel(wm_crop_change)
            with ui.row().classes("items-center gap-2"):
                paint_go = ui.button("Remove what I painted").props("unelevated dense no-caps color=primary")
                crop_go = ui.button("Use this crop").props("unelevated dense no-caps color=primary")
                ui.button("Close", on_click=lambda: tool.set_visibility(False)).props("flat dense no-caps")
            tool_msg = ui.label("").classes("ls-note")
        tool.set_visibility(False)

    async def wm_draw():
        wm_sum.content, wm_html.content = await run.io_bound(SP.wm_render, ds)

    def open_tool(v):
        act, _, rp = v.partition("|")
        if act not in ("paint", "crop") or not rp:
            return
        tool_rp["rp"] = rp
        src, box = SP.wm_tool_info(ds, rp)
        tool.set_visibility(True)
        tool_title.text = ("Paint over the mark: " if act == "paint" else "Crop it yourself: ") + rp
        paint_col.set_visibility(act == "paint")
        crop_col.set_visibility(act == "crop")
        paint_go.set_visibility(act == "paint")
        crop_go.set_visibility(act == "crop")
        tool_msg.text = ""
        if act == "paint":
            paint.show(pic_url(src, 1600))
        else:
            wm_crop.set(box, dsresize.crop_preview(str(src), box))

    async def do_paint():
        a = await paint.mask()
        tool_msg.text = f"⏳ {(await run.io_bound(SP._filler)).capitalize()} fills in what you painted …"
        msg = await run.io_bound(SP.wm_paint_mask, ds, tool_rp["rp"], a)
        wm_msg.text = msg
        if msg.startswith("✔"):
            tool.set_visibility(False)
        await wm_draw()

    async def do_crop():
        l, t, r, b = wm_crop.box()
        msg = SP.wm_crop_apply(ds, tool_rp["rp"], l * 100, r * 100, t * 100, b * 100, wm_crop.aspect.value)[0]
        wm_msg.text = msg
        if msg.startswith("✔"):
            tool.set_visibility(False)
        await wm_draw()
    paint_go.on_click(do_paint)
    crop_go.on_click(do_crop)

    async def wm_apply(only_pending: bool):
        choices = "" if only_pending else json.dumps(await ui.run_javascript(
            "var o = {}; document.querySelectorAll('#wm_html .wm-row').forEach(function(r){ "
            "var s = r.querySelector('.wm-opt.sel'); if (s) o[r.dataset.p] = s.dataset.c; }); return o;") or {})
        await stream(SP.wm_apply_live(ds, choices, only_pending=only_pending), lambda line: setattr(wm_msg, "text", line))
        await wm_draw()
        draw()
    page.on_wm_tool = open_tool

    sm = ui.html("", sanitize=False).classes("w-full")
    with ui.row().classes("items-center gap-2"):
        ms = ui.number("Longest side at most (px)", value=int(saved or F.default_max_side(F.meta(ds)["types"])),
                       min=256, precision=0).props("outlined dense").classes("w-56")
        ui.button("Put the originals back", on_click=lambda: (setattr(msg, "content", dsresize.restore_originals(ds)), draw())) \
            .props("outline dense no-caps")
    with ui.row().classes("w-full no-wrap items-start gap-4"):
        with ui.column().classes("grow basis-3/5 min-w-0 gap-1"):
            note("Size, per picture: what will happen to each picture; change it in the Do column, or click a picture "
                 "to crop it yourself.")
            table = ui.html("", sanitize=False).classes("w-full")
        with ui.card().props("flat bordered").classes("ls-card grow basis-2/5 gap-2") as crop_card:
            cname = ui.label("").classes("font-semibold")
            cur = {"rel": ""}

            def crop_change(l, t, r, b, aspect):
                p = F.root(ds) / cur["rel"]
                from PIL import Image, ImageOps
                with Image.open(p) as im:
                    w, h = ImageOps.exif_transpose(im).size
                bx = dsresize.fit_box(w, h, l, t, r, b, aspect)
                return dsresize.crop_preview(str(p), bx), f"result {int((bx[2] - bx[0]) * w)}×{int((bx[3] - bx[1]) * h)}"
            crop = CropPanel(crop_change)

            def person():
                bx = dsresize.person_box(str(F.root(ds) / cur["rel"]), crop.aspect.value, run=True)
                if not bx:
                    crop.note.text = ("No person found (or the picture tools are not installed: Settings › Trainers "
                                      "and GPU).")
                    return
                crop.set(bx, dsresize.crop_preview(str(F.root(ds) / cur["rel"]), bx), "suggested: around the person")

            def use():
                p = F.root(ds) / cur["rel"]
                from PIL import Image, ImageOps
                with Image.open(p) as im:
                    w, h = ImageOps.exif_transpose(im).size
                over = dsresize.resize_overrides(ds)
                over[cur["rel"]] = {"mode": "crop", "box": dsresize.fit_box(w, h, *crop.box(), crop.aspect.value)}
                dsresize.resize_save_over(ds, over, int(ms.value or 1536))
                crop_card.set_visibility(False)
                draw()
            with ui.row().classes("gap-2"):
                ui.button("Reset", on_click=lambda: (crop.aspect.set_value("free"), crop.set([0, 0, 1, 1]),
                                                     crop.changed())).props("flat dense no-caps")
                ui.button("Around the person", on_click=person).props("outline dense no-caps")
                ui.button("Use this crop", on_click=use).props("unelevated dense no-caps color=primary")
        crop_card.set_visibility(False)
    msg = ui.markdown("")

    def draw():
        a, b, label = V.s6_html(ds, int(ms.value or 1536))
        sm.content, table.content = a, b
        go_b.text = label

    def pick(path):
        rel = str(Path(path).relative_to(F.root(ds)))
        cur["rel"] = rel
        o = dsresize.resize_overrides(ds).get(rel) or {}
        auto = None if o.get("box") else dsresize.person_box(str(F.root(ds) / rel))
        box = o.get("box") or auto or [0, 0, 1, 1]
        crop_card.set_visibility(True)
        cname.text = "Crop " + Path(rel).name
        crop.set(box, dsresize.crop_preview(str(F.root(ds) / rel), box), "suggested: around the person" if auto else "")

    def rmode(arg):
        rel, _, mode = arg.rpartition("|")
        over = dsresize.resize_overrides(ds)
        if mode in ("scale", "none", "upscale"):
            over.pop(rel, None)
        elif mode == "keep":
            over[rel] = {"mode": mode}
        elif mode == "crop":
            return pick(str(F.root(ds) / rel))
        dsresize.resize_save_over(ds, over, int(ms.value or 1536))
        draw()

    async def resize():
        r = await stream(dsresize.apply_resize_steps(ds, int(ms.value or 1536)), lambda line: setattr(msg, "content", line))
        msg.content = r or ""
        page.go(step=7)
    page.on_pick = pick
    page.on_rmode = rmode
    ms.on("keydown.enter", lambda: draw())
    ms.on("blur", lambda: draw())
    with ui.row().classes("items-center gap-2"):
        ui.button("Recommended for the undecided", on_click=lambda: wm_apply(True)).props("outline dense no-caps")
        ui.button("Apply the watermark choices", on_click=lambda: wm_apply(False)).props("outline dense no-caps")
        ui.button("Watermarks are done", on_click=lambda: (setattr(msg, "content", dsresize.wm_done(ds)),
                                                           setattr(page.bar, "content", V.bar_html(page.s)))) \
            .props("outline dense no-caps")
        go_b = ui.button("Resize →", on_click=resize).props("unelevated no-caps color=primary")
    ui.timer(0, wm_draw, once=True)
    draw()


# --------------------------------------------------------------------------- 7 Captions
LEAVE_LABEL = {"character": "Never describe (always part of the person)",
               "style": "Never describe (the style itself: the trigger word learns it)",
               "object": "Never describe (the object itself: the trigger word learns it)",
               "worn": "Never describe (the item's own look: the trigger word learns it)",
               "action": "Never describe (the pose or action itself: the trigger word learns it)",
               "concept": "Never describe (the effect itself: the trigger word learns it)"}

def leave_default(ds) -> str:
    m = F.meta(ds)
    if m.get("leave_out") is not None:
        return m["leave_out"]
    CAP = S.CAP
    if CAP is None:
        return ""
    words = m.get("concept_words") or ""
    if m["purpose"] in F.CONCEPT_KINDS and words:
        return words
    return CAP.STYLE_LEAVE_OUT if m["purpose"] == "style" else CAP.DEFAULT_LEAVE_OUT


def lean_row(ds, tkey, label: str = "", after=None):
    """One LoRA type's 'look of the result': the choice and what it adds (Prepare › Captions, and Train & review › Train for its type)."""
    import lean as L
    with ui.row().classes("w-full items-center gap-3 no-wrap"):
        if label:
            ui.label(label).classes("w-40 shrink-0 font-semibold")
        sel = ui.select(L.choices(tkey), value=L.lean_of(ds, tkey), label="The result should look like") \
            .props("outlined dense").classes("w-64 shrink-0")
        ex = ui.markdown(L.explain(ds, tkey)).classes("ls-note grow")

    def changed(e):
        if not e.value:
            return
        L.set_lean(ds, tkey, e.value)
        ex.content = L.explain(ds, tkey)
        if after:
            after()
    sel.on_value_change(changed)
    return sel, ex


def look_card(ds, types):
    """Prepare › Captions: the kind of the pictures (the LLM) and, per LoRA type, what the result should look like."""
    import lean as L
    labels = F.type_labels()
    url0, model0 = sd_prepare.oc_settings()
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2"):
        ui.label("The look of the result").classes("font-semibold")
        note("Captions say what is in a picture, not what kind of picture it is, so a LoRA made from photos ties the "
             "photo look to the trigger word, and on a drawing model (Illustrious, NoobAI, Pony, Anima) that look "
             "fights the model. So training adds words for the kind of the pictures behind every caption (the "
             "caption files stay as they are), and the choice below decides where they go in the test and sample "
             "pictures: your character in the model's own style puts them in the negative prompt, Photo in the "
             "prompt. Use the same words when you make pictures with the LoRA.")
        kinds = ui.markdown("**Kinds of pictures:** " + L.summary_text(L.summary(ds)))
        rows = []

        def redraw():
            kinds.content = "**Kinds of pictures:** " + L.summary_text(L.summary(ds))
            for t, ex in rows:
                ex.content = L.explain(ds, t)
        for t in types:
            rows.append((t, lean_row(ds, t, labels.get(t, t))[1]))
        prog = ui.markdown("")

        async def check(everything=False):
            await stream(L.check_run(ds, url0, model0, everything), lambda line: setattr(prog, "content", line))
            if not prog.is_deleted:                      # the step was left while it ran: nothing to redraw
                redraw()
        with ui.row().classes("items-center gap-2"):
            b1 = ui.button("Check picture kinds", on_click=lambda: check(False)).props("outline dense no-caps")
            b2 = ui.button("Check them all again", on_click=lambda: check(True)).props("flat dense no-caps")
            ui.button("Stop", on_click=F.STOP.set).props("flat dense no-caps color=negative")
        if not FT.have("ollama") or not model0:
            b1.disable()
            b2.disable()
            note("The kinds come from the LLM (Settings › AI helpers); without it nothing is added.")


def step7(page):
    import sd_prepare as SP
    ds = page.s["ds"]
    m = F.meta(ds)
    purpose = m["purpose"]
    if S.CAP is not None:
        S.CAP.PURPOSE.update(value=purpose, words=m.get("concept_words") or "")
        dscaptions.tell_fixed(ds)
    tkey = page.s.get("tkey") if page.s.get("tkey") in m["types"] else (m["types"] or [""])[0]
    url0, model0 = sd_prepare.oc_settings()
    head("Tag every picture",
         "Tags (Illustrious, Pony, SDXL anime, Anima) are written by the WD tagger (run by sd-scripts; the first time it "
         "downloads about 1.2 GB). Only general tags: no character names, so the trigger word stands for them; the Never "
         "describe list applies as usual. Sentences (FLUX, Qwen-Image, Z-Image, …) are written by "
         "the LLM.")
    checklist(page, 7)
    if not FT.have("ollama"):
        note("The LLM is not installed: tag sets work, sentence captions do not. Write those yourself in Prepare › Review (click "
             f"a picture), or put .txt files next to the pictures. The LLM: {FT.ollama_guide()}, then Settings › Start "
             "and network.")
    ui.html(V.s7_rec_html(purpose), sanitize=False).classes("w-full")
    if m["types"]:
        look_card(ds, m["types"])
    sets_html = ui.html(V.s7_sets_html(ds), sanitize=False).classes("w-full")
    with ui.expansion("Caption settings: trigger word, never describe, length, detail, try on 3 pictures").classes("w-full ls-card"):
        note("The LLM model (Settings › AI helpers) looks at every picture and writes a caption that starts with the "
             "trigger word. For a person, captions describe what changes (clothes, pose, place, light, framing) and leave "
             "out what is always that person, so the trigger word learns it. Try on 3 pictures writes nothing.")
        with ui.row().classes("w-full no-wrap gap-2"):
            trig = ui.input("Trigger word (first word of every caption)", value=m["trigger"] or ds) \
                .props("outlined dense").classes("w-64")
            leave = ui.input(LEAVE_LABEL.get(purpose, LEAVE_LABEL["character"]), value=leave_default(ds)) \
                .props("outlined dense").classes("grow")
        rec_md, style0, length0, detail0 = SP.oc_recommend(tkey, purpose)
        with ui.row().classes("w-full items-end gap-4"):
            style = ui.toggle({"sentences": "Sentences", "tags": "Tags"}, value=style0).props("dense no-caps unelevated")
            with ui.column().classes("gap-0 grow"):
                ui.label("Length (1 very short … 5 very long)").classes("ls-note")
                length = ui.slider(min=1, max=5, step=1, value=length0).props("label markers")
            with ui.column().classes("gap-0 grow"):
                ui.label("Detail (1 basic … 4 everything)").classes("ls-note")
                detail = ui.slider(min=1, max=4, step=1, value=detail0).props("label markers")
        rec = ui.markdown(rec_md)
        ex = ui.html("", sanitize=False).classes("w-full").props('id="oc_ex"')

        def example():
            ex.content = SP.oc_example(style.value, length.value, detail.value, trig.value, tkey)

        def recommended():
            md, s_, l_, d_ = SP.oc_recommend(tkey, purpose)
            rec.content = md
            style.value, length.value, detail.value = s_, l_, d_
            example()
        with ui.row().classes("items-center gap-2"):
            hints = ui.checkbox("Give the old tags to the model as hints (they can be wrong)")
            ui.button("Use recommended", on_click=recommended).props("flat dense no-caps")
            prev_b = ui.button("Try on 3 pictures").props("outline dense no-caps")
            ui.button("Undo last change", on_click=lambda: setattr(out, "content", SP.rv_undo())).props("flat dense no-caps")
        for w in (style, length, detail, trig):
            w.on_value_change(lambda: example())
        example()
    out = ui.markdown("")

    def keep_leave():
        mm = F.meta(ds)
        mm["leave_out"] = leave.value
        F.meta_save(ds, mm)

    async def preview():
        keep_leave()
        await stream(SP.oc_preview(ds, url0, model0, trig.value, leave.value, hints.value, style.value, length.value,
                                   detail.value), lambda line: setattr(out, "content", line))
    prev_b.on_click(preview)

    async def write(only_missing=False):
        keep_leave()
        sets = dscaptions.caption_sets(ds)
        msg = ""

        def lines():
            nonlocal msg
            for st_ in sets:
                last = ""
                for line in dscaptions.write_set(ds, url0, model0, trig.value or ds, leave.value, st_["style"], length.value,
                                        detail.value, st_["ext"], only_missing=only_missing):
                    last = line
                    yield (msg + "\n\n" if msg else "") + line
                msg += ("\n\n" if msg else "") + last
            yield msg
        await stream(lines(), lambda line: setattr(out, "content", line))
        sets_html.content = V.s7_sets_html(ds)
        if is_char or worn:
            mv_draw()
        if worn:
            kind_msg.content = dsworn.worn_balance(ds)
    with ui.row().classes("items-center gap-2"):
        ui.button("Write the captions", on_click=lambda: write(False)).props("unelevated dense no-caps color=primary")
        ui.button("Only pictures without a caption", on_click=lambda: write(True)).props("outline dense no-caps")
        ui.button("Stop", on_click=lambda: (F.STOP.set(), sd_prepare.OC_STOP.update(flag=True))).props("flat dense no-caps color=negative")

    worn = purpose == "worn"
    is_char = DC.base_purpose(purpose) == "character"
    # ---- worn item: kinds and places
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2") as kind_card:
        ui.label("Kinds and where they are worn").classes("font-semibold")
        note("One line per kind of item you want to ask for in a prompt, with the other words the tagger uses for it "
             "after = (for example hair clip = hairclip, hair ornament), and the same for where they are worn (on index "
             "finger, in hair). Make the words the same turns the other words into the kind's name in every caption and "
             "puts the trigger word, the kinds and the places first. It also counts the pictures per kind.")
        w = dsworn.worn_setup(ds)
        with ui.row().classes("w-full no-wrap gap-2"):
            kinds = ui.textarea("Kinds (one per line: name = other words)", value=w["kinds"],
                                placeholder="ring = rings\nhair clip = hairclip, hair ornament").props("outlined").classes("grow")
            places = ui.textarea("Where they are worn (one per line: name = other words)", value=w["places"],
                                 placeholder="on index finger\nin hair = hair clip in hair").props("outlined").classes("grow")
        kind_msg = ui.markdown(dsworn.worn_balance(ds) if worn else "")

        def kind_suggest():
            k, pl = dsworn.suggest_worn(ds, ".txt", trig.value or ds)
            if not (k or pl):
                kind_msg.content = "No kinds found in the captions yet: write the tag captions first."
                return
            merge = lambda cur, new: "\n".join(dict.fromkeys([x for x in (cur or "").splitlines() if x.strip()]
                                                             + [x for x in new.splitlines() if x.strip()]))
            kinds.value, places.value = merge(kinds.value, k), merge(places.value, pl)
            kind_msg.content = ("Found in the captions: check the lines, remove what you don't want to ask for, add the "
                                "rest, then Make the words the same.")

        def kind_save():
            dsworn.set_worn_setup(ds, kinds.value, places.value)
            kind_msg.content = "✔ Saved. " + dsworn.worn_balance(ds)

        def kind_go():
            dsworn.set_worn_setup(ds, kinds.value, places.value)
            kind_msg.content = dsworn.same_words(ds, ".txt", trig.value or ds)
            mv_draw()
            w_draw()
        with ui.row().classes("gap-2"):
            ui.button("Suggest from the tags", on_click=kind_suggest).props("outline dense no-caps")
            ui.button("Save", on_click=kind_save).props("flat dense no-caps")
            ui.button("Make the words the same", on_click=kind_go).props("unelevated dense no-caps color=primary")
        # ---- weight per kind
        ui.label("Weight per kind").classes("font-semibold mt-2")
        note("A kind with few pictures is learned weakly next to a kind with many. With this on, the launch script "
             "gives each kind its own repeat folder: the kind's pictures are trained weight × the repeats, so every kind "
             "counts about the same. Each picture counts for the rarest kind its caption names. Nothing is moved: the "
             "script links the pictures into a view (.lsflow/kinds_view/) at every run. The weights are worked out from "
             "the captions (at most 5); change them if you like, then make the launch script again in Train & review › Train.")
        w_on = ui.checkbox("Give each kind its own repeat folder in new launch scripts")
        w_box = ui.row().classes("w-full gap-x-6 gap-y-1")
        w_msg = ui.markdown("")
        w_nums = {}

        def w_draw():
            kw = dsworn.kind_weights(ds)
            w_on.value = kw["on"]
            w_box.clear()
            w_nums.clear()
            with w_box:
                if not kw["rows"]:
                    note("Write the kinds above and press Make the words the same first.")
                for k, n, w, auto in kw["rows"]:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        w_nums[k] = ui.number(value=w, min=1, max=20, precision=0).props("outlined dense").classes("w-16")
                        ui.label(f"× {k} ({n} pictures; worked out: {auto})")
                if kw["none"]:
                    ui.label(f"no kind named: {kw['none']} pictures (weight 1)").classes("ls-note")

        def w_save():
            w_msg.content = dsworn.set_kind_weights(ds, w_on.value, {k: int(x.value or 1) for k, x in w_nums.items()})

        def w_auto():
            dsworn.set_kind_weights(ds, w_on.value, {})
            w_draw()
            w_msg.content = "Weights worked out again from the captions."
        with ui.row().classes("gap-2"):
            ui.button("Save the weights", on_click=w_save).props("unelevated dense no-caps color=primary")
            ui.button("Work them out again", on_click=w_auto).props("flat dense no-caps")
        if worn:
            w_draw()
    kind_card.set_visibility(worn)
    # ---- tags -> trigger words
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2") as mv_card:
        ui.label("Item tags → trigger words" if worn else "Character tags → trigger words").classes("font-semibold")
        note(("For a worn item the WD tagger writes every tag, also the item's own look (metal, stones, pattern, "
              "material …). Tick the ones that are the item's look: Move takes them out of the captions (so the trigger "
              "word learns them) and puts them in the Item description below. A tag with a kind in it (gold ring) leaves "
              "the kind (ring).") if worn else
             ("For a character the WD tagger writes every tag, also the character's own (hair, eyes, freckles …). Tick "
              "the ones that belong to the character: Move takes them out of the captions (so the trigger word learns "
              "them) and puts them in the Character description below. Ticked already: the traits in most pictures. "
              "The captions with all tags are kept, so Put them back undoes it."))
        mv_tags = ui.select({}, multiple=True, label="Tags of the caption set (pictures that have them)") \
            .props("outlined dense use-chips").classes("w-full")
        mv_msg = ui.markdown("")

        def mv_draw(msg=""):
            rows, n = dscaptions.tag_counts(ds, ".txt", trig.value or ds)
            if not n:
                mv_tags.options, mv_tags.value = {}, []
                mv_tags.update()
                mv_msg.content = msg or "No captions yet: write the tag captions above first."
                return
            mm = F.meta(ds)
            kk, pp = dsworn.worn_names(ds)
            mv_tags.options = {t: f"{t} ({c})" for t, c in rows[:120]}
            mv_tags.value = dscaptions.default_ticks(rows, n, mm["purpose"], mm.get("worn_kind"), kk, pp)
            mv_tags.update()
            moved = dscaptions.moved_tags(ds)
            mv_msg.content = msg or (f"{n} captions, {len(rows)} different tags."
                                     + (f" Moved already: {', '.join(moved)}." if moved else ""))

        def mv_go():
            msg = dscaptions.move_tags(ds, mv_tags.value or [], ".txt", trig.value or ds)
            mv_draw(msg)
            desc.value = dscaptions.description(ds)

        def mv_back():
            msg = dscaptions.put_back(ds, ".txt")
            mv_draw(msg)
            desc.value = dscaptions.description(ds)
        with ui.row().classes("gap-2"):
            ui.button("Read the tags", on_click=lambda: mv_draw()).props("outline dense no-caps")
            ui.button("Move the ticked tags", on_click=mv_go).props("unelevated dense no-caps color=primary")
            ui.button("Put them back", on_click=mv_back).props("flat dense no-caps")
    mv_card.set_visibility(is_char or worn)
    # ---- description next to the trigger word
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2") as desc_card:
        ui.label(("Item" if worn else "Character") + " description, next to the trigger word").classes("font-semibold")
        note("The traits are not in the captions (moved above, or never written), so the trigger word learns them. Name "
             "them here too: they are added to the LoRA's trigger words in its LoRA Manager data, so ComfyUI offers them "
             "next to the trigger word. The captions do not change. Suggest takes the traits the WD tagger saw in most "
             "pictures (never ethnicity, skin or age).")
        desc = ui.input("Item description" if worn else "Character description", value=dscaptions.description(ds),
                        placeholder="silver, leaf design, small green stones" if worn else
                        "round glasses, red scarf, silver earrings").props("outlined dense").classes("w-full")
        desc_msg = ui.markdown("")

        def desc_save():
            d = dscaptions.set_description(ds, desc.value)
            desc.value = d
            desc_msg.content = ((f"✔ Saved. The LoRAs of this dataset get {d} next to their trigger word when they are "
                                 "scanned (Collection › Maintenance › Sync now passes it on to LoRA Manager).") if d
                                else "✔ No description: only the trigger word.")

        def desc_suggest():
            sug = dscaptions.suggest_description(ds)
            if not sug:
                desc_msg.content = ("Nothing to suggest yet: write the tag captions with the WD tagger first (tags only; "
                                    "for sentence captions type the description yourself).")
                return
            words = [w_.strip() for w_ in (desc.value or "").split(",") if w_.strip()]
            for w_ in sug.split(", "):
                if w_.lower() not in {x.lower() for x in words}:
                    words.append(w_)
            desc.value = ", ".join(words)
            desc_msg.content = "Suggested from the tags: check it, add build or height yourself, then Save."
        with ui.row().classes("gap-2"):
            ui.button("Save", on_click=desc_save).props("unelevated dense no-caps color=primary")
            ui.button("Suggest from the tags", on_click=desc_suggest).props("outline dense no-caps")
    desc_card.set_visibility(is_char or worn)
    ui.button("Continue to Review →", on_click=lambda: page.go(step=8)).props("unelevated no-caps color=primary")
    if is_char or worn:
        mv_draw()


# --------------------------------------------------------------------------- 8 Review
def step8(page):
    ds = page.s["ds"]
    head("Review")
    checklist(page, 8)
    sets = dscaptions.caption_sets(ds)
    fixed_draw = fixed_check_card(page, ds, lambda: draw())
    with ui.row().classes("w-full no-wrap items-start gap-4"):
        with ui.card().props("flat bordered").classes("ls-card w-64 flex-none gap-1"):
            ui.label("The folder").classes("font-semibold")
            tree = ui.html("", sanitize=False)
            ui.label("Checks").classes("font-semibold")
            checks = ui.html("", sanitize=False)
        with ui.column().classes("grow min-w-0 gap-3"):
            with ui.card().props("flat bordered").classes("ls-card w-full gap-2"):
                with ui.row().classes("w-full no-wrap items-start gap-4"):
                    img = ui.image("").classes("w-64 flex-none rounded")
                    img.set_visibility(False)
                    with ui.column().classes("grow min-w-0 gap-2"):
                        name = ui.label("Click a picture to see and edit its caption.").classes("ls-note")
                        cap1 = ui.textarea(f"Caption IMG{sets[0]['ext']}").props("outlined autogrow") \
                            .classes("w-full").style("font-family:'JetBrains Mono',monospace")
                        cap2 = ui.textarea(f"Caption IMG{sets[1]['ext']}" if len(sets) > 1 else "Second caption set") \
                            .props("outlined autogrow").classes("w-full")
                        cap2.set_visibility(len(sets) > 1)
                        msg = ui.markdown("")
                        cur = {"p": ""}

                        def save():
                            if not cur["p"]:
                                msg.content = "Click a picture first."
                                return
                            p = Path(cur["p"])
                            dscaptions.set_file(p, sets[0]["ext"]).write_text((cap1.value or "").strip() + "\n", encoding="utf-8")
                            if len(sets) > 1 and (cap2.value or "").strip():
                                dscaptions.set_file(p, sets[1]["ext"]).write_text(cap2.value.strip() + "\n", encoding="utf-8")
                            msg.content = f"✔ Saved the caption of {p.name}."
                        ui.button("Save", on_click=save).props("unelevated dense no-caps color=primary")
            show = ui.toggle(["Problems first", "All"], value="Problems first").props("dense no-caps unelevated")
            g = ui.html("", sanitize=False).classes("w-full")
        with ui.column().classes("w-80 flex-none gap-2"):
            tags_card(page, ds, lambda: draw())

    def draw():
        tree.content, checks.content, g.content = V.s8_render(ds, show.value)
        fixed_draw()

    def pick(path):
        p = Path(path)
        cur["p"] = str(p)
        img.set_source(pic_url(p, 900))
        img.set_visibility(True)
        name.text = p.name
        cap1.value = dscaptions.read_set(p, sets[0]["ext"]) or ""
        cap2.value = (dscaptions.read_set(p, sets[1]["ext"]) or "") if len(sets) > 1 else ""
        msg.content = ""
        ui.run_javascript("window.scrollTo({top: 0, behavior: 'smooth'})")

    def fix(arg):
        action, _, path = arg.partition("|")
        msg.content = F.fix(ds, action, path)
        draw()

    def done():
        F.mark_step(ds, "review")
        page.go(step=9)
    page.on_pick, page.on_fix = pick, fix
    show.on_value_change(lambda: draw())
    ui.button("Continue to Train →", on_click=done).props("unelevated no-caps color=primary")
    draw()


def tags_card(page, ds, redraw):
    """Prepare › Review: every tag of the tag captions with its count; delete, rename or add a tag in every caption (dstags)."""
    import dstags
    ext, rows, ncap = dstags.counts(ds)
    if not ext:
        return
    state = {"rows": rows}
    with ui.card().props("flat bordered").classes("ls-card w-full gap-2"):
        title = ui.label("").classes("font-semibold")
        note("Every tag of the tag captions (IMG" + ext + "), A to Z, with the number of captions it is in. Click one to "
             "pick it. Changes go into every tag caption at once; the trigger word and the sentence captions are never "
             "touched. Undo goes back one change at a time.")
        filt = ui.input("Search the tags").props("outlined dense clearable").classes("w-full")
        lst = ui.html("", sanitize=False).classes("w-full")
        spell = ui.label("").classes("text-xs").style("color:#f0a92a")
        tag = ui.input("Tag (several: commas, to delete)").props("outlined dense").classes("w-full")
        newname = ui.input("New name").props("outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-2 no-wrap"):
            ui.button("Rename", on_click=lambda: act(dstags.rename(ds, tag.value or "", newname.value or ""))) \
                .props("outline dense no-caps").classes("grow")
            ui.button("Delete", on_click=lambda: act(dstags.delete(ds, tag.value or ""))) \
                .props("outline dense no-caps color=negative").classes("grow")
        addt = ui.input("Tag(s) to add").props("outlined dense").classes("w-full")
        where = ui.radio({"after": "after the trigger word", "end": "at the end"}, value="after").props("inline dense")
        ui.button("Add to every caption", on_click=lambda: act(dstags.add(ds, addt.value or "", where.value))) \
            .props("outline dense no-caps").classes("w-full")
        msg = ui.markdown("")
        undo = ui.button("Undo", on_click=lambda: act(dstags.undo(ds))).props("flat dense no-caps")

    def show():
        title.text = f"Tags across the dataset · {len(state['rows'])} tags"
        lst.content = V.tags_html(state["rows"], filt.value or "")
        sp = dstags.spellings(ds)
        spell.text = (" · ".join(" / ".join(g) for g in sp[:3]) + ": the same tag spelled more than one way") if sp else ""
        last = dstags.can_undo(ds)
        undo.text = f"Undo: {last}" if last else "Undo"
        undo.set_enabled(bool(last))

    def act(text):
        msg.content = text
        state["rows"] = dstags.counts(ds)[1]
        show()
        redraw()
        getattr(page, "refresh_checklist", lambda: None)()

    def pick(t):
        tag.value = t
        newname.value = t
    page.on_tagpick = pick
    filt.on_value_change(lambda: show())
    show()


def fixed_check_card(page, ds, redraw):
    """Prepare › Review: captions that still name a fixed feature (fixedfeat.check). Returns its draw function."""
    import fixedfeat as FX
    card = ui.card().props("flat bordered").classes("ls-card w-full gap-1")
    with card:
        title = ui.label("").classes("font-semibold")
        note("Captions that still name a fixed feature or one of its wrong words (written by hand, or by an older "
             "caption run). Left in, that word learns the feature instead of the trigger word.")
        box = ui.column().classes("w-full gap-1")
        with ui.row().classes("items-center gap-2"):
            ui.button("Take them out everywhere", on_click=lambda: out("")).props("unelevated dense no-caps color=primary")
            ui.button("Edit the fixed features (Gather › Setup)", on_click=lambda: page.go(step=2)).props("flat dense no-caps")
        msg = ui.markdown("")

    def out(path):
        msg.content = FX.take_out(ds, path)
        redraw()

    def draw():
        if card.is_deleted:
            return
        if not FX.rows(ds):
            card.set_visibility(False)
            return
        items = FX.check(ds)
        card.set_visibility(True)
        title.text = (f"Fixed features: {len(items)} caption{'s still name' if len(items) != 1 else ' still names'} one"
                      if items else "Fixed features: ✓ no caption names one")
        box.clear()
        with box:
            for it in items[:60]:
                with ui.row().classes("w-full items-center gap-3 no-wrap"):
                    ui.image(pic_url(Path(it["path"]), 120)).classes("w-14 h-14 rounded flex-none").props("fit=cover")
                    with ui.column().classes("grow min-w-0 gap-0"):
                        ui.label(f"{Path(it['path']).name} · IMG{it['ext']}").classes("font-semibold")
                        ui.label(it["caption"][:220]).classes("ls-note truncate")
                    ui.label(", ".join(it["hits"])).classes("ls-chip bad flex-none")
                    ui.button("Take out", on_click=lambda _, p=it["path"]: out(p)).props("outline dense no-caps")
            if len(items) > 60:
                note(f"… {len(items) - 60} more.")
    return draw


# --------------------------------------------------------------------------- 11 LoRA
def step11(page):
    head("LoRA: its LoRA files in the Collection")
    ui.html(V.lora_html(page.s["ds"]), sanitize=False).classes("w-full")
