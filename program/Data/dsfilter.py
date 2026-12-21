# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""Pick › Select: set aside the pictures that show something you never want in this dataset (several people, black
and white …). The people are counted by the LLM with the sort's own question (answers shared with the sort, both
ways); black and white is read from the pixels. Found pictures go to _reserve like the rough sort's, listed in
.lsflow/filter.json, and Put them back moves exactly those back. Pictures pinned 📌 Always stay."""
__version__ = "1.221226l"  # LoRA Studio version, see version.py

import time
from pathlib import Path

import dsflow as F

# key: (label on the page, needs the LLM)
CHOICES = {
    "people": ("Several people", True),
    "mono": ("Black and white (also sepia and other one-colour pictures)", False),
}
MONO_SPREAD = 6.0                                       # colour spread (Cb/Cr standard deviation) below this: one colour


def info(ds) -> dict:
    return F._load(ds, "filter.json") or {}


def is_mono(p: Path) -> bool:
    """A picture in one colour: grey, or grey tinted (sepia, cyanotype). The colour of every pixel is nearly the same,
    whatever the brightness."""
    from PIL import Image, ImageOps
    import numpy as np
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((192, 192))
        a = np.asarray(im.convert("YCbCr"), dtype=np.float32)
    return float(a[..., 1].std()) < MONO_SPREAD and float(a[..., 2].std()) < MONO_SPREAD


def people_of(d: dict) -> int:
    try:
        return int(d.get("people") or 0)
    except (TypeError, ValueError):
        return 0


def run(ds, choices: list[str], url: str = "", model: str = ""):
    """Generator: progress lines, then a summary line (✔ / ⚠). Moves the pictures it finds to _reserve."""
    import datacheck as DC
    import dssort
    import sd_prepare
    choices = [c for c in choices if c in CHOICES]
    if not choices:
        yield "⚠ Tick what to look for."
        return
    F.STOP.clear()
    pn = F.pins(ds)
    imgs = [p for p in F.candidates(ds) if F.pin_of(pn, p) != "keep"]
    found: dict[str, str] = {}
    note = ""
    if "mono" in choices:
        for i, p in enumerate(imgs, 1):
            if F.STOP.is_set():
                break
            if i % 25 == 0:
                yield f"Black and white: {i} of {len(imgs)}"
            try:
                if is_mono(p):
                    found[str(p)] = "black and white"
            except Exception:                            # noqa: BLE001
                pass
    if "people" in choices and not F.STOP.is_set():
        cache = sd_prepare._dc_cache_load()
        rest = [p for p in imgs if str(p) not in found]
        todo = [p for p in rest if dssort._content_cached(p, model, cache)[0] is None]
        futs, pool = {}, None
        if todo:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=DC.PARALLEL)
            futs = {str(p): pool.submit(DC.content, url, model, p, 600.0) for p in todo}
        t0, done = time.time(), 0
        try:
            for p in rest:
                if F.STOP.is_set():
                    note = " Stopped before the end."
                    break
                d, key = dssort._content_cached(p, model, cache)
                if str(p) in futs:
                    left = f", about {int((time.time() - t0) / max(done, 1) * (len(todo) - done) / 60) + 1} min left" \
                        if done else ""
                    yield f"Several people (the LLM): {done + 1} of {len(todo)}{left}"
                    try:
                        d = futs[str(p)].result()
                    except Exception as e:               # noqa: BLE001
                        note = f" The LLM stopped answering: {e}"
                        break
                    cache[key] = d
                    done += 1
                    if done % 5 == 0:
                        sd_prepare._dc_cache_save(cache)
                n = people_of(d or {})
                if n > 1:
                    found[str(p)] = f"{n} people"
        finally:
            sd_prepare._dc_cache_save(cache)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
    if not found:
        yield f"✔ Nothing found in {len(imgs)} pictures.{note}"
        return
    n, errors = dssort.move_to_reserve(ds, list(found))
    old = info(ds)
    moved = list(old.get("moved") or []) + [str(Path(k).parent / Path(k).name.split(".")[0]) for k in found]
    why = {**(old.get("why") or {}), **{Path(k).name: v for k, v in found.items()}}
    F._save(ds, "filter.json", {"at": time.strftime("%Y-%m-%d %H:%M"), "moved": moved, "why": why})
    kinds = {}
    for v in found.values():
        k = "black and white" if v == "black and white" else "several people"
        kinds[k] = kinds.get(k, 0) + 1
    yield (f"✔ {n} of {len(imgs)} pictures set aside in _reserve (" + ", ".join(f"{c} {k}" for k, c in kinds.items())
           + ")" + (f"; {len(errors)} could not be moved: {errors[0]}" if errors else "") + "." + note)


def undo(ds) -> str:
    """The pictures the filter set aside go back to the repeat folder."""
    import trim
    i = info(ds)
    if not i.get("moved"):
        return "Nothing to put back."
    n, errors = trim.move_back(F.root(ds), set(i["moved"]))
    (F._flow(ds) / "filter.json").unlink(missing_ok=True)
    return f"✔ {n} pictures are back" + (f"; {len(errors)} could not be moved." if errors else ".")
