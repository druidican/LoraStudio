# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The tags of a dataset's tag captions (Datasets › Prepare › Review, the card *Tags across the dataset*): every tag (each spelling
apart) with the number of captions it is in, and changes across every caption at once: delete, rename, add (after the trigger word or
at the end). Only the tag captions (the caption set of style "tags": IMG.txt or IMG.tags.txt); sentence captions are
never touched. The trigger word (the first tag) is left out of the list and never changed. Every change is recorded
in UNDO (one entry per change, newest last; *Undo* takes them back one at a time) and with sd_prepare.record_change
(the safety copy in gui_logs/).
"""
from __future__ import annotations
__version__ = "1.221226c"  # LoRA Studio version, see version.py

import re
from pathlib import Path

import dsflow as F

UNDO: list = []          # [(dataset, what was done, {caption file: old text})], newest last
UNDO_KEEP = 20


def tag_ext(ds) -> str:
    """The extension of the dataset's tag captions ('' when it has none)."""
    import dscaptions
    return next((s["ext"] for s in dscaptions.caption_sets(ds) if s["style"] == "tags"), "")


def _key(tag: str) -> str:
    return re.sub(r"\s+", " ", tag.replace("_", " ")).strip().lower()


def _split(text: str) -> list[str]:
    return [t.strip() for t in (text or "").replace("\n", ",").split(",") if t.strip()]


def _trigger(ds) -> str:
    return (F.meta(ds).get("trigger") or ds).strip()


def _captions(ds, ext) -> list[tuple[Path, list[str]]]:
    """[(caption file, tags)] of every picture that has a tag caption."""
    import dscaptions
    out = []
    for p in F.images(ds):
        f = dscaptions.set_file(p, ext)
        if f.is_file():
            out.append((f, _split(f.read_text(encoding="utf-8", errors="ignore"))))
    return out


def _is_trigger(tags: list[str], i: int, trig: str) -> bool:
    return i == 0 and _key(tags[0]) == _key(trig)


def counts(ds) -> tuple[str, list[tuple[str, int]], int]:
    """(extension, [(tag, number of captions)] in alphabetical order, number of captions). The trigger word is left
    out. Spellings are kept apart (blue_eyes and blue eyes are two rows), so differences show and can be renamed."""
    ext = tag_ext(ds)
    if not ext:
        return "", [], 0
    trig = _trigger(ds)
    caps = _captions(ds, ext)
    n: dict = {}
    for _, tags in caps:
        for t in set(t for i, t in enumerate(tags) if not _is_trigger(tags, i, trig)):
            n[t] = n.get(t, 0) + 1
    return ext, sorted(n.items(), key=lambda r: (_key(r[0]), r[0])), len(caps)


def spellings(ds) -> list[list[str]]:
    """Tags spelled more than one way (blue_eyes / blue eyes / Blue eyes), each group most used first."""
    _, rows, _ = counts(ds)
    groups: dict = {}
    for t, n in rows:
        groups.setdefault(_key(t), []).append((n, t))
    return [[t for _, t in sorted(g, reverse=True)] for g in groups.values() if len(g) > 1]


def _write(ds, desc: str, changed: dict) -> None:
    """changed: {file: (old text, new tags)}. Records the old texts for Undo, then writes."""
    import sd_prepare
    if not changed:
        return
    old = {f: o for f, (o, _) in changed.items()}
    sd_prepare.record_change(f"{desc} in the tag captions of {ds}", old)
    UNDO.append((ds, desc, old))
    del UNDO[:-UNDO_KEEP]
    for f, (_, tags) in changed.items():
        f.write_text(", ".join(tags) + "\n", encoding="utf-8")


def _edit(ds, desc: str, fn) -> int:
    """Run fn(tags, trigger) -> new tags or None on every tag caption; returns the number of captions changed."""
    ext = tag_ext(ds)
    if not ext:
        return 0
    trig = _trigger(ds)
    changed = {}
    for f, tags in _captions(ds, ext):
        new = fn(list(tags), trig)
        if new is not None and new != tags:
            changed[f] = (f.read_text(encoding="utf-8", errors="ignore"), new)
    _write(ds, desc, changed)
    return len(changed)


def _names(tags_text) -> list[str]:
    return [t for t in _split(tags_text) if _key(t)]


def delete(ds, tags_text: str) -> str:
    """Take one or more tags (comma-separated) out of every tag caption."""
    gone = set(_names(tags_text))
    if not gone:
        return "Write or pick the tag(s) to delete."

    def fn(tags, trig):
        return [t for i, t in enumerate(tags) if _is_trigger(tags, i, trig) or t not in gone]
    n = _edit(ds, "deleted " + ", ".join(sorted(gone)), fn)
    return (f"✔ Deleted {', '.join(sorted(gone))} from {n} caption{'s' if n != 1 else ''}." if n
            else "No caption has that tag.")


def rename(ds, old: str, new: str) -> str:
    """Rename a tag everywhere; where a caption already has the new name, the old one simply goes."""
    old = (old or "").strip()
    new = re.sub(r"\s+", " ", (new or "").replace(",", " ")).strip()
    nk = _key(new)
    if not old or not nk:
        return "Write the tag and its new name."
    if old == new:
        return "The new name is the same."

    def fn(tags, trig):
        if not any(t == old and not _is_trigger(tags, i, trig) for i, t in enumerate(tags)):
            return None
        out, have = [], False
        for i, t in enumerate(tags):
            k = _key(t)
            if _is_trigger(tags, i, trig):
                out.append(t)
            elif t == old or k == nk:
                if not have:
                    out.append(new)
                    have = True
            else:
                out.append(t)
        return out
    n = _edit(ds, f"renamed {old} to {new}", fn)
    return f"✔ Renamed {old} to {new} in {n} caption{'s' if n != 1 else ''}." if n else "No caption has that tag."


def add(ds, tags_text: str, where: str = "after") -> str:
    """Add one or more tags to every tag caption that does not have them: right after the trigger word (where='after')
    or at the end."""
    new = _names(tags_text)
    if not new:
        return "Write the tag(s) to add."

    def fn(tags, trig):
        have = {_key(t) for t in tags}
        todo = [t for t in new if _key(t) not in have]
        if not todo:
            return None
        if where == "end":
            return tags + todo
        at = 1 if tags and _key(tags[0]) == _key(trig) else 0
        return tags[:at] + todo + tags[at:]
    n = _edit(ds, "added " + ", ".join(new), fn)
    place = "at the end" if where == "end" else "after the trigger word"
    return (f"✔ Added {', '.join(new)} {place} in {n} caption{'s' if n != 1 else ''}." if n
            else "Every caption has it already.")


def can_undo(ds) -> str:
    """What Undo would take back for this dataset ('' when nothing)."""
    return next((d for x, d, _ in reversed(UNDO) if x == ds), "")


def undo(ds) -> str:
    """Take back this dataset's newest tag change."""
    i = next((i for i in range(len(UNDO) - 1, -1, -1) if UNDO[i][0] == ds), None)
    if i is None:
        return "Nothing to undo."
    _, desc, old = UNDO.pop(i)
    for f, text in old.items():
        try:
            f.write_text(text, encoding="utf-8")
        except OSError:
            pass
    return f"↩ Undone: {desc}."
