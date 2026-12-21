# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""Pictures named after their dataset: <dataset>_001, <dataset>_002 … (owner 2026-12-21).

`renumber(ds)` gives every picture in the dataset's repeat folders that does not have such a name yet the next free
number, when a dataset is made, when pictures are added and every time the dataset is opened (pictures dropped into
the folder by hand get their names then). Never while a training run uses the dataset.

Everything that belongs to a picture follows its new name:
  - its caption files (IMG.txt, IMG.<style>.txt, IMG.caption); sd-scripts' latent caches (IMG*.npz) are deleted
    (they are made again);
  - its untouched copy in _originals/<repeat folder>/ and in _set_aside/originals/<repeat folder>/;
  - a close-up made from it (closeup_<name>.png, worn items) gets closeup_<new name>.png;
  - pins (by name) and every cache in .lsflow/ (JSON: a string or key equal to the old path, file name or name
    becomes the new one).
Pictures LoRA Studio made itself keep their kind of name (closeup_…, own_<framing>_N: the program counts them by it).
"""
from __future__ import annotations
__version__ = "1.221226n"  # LoRA Studio version, see version.py

import json
import re
import uuid
from pathlib import Path

import dsflow as F

KEEP_PREFIX = ("closeup_", "own_")
SIDE_EXT = (".txt", ".caption")


def _rx(ds) -> re.Pattern:
    return re.compile(rf"^{re.escape(ds)}_(\d{{3,}})$", re.I)


def plan(ds) -> list[tuple[Path, Path]]:
    """[(picture, new path)] for the pictures without a <dataset>_NNN name, in name order, numbered after the highest
    number in use (numbers are never reused within a folder)."""
    rx = _rx(ds)
    out = []
    by_folder: dict = {}
    for p in F.images(ds):
        by_folder.setdefault(p.parent, []).append(p)
    for folder, pics in by_folder.items():
        used = [int(m.group(1)) for p in pics if (m := rx.match(p.stem))]
        taken = {p.stem.lower() for p in folder.iterdir()} if folder.is_dir() else set()
        todo = sorted((p for p in pics if not rx.match(p.stem) and not p.name.lower().startswith(KEEP_PREFIX)),
                      key=lambda p: p.name.lower())
        if not todo:
            continue
        n = max(used, default=0)
        width = max(3, len(str(n + len(todo))))
        for p in todo:
            while True:
                n += 1
                stem = f"{ds}_{n:0{width}d}"
                if stem.lower() not in taken:
                    break
            taken.add(stem.lower())
            out.append((p, p.with_name(stem + p.suffix.lower())))
    return out


def _companions(p: Path) -> list[Path]:
    """Caption files and caches next to a picture that belong to it (IMG.txt, IMG.tags.txt, IMG.caption, IMG*.npz)."""
    out = []
    for f in p.parent.glob(glob_escape(p.stem) + ".*"):
        if f == p or not f.is_file():
            continue
        rest = f.name[len(p.stem):]
        if rest.lower().endswith(SIDE_EXT) and rest.count(".") <= 2:
            out.append(f)
    return out


def glob_escape(s: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", s)


def _swap(value, table: dict):
    if isinstance(value, str):
        return table.get(value, value)
    if isinstance(value, list):
        return [_swap(v, table) for v in value]
    if isinstance(value, dict):
        return {table.get(k, k): _swap(v, table) for k, v in value.items()}
    return value


def busy(ds) -> bool:
    try:
        import libsync
        r = F.root(ds)
        return any(r == b or r in b.parents or b in r.parents for b in libsync.busy_datasets())
    except Exception:                                    # noqa: BLE001
        return False


def renumber(ds) -> str:
    """Rename the pictures that need it; '' when nothing was done, else a short message."""
    if not ds:
        return ""
    todo = plan(ds)
    if not todo:
        return ""
    if busy(ds):
        return f"{len(todo)} pictures get their new names after the training run."
    root = F.root(ds)
    table: dict = {}
    moves: list[tuple[Path, Path]] = []
    for old, new in todo:
        rel_old, rel_new = old.relative_to(root), new.relative_to(root)
        moves.append((old, new))
        for c in _companions(old):
            moves.append((c, new.with_name(new.stem + c.name[len(old.stem):])))
        for f in old.parent.glob(glob_escape(old.stem) + "*.npz"):
            f.unlink(missing_ok=True)
        for base in (root / F.ORIGINALS, root / "_set_aside" / "originals"):
            o = base / rel_old
            if o.is_file():
                moves.append((o, base / rel_new.with_suffix(o.suffix)))
        cu = old.with_name(f"closeup_{old.stem}.png")
        if cu.is_file():
            newcu = new.with_name(f"closeup_{new.stem}.png")
            moves.append((cu, newcu))
            for c in _companions(cu):
                moves.append((c, newcu.with_name(newcu.stem + c.name[len(cu.stem):])))
            table.update({str(cu): str(newcu), cu.name: newcu.name, cu.stem: newcu.stem})
        table.update({str(old): str(new), old.name: new.name, old.stem: new.stem})
    temp = []                                             # two steps, so a new name never meets an old one
    for a, b in moves:
        t = a.with_name(f".lsren_{uuid.uuid4().hex[:10]}{a.suffix}")
        a.rename(t)
        temp.append((t, b))
    for t, b in temp:
        t.rename(b)
    m = F.meta(ds)                                        # pins are by name (lower case)
    low = {k.lower(): v.lower() for k, v in table.items()}
    m["pins"] = {low.get(k, k): v for k, v in (m.get("pins") or {}).items()}
    F.meta_save(ds, m)
    flow = root / F.FLOW_DIR
    for j in flow.rglob("*.json") if flow.is_dir() else []:
        if j.name == "dataset.json":
            continue
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        new_d = _swap(d, table)
        if new_d != d:
            j.write_text(json.dumps(new_d, indent=1), encoding="utf-8")
    F._SIG_CACHE.clear()
    return f"✔ {len(todo)} pictures renamed to {ds}_NNN."


def sideways(ds) -> list[Path]:
    """Pictures stored turned (an EXIF orientation tag, usual for phone photos): LoRA Studio shows them upright, but
    sd-scripts reads the pixels as stored and would train on a sideways or mirrored picture."""
    from PIL import Image
    out = []
    for p in F.images(ds):
        try:
            with Image.open(p) as im:
                if im.getexif().get(0x0112, 1) not in (0, 1):
                    out.append(p)
        except Exception:                                # noqa: BLE001
            pass
    return out


def upright(ds) -> str:
    """Turn the pictures of sideways() the right way in the file itself (the tag goes), the untouched files to
    _originals/, their latent caches deleted; '' when nothing was done, else a short message."""
    if not ds:
        return ""
    todo = sideways(ds)
    if not todo:
        return ""
    if busy(ds):
        return f"{len(todo)} pictures are stored sideways: they are turned the right way after the training run."
    from PIL import Image, ImageOps
    F.ensure_originals(ds, todo)
    n, errs = 0, []
    for p in todo:
        try:
            with Image.open(p) as im0:
                fmt = im0.format
                im = ImageOps.exif_transpose(im0)
                im.load()
            kw = {}
            ex = im.getexif()
            ex.pop(0x0112, None)
            if fmt in ("JPEG", "WEBP", "PNG") and len(ex):
                kw["exif"] = ex.tobytes()
            if fmt == "JPEG":
                kw.update(quality=95, subsampling=0)
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
            if im.info.get("icc_profile"):
                kw["icc_profile"] = im.info["icc_profile"]
            im.save(p, format=fmt or None, **kw)
            for f in p.parent.glob(glob_escape(p.stem) + "*.npz"):
                f.unlink(missing_ok=True)
            n += 1
        except Exception as e:                           # noqa: BLE001
            errs.append(f"{p.name}: {e}")
    try:
        F._SIG_CACHE.clear()
    except Exception:                                    # noqa: BLE001
        pass
    return (f"{n} pictures were stored sideways or mirrored (phone photos): they are turned the right way now, so "
            f"training sees them as you do. The untouched files are in {F.ORIGINALS}/."
            + (f" Could not turn: {'; '.join(errs[:3])}" if errs else ""))

