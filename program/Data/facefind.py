# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""New dataset › Find a person: pick a face in a reference picture, scan a folder (and its subfolders) for pictures
of the same person, suggest which to keep. The page is UI/ds_newface.py; the dataset is made by dsflow.create.

The faces are found and compared with InsightFace's "buffalo_l" models (SCRFD det_10g for the faces and their five
points, ArcFace w600k_r50 for a 512-number description of each face), run by onnxruntime on the CPU (or a GPU when
the onnxruntime build has one). The models are downloaded once (~290 MB, of which ~190 MB are kept) into
userdata/pictools_models/faces/. They are InsightFace's, licensed for non-commercial research use only (NOTICE).

Pictures are read with Pillow, so there is no OpenCV. Each scanned picture's faces are kept in memory for the
session (path + mtime), so adding or removing a reference face scores everything again at once without a new scan.
"""
from __future__ import annotations
__version__ = "1.281126b"  # LoRA Studio version, see version.py

import hashlib
import shutil
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import lspaths as _LP  # noqa: E402  (program/lspaths.py: ROOT, PROG, USER)

MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
MODEL_DIR = _LP.USER / "pictools_models" / "faces"
NEEDED = ("det_10g.onnx", "w600k_r50.onnx")
CROPS = _LP.USER / "gui_cache" / "facefind"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SKIP_DIRS = {"_reserve", "_originals", ".lsflow", "_set_aside", "model", "log", "LoraManager", "cache", "_compare"}
MAX_SIDE = 1600              # big pictures are made smaller first: quicker, the same answer
DET_SIZE = 640
DET_THRESH = 0.5
THRESHOLD = 0.40             # default "same person" line: same person ≈ 0.5-0.95, others mostly below 0.25
MIN_FACE = 40                # faces smaller than this (px, short side) are ignored: too small to judge

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

_E = {"engine": None, "lock": threading.Lock()}
STATE = {"stop": False}
_SEEN: dict = {}             # path -> {"mt": mtime, "embs": (n, 512) array, "crops": [Path], "sizes": [px], "err": str}


# --------------------------------------------------------------------------- models
def has_runtime() -> bool:
    import importlib.util
    return importlib.util.find_spec("onnxruntime") is not None


def ready() -> bool:
    return has_runtime() and models_present()


def missing_text() -> str:
    if not has_runtime():
        return ("The package onnxruntime is missing. Restart LoRA Studio with start.sh: it installs the packages of "
                "requirements.txt by itself.")
    return "" if models_present() else "The face models are downloaded the first time (~290 MB, once)."


def models_present() -> bool:
    return all((MODEL_DIR / n).is_file() for n in NEEDED)


def download():
    """Generator: download buffalo_l.zip once and keep the two models used. Yields progress lines."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = MODEL_DIR / "buffalo_l.zip.part"
    yield "Downloading the face models (~290 MB, only once) …"
    with urllib.request.urlopen(MODEL_URL, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, last = 0, 0.0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if time.time() - last > 1:
                last = time.time()
                yield (f"Downloading the face models … {got * 100 // total} %" if total
                       else f"Downloading the face models … {got >> 20} MB")
    with zipfile.ZipFile(part) as z:
        for m in z.namelist():
            if Path(m).name in NEEDED:
                with z.open(m) as src, open(MODEL_DIR / Path(m).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    part.unlink(missing_ok=True)
    if not models_present():
        raise RuntimeError("the download did not contain the face models")
    yield "Face models ready."


def engine():
    with _E["lock"]:
        if _E["engine"] is None:
            _E["engine"] = _Engine()
        return _E["engine"]


def unload():
    """Free the models' memory (after a dataset is made)."""
    with _E["lock"]:
        _E["engine"] = None
    _SEEN.clear()


class _Engine:
    def __init__(self):
        import onnxruntime as ort
        have = ort.get_available_providers()
        prov = [p for p in ("MIGraphXExecutionProvider", "ROCMExecutionProvider", "CUDAExecutionProvider")
                if p in have] + ["CPUExecutionProvider"]
        o = ort.SessionOptions()
        o.log_severity_level = 3
        self.det = ort.InferenceSession(str(MODEL_DIR / "det_10g.onnx"), o, providers=prov)
        self.rec = ort.InferenceSession(str(MODEL_DIR / "w600k_r50.onnx"), o, providers=prov)
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [x.name for x in self.det.get_outputs()]
        self.rec_in = self.rec.get_inputs()[0].name
        used = self.det.get_providers()[0]
        self.device = "CPU" if used == "CPUExecutionProvider" else "GPU (" + used.replace("ExecutionProvider", "") + ")"
        self._centers: dict = {}

    def detect(self, rgb: np.ndarray):
        """SCRFD: [(box x1 y1 x2 y2, score, 5x2 points)], biggest face first."""
        h, w = rgb.shape[:2]
        s = DET_SIZE / max(h, w)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.float32)
        canvas[:nh, :nw] = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.det.run(self.det_out, {self.det_in: blob})
        scores_l, boxes_l, kps_l = [], [], []
        for i, st in enumerate((8, 16, 32)):
            sc = outs[i].reshape(-1)
            keep = np.where(sc >= DET_THRESH)[0]
            if not keep.size:
                continue
            fh = fw = DET_SIZE // st
            if st not in self._centers:
                c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * st
                self._centers[st] = np.repeat(c, 2, axis=0)
            ctr = self._centers[st][keep]
            b = outs[i + 3].reshape(-1, 4)[keep] * st
            k = outs[i + 6].reshape(-1, 5, 2)[keep] * st
            boxes_l.append(np.stack([ctr[:, 0] - b[:, 0], ctr[:, 1] - b[:, 1],
                                     ctr[:, 0] + b[:, 2], ctr[:, 1] + b[:, 3]], axis=1))
            kps_l.append(k + ctr[:, None, :])
            scores_l.append(sc[keep])
        if not scores_l:
            return []
        sc = np.concatenate(scores_l)
        bx = np.concatenate(boxes_l) / s
        kp = np.concatenate(kps_l) / s
        order = sc.argsort()[::-1]
        bx, sc, kp = bx[order], sc[order], kp[order]
        faces = [(bx[j], float(sc[j]), kp[j]) for j in _nms(bx, 0.4)]
        faces.sort(key=lambda f: -(f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
        return faces

    def describe(self, rgb: np.ndarray, faces):
        """ArcFace: aligned 112×112 crops and their normalised 512-number descriptions."""
        if not faces:
            return np.zeros((0, 512), np.float32), []
        crops = [_align(rgb, f[2]) for f in faces]
        blob = ((np.stack(crops).astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
        e = self.rec.run(None, {self.rec_in: blob})[0]
        return e / np.linalg.norm(e, axis=1, keepdims=True), crops


def _nms(boxes, thresh):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order, keep = np.arange(len(boxes)), []
    while order.size:
        i = order[0]
        keep.append(int(i))
        r = order[1:]
        iw = np.maximum(0, np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]) + 1)
        ih = np.maximum(0, np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]) + 1)
        inter = iw * ih
        order = r[inter / (areas[i] + areas[r] - inter) <= thresh]
    return keep


def _align(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Turn, scale and move the face so its five points sit where ArcFace expects them (Umeyama)."""
    src, dst = kps.astype(np.float64), ARCFACE_DST.astype(np.float64)
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    cov = dc.T @ sc / len(src)
    u, d, vt = np.linalg.svd(cov)
    sgn = np.eye(2)
    if np.linalg.det(cov) < 0:
        sgn[1, 1] = -1
    r = u @ sgn @ vt
    scale = (d * np.diag(sgn)).sum() / sc.var(0).sum()
    a = scale * r                                       # dst = a @ src + t
    t = md - a @ ms
    inv = np.linalg.inv(a)                              # Pillow wants dst -> src
    ti = -inv @ t
    img = Image.fromarray(rgb).transform((112, 112), Image.AFFINE,
                                         (inv[0, 0], inv[0, 1], ti[0], inv[1, 0], inv[1, 1], ti[1]),
                                         resample=Image.BILINEAR)
    return np.asarray(img)


# --------------------------------------------------------------------------- pictures
def _load(p: Path):
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im)
            im = im.convert("RGB")
            scale = min(1.0, MAX_SIDE / max(im.size))
            if scale < 1:
                im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
            return np.asarray(im), scale
    except Exception:                                    # noqa: BLE001
        return None, 1.0


def _crop_file(p: Path, i: int) -> Path:
    return CROPS / f"{hashlib.sha1(str(p).encode()).hexdigest()[:16]}_{i}.jpg"


def _save_crop(arr: np.ndarray, dest: Path, side: int = 112):
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).resize((side, side), Image.BILINEAR).save(dest, quality=85)


def _analyse(p: Path, rgb: np.ndarray, scale: float, min_face: int, keep_crops: bool = True) -> dict:
    eng = engine()
    faces = eng.detect(rgb)
    sizes = [int(min(f[0][2] - f[0][0], f[0][3] - f[0][1]) / scale) for f in faces]
    faces = [f for f, sz in zip(faces, sizes) if sz >= min_face]
    sizes = [sz for sz in sizes if sz >= min_face]
    embs, crops = eng.describe(rgb, faces)
    files = []
    if keep_crops:
        for i, c in enumerate(crops):
            f = _crop_file(p, i)
            _save_crop(c, f, 96)
            files.append(f)
    return {"embs": embs, "crops": files, "sizes": sizes, "err": ""}


def reference_faces(path: str, min_face: int = 20) -> list[dict]:
    """The faces in a reference picture: [{"emb", "crop", "size", "path"}], biggest first."""
    p = Path(path).expanduser()
    rgb, scale = _load(p)
    if rgb is None:
        raise ValueError(f"Could not read {p}")
    eng = engine()
    faces = eng.detect(rgb)
    faces = [f for f in faces if min(f[0][2] - f[0][0], f[0][3] - f[0][1]) / scale >= min_face]
    embs, crops = eng.describe(rgb, faces)
    out = []
    stamp = int(time.time() * 1000)
    for i, (e, c, f) in enumerate(zip(embs, crops, faces)):
        dest = CROPS / "ref" / f"{stamp}_{i}.jpg"
        _save_crop(c, dest, 160)
        out.append({"emb": e, "crop": str(dest), "path": str(p),
                    "size": int(min(f[0][2] - f[0][0], f[0][3] - f[0][1]) / scale)})
    return out


def pictures_in(folder: Path, sub: bool) -> list[Path]:
    it = folder.rglob("*") if sub else folder.iterdir()
    out = []
    for p in it:
        try:
            if p.is_file() and p.suffix.lower() in IMG_EXT \
                    and not (set(p.relative_to(folder).parts[:-1]) & SKIP_DIRS):
                out.append(p)
        except OSError:
            continue
    return sorted(out)


def scan(folder: str, sub: bool = True, min_face: int = MIN_FACE):
    """Generator: find and describe the faces in every picture of the folder. Yields progress lines; returns the
    list of picture paths. Pictures seen before in this session (same file, same time) are not read again."""
    STATE["stop"] = False
    src = Path(folder).expanduser()
    if not src.is_dir():
        raise ValueError(f"{src} is not a folder")
    if not models_present():
        yield from download()
    eng = engine()
    pics = pictures_in(src, sub)
    if not pics:
        yield f"No pictures in {src}."
        return []
    todo = []
    for p in pics:
        try:
            mt = p.stat().st_mtime_ns
        except OSError:
            continue
        old = _SEEN.get(str(p))
        if not (old and old["mt"] == mt and old.get("min_face") == min_face):
            todo.append((p, mt))
    yield f"{len(pics)} pictures, {len(todo)} to read · faces are looked for on the {eng.device} …"
    t0, last = time.time(), 0.0
    with ThreadPoolExecutor(max_workers=4) as pool:
        win = 12
        futs = [pool.submit(_load, p) for p, _ in todo[:win]]
        for i, (p, mt) in enumerate(todo):
            if STATE["stop"]:
                for f in futs[i:]:
                    if f is not None:
                        f.cancel()
                yield f"Stopped after {i} of {len(todo)} pictures."
                break
            if i + win < len(todo):
                futs.append(pool.submit(_load, todo[i + win][0]))
            rgb, scale = futs[i].result()
            futs[i] = None
            if rgb is None:
                rec = {"embs": np.zeros((0, 512), np.float32), "crops": [], "sizes": [], "err": "could not be read"}
            else:
                rec = _analyse(p, rgb, scale, min_face)
            rec["mt"], rec["min_face"] = mt, min_face
            _SEEN[str(p)] = rec
            if time.time() - last > 0.5:
                last = time.time()
                rate = (i + 1) / max(0.001, time.time() - t0)
                left = int((len(todo) - i - 1) / rate) if rate else 0
                yield f"{i + 1} / {len(todo)} pictures · {rate:.1f} a second · about {left // 60} min {left % 60} s left"
    return [p for p in pics if str(p) in _SEEN]


def score(pics: list[Path], refs: list[dict]) -> list[dict]:
    """[{"path", "score" (None = no face), "faces", "crop" (best face), "err"}], best first. The score of a picture
    is the best of (each face × each reference face): one matching face in a group picture is enough."""
    R = np.stack([r["emb"] for r in refs]) if refs else np.zeros((0, 512), np.float32)
    out = []
    for p in pics:
        rec = _SEEN.get(str(p))
        if rec is None:
            continue
        row = {"path": str(p), "score": None, "faces": len(rec["sizes"]), "crop": "",
               "err": rec.get("err", "")}
        if len(rec["embs"]) and len(R):
            sims = (rec["embs"] @ R.T).max(axis=1)
            b = int(sims.argmax())
            row["score"] = float(sims[b])
            row["crop"] = str(rec["crops"][b]) if b < len(rec["crops"]) else ""
        out.append(row)
    out.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))
    return out


def clear_crops():
    """A new scan of another folder: the small face pictures of the last one are no longer needed."""
    _SEEN.clear()
    if CROPS.is_dir():
        for f in CROPS.glob("*.jpg"):                    # the reference faces (CROPS/ref) stay
            f.unlink(missing_ok=True)
