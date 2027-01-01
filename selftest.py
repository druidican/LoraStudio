#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""LoRA Studio self-test: a quick check of the main parts, without training and without changing anything of yours.

    ./venv/bin/python selftest.py          (in the program folder; -v prints every check)
    ./venv/bin/python selftest.py --machine            (check THIS computer: GPU, trainers, model files, the LLM,
                                                        ComfyUI, then a 10-step training; see machinecheck.py)
    ./venv/bin/python selftest.py --machine --no-train (the same without the training)

It checks that all program files are of one version, that every part loads, that the page builds, and runs the main
logic on a small made-up dataset in a temporary folder: the launch script of every LoRA type (plan, form round trip,
command, version numbers), the dataset steps (overview, repeat folder rename), captions and the
ComfyUI test-picture graph. Your settings files are only read; the made-up dataset is deleted at the end.
Exit code 0 = all passed.
"""
from __future__ import annotations
__version__ = "1.010127c"  # LoRA Studio version, see version.py

import importlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "program" / "lspaths.py").is_file():          # an update from the old one-folder layout
    print("LoRA Studio self-test\n  ✕ the folder program/ is missing: this version has a new folder layout. "
          "Install it once with ./install.sh (your settings move to userdata/ by themselves).")
    sys.exit(1)
sys.path.insert(0, str(HERE / "program"))
import lspaths  # noqa: E402
lspaths.bootstrap()
sys.path.insert(len(lspaths.folders()), str(HERE))             # version.py (after the program folders)
os.chdir(HERE)
VERBOSE = "-v" in sys.argv
RESULTS = []

if "--machine" in sys.argv:
    import machinecheck
    machinecheck.run(train="--no-train" not in sys.argv, say=lambda s: print(s, flush=True))
    sys.exit(0)


def check(name):
    def wrap(fn):
        t = time.time()
        try:
            note = fn()
            RESULTS.append((True, name, note or ""))
            print(f"  ✓ {name}" + (f"  ({note})" if note and VERBOSE else "") + f"  [{time.time() - t:.1f} s]")
        except Exception as e:                           # noqa: BLE001
            RESULTS.append((False, name, repr(e)))
            print(f"  ✕ {name}: {e!r}")
            if VERBOSE:
                traceback.print_exc()
        return fn
    return wrap


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


print("LoRA Studio self-test")

# ---------------------------------------------------------------- versions
import version  # noqa: E402

print(f"  version {version.VERSION}")


@check("all program files are the ones of this release")
def _versions():
    bad = version.problems()
    need(not bad, ", ".join(f"{p['name']} ({p['state']} {p['version']})" for p in bad))
    return f"{len(version.PARTS)} files"


# ---------------------------------------------------------------- every part loads
SKIP_IMPORT = {"pictools_worker.py", "lora_studio.py", "selftest.py"}   # runs in another venv / starts the program
try:                                     # an update from the Gradio version tests the new files before start.sh has
    import nicegui  # noqa: F401          # installed the new packages: the pages are checked at the next self-test
    HAVE_NICEGUI = True
except ImportError:
    HAVE_NICEGUI = False


@check("every part loads")
def _imports():
    import sdgui  # noqa: F401  (first: the parts need it)
    n = 0
    for name, _ in version.PARTS:
        if name.endswith(".py") and Path(name).name not in SKIP_IMPORT and (HAVE_NICEGUI or "/UI/" not in name):
            importlib.import_module(Path(name).stem)
            n += 1
    return f"{n} modules" + ("" if HAVE_NICEGUI else " (the pages need NiceGUI: start.sh installs it at the next start)")


import sdgui as G  # noqa: E402
import dsfiles
import sdqueue
import sd_script

TMP = Path(tempfile.mkdtemp(prefix="lorastudio_selftest_"))
DS = "selftest_set"
_saved = {k: getattr(G, k) for k in ("IMAGES_DIR", "CONFIG_DIR", "SCAN_SCRIPT")}


def make_dataset():
    from PIL import Image, ImageDraw
    rep = TMP / "datasets" / DS / f"10_{DS}"
    rep.mkdir(parents=True)
    for i in range(8):
        im = Image.new("RGB", (768 + 64 * (i % 3), 1024), (40 + 20 * i, 90, 160 - 10 * i))
        d = ImageDraw.Draw(im)
        d.ellipse((200, 150 + 10 * i, 560, 800), fill=(220, 180, 140))
        d.rectangle((300, 820, 460, 1000), fill=(30, 30, 30))
        im.save(rep / f"pic_{i:02d}.png")
        (rep / f"pic_{i:02d}.txt").write_text(f"selftest_set, a person, red background, picture {i}\n")
    G.IMAGES_DIR = TMP / "datasets"
    G.CONFIG_DIR = TMP / "cfg"
    G.CONFIG_DIR.mkdir()
    if not G.SCAN_SCRIPT:                      # Lora_Datatypes.py next to the program (lora_studio.py sets this)
        G.SCAN_SCRIPT = dsfiles.find_scan_script(None)
    return rep


@check("the made-up dataset is found")
def _dataset():
    make_dataset()
    need(DS in dsfiles.list_lora_dirs(), f"{DS} not in {dsfiles.list_lora_dirs()}")
    st = sd_script.dataset_stats(DS)
    rows = [r for r in st["rows"] if not r.get("virtual")]
    need(len(rows) == 1 and rows[0]["repeats"] == 10, f"repeat folder rows: {rows}")
    return f"{len(dsfiles.list_images(rows[0]['folder']))} pictures"


# ---------------------------------------------------------------- launch scripts
@check("a launch script for every LoRA type")
def _plans():
    sc, presets = sd_script.merged_presets()
    need(sc is not None and presets, "Lora_Datatypes.py did not load")
    done = []
    for tkey in sorted(presets):
        p = sd_script.make_plan(DS, tkey)
        t = p["script_text"]
        need(t.strip() and p["filename"].endswith(".sh"), f"{tkey}: empty script or name")
        vals = sd_script.read_form(t)
        need(vals, f"{tkey}: the form could not read the script")
        again = sd_script.apply_form(t, vals)
        again = again[0] if isinstance(again, tuple) else again
        need(sd_script.read_form(again) == vals, f"{tkey}: form round trip changes the settings")
        need(sd_script.training_command(t), f"{tkey}: no training command found")
        done.append(tkey)
    return ", ".join(done)


@check("NoobAI: EPS like Illustrious, V-pred with v_parameterization and zero terminal SNR, no noise offset")
def _noobai():
    eps, vp = sd_script.make_plan(DS, "noobai")["script_text"], sd_script.make_plan(DS, "noobai_vpred")["script_text"]
    need("--v_parameterization" not in eps and "--noise_offset" in eps, "EPS script has V-pred flags")
    need("--v_parameterization" in vp and "--zero_terminal_snr" in vp and "--noise_offset" not in vp, "V-pred flags")
    need("masterpiece, best quality, newest" in vp and "--sample_sampler euler" in vp, "V-pred quality words / sampler")
    need(G.script_type("a.sh", vp) == "noobai_vpred" and G.script_type("b.sh", eps) == "noobai", "types not recognised")
    return "EPS and V-pred scripts as expected"


@check("character defaults: Illustrious as tested, SDXL drawing with text encoders, SDXL photo recipe, FLUX/Chroma rank 32, Z-Image Base without the adapter")
def _chardefaults():
    import dsflow as F
    sc, presets = sd_script.merged_presets()
    sd_script.set_choice("character", "balanced")
    ill = sd_script.make_plan(DS, "illustrious")["script_text"]
    miss = [f for f in ("--text_encoder_lr 5e-5", "--train_batch_size 1") if f not in ill]
    miss += [f"no {f}" for f in ("--network_train_unet_only", "--clip_skip") if f in ill]
    need(not miss, f"Illustrious: not the owner's tested setup: {miss}")
    import lean
    keep = (F.meta(DS).get("lean") or {}).get("sdxl")
    try:
        lean.set_lean(DS, "sdxl", "drawing")
        sx = sd_script.make_plan(DS, "sdxl")["script_text"]
        need("--text_encoder_lr 5e-5" in sx and "--network_train_unet_only" not in sx and "--clip_skip" not in sx,
             "SDXL (drawing): text encoders not trained")
        lean.set_lean(DS, "sdxl", "photo")
        sx = sd_script.make_plan(DS, "sdxl")["script_text"]
        need("--network_train_unet_only" in sx and "--text_encoder_lr" not in sx and "--network_alpha 16" in sx
             and "--learning_rate 5e-5" in sx, "SDXL (photo): not the photo recipe")
    finally:
        m = F.meta(DS)
        if keep is None:
            (m.get("lean") or {}).pop("sdxl", None)
        else:
            m.setdefault("lean", {})["sdxl"] = keep
        F.meta_save(DS, m)
    for t in ("flux", "chroma"):
        need("--network_dim 32 --network_alpha 32" in sd_script.make_plan(DS, t)["script_text"], f"{t}: not rank 32/32")
    zib, zit = sd_script.make_plan(DS, "zimagebase")["script_text"], sd_script.make_plan(DS, "zimage")["script_text"]
    need("BASE_WEIGHTS" not in zib and "z_image_bf16" in zib, "Z-Image Base: adapter in the script or wrong model")
    need("BASE_WEIGHTS" in zit, "Z-Image Turbo lost its adapter")
    need(sd_script.infer_type(zib, presets, "") == "zimagebase" and sd_script.infer_type(zit, presets, "") == "zimage",
         f"type detection: {sd_script.infer_type(zib, presets, '')} / {sd_script.infer_type(zit, presets, '')}")


@check("each launch script trains on its own caption set; Anima/FLUX/Chroma can have both")
def _capsets():
    import dsflow as F
    import dscaptions
    import sd_script as SS
    old = F.meta(DS)
    try:
        sd_script.set_choice("character", "balanced")
        F.meta_save(DS, {**old, "types": ["illustrious", "zimage"], "caption_choice": "auto", "train_style": {}})
        need([x["ext"] for x in dscaptions.caption_sets(DS)] == [".txt", ".sentences.txt"], dscaptions.caption_sets(DS))
        zit = sd_script.make_plan(DS, "zimage")["script_text"]
        need('CAPTION_EXT=".sentences.txt"' in zit and 'caption_extension = \\".txt\\"' in zit,
             "Z-Image does not train on the sentence set")
        need('--caption_extension ".txt"' in sd_script.make_plan(DS, "illustrious")["script_text"], "Illustrious lost IMG.txt")
        F.meta_save(DS, {**F.meta(DS), "types": ["illustrious", "anima"], "caption_choice": "both"})
        need(len(dscaptions.train_sets(DS, "anima")) == 2 and len(dscaptions.train_sets(DS, "illustrious")) == 1, "anima should have both")
        need('--caption_extension ".txt"' in sd_script.make_plan(DS, "anima")["script_text"], "Anima's usual set is the tags")
        dscaptions.set_train_style(DS, "anima", "sentences")
        t = sd_script.make_plan(DS, "anima")["script_text"]
        need('--caption_extension ".sentences.txt"' in t, "the pick in step 9 is not used")
        need('--caption_extension ".txt"' in SS.set_caption_ext(t, ".txt"), "set_caption_ext")
        need('CAPTION_EXT=".tags.txt"' in SS.set_caption_ext(zit, ".tags.txt"), "set_caption_ext (musubi)")
    finally:
        F.meta_save(DS, old)


UPSCALE_WF = {"nodes": [
    {"id": 1, "type": "LoadImage", "mode": 0, "inputs": [{"name": "image", "type": "COMBO", "widget": {"name": "image"},
     "link": None}, {"name": "upload", "type": "IMAGEUPLOAD", "widget": {"name": "upload"}, "link": None}],
     "outputs": [{"name": "IMAGE", "type": "IMAGE"}], "widgets_values": ["x.png", "image"]},
    {"id": 2, "type": "CompileSettings", "mode": 4, "inputs": [], "outputs": [{"name": "ARGS", "type": "ARGS"}],
     "widgets_values": []},
    {"id": 3, "type": "SeedVR2LoadDiTModel", "mode": 0, "inputs": [{"name": "compile", "type": "ARGS", "link": 2},
     {"name": "model", "type": "COMBO", "widget": {"name": "model"}, "link": None}],
     "outputs": [{"name": "DIT", "type": "SEEDVR2_DIT"}], "widgets_values": ["pip_upscaler-Q8_0.gguf"]},
    {"id": 4, "type": "SeedVR2VideoUpscaler", "mode": 0, "inputs": [
        {"name": "image", "type": "IMAGE", "link": 1}, {"name": "dit", "type": "SEEDVR2_DIT", "link": 3},
        {"name": "seed", "type": "INT", "widget": {"name": "seed"}, "link": None},
        {"name": "resolution", "type": "INT", "widget": {"name": "resolution"}, "link": None},
        {"name": "max_resolution", "type": "INT", "widget": {"name": "max_resolution"}, "link": None},
        {"name": "input_noise_scale", "type": "FLOAT", "widget": {"name": "input_noise_scale"}, "link": None},
        {"name": "latent_noise_scale", "type": "FLOAT", "widget": {"name": "latent_noise_scale"}, "link": None}],
     "outputs": [{"name": "IMAGE", "type": "IMAGE"}], "widgets_values": [42, "fixed", 2048, 2048, 0, 0]},
    {"id": 5, "type": "SaveImage", "mode": 0, "inputs": [{"name": "images", "type": "IMAGE", "link": 4},
     {"name": "filename_prefix", "type": "STRING", "widget": {"name": "filename_prefix"}, "link": None}],
     "outputs": [], "widgets_values": ["ComfyUI"]},
    {"id": 6, "type": "Note", "mode": 0, "inputs": [], "outputs": [], "widgets_values": ["a note"]}],
    "links": [[1, 1, 0, 4, 0, "IMAGE"], [2, 2, 0, 3, 0, "ARGS"], [3, 3, 0, 4, 1, "SEEDVR2_DIT"],
              [4, 4, 0, 5, 0, "IMAGE"]]}


def _pretend_comfy(folder: Path):
    """A tiny ComfyUI in this process: takes an uploaded picture and 'upscales' it to the requested short side."""
    from PIL import Image
    import threading
    import uuid
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    hist = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, b, ctype="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/system_stats":
                return self._send(b"{}")
            if u.path.startswith("/history/"):
                pid = u.path.rsplit("/", 1)[-1]
                return self._send(json.dumps({pid: hist[pid]} if pid in hist else {}).encode())
            if u.path == "/view":
                return self._send((folder / urllib.parse.parse_qs(u.query)["filename"][0]).read_bytes(), "image/png")
            self._send(b"{}")

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/upload/image":
                b = self.headers["Content-Type"].split("boundary=")[1].encode()
                part = next(x for x in raw.split(b"--" + b) if b'name="image"' in x)
                head, body = part.split(b"\r\n\r\n", 1)
                name = head.split(b'filename="')[1].split(b'"')[0].decode()
                (folder / name).write_bytes(body[:-2])
                return self._send(json.dumps({"name": name, "subfolder": "lorastudio"}).encode())
            g = json.loads(raw)["prompt"]
            src = next(v["inputs"]["image"] for v in g.values() if v["class_type"] == "LoadImage").split("/")[-1]
            up = next(v["inputs"] for v in g.values() if v["class_type"] == "SeedVR2VideoUpscaler")
            im = Image.open(folder / src)
            f = up["resolution"] / min(im.size)
            pid = uuid.uuid4().hex
            im.resize((round(im.width * f), round(im.height * f))).save(folder / f"{pid}.png")
            hist[pid] = {"status": {"status_str": "success", "completed": True},
                         "outputs": {"5": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}}}
            self._send(json.dumps({"prompt_id": pid, "node_errors": {}}).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@check("upscale workflow: your ComfyUI workflow gets the picture, the size and the noise")
def _upscalewf():
    from PIL import Image
    import comfytest as CT
    import comfyupscale as U
    api = U.to_api(UPSCALE_WF)
    need(set(api) == {"1", "3", "4", "5"}, f"bypassed / note nodes: {sorted(api)}")
    need(api["1"]["inputs"] == {"image": "x.png"} and "compile" not in api["3"]["inputs"], api)
    need(api["4"]["inputs"]["resolution"] == 2048 and api["4"]["inputs"]["seed"] == 42, api["4"])
    pl = U.plan(512, 768, 1024)
    need(pl["resolution"] == 1024 and pl["factor"] == 2.0 and pl["input_noise"] == 0.1, pl)
    need(U.plan(1024, 1024, 1024)["input_noise"] == 0.0 and U.plan(200, 200, 1024)["latent_noise"] > 0, "noise rule")
    g = U.graph(api, "lorastudio/a.png", pl, "p")
    need(g["4"]["inputs"]["resolution"] == 1024 and g["1"]["inputs"]["image"] == "lorastudio/a.png", g)
    tmp = Path(tempfile.mkdtemp())
    srv = _pretend_comfy(tmp)
    old = (U.WF, U.FILE, CT.settings, U._free_ollama)
    try:
        U.WF, U.FILE = tmp / "wf.json", tmp / "up.json"
        U.WF.write_text(json.dumps(UPSCALE_WF))
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        CT.settings = lambda: {"url": url}
        U._free_ollama = lambda: None
        src = tmp / "small.png"
        Image.new("RGB", (300, 400), (10, 120, 200)).save(src)
        r = U.upscale(src, tmp / "big.png", 1024)
        with Image.open(tmp / "big.png") as im:
            need(min(im.size) == 1024, f"upscaled to {im.size}")
        need(r["factor"] > 3, r)
    finally:
        U.WF, U.FILE, CT.settings, U._free_ollama = old
        srv.shutdown()


@check("detailed scan: gaps, and suggestions to add, upscale and crop (characters)")
def _detailscan():
    from PIL import Image
    import detailscan as DSC
    import dsflow as F
    import dssort
    old_meta, old_ask, old_sort, old_enl = F.meta(DS), DSC.ask, dssort.sort_result(DS), DSC._enlarge
    DSC._enlarge = lambda src, dst, target: ""       # never the user's ComfyUI or picture tools in a test
    rep = F.root(DS)
    pics = sorted(p for p in rep.rglob("*.png") if "_originals" not in p.parts)[:4]
    try:
        F.meta_save(DS, {**old_meta, "purpose": "character", "types": ["illustrious"], "detailed_scan": True, "pins": {}})
        need(DSC.enabled(DS), "not enabled")
        Image.new("RGB", (2048, 2048), (90, 90, 90)).save(pics[0])
        Image.new("RGB", (640, 640), (90, 90, 90)).save(pics[1])
        sort = {"pics": {str(p): {"cat": "good", "framing": "upper body", "outfit": "coat", "place": "park", "w": 1024,
                                  "h": 1024, "warn": [], "why": ""} for p in pics}}
        sort["pics"][str(pics[0])].update(w=2048, h=2048)
        sort["pics"][str(pics[1])].update(w=640, h=640)
        sort["pics"][str(pics[3])].update(cat="alike", why="one of 4 alike")
        F._save(DS, "sort.json", sort)
        answers = {pics[0].name: {"angle": "front", "pose": "standing", "face_box": [1000, 300, 1160, 460]},
                   pics[3].name: {"angle": "back", "pose": "standing"}}
        DSC.ask = lambda url, model, p: {"angle": "front", "pose": "standing", "expression": "neutral",
                                         "lighting": "daylight", "face_box": None, "detail_box": None, "detail": "",
                                         "W": 0, "H": 0, **answers.get(Path(p).name, {})}
        for line in DSC.run(DS, "http://x", "m"):
            pass
        r = DSC.result(DS)
        kinds = {(i["kind"], Path(i["path"]).name) for i in r["items"]}
        need(("add", pics[3].name) in kinds, f"the back view is not suggested: {kinds}")
        need(("upscale", pics[1].name) in kinds, f"the small picture is not suggested: {kinds}")
        need(("crop", pics[0].name) in kinds, f"the small face is not suggested: {kinds}")
        need(any("side" in g for g in r["gaps"]), r["gaps"])
        both = DSC._crops("p.png", "p.png", {"face_box": [535, 350, 725, 525], "detail_box": [490, 250, 795, 425],
                                             "detail": "a wreath"}, 1344, 1728, 896, 1024)
        need(len(both) == 1 and "face and wreath" in both[0]["label"], f"overlapping crops not merged: {both}")
        crop = next(i for i in r["items"] if i["kind"] == "crop")
        add = next(i for i in r["items"] if i["kind"] == "add")
        out = list(DSC.apply(DS, [crop["id"], add["id"]]))
        new = list(pics[0].parent.glob(pics[0].stem + "_face*.png"))
        need(new and F.pin_of(F.pins(DS), new[0]) == "keep" and F.pin_of(F.pins(DS), pics[3]) == "keep", out[-1])
    finally:
        for f in pics[0].parent.glob(pics[0].stem + "_face*.png"):
            f.unlink(missing_ok=True)
        DSC.ask, DSC._enlarge = old_ask, old_enl
        F.meta_save(DS, old_meta)
        (F.root(DS) / ".lsflow" / "detail.json").unlink(missing_ok=True)
        if old_sort is None:
            (F.root(DS) / ".lsflow" / "sort.json").unlink(missing_ok=True)
        else:
            F._save(DS, "sort.json", old_sort)


@check("speed: a launch script's type is remembered")
def _speed():
    G._TYPE_CACHE.clear()
    t = 'accelerate launch sdxl_train_network.py --output_name "pipILLV1"\n'
    need(G.script_type("x.sh", t) == "illustrious" and len(G._TYPE_CACHE) == 1, "type cache")


@check("a run stopped before its final LoRA counts as not run")
def _stoppedrun():
    import types as _t
    d = Path(tempfile.mkdtemp())
    try:
        (d / "model").mkdir()
        sc = d / "pipILLV1.sh"
        sc.write_text(f'accelerate launch sdxl_train_network.py --output_dir "{d / "model"}" --output_name "pipILLV1"\n')
        run = _t.SimpleNamespace(script=str(sc), started=time.time())
        need(not sdqueue.wrote_final(run), "no final LoRA, but counted as written")
        (d / "model" / "pipILLV1.safetensors").write_bytes(b"x")
        need(sdqueue.wrote_final(run), "final LoRA not seen")
    finally:
        shutil.rmtree(d, ignore_errors=True)


@check("the steps run in the natural order: Setup before the usable scan")
def _steporder():
    import dsflow as F
    keys = [k for _, k, _ in F.STEPS]
    need(keys == ["folder", "setup", "scan", "sort", "select", "resize", "tags", "review", "script"], keys)
    need([n for n, _, _ in F.STEPS] == list(range(1, 10)), "step numbers")


@check("sentence captions of a character begin 'trigger, a class word, ...'")
def _classword():
    import captioner as C
    old = dict(C.PURPOSE)
    try:
        C.PURPOSE.update(value="character", **{"class": "robot"})
        need(C.clean("pip sits on a bench", "pip") == "pip, a robot, sits on a bench", C.clean("pip sits on a bench", "pip"))
        need(C.clean("A robot stands in the rain", "pip") == "pip, a robot, stands in the rain", "subject not replaced")
        need("pip, a robot," in C.build_prompt("sentences", "pip", "hair colour", 3, 3), "prompt rule missing")
        C.PURPOSE.update(value="style")
        need(C.clean("pip sits", "pip") == "pip sits", "style captions changed")
    finally:
        C.PURPOSE.clear(); C.PURPOSE.update(old)


@check("fixed features: out of tags and sentences, the class word goes with the gender")
def _fixed():
    import dsflow as F
    import dscaptions
    import fixedfeat as FX
    ts = sorted(["orange visor", "goggles", "male", "man", "1boy"], key=lambda t: (-len(t), t))
    need(FX.strip_tags("pip, 1boy, orange visor, standing, woman", ts, "pip") == "pip, standing, woman", "tags")
    got = FX.strip_sentences("pip wears an orange visor and stands in a female crowd near a man.", ts, "pip")
    need(got == "pip stands in a female crowd.", got)
    got = FX.strip_sentences("pip walks along a street, his goggles reflect the light, the sky is blue.", ts, "pip")
    need(got == "pip walks along a street, the sky is blue.", got)
    m = F.meta(DS)
    old = m.get("fixed")
    try:
        FX.save(DS, [{"word": "red background", "wrong": "red, background"}])
        need(not FX.drops_class(DS) and FX.class_word(DS) == m.get("class_word", "person"), "class word kept")
        need(len(FX.check(DS)) == 8, f"step 8 check: {len(FX.check(DS))}")
        FX.save(DS, [{"word": "red background", "wrong": ""}, {"word": "male", "wrong": "man"}])
        need(FX.drops_class(DS) and FX.class_word(DS) == "", "class word dropped with the gender")
        need("NEVER name or describe these" in FX.prompt_rule(DS, DS), "prompt rule")
        FX.take_out(DS)
        cap = dscaptions.read_set(F.images(DS)[0], ".txt")
        need("red background" not in cap and "person" not in cap, cap)
    finally:
        m = F.meta(DS)
        m["fixed"] = old or []
        F.meta_save(DS, m)
    return "tags, sentences, class word, step 8"


@check("step 8: tags across the dataset (count, rename, add, delete, undo)")
def _dstags():
    import dsflow as F
    import dstags
    m = F.meta(DS)
    keep = {k: m.get(k) for k in ("types", "trigger")}
    files = [p.with_suffix(".txt") for p in F.images(DS)]
    before = [f.read_text() for f in files]
    try:
        m["types"], m["trigger"] = ["illustrious"], "selftest_set"
        F.meta_save(DS, m)
        for i, f in enumerate(files):
            f.write_text(f"selftest_set, a person, picture {i}\n")
        files[0].write_text("selftest_set, a person, blue_eyes, red background\n")
        files[1].write_text("selftest_set, blue eyes, a person\n")
        ext, rows, n = dstags.counts(DS)
        d = dict(rows)
        need(ext == ".txt" and n == len(files) and "selftest_set" not in d, f"{ext} {n} {rows}")
        need(d.get("blue_eyes") == 1 and d.get("blue eyes") == 1 and d.get("a person") == len(files), rows)
        need([r[0] for r in rows] == sorted((r[0] for r in rows), key=lambda t: (t.replace("_", " ").lower(), t)), rows)
        dstags.rename(DS, "blue_eyes", "blue eyes")
        need(dict(dstags.counts(DS)[1]).get("blue eyes") == 2 and "blue_eyes" not in dict(dstags.counts(DS)[1]), "rename")
        dstags.add(DS, "solo", "after")
        dstags.add(DS, "simple background", "end")
        first = files[2].read_text().strip()
        need(first.startswith("selftest_set, solo, ") and first.endswith(", simple background"), first)
        dstags.delete(DS, "a person, red background")
        d = dict(dstags.counts(DS)[1])
        need("a person" not in d and "red background" not in d and d.get("solo") == len(files), d)
        for _ in range(4):
            dstags.undo(DS)
        need([f.read_text() for f in files][:2] == ["selftest_set, a person, blue_eyes, red background\n",
                                                    "selftest_set, blue eyes, a person\n"], "undo")
        need(dstags.undo(DS) == "Nothing to undo.", "undo empty")
    finally:
        for f, t in zip(files, before):
            f.write_text(t)
        m = F.meta(DS)
        m.update(keep)
        F.meta_save(DS, m)
    return "spellings apart, rename, add after trigger / at end, delete, undo ×4"


@check("a FLUX.2 or Z-Image run with the other model's VAE is refused before it starts (also through script variables)")
def _musubi_vae():
    import struct
    import sdgui
    tmp = Path(tempfile.mkdtemp())

    def vae(name, ch):
        head = json.dumps({"decoder.conv_in.weight": {"dtype": "F16", "shape": [512, ch, 3, 3], "data_offsets": [0, 0]},
                           "decoder.up_blocks.0.x": {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}}).encode()
        f = tmp / name
        f.write_bytes(struct.pack("<Q", len(head)) + head)
        return f
    f1, f2 = vae("ae_flux1.safetensors", 16), vae("ae_flux2.safetensors", 32)

    def body(script, v):
        return f'VAE="{v}"\naccelerate launch src/musubi_tuner/{script} \\\n  --vae "${{VAE}}" \\\n  --dit x\n'
    bad = sdgui.model_problem(body("flux_2_train_network.py", f1))
    need(bad.startswith("❌") and "FLUX.2" in bad and "16-channel" in bad, bad)
    need(sdgui.model_problem(body("flux_2_train_network.py", f2)) == "", "FLUX.2 AE refused")
    need(sdgui.model_problem(body("zimage_train_network.py", f1)) == "", "FLUX AE refused for Z-Image")
    need("Z-Image" in sdgui.model_problem(body("zimage_train_network.py", f2)), "FLUX.2 AE taken for Z-Image")
    return "FLUX.1 AE refused for FLUX.2, FLUX.2 AE refused for Z-Image, the right ones pass"


@check("LoRA types you use: hidden types leave the lists, a dataset's own types stay")
def _hidden_types():
    import sd_script
    f = sd_script._hidden_file()
    old = f.read_text(encoding="utf-8") if f.is_file() else None
    try:
        all_k = [k for _, k in sd_script.type_choices()]
        sd_script.set_hidden(["sd15", "sd3"])
        shown = [k for _, k in sd_script.shown_choices()]
        need("sd15" not in shown and "sd3" not in shown and len(shown) == len(all_k) - 2, shown)
        need("sd15" in [k for _, k in sd_script.shown_choices(keep=["sd15"])], "keep")
        need(sd_script.hidden_types() == {"sd15", "sd3"}, "saved")
        sd_script.set_hidden([])
        need(len(sd_script.shown_choices()) == len(all_k), "show all")
    finally:
        if old is None:
            f.unlink(missing_ok=True)
        else:
            f.write_text(old, encoding="utf-8")
    return "hide, keep a dataset's own, show all again"


@check("plain SDXL with the look Photo trains with the photo recipe; Illustrious keeps the tested one")
def _photo_recipe():
    import sd_script as SS
    recs = SS.load_recs()
    _, presets = SS.merged_presets()

    def run(tkey, look):
        out, _ = recs.apply(tkey, dict(presets[tkey]), "character", "balanced", 38, {}, None, look=look)
        fl = " ".join(out["flags"])
        return out, fl
    out, fl = run("sdxl", "photo")
    need("--network_alpha 16" in fl and "--network_train_unet_only" in fl and "--text_encoder_lr" not in fl, fl)
    need(1000 <= out["steps"] <= 1800, out["steps"])
    need(out.get("lr") == "5e-5", out.get("lr"))
    out, fl = run("sdxl", "own")
    need("--network_alpha 32" in fl and "--text_encoder_lr 5e-5" in fl, fl)
    out, fl = run("illustrious", "photo")
    need("--network_alpha 32" in fl and "--text_encoder_lr 5e-5" in fl, fl)
    return "photo: alpha 16, UNet only, 1000-1800 steps; Illustrious unchanged"


@check("pictures stored sideways (phone photos) are turned the right way in the file before training")
def _upright():
    from PIL import Image
    import dsflow as F
    import dsrename
    p = sorted(F.images(DS))[0]
    keep = p.read_bytes()
    orig = F.root(DS) / F.ORIGINALS / p.relative_to(F.root(DS))
    had_orig = orig.is_file()
    try:
        im = Image.new("RGB", (60, 40), (200, 50, 50))
        im.paste((20, 20, 220), (0, 0, 10, 40))                          # a blue stripe on the left
        ex = Image.Exif()
        ex[0x0112] = 6                                                    # "turn 90° clockwise to show"
        fmt = "JPEG" if p.suffix.lower() in (".jpg", ".jpeg") else "PNG"
        im.save(p, format=fmt, exif=ex.tobytes())
        npz = p.with_name(p.stem + "_0060x0040_sdxl.npz")
        npz.write_bytes(b"x")
        need(dsrename.sideways(DS) == [p], dsrename.sideways(DS))
        msg = dsrename.upright(DS)
        need(msg.startswith("1 pictures were stored sideways"), msg)
        with Image.open(p) as im2:
            need(im2.size == (40, 60) and im2.getexif().get(0x0112, 1) == 1, (im2.size, dict(im2.getexif())))
            px = im2.convert("RGB").getpixel((20, 2))
            need(px[2] > 150 and px[0] < 100, f"stripe not on top: {px}")      # turned, not just untagged
        need(not npz.exists() and orig.is_file(), "cache kept or original missing")
        need(dsrename.upright(DS) == "", "turned twice")
    finally:
        p.write_bytes(keep)
        if not had_orig:
            orig.unlink(missing_ok=True)
    return "found, turned in the file, tag gone, cache deleted, original kept"


@check("set aside pictures with several people or in black and white, and put them back")
def _dsfilter():
    from PIL import Image
    import datacheck as DC
    import dsfilter
    import dsflow as F
    import sd_prepare
    pics = sorted(F.images(DS))[:3]
    before = {p: p.read_bytes() for p in pics}
    old_content, old_meta = DC.content, F.meta(DS)
    try:
        Image.new("RGB", (64, 64), (120, 100, 70)).save(pics[0])            # sepia: one colour
        Image.effect_mandelbrot((64, 64), (-2, -1.5, 1, 1.5), 40).convert("RGB").save(pics[1])
        im = Image.new("RGB", (64, 64), (200, 30, 30))
        im.paste((20, 60, 220), (32, 0, 64, 64))
        im.save(pics[2])                                                    # colour, and 3 people (below)
        need(dsfilter.is_mono(pics[0]) and dsfilter.is_mono(pics[1]) and not dsfilter.is_mono(pics[2]), "mono")
        asked = []
        DC.content = lambda url, model, p, timeout=600.0, detail=False: (asked.append(p.name),
                                                                         {"people": 3 if p == pics[2] else 1})[1]
        m = F.meta(DS)
        m["pins"] = {**(m.get("pins") or {}), F._pin_key(pics[1]): "keep"}  # pinned: stays
        F.meta_save(DS, m)
        n0 = len(F.images(DS))
        out = list(dsfilter.run(DS, ["mono", "people"], "http://x", "selftest-model"))
        need(out[-1].startswith("✔ 2 of"), out[-1])
        left = {p.name for p in F.images(DS)}
        need(pics[0].name not in left and pics[2].name not in left and pics[1].name in left, left)
        need(len(F.images(DS)) == n0 - 2, "count")
        asked.clear()
        list(dsfilter.run(DS, ["people"], "http://x", "selftest-model"))
        need(not asked, f"asked again: {asked}")                            # the answers are kept
        need(dsfilter.undo(DS).startswith("✔ 2"), "undo")
        need(len(F.images(DS)) == n0 and not dsfilter.info(DS), "all back")
    finally:
        DC.content = old_content
        F.meta_save(DS, old_meta)
        for p, b in before.items():
            p.write_bytes(b)
        c = sd_prepare._dc_cache_load()
        for k in [k for k in c if k.endswith("|selftest-model")]:
            c.pop(k)
        sd_prepare._dc_cache_save(c)
    return "sepia and grey found, colour kept, 3 people found, pins stay, answers kept, put back"


@check("review and export: the check at the end")
def _export_check():
    import lmexport as LX
    need(LX.view("no_such_run.log") is None, "a missing run")
    need(LX.check_step([])[0] == "❌", "an unfinished export")
    f = TMP / "exp" / "x.safetensors"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"lora")
    import hashlib
    sha = hashlib.sha256(b"lora").hexdigest()
    (f.parent / "x.metadata.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    need(LX.check_step([], f, sha)[0] == "✔", LX.check_step([], f, sha))
    need(LX.check_step([], f, "0" * 64)[0] == "❌", "another hash")
    return "missing run, hash, metadata"


@check("rough sort of a big dataset: the best kept, the rest to _reserve, and back")
def _rough():
    import dsflow as F
    import dssort
    before = len(F.candidates(DS))
    need(before >= 4, f"{before} pictures")
    lines = list(dssort.rough_run(DS, F.meta(DS)["types"] or ["sdxl"], 3))
    try:
        need(lines[-1] == "done" and lines[-2].startswith("✔"), lines[-2:])
        need(len(F.candidates(DS)) == 3 and dssort.rough_info(DS)["kept"] == 3, len(F.candidates(DS)))
    finally:
        msg = dssort.rough_undo(DS)
    need(len(F.candidates(DS)) == before and dssort.rough_info(DS) is None, msg)
    need(dssort.rough_target(DS) >= 40, dssort.rough_target(DS))
    return f"3 of {before} kept, all back; keeps {dssort.rough_target(DS)} for this dataset"


@check("a run whose launch script is gone is read from the copy kept with its log")
def _script_copy():
    import sdgui as S
    import sd_script
    import training_ui as T
    d = TMP / "logcopy"
    ds = TMP / "logcopy_ds" / "robo"
    d.mkdir(parents=True, exist_ok=True)
    ds.mkdir(parents=True, exist_ok=True)
    old = S.LOG_DIR
    S.LOG_DIR = d
    try:
        log = d / "20261130_071051_roboSDXLV1.log"
        log.write_text(f"##LS_SCRIPT {ds / 'roboSDXLV1.sh'}\n--- exited with code 0 --- (ran 0:01:00)\n", encoding="utf-8")
        (d / "20261130_071051_roboSDXLV1.sh").write_text('OUTPUT_DIR="${TRAIN_DIR}/model"\n', encoding="utf-8")
        T._LOGSCRIPT.clear()
        sc = T.log_script(log)
        need(sc.endswith("20261130_071051_roboSDXLV1.sh") and Path(sc).parent == d, sc)
        need(sd_script.script_home(sc) == ds, sd_script.script_home(sc))
        need(T.script_info(sc)["dataset"] == "robo", T.script_info(sc)["dataset"])
    finally:
        S.LOG_DIR = old
        T._LOGSCRIPT.clear()
    return "found, dataset robo"


@check("launch script names count up (V1, V2, ...)")
def _names():
    sc, presets = sd_script.merged_presets()
    tkey = "sdxl" if "sdxl" in presets else sorted(presets)[0]
    p = sd_script.make_plan(DS, tkey)
    lora = dsfiles.lora_path(DS)
    base, n = sd_script.next_script_version(lora, p["script_text"])
    need(base, "no base name in the script")
    f = lora / p["filename"]
    f.write_text(sd_script.set_script_version(p["script_text"], base, n))
    base2, n2 = sd_script.next_script_version(lora, f.read_text())
    need(n2 == n + 1, f"after V{n} the next is V{n2}")
    f.unlink()
    return f"{base}V{n} → {base2}V{n2}"


# ---------------------------------------------------------------- dataset steps
@check("dataset steps: overview")
def _flow():
    import dsflow as F
    ov = F.overview([DS])
    need(ov and ov[0]["n"] == 8, f"overview: {ov}")
    return f"next step {ov[0]['next']}"


@check("test pictures: ComfyUI's name for a renamed or moved model file")
def _comfy_names():
    import comfytest as CT
    names = ["Anima/anime/anima-base-v1.0.safetensors", "Anima/furry/NovaFurryAMV30.safetensors"]
    need(CT.match_name("Anima/furry/novaFurryAM_v30.safetensors", names) == names[1], "renamed file not found")
    need(CT.match_name("anima-base-v1.0.safetensors", names) == names[0], "moved file not found")
    need(CT.match_name("gone.safetensors", names) == "", "a missing file was matched")
    return "renamed, moved and missing files"


@check("Anima: a wrong VAE stops the run before it starts")
def _anima_vae():
    import json, struct, tempfile
    import sdgui as G
    with tempfile.TemporaryDirectory() as d:
        def mk(name, shape):
            h = json.dumps({"decoder.conv_in.weight": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 2]},
                            "decoder.up_blocks.0.x": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
            p = Path(d) / name
            p.write_bytes(struct.pack("<Q", len(h)) + h + b"\0\0")
            return p
        good, bad = mk("qwen_image_vae.safetensors", [384, 16, 3, 3, 3]), mk("qwen_image_2.1_vae.safetensors", [1152, 64, 1, 3, 3])
        need(G.model_problem(f'accelerate launch anima_train_network.py --vae "{good}"') == "", "right VAE refused")
        need("qwen_image_vae" in G.model_problem(f'accelerate launch anima_train_network.py --vae "{bad}"'), "wrong VAE let through")
    return "64-channel VAE refused, Qwen-Image VAE accepted"


@check("MOSS-Image: files recognised, the W4A8 text encoder refused, script, test pictures, API workflows")
def _moss():
    import json, struct, tempfile
    import sdgui as G
    import model_guide as MG
    import sd_script
    import comfytest as CT

    with tempfile.TemporaryDirectory() as d:
        def mk(name, keys):
            h = json.dumps({k: {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 2]} for k in keys}).encode()
            p = Path(d) / name
            p.write_bytes(struct.pack("<Q", len(h)) + h + b"\0\0")
            return p
        dit = mk("moss_image_sft_int8_convrot.safetensors", ["video_embedder.weight", "text_embedder.proj.weight",
                                                               "layers.0.proj.qkv.weight", "layers.0.proj.qkv.comfy_quant"])
        te = mk("qwen3.5_9b_int8_convrot.safetensors", ["model.language_model.embed_tokens.weight",
                                                        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                                                        "model.language_model.layers.0.linear_attn.in_proj_qkv.comfy_quant"])
        gq = mk("qwen3.5_9b_w4a8_gptq.safetensors", ["model.language_model.layers.0.linear_attn.in_proj_qkv.qweight",
                                                     "model.language_model.layers.0.linear_attn.in_proj_qkv.scales"])
        st = mk("qwen3.5_9b_uncensored_int8_convrot.safetensors",
                ["model.language_model.layers.1.linear_attn.in_proj_qkv.weight",
                 "model.language_model.layers.1.linear_attn.in_proj_qkv.comfy_quant",
                 "model.language_model.layers.1.linear_attn.in_proj_qkv.input_scale"])
        kinds = [MG.identify(str(p)).get("kind") for p in (dit, te, gq, st)]
        need(kinds == ["moss_image", "qwen35_9b", "qwen35_gptq", "qwen35_static"], f"kinds: {kinds}")
        need(MG.identify(str(dit)).get("quant") == "int8_convrot", "int8 file not marked")
        cmd = 'accelerate launch moss_image_train_network.py --text_encoder "{}" --vae x'
        need(G.model_problem(cmd.format(te)) == "", "int8 text encoder refused")
        need("qwen3.5_9b_int8_convrot" in G.model_problem(cmd.format(gq)), "W4A8 text encoder let through")
        need("input scales" in G.model_problem(cmd.format(st)), "int8 text encoder with input scales let through")
    t = sd_script.make_plan(DS, "moss")["script_text"]
    for x in ("moss_image_train_network.py", "networks.lora_generic", "--cache_text_encoder_outputs",
              "--network_train_unet_only", "truncated_logit_normal"):
        need(x in t, f"script lacks {x}")
    need(CT.family("moss") == "moss", "no test-picture family")
    wf = {"kind": "unet", "unet": "m.safetensors", "clip": "q.safetensors", "clip_type": "moss_image", "vae": "v",
          "steps": 25, "cfg": 2.5, "sampler": "er_sde", "scheduler": "simple", "width": 1024, "height": 1024,
          "latent_node": "EmptyFlux2LatentImage",
          "slg": {"double_layers": "", "single_layers": "22", "start_percent": 0.0, "end_percent": 0.5}}
    g = CT.graph(wf, "x.safetensors", "pip", 1, "t")
    need(g["8"]["class_type"] == "EmptyFlux2LatentImage", "latent node")
    need(g["9"]["inputs"]["model"] == ["5g", 0] and g["5g"]["inputs"]["model"] == ["5", 0], "skip-layer node")
    need(CT._pick(["moss/moss_image_base_bf16.safetensors", "moss_image_sft_int8_convrot.safetensors"], ("moss",),
                  ("sftint8", "sft", "int8", "")) == "moss_image_sft_int8_convrot.safetensors", "SFT int8 first")
    api = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors", "weight_dtype": "default"}},
           "2": {"class_type": "ModelAttentionBackend", "inputs": {"attention": "comfy kitchen attention", "model": ["1", 0]}},
           "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "q.safetensors", "type": "moss_image"}},
           "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "worst quality", "clip": ["3", 0]}},
           "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a robot", "clip": ["3", 0]}},
           "6": {"class_type": "EmptyLatentImage", "inputs": {"width": 1280, "height": 1920, "batch_size": 1}},
           "7": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["4", 0],
                                                      "latent_image": ["6", 0], "steps": 20, "cfg": 3,
                                                      "sampler_name": "er_sde", "scheduler": "sgm_uniform",
                                                      "denoise": 1, "seed": 1}}}
    r = CT.read_workflow(api)
    need((r["unet"], r["clip_type"], r["steps"], r["cfg"], r["sampler"], r["scheduler"], r["width"], r["height"],
          r["negative"], r.get("attention")) == ("m.safetensors", "moss_image", 20, 3.0, "er_sde", "sgm_uniform", 1280,
                                                 1920, "worst quality", "comfy kitchen attention"), f"API read: {r}")
    need(CT.graph(r, "x.safetensors", "pip", 1, "t")["5a"]["class_type"] == "ModelAttentionBackend", "attention node")
    ui = {"nodes": [{"id": 1, "type": "KSampler", "inputs": [{"name": "negative", "link": 1}],
                     "widgets_values_named": {"steps": 20, "denoise": 1}},
                    {"id": 2, "type": "CLIPTextEncode", "inputs": [{"name": "text", "link": 2}],
                     "outputs": [{"name": "CONDITIONING"}], "widgets_values_named": {}},
                    {"id": 3, "type": "PrimitiveNode", "outputs": [{"name": "STRING"}],
                     "widgets_values_named": {"value": "blurry"}}],
          "links": [[1, 2, 0, 1, 2, "CONDITIONING"], [2, 3, 0, 2, 1, "STRING"]]}
    need(CT.read_workflow(ui)["negative"] == "blurry", "negative from a primitive node")
    return "DiT / int8 / W4A8 told apart, script, test graph, API workflow read"


@check("applications-menu shortcut (made in a throw-away folder)")
def _shortcut():
    import os, tempfile, subprocess
    import shortcut as SC
    if not SC.possible()[0]:
        return "not a Linux desktop: skipped"
    with tempfile.TemporaryDirectory() as d:
        old = os.environ.get("XDG_DATA_HOME")
        os.environ["XDG_DATA_HOME"] = d
        try:
            launcher_old = SC.LAUNCHER
            SC.LAUNCHER = Path(d) / "lorastudio-launch.sh"
            need(SC.make().startswith("✔") and SC.exists(), "shortcut not made")
            t = SC.entry().read_text()
            need("Exec=\"" in t and "Icon=" in t and SC.ICON.is_file(), "desktop entry")
            r = subprocess.run(["bash", "-n", str(SC.LAUNCHER)], capture_output=True, text=True)
            need(r.returncode == 0, f"launcher script: {r.stderr}")
            need(SC.remove().startswith("✔") and not SC.exists(), "not removed")
        finally:
            SC.LAUNCHER = launcher_old
            if old is None:
                os.environ.pop("XDG_DATA_HOME", None)
            else:
                os.environ["XDG_DATA_HOME"] = old
    return "made, checked, removed"


@check("no Hugging Face token in launch scripts; Z-Image Turbo strength 1.3")
def _token_strength():
    import sdgui as G
    import sd_settings
    import comfytest as CT
    old = '#!/bin/bash\n# Hugging Face token (fill in if needed)\nexport HF_TOKEN="hf_secret123"\necho x\n'
    new, had = sd_settings.scrub_hf(old)
    need(had and "hf_secret123" not in new and 'export HF_TOKEN\n' in new, "token not taken out")
    need(sd_settings.scrub_hf(new) == (new, False), "not the same on a second pass")
    need("hf_secret" not in G.fix_flags(old)[0], "fix_flags keeps the token")
    g = CT.graph({"kind": "ckpt", "ckpt": "m", "steps": 8, "cfg": 1, "sampler": "euler", "scheduler": "simple",
                  "width": 64, "height": 64, "lora_strength": CT.lora_strength("zimage")}, "x", "p", 1, "t")
    need(g["5"]["inputs"]["strength_model"] == 1.3 and CT.lora_strength("sdxl") == 1.0, "strength")
    return "token read at run time, strength 1.3"


@check("test pictures: a model loader's own settings are kept (an int8 loader)")
def _loader_inputs():
    import comfytest as CT
    d = {"nodes": [{"id": 1, "type": "OTUNetLoaderW8A8", "widgets_values_named": {
        "unet_name": "a.safetensors", "model_type": "anima", "lora_mode": "x", "weight_dtype": "int8"}},
        {"id": 2, "type": "CLIPLoader", "widgets_values_named": {"clip_name": "q.safetensors", "type": "x"}},
        {"id": 3, "type": "VAELoader", "widgets_values_named": {"vae_name": "v.safetensors"}}], "links": []}
    wf = CT.read_workflow(d)
    g = CT.graph(wf, "l", "p", 1, "t")
    need(g["1"]["class_type"] == "OTUNetLoaderW8A8" and g["1"]["inputs"]["lora_mode"] == "x"
         and g["1"]["inputs"]["unet_name"] == "a.safetensors" and "weight_dtype" in g["1"]["inputs"], g["1"])
    g = CT.graph({**wf, "unet_node": "UNETLoader", "unet_inputs": {}}, "l", "p", 1, "t")
    need(g["1"]["inputs"].get("weight_dtype") == "default", "UNETLoader without settings")
    return "kept, UNETLoader default"


@check("musubi scripts check the model files first (ComfyUI int8/fp8, Qwen3-VL)")
def _musubi_files():
    import Lora_Datatypes as L
    txt = L.render_musubi_script("/x", "/y", "plan", "cmd", {}, dict(L.PRESETS["zimage"]), 1)
    need("<<'PYFILES'" in txt and '"text_encoder=${TEXT_ENCODER}"' in txt, "no model file check in stage 1")
    need("'model.embed_tokens.weight'" in txt, "no Qwen3 text-model check")
    return "stage 1 reads the headers"


@check("test pictures: Z-Image (shift, GGUF loaders)")
def _zimage_graph():
    import comfytest as CT
    need(CT.family("zimage") == "zimage" and CT.family("zimagebase") == "zimage", "Z-Image family")
    wf = {"kind": "unet", "unet": "z.gguf", "unet_node": "UnetLoaderGGUF", "clip": "q.gguf", "clip_node": "CLIPLoaderGGUF",
          "clip_type": "lumina2", "vae": "ae.safetensors", "shift": 3.0, "steps": 8, "cfg": 1.0,
          "sampler": "res_multistep", "scheduler": "simple", "width": 832, "height": 1216}
    g = CT.graph(wf, "x.safetensors", "pip", 1, "t")
    need(g["1"]["class_type"] == "UnetLoaderGGUF" and "weight_dtype" not in g["1"]["inputs"], "GGUF unet loader")
    need(g["2"]["class_type"] == "CLIPLoaderGGUF" and g["1s"]["inputs"]["shift"] == 3.0, "GGUF clip / shift")
    need(CT._pick(["ZImageTurbo/z_image_turbo_bf16.safetensors", "ZImageTurbo/z_image_turbo_int8_convrot.safetensors",
                   "z_image_bf16.safetensors"], ("zimage", "turbo"), ("int8", "fp8", "bf16")).endswith("int8_convrot.safetensors"),
         "int8 Turbo first")
    return "GGUF loaders, shift 3, int8 picked"


@check("your pictures made with the LoRA (step 5)")
def _own():
    import gapfill as GF
    rows = GF.own_pictures(DS)
    need(isinstance(rows, list), "own_pictures is not a list")
    need(GF.what_text({"bad": "x"}).startswith("✗") and GF.what_text({"framing": "close-up"}) == "✓ close-up",
         "what_text")
    return f"{len(rows)} picture(s)"


@check("dataset steps: repeat folder rename (10 → 20 → 10)")
def _repeats():
    import dsflow as F
    msg = F.rename_repeats(DS, 20)
    need(msg and not msg.startswith("⚠"), f"rename: {msg!r}")
    need((dsfiles.lora_path(DS) / f"20_{DS}").is_dir(), "20_ folder missing")
    F.rename_repeats(DS, 10)
    need((dsfiles.lora_path(DS) / f"10_{DS}").is_dir(), "renaming back failed")


# ---------------------------------------------------------------- captions
@check("captions: purposes and cleaning")
def _captions():
    import captioner as CAP
    need(CAP.PURPOSE, "no purposes")
    out = CAP.clean("Caption: A photo of a person standing, red background.", "selftest_set")
    need(isinstance(out, str) and "selftest_set" in out and not out.lower().startswith("caption"), f"clean gave {out!r}")
    line, _ = CAP.clean_tags("Red Background, person, person, standing", "selftest_set", "", 10)
    need(line.startswith("selftest_set") and line.count("person") == 1, f"clean_tags gave {line!r}")


# ---------------------------------------------------------------- ComfyUI test pictures
TINY_WF = {
    "nodes": [
        {"id": 1, "type": "CheckpointLoaderSimple", "widgets_values_named": {"ckpt_name": "model.safetensors"}},
        {"id": 2, "type": "CLIPTextEncode", "inputs": [], "widgets_values_named": {"text": "masterpiece, best quality\n\na cat"}},
        {"id": 3, "type": "CLIPTextEncode", "inputs": [], "widgets_values_named": {"text": "blurry"}},
        {"id": 4, "type": "EmptyLatentImage", "widgets_values_named": {"width": 832, "height": 1216}},
        {"id": 5, "type": "KSampler", "inputs": [{"name": "positive", "link": 10}, {"name": "negative", "link": 11}],
         "widgets_values_named": {"steps": 28, "cfg": 5.5, "sampler_name": "euler_ancestral", "scheduler": "normal",
                                  "denoise": 1.0}},
    ],
    "links": [[10, 2, 0, 5, 1, "CONDITIONING"], [11, 3, 0, 5, 2, "CONDITIONING"]],
}


@check("test pictures: a new LoRA file gets a new name in ComfyUI; prompts are the trained captions with the trigger")
def _comfy_fresh():
    import comfytest as CT
    import dsflow as F
    tmp = Path(tempfile.mkdtemp())
    f = tmp / "x_V1.safetensors"
    f.write_bytes(b"one")
    old = CT.lora_names
    CT.lora_names = lambda url: []
    try:
        c1, n1 = CT._stage(f, "http://x", tmp)
        time.sleep(0.01)
        f.write_bytes(b"two!")
        c2, n2 = CT._stage(f, "http://x", tmp)
        need(n1 != n2 and c1.name.startswith("x_V1_") and c1.read_bytes() == b"one", f"{n1} {n2}")
        need(CT._stamp(f) != "" and CT._stamp(tmp / "gone") == "", "stamp")
    finally:
        CT.lora_names = old
    m = F.meta(DS)
    keep = m.get("trigger")
    m["trigger"] = "zqx"
    F.meta_save(DS, m)
    try:
        info = {"dataset": DS, "text": "", "out_dir": tmp, "out_name": "x_V1"}
        need(CT._with_trigger(info, "a cat") == "zqx, a cat" and CT._with_trigger(info, "ZQX, a cat") == "ZQX, a cat",
             "trigger")
        pr = CT.prompts_for(info, 2)
        need(pr and all(p["text"].lower().startswith("zqx") or "zqx" in p["text"].lower() for p in pr), pr)
        need(CT.prompts_for(info, 2) == pr, "kept while the captions stay")
        (CT.compare_dir(info) / "prompts.json").write_text(json.dumps([{"text": "old", "seed": 1, "from": "gone.png"}] * 2))
        need(CT.prompts_for(info, 2) == pr, "stale prompts not picked again")
    finally:
        m = F.meta(DS)
        m["trigger"] = keep
        F.meta_save(DS, m)
    return "new name per file, pictures per file, trigger in every prompt"


@check("Chroma test pictures: GGUF loaders, T5 options and the custom sampler read from a workflow")
def _comfy_chroma():
    import comfytest as CT

    def n(typ, inputs):
        return {"class_type": typ, "inputs": inputs}
    api = {"1": n("LoaderGGUF", {"gguf_name": "C/chroma.gguf"}),
           "2": n("ClipLoaderGGUF", {"clip_name": "t5/t5.gguf", "type": "chroma", "device": "default"}),
           "3": n("ModelSamplingAuraFlow", {"shift": 1, "sampling": "flow", "model": ["1", 0]}),
           "4": n("VAELoader", {"vae_name": "Flux/ae.safetensors"}),
           "5": n("T5TokenizerOptions", {"min_padding": 1, "min_length": 0, "clip": ["2", 0]}),
           "6": n("CLIPTextEncode", {"text": "", "clip": ["5", 0]}),
           "7": n("CLIPTextEncode", {"text": "", "clip": ["5", 0]}),
           "8": n("CFGGuider", {"cfg": 1, "model": ["3", 0], "positive": ["7", 0], "negative": ["6", 0]}),
           "9": n("KSamplerSelect", {"sampler_name": "euler"}),
           "10": n("BasicScheduler", {"scheduler": "beta", "steps": 10, "denoise": 1, "model": ["3", 0]}),
           "11": n("RandomNoise", {"noise_seed": 1}),
           "12": n("EmptySD3LatentImage", {"width": 768, "height": 1024, "batch_size": 1}),
           "13": n("SamplerCustomAdvanced", {"noise": ["11", 0], "guider": ["8", 0], "sampler": ["9", 0],
                                             "sigmas": ["10", 0], "latent_image": ["12", 0]})}
    w = CT.read_workflow(api)
    need((w["kind"], w["unet"], w["unet_node"], w["clip_node"], w["clip_type"]) ==
         ("unet", "C/chroma.gguf", "LoaderGGUF", "ClipLoaderGGUF", "chroma"), w)
    need((w["steps"], w["cfg"], w["sampler"], w["scheduler"], w["shift"]) == (10, 1.0, "euler", "beta", 1.0), w)
    need(w.get("t5_options") == {"min_padding": 1, "min_length": 0}, w.get("t5_options"))
    g = CT.graph(w, "mine.safetensors", "p", 1, "t")
    need(g["1"]["inputs"].get("gguf_name") == "C/chroma.gguf" and "unet_name" not in g["1"]["inputs"], g["1"])
    need(g["6"]["inputs"]["clip"] == ["5t", 0] and g["5t"]["inputs"]["clip"] == ["5", 1], "T5 options after the LoRA")
    need(CT.family("chroma") == "chroma" and "chroma" in CT.OWN, "Chroma family")
    return "Chroma: GGUF loaders, T5 tokenizer options and SamplerCustomAdvanced read; built-in family"


@check("test pictures: a switch, a Pixaroma size and a speed LoRA are read; built-ins find their files by name")
def _comfy_own():
    import comfytest as CT

    def n(typ, inputs, title=""):
        return {"class_type": typ, "inputs": inputs, "_meta": {"title": title}}
    api = {"1": n("UNETLoader", {"unet_name": "Q/q.safetensors", "weight_dtype": "default"}),
           "2": n("CLIPLoader", {"clip_name": "Q/te.safetensors", "type": "qwen_image", "device": "default"}),
           "3": n("VAELoader", {"vae_name": "Q/vae.safetensors"}),
           "4": n("LoraLoaderModelOnly", {"lora_name": "Q/q-Lightning-4steps.safetensors", "strength_model": 1, "model": ["1", 0]}),
           "5": n("PrimitiveBoolean", {"value": True}),
           "6": n("ComfySwitchNode", {"switch": ["5", 0], "on_false": ["1", 0], "on_true": ["4", 0]}),
           "7": n("ModelSamplingAuraFlow", {"shift": 3.1, "model": ["6", 0]}),
           "8": n("PrimitiveInt", {"value": 50}), "9": n("PrimitiveInt", {"value": 4}),
           "10": n("ComfySwitchNode", {"switch": ["5", 0], "on_false": ["8", 0], "on_true": ["9", 0]}),
           "11": n("PixaromaResolution", {"ResolutionState": json.dumps({"mode": "preset", "w": 768, "h": 1024})}),
           "12": n("EmptySD3LatentImage", {"width": ["11", 0], "height": ["11", 1], "batch_size": 1}),
           "13": n("CLIPTextEncode", {"text": "", "clip": ["2", 0]}),
           "14": n("CLIPTextEncode", {"text": "blurry", "clip": ["2", 0]}),
           "15": n("KSampler", {"seed": 1, "steps": ["10", 0], "cfg": 1, "sampler_name": "euler", "scheduler": "simple",
                                "denoise": 1, "model": ["7", 0], "positive": ["13", 0], "negative": ["14", 0],
                                "latent_image": ["12", 0]})}
    w = CT.read_workflow(api)
    need((w["steps"], w["width"], w["height"], w["shift"]) == (4, 768, 1024, 3.1), w)
    need(w.get("extra_loras") == [{"name": "Q/q-Lightning-4steps.safetensors", "strength": 1.0}], w.get("extra_loras"))
    api["5"]["inputs"]["value"] = False
    w2 = CT.read_workflow(api)
    need(w2["steps"] == 50 and not w2.get("extra_loras"), w2)
    g = CT.graph(w, "mine.safetensors", "p", 1, "t")
    need(g["5"]["inputs"]["model"] == ["1s", 0] and g["1s"]["inputs"]["model"] == ["1l0", 0], "speed LoRA order")
    old = CT.model_names, CT.lora_names, CT.settings()
    try:
        CT.model_names = lambda url, what="ckpt", node="": {
            "unet": ["elsewhere/qwen-image-2512-int8-ConvRot.safetensors"],
            "clip": ["Qwen/Qwen2.5-VL-7B-Instruct-heretic-int8-convrot.safetensors"],
            "vae": ["Qwen/qwen_image_vae.safetensors"], "ckpt": ["other.safetensors"]}.get(what, [])
        CT.lora_names = lambda url: ["x/Qwen-Image-2512-Lightning-4steps-V1.0-fp32.safetensors"]
        wf, msg = CT.use_builtin("qwen")
        need(wf["unet"] == "elsewhere/qwen-image-2512-int8-ConvRot.safetensors" and msg.startswith("✔"), msg)
        need(wf["extra_loras"][0]["name"].startswith("x/") and wf["steps"] == 4, wf)
        wf, msg = CT.use_builtin("illustrious")
        need(msg.startswith("⚠") and CT.settings()["fixed"]["illustrious"].startswith("masterpiece"), msg)
        need(CT.family("qwenimage") == "qwen", "family")
    finally:
        CT.model_names, CT.lora_names = old[0], old[1]
        CT.save_settings(families=old[2]["families"], fixed=old[2]["fixed"])
    return "switch both ways, Pixaroma size, Lightning kept before the shift, files found in another folder"


@check("test pictures: a workflow saved the normal way is read by name (widget markers, or ComfyUI's list)")
def _comfy_saved():
    import comfytest as CT

    def wf(markers):
        def n(i, typ, vals, names, ins=()):
            inputs = [{"name": a, "type": t, "link": None} for a, t in ins]
            if markers:
                inputs += [{"name": k, "type": "X", "widget": {"name": k}, "link": None} for k in names]
            return {"id": i, "type": typ, "mode": 0, "inputs": inputs, "outputs": [], "widgets_values": vals}
        nodes = [n(1, "CheckpointLoaderSimple", ["my_model.safetensors"], ["ckpt_name"]),
                 n(2, "CLIPTextEncode", ["score_9, best quality\n\na cat"], ["text"], [("clip", "CLIP")]),
                 n(3, "CLIPTextEncode", ["blurry"], ["text"], [("clip", "CLIP")]),
                 n(4, "EmptyLatentImage", [832, 1216, 1], ["width", "height", "batch_size"]),
                 n(5, "KSampler", [7, "fixed", 31, 4.5, "dpmpp_2m", "karras", 1.0],
                   ["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"],
                   [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING")]),
                 n(6, "VAEDecode", [], [])]
        nodes[4]["inputs"][1]["link"], nodes[4]["inputs"][2]["link"] = 1, 2
        for x in nodes:
            x["outputs"] = [{"name": "CONDITIONING"}] if x["type"] == "CLIPTextEncode" else []
        return {"nodes": nodes, "links": [[1, 2, 0, 5, 1, "CONDITIONING"], [2, 3, 0, 5, 2, "CONDITIONING"]]}
    info = {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["my_model.safetensors"]]}}},
            "CLIPTextEncode": {"input": {"required": {"text": ["STRING"], "clip": ["CLIP"]}}},
            "EmptyLatentImage": {"input": {"required": {"width": ["INT"], "height": ["INT"], "batch_size": ["INT"]}}},
            "KSampler": {"input": {"required": {"model": ["MODEL"], "seed": ["INT"], "steps": ["INT"], "cfg": ["FLOAT"],
                                                "sampler_name": [["dpmpp_2m"]], "scheduler": [["karras"]],
                                                "positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
                                                "latent_image": ["LATENT"], "denoise": ["FLOAT"]}}}}
    for d, oi in ((wf(True), None), (wf(False), info)):
        need(CT.unnamed(d) == (oi is not None), "unnamed")
        w = CT.read_workflow(d, oi)
        got = (w["ckpt"], w["steps"], w["cfg"], w["sampler"], w["scheduler"], w["width"], w["height"], w["negative"],
               w["fixed"])
        need(got == ("my_model.safetensors", 31, 4.5, "dpmpp_2m", "karras", 832, 1216, "blurry", "score_9, best quality"),
             got)
    return "new ComfyUI (markers) and older files (ComfyUI's list)"


@check("ComfyUI: reading a workflow and the test graph")
def _comfy():
    import comfytest as CT
    wf = CT.read_workflow(TINY_WF)
    need(wf["ckpt"] == "model.safetensors" and wf["steps"] == 28 and wf["cfg"] == 5.5, f"read: {wf}")
    need((wf["width"], wf["height"]) == (832, 1216), f"size: {wf['width']}x{wf['height']}")
    need(wf["negative"] == "blurry", f"negative: {wf['negative']!r}")
    g = CT.graph(wf, "_lorastudio_test/x.safetensors", "a cat", 1, "t")
    kinds = {v["class_type"] for v in g.values()}
    need({"LoraLoader", "KSampler", "SaveImage"} <= kinds, f"graph nodes: {kinds}")
    eps = {k: Path(f"e{k}") for k in range(1, 11)}
    picked = CT.pick_epochs(eps, Path("final"), 6, 2)
    need([lab for lab, _ in picked] == ["epoch 4", "epoch 5", "epoch 6", "epoch 7", "epoch 8", "final"],
         f"picked {picked}")


# ---------------------------------------------------------------- best mark (in a temporary completed.json)
@check("best-version mark and Completed marks together")
def _best():
    import completed as CP
    old = CP.FILE
    CP.FILE = TMP / "completed.json"
    try:
        CP.set_done("selftest_set", "illustrious", True, lora="selftest_setILLV2")
        CP.set_best("selftest_set", "Illustrious", 1)
        need(CP.best_version("selftest_set", "illustrious") == 1, "best mark not read back")
        CP.set_done("selftest_set", "illustrious", True, lora="selftest_setILLV3")
        need(CP.best_version("selftest_set", "illustrious") == 1, "a Completed mark removed the best mark")
        need(CP.is_done("selftest_set", "illustrious", version=3), "Completed mark lost")
        CP.set_best("selftest_set", "illustrious", None)
        need(CP.best_version("selftest_set", "illustrious") is None, "best mark not removed")
    finally:
        CP.FILE = old


# ---------------------------------------------------------------- self-update: reading a LoraStudio.zip
@check("self-update reads a LoraStudio.zip")
def _selfupdate():
    import zipfile
    import selfupdate as SU
    z = TMP / "LoraStudio.zip"
    with zipfile.ZipFile(z, "w") as zz:
        for name, _ in version.PARTS:
            if (HERE / name).is_file():
                zz.write(HERE / name, f"LoraStudio/{name}")
    pl = SU.plan(z)
    need(pl["zip"]["version"] == version.VERSION and pl["same"], "the version in the zip was not read")
    changed = [r["name"] for r in pl["rows"] if r["state"] != "same"]
    need(not changed, f"the same files show as changed: {changed[:5]}")
    bad = TMP / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zz:
        zz.writestr("x/readme.txt", "no")
    try:
        SU.read_zip(bad)
        raise AssertionError("a zip without version.py was accepted")
    except ValueError:
        pass


# ---------------------------------------------------------------- dataset folder: only <N>_<dataset name> counts
@check("only the repeat folder <N>_<dataset name> is the dataset")
def _onlymain():
    import dsflow as F
    from PIL import Image
    d = dsfiles.lora_path(DS)
    (d / "5_other").mkdir()
    Image.new("RGB", (512, 512)).save(d / "5_other" / "x.png")
    (d / "_reserve").mkdir(exist_ok=True)
    Image.new("RGB", (512, 512)).save(d / "_reserve" / "y.png")
    try:
        st = sd_script.dataset_stats(DS)
        need([r["folder"].name for r in st["rows"]] == [f"10_{DS}"], f"rows: {[r['folder'].name for r in st['rows']]}")
        need(len(F.images(DS)) == 8 and len(F.extra_pictures(DS)) == 2, "pictures outside the repeat folder counted")
        F.set_include_extra(DS, True)
        need(len(F.candidates(DS)) == 10, "the step-2 setting does not add the other pictures")
        note = F.script_saved(DS)
        need(not F.include_extra(DS) and (d / "_extra" / "5_other").is_dir(), f"after a launch script: {note}")
    finally:
        shutil.rmtree(d / "_extra", ignore_errors=True)
        shutil.rmtree(d / "5_other", ignore_errors=True)
        shutil.rmtree(d / "_reserve", ignore_errors=True)
        F.set_include_extra(DS, False)


# ---------------------------------------------------------------- what went wrong, the report, the manual
@check("failed runs are explained in a few words")
def _failcodes():
    import failcodes as FC
    cases = {"OOM": "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB\n--- exited with code 1 ---",
             "NAN": "steps: 10%| | 10/100 [avr_loss=nan]\n--- exited with code 1 ---",
             "IMPORT": "line 3: accelerate: command not found\n--- exited with code 127 ---",
             "ARGS": "train_network.py: error: unrecognized arguments: --foo",
             "EXIT": "--- exited with code 2 ---"}
    for code, log in cases.items():
        e = FC.explain(log)
        need(e and e["code"] == code, f"{code}: got {e and e['code']}")


@check("Report for Claude removes the token and the home folder")
def _report():
    import report as R
    home = str(Path.home())
    out = R.redact(f"HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz123\npath {home}/Datasets/x\nkey sk-abcdefghijklmnopqrstuvwxyz")
    need("hf_abc" not in out and "sk-abc" not in out, "a token is left in the report")
    need(home == "/" or home not in out, "the home folder is left in the report")


@check("the manual has its chapters and pictures")
def _manual():
    import manual as M
    if not M.DIR.is_dir():
        return "not installed yet (an update from before 1.251026d: install the zip once more)"
    ch = M.chapters()
    need(len(ch) >= 5, f"only {len(ch)} chapters")
    missing = []
    import re as _re
    for c in ch:
        for img in _re.findall(r"\]\((img/[^)\s]+)\)", c["file"].read_text(encoding="utf-8")):
            if not (M.DIR / img).is_file():
                missing.append(img)
    need(not missing, f"pictures missing: {missing[:4]}")
    return f"{len(ch)} chapters"


@check("what is installed: missing parts are greyed out")
def _features():
    import features as FT
    import llmlink
    saved, keep = dict(FT._CACHE), llmlink.installed
    llmlink.installed = lambda: False           # this machine's LLM (here or on another computer) must not count
    try:
        FT._CACHE["data"] = {"ollama": "none", "sd_scripts": "existing", "musubi": "none"}
        need(not FT.have("ollama") and FT.have("sd_scripts") and not FT.have("musubi"), "have() reads features.json wrong")
        need(FT.label("Tags", "ollama") == "Tags (LLM missing)", "label() does not add '(LLM missing)'")
        need(FT.can_train("sdxl") and not FT.can_train("zimage"), "can_train() picks the wrong trainer")
        need(not FT.can_train_text('MUSUBI_DIR="x"') and FT.can_train_text('SD_SCRIPTS_DIR="x"'), "can_train_text() wrong")
        FT._CACHE["data"] = {}
        need(FT.have("ollama") and FT.have("musubi"), "without features.json everything must count as present")
    finally:
        FT._CACHE.clear(); FT._CACHE.update(saved)
        llmlink.installed = keep
    return ", ".join(f"{n} {'yes' if ok else 'missing'}" for n, _, ok in FT.summary())


@check("the shared LLM: model lists never start it, old Ollama names are mapped")
def _llmlink():
    import json as _j
    import tempfile
    import urllib.request
    import llmlink as L
    keep = (L.CONF, L.SETTINGS_FILE, L.STATE_FILE, L.CLIENTS, L.LOG_FILE, L.server_exe, L.health)
    claude = L.CLAUDE                                        # the real choice of this computer (macOS / Windows: Claude)
    with tempfile.TemporaryDirectory() as td:
        L.CONF = Path(td)
        L.CLAUDE = False                                     # the Lemonade part is tested as on Linux, everywhere
        L.SETTINGS_FILE, L.STATE_FILE, L.CLIENTS, L.LOG_FILE = (L.CONF / "s.json", L.CONF / "st.json",
                                                               L.CONF / "c", L.CONF / "l.log")
        L.health = lambda fresh=False: None                  # the server is off
        L.server_exe = lambda: None                          # and not installed
        try:
            L._set_state(models=["user.Qwen2.5-VL-7B-abliterated"])
            r = urllib.request.Request("http://127.0.0.1:11434/api/tags")
            with L.urlopen(r, timeout=2) as a:
                names = [m["name"] for m in _j.loads(a.read())["models"]]
            need(names == ["user.Qwen2.5-VL-7B-abliterated"], f"the model list while off: {names}")
            need(L.resolve("huihui_ai/qwen2.5-vl-abliterated:7b", True) == "user.Qwen2.5-VL-7B-abliterated",
                 "an old Ollama name is not mapped")
            need(L.resolve("something-else", True) == L.settings()["roles"]["vision"], "unknown names: not the default")
            need(L.same("user.Qwen2.5-VL-7B-abliterated:latest", "Qwen2.5-VL-7B-abliterated"),
                 "names with Lemonade's :latest / user. are not the same model")
            need(L.resolve("Qwen2.5-VL-7B-abliterated", True) == "user.Qwen2.5-VL-7B-abliterated",
                 "a name without user. is not found")
            try:
                L.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", data=b'{"model": "x"}'), timeout=2)
                need(False, "a question without Lemonade must say it is not installed")
            except L.LLMError as e:
                need("not installed" in str(e), f"wrong message: {e}")
            # the operating system decides (30 Nov 2026): macOS and Windows Claude, Linux Lemonade; an old saved
            # "another computer" setting is ignored
            need(claude == (L.MAC or L.WINDOWS or os.environ.get("LLMLINK_CLAUDE") == "1"), "the OS rule")
            L.save_settings(where="other", server="192.168.1.20", share=True)
            need(L.url().startswith("http://127.0.0.1") and "another computer" not in L.status_line(),
                 "an old 'another computer' setting is still used")
        finally:
            L.CONF, L.SETTINGS_FILE, L.STATE_FILE, L.CLIENTS, L.LOG_FILE, L.server_exe, L.health = keep
            L.CLAUDE = claude
    return "lists from the last list seen, names mapped, a clear message when it is missing, the OS decides"


@check("the training venv check finds a ROCm part that does not fit PyTorch")
def _venvcheck():
    import tempfile
    import venvcheck as VC
    with tempfile.TemporaryDirectory() as td:
        for name, ver in (("torch", "2.13.0+rocm10.0.0"), ("rocm-sdk-core", "10.0.0"), ("rocm-sdk-devel", "10.1.0"),
                          ("rocm-bootstrap", "0.3.0")):
            d = Path(td) / f"{name.replace('-', '_')}-{ver}.dist-info"
            d.mkdir()
            (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {ver}\n")
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = td
        try:
            r = VC.inspect(Path(sys.executable), only_path=True)
        finally:
            if old is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old
    need(r["kind"] == "rocm" and r["want"] == "10.0.0", f"read wrong: {r['kind']} {r['want']}")
    need([b[0] for b in r["bad"]] == ["rocm-sdk-devel"], f"found {r['bad']}")
    VC.inspect()                                     # the real one again, for the Health check
    return VC.LAST.get("text", "")


@check("WD tagger: tags cleaned like the LLM's (trigger first, traits out, 1girl kept)")
def _wdtags():
    import captioner as C
    line, dropped = C.clean_tags("1girl, solo, blue_eyes, blonde_hair, smile, 1. outdoors", "selftest",
                                 C.DEFAULT_LEAVE_OUT, 20)
    need(line.startswith("selftest, 1girl, solo"), f"got {line!r}")
    need("blue eyes" not in line and "blonde hair" not in line and "outdoors" in line, f"got {line!r}")
    import wdtagger as WD
    need(WD.REPO == "SmilingWolf/wd-eva02-large-tagger-v3", "another tagger model")
    return line


@check("the Hugging Face download list covers every built-in LoRA type and reads pasted links")
def _hfdl():
    import hfdownload as HD
    import Lora_Datatypes as L
    for t, cfg in L.PRESETS.items():
        k = HD.known(t)
        for flag, _ in cfg.get("model_args", []):
            need(flag.lstrip("-") in k, f"{t}: no download for {flag}")
    need(HD.parse_link("https://huggingface.co/a/b/blob/main/x/y.safetensors?download=true") == ("a/b", "main", "x/y.safetensors"),
         "a /blob/ link was not read")
    need(HD.parse_link("https://huggingface.co/a/b/resolve/v2/z.safetensors") == ("a/b", "v2", "z.safetensors"),
         "a /resolve/ link was not read")
    need(HD.parse_link("https://example.com/x.safetensors") is None, "a link to another site was taken")
    need(HD.part_paths("te/model-00001-of-00003.safetensors", 3)[2] == "te/model-00003-of-00003.safetensors",
         "the parts of a split file are wrong")
    return f"{len(L.PRESETS)} types"


@check("Personal sync merges .metadata.json both ways (missing and empty fields filled, newer file wins)")
def _metamerge():
    import libsync
    a = {"notes": "", "tags": ["a"], "civitai": {"trainedWords": ["trig"]}, "favorite": True}
    b = {"notes": "mine", "tags": ["b"], "civitai": {"trainedWords": [], "id": 5}, "extra": 1}
    m = libsync.merge_meta(a, b, a_wins=False)
    need(m["notes"] == "mine" and m["civitai"] == {"trainedWords": ["trig"], "id": 5}, f"got {m}")
    need(m["tags"] == ["b"] and m["favorite"] is True and m["extra"] == 1, f"got {m}")
    need(libsync.merge_meta(a, b, a_wins=True)["tags"] == ["a"], "the newer file did not win")


@check("training card: version and clip skip go to LoRA Manager, trigger words come back, old notes text goes")
def _tcard():
    import json as _j
    import libsync
    import trainingcard as TC
    ls = TC.apply({"notes": "Trained on 2026-10-20 from the dataset x. 10 epochs.\n\nMy note"},
                  {"version": "V1", "trigger": "x", "clip_skip": ""}, "sig")
    need(ls["notes"] == "My note", f"the old training text stayed in Notes: {ls['notes']!r}")
    need(ls["civitai"]["name"] == "V1" and _j.loads(ls["usage_tips"])["clip_skip"] == 1, "version / clip skip not set")
    lm = {"model_name": "mine", "civitai": {"trainedWords": ["a", "b"]}, "usage_tips": '{"strength": 0.8}',
          "modelDescription": ""}
    m = libsync.sync_rules(lm, ls, libsync.merge_meta(lm, ls, False))
    need(m["civitai"]["name"] == "V1", "LoRA Studio's version did not win")
    need(m["civitai"]["trainedWords"] == ["a", "b"], "LoRA Manager's trigger words were not taken")
    tips = _j.loads(m["usage_tips"])
    need(tips.get("strength") == 0.8 and tips.get("clip_skip") == 1, f"usage tips not merged: {tips}")
    need(m["model_name"] == "mine" and m["modelDescription"] == "", "LoRA Manager's own fields were changed")


@check("character description: suggested from the left-out tags, added next to the trigger word")
def _desc():
    import captioner as C
    import trainingcard as TC
    t = C.trait_tags("1girl, blonde_hair, blue eyes, dark skin, large breasts, freckles, smile", C.DEFAULT_LEAVE_OUT)
    need(t == ["blonde hair", "blue eyes", "freckles"], f"wrong traits suggested: {t}")
    sc = TC.apply({"civitai": {"trainedWords": ["pip"]}}, {"trigger": "pip", "description": "tall, blonde hair"}, "s")
    need(sc["civitai"]["trainedWords"] == ["pip", "tall", "blonde hair"], f"not next to the trigger: {sc['civitai']}")
    sc2 = TC.apply(sc, {"trigger": "pip", "description": "slim build"}, "s")
    need(sc2["civitai"]["trainedWords"] == ["pip", "slim build"], f"the old description stayed: {sc2['civitai']}")


@check("step 7: all tags written, ticked character tags move to the trigger words and back")
def _tagmove():
    import tempfile
    import dsflow as F
    import dscaptions
    d = Path(tempfile.mkdtemp())
    imgs = []
    for i, line in enumerate(["pip, blonde hair, blue eyes, smile, outdoors", "pip, blonde hair, blue eyes, indoors",
                              "pip, blonde hair, sitting"]):
        img = d / f"{i}.png"
        img.write_bytes(b"x")
        (d / f"{i}.txt").write_text(line + "\n", encoding="utf-8")
        imgs.append(img)
    store = {"m": {"purpose": "character", "types": []}}
    saved = {k: getattr(F, k) for k in ("images", "meta", "meta_save", "_flow")}
    saved_set_file = dscaptions.set_file
    F.images, F.meta, F.meta_save = (lambda ds: imgs), (lambda ds: store["m"]), (lambda ds, m: store.update(m=m))
    F._flow, dscaptions.set_file = (lambda ds: d / ".lsflow"), (lambda img, ext: img.with_suffix(ext))
    try:
        rows, n = dscaptions.tag_counts("pip", ".txt", "pip")
        need(n == 3 and rows[0] == ("blonde hair", 3), f"wrong counts: {rows[:3]}")
        tick = dscaptions.default_ticks(rows, n)
        need(tick == ["blonde hair", "blue eyes"], f"wrong pre-ticks: {tick}")
        dscaptions.move_tags("pip", tick, ".txt", "pip")
        need((d / "0.txt").read_text().strip() == "pip, smile, outdoors", (d / "0.txt").read_text())
        need(dscaptions.description("pip") == "blonde hair, blue eyes", f"description: {dscaptions.description('pip')}")
        dscaptions.put_back("pip", ".txt")
        need((d / "0.txt").read_text().strip() == "pip, blonde hair, blue eyes, smile, outdoors", "not put back")
        need(dscaptions.description("pip") == "", f"description not undone: {dscaptions.description('pip')}")
    finally:
        for k, v in saved.items():
            setattr(F, k, v)
        dscaptions.set_file = saved_set_file


@check("worn items: kind and place words made the same, the item's look moved out, the kinds kept")
def _worn():
    import tempfile
    import dsflow as F
    import dsworn
    import dscaptions
    d = Path(tempfile.mkdtemp())
    imgs = []
    for i, line in enumerate(["lsjc, 1girl, gold ring, rings, silver, on finger, brown hair, indoors",
                              "lsjc, 1girl, hairclip, silver, in hair, smile, outdoors",
                              "lsjc, 1girl, ring, silver, hairclip, on finger, in hair, red dress"]):
        img = d / f"{i}.png"
        img.write_bytes(b"x")
        (d / f"{i}.txt").write_text(line + "\n", encoding="utf-8")
        imgs.append(img)
    store = {"m": {"purpose": "worn", "worn_kind": "jewelry", "types": []}}
    import sd_prepare
    saved = {k: getattr(F, k) for k in ("images", "meta", "meta_save", "_flow")}
    saved_set_file, saved_record = dscaptions.set_file, sd_prepare.record_change
    F.images, F.meta, F.meta_save = (lambda ds: imgs), (lambda ds: store["m"]), (lambda ds, m: store.update(m=m))
    F._flow, dscaptions.set_file = (lambda ds: d / ".lsflow"), (lambda img, ext: img.with_suffix(ext))
    sd_prepare.record_change = lambda *a, **k: None
    try:
        k, pl = dsworn.suggest_worn("lsjc", ".txt", "lsjc")
        need("ring = rings" in k and "hair clip = hairclip" in k, f"kinds not suggested: {k!r}")
        dsworn.set_worn_setup("lsjc", "ring = rings\nhair clip = hairclip", "on finger\nin hair")
        msg = dsworn.same_words("lsjc", ".txt", "lsjc")
        need((d / "0.txt").read_text().startswith("lsjc, ring, on finger, 1girl, gold ring"), (d / "0.txt").read_text())
        need("**ring** 2" in msg and "**hair clip** 2" in msg, f"balance: {msg}")
        rows, n = dscaptions.tag_counts("lsjc", ".txt", "lsjc")
        tick = dscaptions.default_ticks(rows, n, "worn", "jewelry", ["ring", "hair clip"], ["on finger", "in hair"])
        need("silver" in tick and "ring" not in tick and "1girl" not in tick, f"wrong pre-ticks: {tick}")
        dscaptions.move_tags("lsjc", ["silver", "gold ring"], ".txt", "lsjc")
        t0 = (d / "0.txt").read_text()
        need("silver" not in t0 and "gold ring" not in t0 and t0.startswith("lsjc, ring,"), t0)
        need(dscaptions.description("lsjc") == "silver, gold ring", dscaptions.description("lsjc"))
    finally:
        for k_, v in saved.items():
            setattr(F, k_, v)
        dscaptions.set_file = saved_set_file
        sd_prepare.record_change = saved_record


@check("AMD GPU values are read from amd-smi (ROCm 10+) as from rocm-smi")
def _amdsmi():
    import gpusmi as GS
    a = [{"gpu": 0, "usage": {"gfx_activity": {"value": 37, "unit": "%"}},
          "power": {"socket_power": {"value": 212, "unit": "W"}, "power_limit": {"value": 304, "unit": "W"}},
          "temperature": {"edge": {"value": 61, "unit": "C"}, "hotspot": {"value": 78, "unit": "C"}},
          "mem_usage": {"total_vram": {"value": 16304, "unit": "MB"}, "used_vram": {"value": 9120, "unit": "MB"}}}]
    c = GS.parse_amd_smi(a)[0]
    need((c["load"], c["temp"], c["junction"], c["power"]) == (37, 61, 78, 212), f"amd-smi metric: {c}")
    need(abs(c["vram_total"] / 2 ** 20 - 16304) < 1, f"VRAM not in bytes: {c}")
    m = GS.parse_amd_smi({"gpu_data": [{"gpu": 0, "gfx": "55 %", "vram_used": "8000 MB", "vram_total": "16304 MB",
                                        "hotspot_temperature": "80 °C", "power_usage": "180 W"}]})[0]
    need((m["load"], m["junction"], m["power"]) == (55, 80, 180) and m["vram_used"] == 8000 * 2 ** 20, f"monitor: {m}")


@check("Pony gets score_9 … in front of the captions, Illustrious masterpiece, best quality behind")
def _quality():
    import sd_script as SS
    pony = SS.add_quality("pony", {"label": "Pony (SDXL)", "flags": ["--shuffle_caption --keep_tokens 1"]})
    need('--caption_prefix "score_9, score_8_up, score_7_up, source_anime,"' in pony["flags"], pony["flags"])
    need("--shuffle_caption --keep_tokens 5" in pony["flags"], f"keep_tokens not moved: {pony['flags']}")
    ill = SS.add_quality("illustrious", {"label": "Illustrious (SDXL)", "flags": ["--keep_tokens 1"]})
    need('--caption_suffix ", masterpiece, best quality"' in ill["flags"] and "--keep_tokens 1" in ill["flags"], ill)
    need(not SS.add_quality("sdxl", {"label": "SDXL", "flags": []}).get("quality_words"), "plain SDXL got quality words")


@check("NaN: judged by the loss of each step (sd-scripts' average stays NaN); a lasting NaN stops the run and makes a zip")
def _nan_once():
    import sdloss
    import tempfile as _t
    import zipfile as _z
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    def tb(d, losses):
        w = EventFileWriter(d)
        for i, v in enumerate(losses, 1):
            w.add_event(event_pb2.Event(step=i, summary=summary_pb2.Summary(
                value=[summary_pb2.Summary.Value(tag="loss/current", simple_value=v)])))
        w.close()
        return sorted(Path(d).glob("events.out.tfevents.*"))
    nan = float("nan")
    with _t.TemporaryDirectory() as d:
        run = G.Run()
        for i, v in [(1, "0.12"), (2, "nan"), (3, "nan"), (4, "nan")]:      # avr_loss: NaN for good after step 2
            sdloss._note_loss(run, f"steps:  5%| | {i}/100 [00:01<00:10, avr_loss={v}]")
        need(run.nan_at and run.nan_at["step"] == 2, "NaN avr_loss not seen")
        sdloss.check_nan(run, files=tb(d + "/a", [0.1, nan] + [0.1] * 30), final=True)
        need(run.nan_ok and not run.nan_stop and not G.diverged(run) and G.nan_text(run) == "", "one bad step counted as failed")
        need("1 NaN step" in G.nan_note(run), "no note for the bad step")
        need(sdloss.loss_analysis([(1, 0.1, 1), (2, nan, 1)], run.nan_ok)["level"] != "bad", "analysis: bad after recovery")
        need(sdloss.loss_analysis([(1, 0.1, 1), (2, nan, 1)])["level"] == "bad", "analysis: NaN not shown")
        run = G.Run()
        sdloss._note_loss(run, "steps:  5%| | 2/100 [00:01<00:10, avr_loss=nan]")
        sdloss.check_nan(run, files=tb(d + "/b", [0.1, 0.1] + [nan] * 25), final=True)
        need("every step" in run.nan_stop and "stopped by LoRA Studio" in G.nan_text(run), "a lasting NaN not stopped")
        run = G.Run()
        sdloss._note_loss(run, "steps:  5%| | 2/100 [00:01<00:10, avr_loss=nan]")
        sdloss.check_nan(run, files=tb(d + "/c", ([0.1] * 9 + [nan]) * sdloss.NAN_EVENTS_STOP + [0.1]), final=True)
        need("NaN at" in run.nan_stop, "repeated NaN steps not stopped")
        import troublezip as TZ
        keep = TZ.OUT_DIR
        TZ.OUT_DIR = Path(d)
        try:
            log = Path(d) / "20261215_120000_pipILLV1.log"
            log.write_text("start\nsteps: 5%| | 5/100 [avr_loss=nan]\r\nsteps: 5%| | 6/100 [avr_loss=nan]\nHF_TOKEN=hf_" + "a" * 30 + "\n")
            run.logfile, run.script, run.started = str(log), "", time.time()
            zp = TZ.make(run)
            names = _z.ZipFile(zp).namelist()
            need({"README.txt", "report.md", "run.log", "packages.txt", "dataset.txt", "nan_steps.txt"} <= set(names),
                 f"zip parts: {names}")
            need("hf_aaaa" not in _z.ZipFile(zp).read("run.log").decode(), "the token is in the zip")
        finally:
            TZ.OUT_DIR = keep
    return "a few NaN steps pass; NaN at every step or at many steps stops the run and makes the zip"


@check("NaN: Claude's answer is checked, the same cause across runs becomes a one-click fix")
def _nanlearn():
    import http.server
    import threading
    import zipfile as _z
    import tempfile as _t
    import llmlink as L
    import nanlearn as NL
    answer = {"cause_key": "lr_too_high", "cause": "The learning rate is too high.", "evidence": ["NaN at step 734"],
              "confidence": "high", "fixes": [{"setting": "learning_rate", "value": 5e-5, "why": "lower"},
                                              {"setting": "rm -rf", "value": 1, "why": "bad"},
                                              {"setting": "optimizer_type", "value": "AdamW; rm x", "why": "bad"}]}

    class Fake(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            ok = body["model"] == NL.MODEL and "launch_script.sh" in body["messages"][0]["content"]
            out = json.dumps({"content": [{"type": "text", "text": json.dumps(answer) if ok else "{}"}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    keep = (NL.FILE, L.CLAUDE_URL, L.claude_key)
    with _t.TemporaryDirectory() as d:
        try:
            NL.FILE = Path(d) / "nanlearn.json"
            L.CLAUDE_URL = f"http://127.0.0.1:{srv.server_port}/v1/messages"
            L.claude_key = lambda: "sk-ant-test"
            zp = Path(d) / "run1.zip"
            with _z.ZipFile(zp, "w") as z:
                z.writestr("launch_script.sh", "#!/bin/bash\naccelerate launch sdxl_train_network.py --learning_rate 1e-4\n")
                z.writestr("nan_steps.txt", "734 nan")
            a = NL.ask_claude(zp, "illustrious", "NaN at every step")
            need(a["cause_key"] == "lr_too_high" and [f["setting"] for f in a["fixes"]] == ["learning_rate"], a)
            for i, ds in enumerate(["pip", "nova"]):
                got = []
                NL.analyse(zp, ds, "illustrious", f"run{i}.log", "NaN", got.append)
                t0 = time.time()
                while not got and time.time() - t0 < 10:
                    time.sleep(0.05)
                need(got and "learning rate too high" in got[0], got)
            need(zp.with_suffix(".claude.md").is_file(), "no .claude.md")
            sug = NL.suggestions()
            need(len(sug) == 1 and sug[0]["settings"] == {"learning_rate": 5e-5} and sug[0]["datasets"] == ["nova", "pip"], sug)
            NL.use(sug[0]["id"])
            need(not NL.suggestions(), "a used fix is still offered")
            cfg, notes = NL.apply_cfg("illustrious", {"lr": "1e-4", "flags": ["--noise_offset 0.03"]})
            need(cfg["lr"] == "5e-05" and notes, cfg)
            need(NL.apply_cfg("pony", {"lr": "1e-4"})[0]["lr"] == "1e-4", "another type changed")
            NL.undo("illustrious")
            need(NL.apply_cfg("illustrious", {"lr": "1e-4"})[0]["lr"] == "1e-4" and NL.suggestions(), "undo")
            need(NL.parse("no json")["cause_key"] == "other", "bad answer")
        finally:
            NL.FILE, L.CLAUDE_URL, L.claude_key = keep
            srv.shutdown()
    return "fake Claude: bad settings dropped, 2 datasets → suggestion, use / undo per type"


@check("a launch script never samples without prompts; --clip_skip stays")
def _fixflags():
    import sdgui as G
    import sd_script as SS
    a = 'accelerate launch sdxl_train_network.py \\\n  --seed 42 --sample_every_n_epochs 1 --clip_skip 2\n'
    b, n = G.fix_flags(a)
    need("--sample_every_n_epochs" not in b and "--clip_skip 2" in b and len(n) == 1, b)
    c = 'accelerate launch sdxl_train_network.py --sample_every_n_epochs 1 --sample_prompts "p.txt"\n'
    need(G.fix_flags(c)[0] == c, "sampling with prompts was changed")
    vals = ["1" if f == "sample_every_n_epochs" else "2" if f == "clip_skip" else "" for f, _ in SS.FORM_FIELDS]
    t, _, _ = SS.apply_form('accelerate launch sdxl_train_network.py --seed 42\n', vals)
    need("--sample_every_n_epochs" not in t and "--clip_skip 2" in t, t)


@check("a chosen LoRA goes into the folder of its LoRA type, never a LoRA folder's root")
def _copytarget():
    import tempfile
    import housekeeping as HK
    r = Path(tempfile.mkdtemp())
    (r / "illustrious").mkdir()
    (r / "oldILLV1.safetensors").write_bytes(b"x")
    t = HK.copy_target("oldILLV2", [str(r)], "Illustrious (SDXL)")
    need(t["dir"] == r / "illustrious", f"went to {t['dir']}")
    need(HK.copy_target("newSDXLV1", [str(r)], "SDXL")["dir"] == r / "SDXL", "no new type folder")


@check("the queue stops what a run leaves behind")
def _sweep():
    import subprocess
    import time as _t
    pr = subprocess.Popen(["bash", "-c", "sleep 60 & exit 0"], start_new_session=True)
    pr.wait()
    _t.sleep(0.3)
    need(sdqueue.sweep_run(pr) == 1, "a left-over process was not found")
    need(sdqueue.sweep_run(pr) == 0, "the process group is still there after the sweep")


@check("find a person: best face scores the picture, alignment, a dataset from chosen pictures")
def _facefind():
    import tempfile
    import numpy as np
    from PIL import Image
    import dsflow as F
    import facefind as FF
    a, b = np.zeros(512, np.float32), np.zeros(512, np.float32)
    a[0], b[1] = 1, 1
    old_seen = dict(FF._SEEN)
    try:
        FF._SEEN.clear()
        FF._SEEN["/x/group.jpg"] = {"embs": np.stack([b, a]), "crops": [Path("/c0"), Path("/c1")], "sizes": [80, 60]}
        FF._SEEN["/x/other.jpg"] = {"embs": np.stack([b]), "crops": [Path("/c2")], "sizes": [90]}
        FF._SEEN["/x/none.jpg"] = {"embs": np.zeros((0, 512), np.float32), "crops": [], "sizes": []}
        rows = FF.score([Path("/x/none.jpg"), Path("/x/other.jpg"), Path("/x/group.jpg")], [{"emb": a}])
        need([r["path"] for r in rows] == ["/x/group.jpg", "/x/other.jpg", "/x/none.jpg"],
             f"not best first, no face last: {rows}")
        need(abs(rows[0]["score"] - 1) < 1e-6 and rows[0]["crop"] == "/c1", "the matching face of a group is not used")
        need(rows[2]["score"] is None and rows[0]["faces"] == 2, "faces or 'no face' counted wrong")
    finally:
        FF._SEEN.clear()
        FF._SEEN.update(old_seen)
    img = np.zeros((300, 300, 3), np.uint8)
    kps = FF.ARCFACE_DST * 2 + 40                       # the template, twice as big and moved
    nx, ny = kps[2].round().astype(int)
    img[ny - 6:ny + 7, nx - 6:nx + 7] = 255             # a white square on the nose point
    out = FF._align(img, kps.astype(np.float32))
    tx, ty = FF.ARCFACE_DST[2].round().astype(int)
    need(out.shape == (112, 112, 3), "the aligned face is not 112×112")
    need(out[ty - 1:ty + 2, tx - 1:tx + 2].mean() > 200 and out[10:20, 10:20].mean() < 5,
         "alignment does not move the face points to the template")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "ds").mkdir()
        (t / "src" / "sub").mkdir(parents=True)
        p1, p2 = t / "src" / "a.png", t / "src" / "sub" / "a.png"
        for p in (p1, p2):
            Image.new("RGB", (64, 64)).save(p)
        (t / "src" / "a.txt").write_text("tag")
        old = F.datasets_dir
        try:
            F.datasets_dir = lambda: t / "ds"
            ds, msg = F.create("", "Pers", 5, "", [str(p1), str(p2)])
            need(ds == "Pers", f"no dataset made: {msg}")
            rep = t / "ds" / "Pers" / "5_Pers"
            need(sorted(x.name for x in rep.iterdir()) == ["a.png", "a.txt", "a_1.png"],
                 f"pictures or caption not copied: {sorted(x.name for x in rep.iterdir())}")
            need(p1.exists() and p2.exists(), "the scanned pictures must stay where they are")
            need(F.create("", "Pers", 5, "", [str(p1)])[0] == "", "an existing dataset is overwritten")
        finally:
            F.datasets_dir = old


@check("step 5 pins win over the rules; the sort leaves out pictures that teach nothing about the subject")
def _pins():
    import datacheck as DC
    import dsflow as F
    need(DC.teaches({"teaches": "1"}) == 1 and DC.teaches({}) is None, "the usefulness rating is not read")
    bad = [t for s, t in DC.content_issues({"people": 1, "teaches": 1}, "character") if s == DC.BAD]
    need(any("teaches almost nothing" in t for t in bad), f"a useless picture is not left out: {bad}")
    need(not any("teaches" in t for s, t in DC.content_issues({"people": 1, "teaches": 1}, "style")),
         "the usefulness rating should not judge a style LoRA")
    dress = {"people": 1, "teaches": 3, "face_size": "tiny", "features_visible": True, "framing": "full body"}
    need(any(s == DC.BAD and "face too small" in t for s, t in DC.content_issues(dress, "character")),
         "a tiny figure with a tiny face is not left out")
    pose = {"people": 1, "teaches": 3, "face_size": "small", "features_visible": False}
    need(any(s == DC.BAD and "hides nearly everything" in t for s, t in DC.content_issues(pose, "character")),
         "a pose that hides the character is not left out")
    need(DC.plain_part("both feet") and DC.plain_part("hands") and not DC.plain_part("tail") and
         not DC.plain_part("horns"), "plain parts (hands, feet) are not told from features (tail, horns)")
    old = F.pins
    try:
        F.pins = lambda ds: {"a": "keep", "b": "never"}
        rows = [{"path": "/x/10_d/a.png", "cat": "out"}, {"path": "/x/10_d/b.png", "cat": "good"},
                {"path": "/x/10_d/c.png", "cat": "good"}]
        first, cands = F._apply_pins("d", rows, [r for r in rows if r["cat"] == "good"])
        need([r["path"] for r in first] == ["/x/10_d/a.png"], "an 'always keep' pin is not taken first")
        need([r["path"] for r in cands] == ["/x/10_d/c.png"], "a 'never' pin is still a candidate")
        F._pin_reasons(rows)
        need(rows[0]["keep"] is True and rows[1]["keep"] is False, "the pins do not decide keep")
    finally:
        F.pins = old


@check("sorting stays valid when pictures move or are removed (only new pictures ask for a new sort)")
def _sortkeep():
    import dssort
    pics = {"/a/10_x/p1.png": {"cat": "good"}, "/a/10_x/p2.png": {"cat": "out"}}
    find = dssort.sort_lookup(pics)
    need(find("/a/20_x/p1.png") is not None, "a renamed repeat folder lost the sort")
    need(find("/a/10_x/p2.webp") is not None, "another format lost the sort")
    need(find("/a/10_x/p9.png") is None, "a new picture was taken as sorted")


# ---------------------------------------------------------------- the page
@check("Collection: the 🗑 older mark and the older-versions plan")
def _older():
    from types import SimpleNamespace as NS
    import libcards
    import delete as DEL
    d = TMP / "older"
    d.mkdir(exist_ok=True)
    old, new = d / "xV1.safetensors", d / "xV2.safetensors"
    new.write_bytes(b"x")
    v1 = NS(dataset_path=old, epoch_files=[(2, d / "xV1-000002.safetensors")])
    v2 = NS(dataset_path=new, epoch_files=[])
    need(not libcards.old_left([v1, v2]), "nothing left of V1")
    old.write_bytes(b"x")
    need(libcards.old_left([v1, v2]) and not libcards.old_left([v2]), "V1 left")
    need("ll_older" in libcards.older_mark("g1"), "mark")
    e = [{"gid": "g", "title": "x", "keep": "V2", "size": 1, "_plan": {},
          "versions": [{"key": "k1", "label": "V1", "files": [str(old)], "size": 1}]}]
    need("keep V2" in DEL.older_text(e) and "V1" in DEL.older_text(e), DEL.older_text(e))
    need(DEL.delete_older([]) == "Nothing to delete.", "empty")
    return "mark, list text"


@check("debug mode: caught errors are recorded once per place")
def _debuglog():
    import contextlib
    import io
    import debuglog as DL
    DL._ROOTS = (str(Path(__file__).resolve().parent) + "/",)
    DL._SEEN.clear()

    def boom():
        try:
            int("x")
        except ValueError as e:
            return e
    e = boom()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for _ in range(5):
            DL._handled(boom.__code__, 0, e)
        DL._handled(boom.__code__, 0, FileNotFoundError(2, "gone", "/x/y.json"))
        DL._handled(boom.__code__, 0, StopIteration())
    t = out.getvalue()
    need(t.count("caught and handled") == 3 and "only counted" in t and "ValueError" in t, t)
    need("file not there" in t and "/x/y.json" in t and "StopIteration" not in t, t)
    return "3 times then counted, missing files short"


@check("pictures are renamed <dataset>_NNN; captions, copies, close-ups, pins and caches follow")
def _rename():
    import shutil
    from PIL import Image
    import dsflow as F
    import dsrename as R
    name = "selftest_ren"
    root = TMP / "datasets" / name
    rep = root / f"10_{name}"
    rep.mkdir(parents=True)
    try:
        for n in ("b.jpg", "a.png", f"{name}_002.png", "own_close_1.png"):
            Image.new("RGB", (64, 64), (90, 90, 90)).save(rep / n)
        Image.new("RGB", (32, 32)).save(rep / "closeup_a.png")
        (rep / "a.txt").write_text("selftest_ren, a\n")
        (rep / "a.tags.txt").write_text("tags a\n")
        (rep / "a.npz").write_text("cache")
        (rep / "closeup_a.txt").write_text("close a\n")
        (root / "_originals" / rep.name).mkdir(parents=True)
        shutil.copy(rep / "a.png", root / "_originals" / rep.name / "a.png")
        F.set_pin(name, rep / "a.png", "keep")
        (root / F.FLOW_DIR).mkdir(exist_ok=True)
        (root / F.FLOW_DIR / "sort.json").write_text(json.dumps({"pics": {str(rep / "a.png"): {"cat": "good"}},
                                                                   "names": ["b.jpg", "x.png"]}))
        msg = R.renumber(name)
        got = sorted(p.name for p in rep.iterdir())
        want = sorted([f"{name}_002.png", f"{name}_003.png", f"{name}_004.jpg", "own_close_1.png",
                       f"closeup_{name}_003.png", f"{name}_003.txt", f"{name}_003.tags.txt", f"closeup_{name}_003.txt"])
        need(got == want, f"{msg} {got}")
        need((root / "_originals" / rep.name / f"{name}_003.png").is_file(), "the untouched copy did not follow")
        need(F.pins(name) == {f"{name}_003": "keep"}, F.pins(name))
        d = json.loads((root / F.FLOW_DIR / "sort.json").read_text())
        need(list(d["pics"]) == [str(rep / f"{name}_003.png")] and d["names"] == [f"{name}_004.jpg", "x.png"], d)
        need(R.renumber(name) == "", "renamed twice")
        (rep / f"{name}_003.tags.txt").unlink()
        (root / F.FLOW_DIR / "sort.json").unlink()              # the pretend sort above is not a real one
        (rep / f"{name}_003.txt").write_text(f"{name}, blue_eyes\n")
        (rep / f"{name}_004.txt").write_text(f"{name}, blue eyes, smile\n")
        m = F.meta(name)
        m["types"], m["trigger"] = ["illustrious"], name
        F.meta_save(name, m)
        import dstags
        need(dstags.spellings(name) == [["blue eyes", "blue_eyes"]] or dstags.spellings(name) == [["blue_eyes", "blue eyes"]],
             dstags.spellings(name))
        ck = {n: st for n, st, _, _ in F.prepare_checklist(name)}
        need(ck.get("Tags") == "warn" and "Review" in ck, ck)
        need(F.stage_of(5) == 2 and F.stage_of(12) == 4 and F.stage_home(name, 2) == 5, "stages")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return "a.png → _003 (after the _002 in use), b.jpg → _004; own_/closeup_ keep their kind"


@check("recommended models: found on a pretend Hugging Face and Civitai, kept in _models, linked, slots set")
def _modelpicks():
    import http.server
    import threading
    import tempfile as _t
    import hfdownload as HD
    import modelpicks as MP
    import sd_settings as SS
    blob = b"x" * 3000

    class Fake(http.server.BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype="application/octet-stream", code=200):
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self):
            self._send(blob)

        def do_GET(self):
            if self.path.startswith("/api/models/SG161222/RealVisXL_V5.0/tree"):
                return self._send(json.dumps([{"type": "file", "path": "README.md", "size": 10},
                                              {"type": "file", "path": "RealVisXL_V5.0_fp32.safetensors", "size": 6000},
                                              {"type": "file", "path": "RealVisXL_V5.0_fp16.safetensors", "size": 3000}]).encode(),
                                  "application/json")
            if self.path.startswith("/api/v1/models/133005"):
                port = self.server.server_port
                return self._send(json.dumps({"modelVersions": [{"name": "Ragnarok", "files": [
                    {"name": "juggernautXL_ragnarok.safetensors", "primary": True, "sizeKB": 3000 / 1024,
                     "downloadUrl": f"http://127.0.0.1:{port}/dl/1"}]}]}).encode(), "application/json")
            if self.path.startswith("/dl/1"):
                return self._send(blob if "token=civkey" in self.path else b"", code=200 if "token=civkey" in self.path else 401)
            self._send(blob)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    keep = (HD.ENDPOINT, MP.CIVITAI, MP.KEY_FILE, MP.STATE, G.DEFAULT_MODEL_DIR)
    with _t.TemporaryDirectory() as d:
        try:
            HD.ENDPOINT = MP.CIVITAI = f"http://127.0.0.1:{srv.server_port}"
            MP.KEY_FILE, MP.STATE = Path(d) / "civ.txt", Path(d) / "picks.json"
            G.DEFAULT_MODEL_DIR = str(Path(d) / "models")
            lines = list(MP.fetch("sdxl", "realvis5"))
            dest = TMP / "datasets" / "_models" / "checkpoints" / "RealVisXL_V5.0_fp16.safetensors"
            need(dest.is_file() and dest.stat().st_size == 3000, lines[-1])
            link = Path(d) / "models" / "checkpoints" / "RealVisXL_V5.0_fp16.safetensors"
            need(link.is_symlink() and link.resolve() == dest.resolve(), "no link in the models folder")
            need(SS.read_settings()["sdxl"]["pretrained_model_name_or_path"] == str(dest), "slot not set")
            need(MP.chosen("sdxl") == "realvis5", MP.chosen("sdxl"))
            need("Civitai API key" in list(MP.fetch("sdxl", "juggernaut"))[-1], "no key asked")
            need("✔" in MP.save_civitai_key("civkey" + "a" * 20), "key not saved")
            MP.KEY_FILE.write_text("civkey\n")
            lines = list(MP.fetch("sdxl", "juggernaut"))
            need((TMP / "datasets" / "_models" / "checkpoints" / "juggernautXL_ragnarok.safetensors").is_file(), lines[-1])
            need(MP.chosen("sdxl") == "juggernaut" and "datasets" not in [x["name"] for x in []], "chosen")
            import dsfiles
            need("_models" not in dsfiles.list_lora_dirs(), "_models listed as a dataset")
        finally:
            HD.ENDPOINT, MP.CIVITAI, MP.KEY_FILE, MP.STATE, G.DEFAULT_MODEL_DIR = keep
            srv.shutdown()
            sec = SS.read_settings()
            sec.pop("sdxl", None)
            SS.write_settings(sec)
    return "RealVisXL from the repo list (fp16 picked), Juggernaut from Civitai with the key, links, slots"


@check("the page builds (every tab)")
def _page():
    """Start the program on a free port with LS_PAGE_CHECK (no queue, no updates, no login), open the page once."""
    if not HAVE_NICEGUI:
        return "not yet: NiceGUI is installed by start.sh at the next start"
    import socket
    import subprocess
    import urllib.error
    import urllib.request
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    env = {**os.environ, "LS_PAGE_CHECK": "1"}
    p = subprocess.Popen([sys.executable, str(HERE / "lora_studio.py"), "--no-browser", "--port", str(port)],
                         cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        html, err = "", ""
        for _ in range(120):
            time.sleep(0.5)
            if p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30) as r:
                    html = r.read().decode("utf-8", "replace")
                break
            except OSError as e:
                err = repr(e)
        need(html, f"no page: {err or 'the program stopped'}")
        need("Collection" in html and "Datasets" in html and "Settings" in html, "the tabs are missing")
        for path in ("/m", "/m/status"):                 # the phone page (its routes come with its import)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as r:
                    need(r.status == 200, f"{path}: {r.status}")
            except urllib.error.HTTPError as e:
                need(False, f"the phone page {path} answers {e.code}")
    finally:
        p.terminate()
        try:
            out = p.communicate(timeout=15)[0]
        except subprocess.TimeoutExpired:
            p.kill()
            out = p.communicate()[0]
    need("Traceback" not in out, out[out.find("Traceback"):][:400])
    return f"{len(html) // 1024} kB"


# ---------------------------------------------------------------- done
for k, v in _saved.items():
    setattr(G, k, v)
shutil.rmtree(TMP, ignore_errors=True)
bad = [r for r in RESULTS if not r[0]]
print(f"\n{len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + ("" if not bad else ":"))
for _, name, why in bad:
    print(f"  ✕ {name}: {why}")
if "--json" in sys.argv:
    print(json.dumps([{"ok": a, "name": b, "note": c} for a, b, c in RESULTS]))
sys.exit(1 if bad else 0)
