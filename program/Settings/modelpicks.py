# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The recommended models to train on, per LoRA type, downloaded on a click (Settings › Trainers and models › Model
files, owner 2026-12-21).

PICKS lists, per LoRA type, the models worth training on: for photo LoRAs the picks of the photorealism guide
(https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/, checked December 2026), else
the type's own base model (hfdownload.KNOWN). A pick is every file the type needs: a checkpoint, or a diffusion model
with its text encoder(s) and VAE. Files come from Hugging Face (the file is found in the repo's list, so a renamed
file still works) or Civitai (the model's newest version, its primary file; Civitai wants your API key, kept in
userdata/civitai_token.txt, never in backups or zips).

Everything is saved in <dataset folder>/_models/<kind>/ with a link from your models folder (hfdownload.dest_for,
link_in), and the type's model slots are set to it, like pressing Save on Model files: new launch scripts of that
type train on it.
"""
from __future__ import annotations
__version__ = "1.221226f"  # LoRA Studio version, see version.py

import json
import os
import re
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import hfdownload as HD
import lspaths

CIVITAI = "https://civitai.com"
KEY_FILE = lspaths.USER / "civitai_token.txt"
GUIDE = "https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/"
FP16 = [r"(?i)fp16.*\.safetensors$", r"(?i)\.safetensors$"]

# tkey -> [{id, name, why, size, licence, files: [{flag, hf: (repo, [patterns]) | known: True | civitai: model id}]}]
PICKS: dict[str, list[dict]] = {
    "sdxl": [
        {"id": "realvis5", "name": "RealVisXL V5.0", "size": "6.5 GB", "licence": "open (Hugging Face)",
         "why": "Portraits and the analog film look; the guide's pick for people. On Hugging Face, no key needed.",
         "files": [{"flag": "pretrained_model_name_or_path", "hf": ("SG161222/RealVisXL_V5.0", FP16)}]},
        {"id": "juggernaut", "name": "Juggernaut XL Ragnarok", "size": "7.1 GB", "licence": "Civitai",
         "why": "The best all-round SDXL photo model (final version). Needs your Civitai key.",
         "files": [{"flag": "pretrained_model_name_or_path", "civitai": 133005}]},
        {"id": "cyberrealistic", "name": "CyberRealistic XL", "size": "6.5 GB", "licence": "Civitai",
         "why": "Clean, commercial-looking shots; still updated. Needs your Civitai key.",
         "files": [{"flag": "pretrained_model_name_or_path", "civitai": 312530}]},
        {"id": "sdxl_base", "name": "SDXL 1.0 base", "size": "6.9 GB", "licence": "open",
         "why": "Stability's own base: LoRAs trained on it work on most SDXL models.",
         "files": [{"flag": "pretrained_model_name_or_path", "known": True}, {"flag": "vae", "known": True}]},
    ],
    "sd15": [
        {"id": "realvision6", "name": "Realistic Vision V6.0 B1 (no VAE) + its VAE", "size": "2.1 + 0.3 GB",
         "licence": "open (Hugging Face)",
         "why": "The low-memory photo pick (4-6 GB of video memory); needs the vae-ft-mse VAE, which comes with it.",
         "files": [{"flag": "pretrained_model_name_or_path", "hf": ("SG161222/Realistic_Vision_V6.0_B1_noVAE", FP16)},
                   {"flag": "vae", "hf": ("stabilityai/sd-vae-ft-mse-original", [r"(?i)ema.*\.safetensors$",
                                                                                r"(?i)\.safetensors$"])}]},
    ],
    "zimage": [
        {"id": "zimage_turbo", "name": "Z-Image Turbo + Qwen3 4B + FLUX VAE", "size": "12 + 8 GB", "licence": "Apache-2.0",
         "why": "The guide's default for new photo work. Diffusion model, text encoder, VAE and the training adapter.",
         "files": [{"flag": f, "known": True} for f in ("dit", "text_encoder", "vae", "base_weights")]},
    ],
    "zimagebase": [
        {"id": "zimage_base", "name": "Z-Image Base + Qwen3 4B + FLUX VAE", "size": "12 + 8 GB", "licence": "Apache-2.0",
         "why": "The undistilled Z-Image: train characters on it, use them on Turbo.",
         "files": [{"flag": f, "known": True} for f in ("dit", "text_encoder", "vae")]},
    ],
    "flux2": [
        {"id": "flux2_klein4b", "name": "FLUX.2 klein base 4B + text encoder + VAE", "size": "7.8 + 8 GB",
         "licence": "Apache-2.0",
         "why": "Fast, commercial use allowed; the guide's FLUX.2 pick.",
         "files": [{"flag": f, "known": True} for f in ("dit", "text_encoder", "vae")]},
    ],
    "qwenimage": [
        {"id": "qwen_image", "name": "Qwen-Image + Qwen2.5-VL 7B + VAE", "size": "20 + 9 GB", "licence": "research",
         "why": "Needs 24 GB of video memory; for experiments.",
         "files": [{"flag": f, "known": True} for f in ("dit", "text_encoder", "vae")]},
    ],
}
_BASE_NOTE = "This type's own base model, the one LoRA Studio's settings were made for."


def picks(tkey: str) -> list[dict]:
    """The picks of a LoRA type; types without a photo list get their own base model (all its files)."""
    if tkey in PICKS:
        return PICKS[tkey]
    k = HD.KNOWN.get(tkey)
    if not k:
        return []
    return [{"id": f"{tkey}_base", "name": "Base model: " + Path(next(iter(k.values()))[1]).name, "size": "",
             "licence": "", "why": _BASE_NOTE, "files": [{"flag": f, "known": True} for f in k]}]


# --------------------------------------------------------------------------- Civitai key
def civitai_key() -> str:
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_civitai_key(key: str) -> str:
    key = (key or "").strip()
    if not key:
        KEY_FILE.unlink(missing_ok=True)
        return "The Civitai key is removed."
    if not re.fullmatch(r"[A-Za-z0-9_\-]{20,128}", key):
        return "That does not look like a Civitai API key (civitai.com › Account settings › API keys)."
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key + "\n", encoding="utf-8")
    os.chmod(KEY_FILE, 0o600)
    return "✔ Civitai key saved (readable only by you; never in backups or zips)."


# --------------------------------------------------------------------------- finding the files
def _json(url: str, token: str = "") -> dict:
    h = {"User-Agent": "LoRA-Studio"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def hf_file(repo: str, patterns: list[str]) -> tuple[str, int]:
    """(path in the repo, size) of the first file matching the patterns, in the repo's root first."""
    d = _json(f"{HD.ENDPOINT}/api/models/{repo}/tree/main?recursive=true", HD._token())
    files = [(e["path"], int(e.get("size") or (e.get("lfs") or {}).get("size") or 0)) for e in d if e.get("type") == "file"]
    for pat in patterns:
        hit = sorted((f for f in files if re.search(pat, f[0])), key=lambda f: (f[0].count("/"), -f[1]))
        if hit:
            return hit[0]
    raise RuntimeError(f"no model file in {repo}")


def civitai_file(model_id: int) -> dict:
    """{name, url, size, version} of the primary file of the model's newest version (the key goes into the url)."""
    key = civitai_key()
    d = _json(f"{CIVITAI}/api/v1/models/{int(model_id)}", key)
    ver = (d.get("modelVersions") or [{}])[0]
    files = [f for f in ver.get("files") or [] if str(f.get("name", "")).endswith(".safetensors")]
    f = next((x for x in files if x.get("primary")), files[0] if files else None)
    if not f:
        raise RuntimeError(f"no .safetensors file in Civitai model {model_id}")
    url = f["downloadUrl"] + ("&" if "?" in f["downloadUrl"] else "?") + urllib.parse.urlencode({"token": key}) if key \
        else f["downloadUrl"]
    return {"name": re.sub(r"[^A-Za-z0-9._-]+", "_", f["name"]), "url": url, "size": int(float(f.get("sizeKB") or 0) * 1024),
            "version": ver.get("name", "")}


# --------------------------------------------------------------------------- state and download
def _slot_dir(tkey: str, flag: str) -> str:
    import sd_settings as SS
    return (SS.read_settings().get(tkey, {}) or {}).get(flag + ".dir", "")


STATE = lspaths.USER / "model_picks.json"


def _state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def chosen(tkey: str) -> str:
    """The pick this type trains on now ('' when its slots point elsewhere, e.g. a file you chose yourself)."""
    e = _state().get(tkey) or {}
    try:
        cur = HD.current_files(tkey)
    except Exception:                                    # noqa: BLE001
        return ""
    ok = e.get("files") and all(cur.get(f) == p and Path(p).is_file() for f, p in e["files"].items())
    return e.get("pick", "") if ok else ""


def _remember(tkey: str, pick_id: str, files: dict) -> None:
    d = _state()
    d[tkey] = {"pick": pick_id, "files": files}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(d, indent=1), encoding="utf-8")


def fetch(tkey: str, pick_id: str, stop=None):
    """Generator of Markdown lines: every file of the pick into _models/, linked, the slots set."""
    stop = stop or HD.STOP
    pick = next((p for p in picks(tkey) if p["id"] == pick_id), None)
    if pick is None:
        yield "❌ Unknown model."
        return
    log, got = [], {}
    for f in pick["files"]:
        flag = f["flag"]
        if "known" in f:
            last = ""
            gen = HD.fetch(tkey, flag, slot_dir=_slot_dir(tkey, flag), stop=stop)
            try:
                while True:
                    last = next(gen)
                    yield "\n\n".join(log + [last])
            except StopIteration as e:
                path = e.value
            log.append(last)
            if not path:
                return
            got[flag] = str(path)
            continue
        try:
            if "hf" in f:
                repo, pats = f["hf"]
                yield "\n\n".join(log + [f"⏳ Looking up `{repo}` on Hugging Face …"])
                path, size = hf_file(repo, pats)
                url, label = "", Path(path).name
            else:
                if not civitai_key():
                    yield "\n\n".join(log + ["❌ This model is on Civitai: save your Civitai API key above first."])
                    return
                yield "\n\n".join(log + ["⏳ Looking up the model on Civitai …"])
                c = civitai_file(f["civitai"])
                repo, path, size, url, label = "civitai", c["name"], c["size"], c["url"], c["name"]
        except (urllib.error.URLError, OSError, ValueError, RuntimeError, KeyError) as e:
            yield "\n\n".join(log + [f"❌ Could not find the file: {getattr(e, 'reason', e)}"])
            return
        try:
            dest = HD.dest_for(flag, tkey, repo, path)
        except RuntimeError as e:
            yield "\n\n".join(log + [f"❌ {e}"])
            return
        if not (dest.is_file() and (not size or dest.stat().st_size == size)):
            free = shutil.disk_usage(HD._existing(dest.parent)).free
            if size and free < size + 512 * 1024 * 1024:
                yield "\n\n".join(log + [f"❌ Not enough free space for `{label}`: {HD.gb(size)} needed, {HD.gb(free)} free."])
                return
            stop.clear()
            gen = HD.download(repo, path, dest, size=size, stop=stop, label=label, url=url)
            ok = False
            try:
                while True:
                    yield "\n\n".join(log + [next(gen)])
            except StopIteration as e:
                ok = bool(e.value)
            if not ok:
                return
        HD.link_in(dest, flag, tkey, _slot_dir(tkey, flag))
        HD._save_slot(tkey, flag, dest)
        got[flag] = str(dest)
        log.append(f"✔ `--{flag}` = `{dest}`")
    _remember(tkey, pick_id, got)
    yield "\n\n".join(log + [f"**✔ {pick['name']} is ready: new launch scripts of this type train on it.**"])


JOB = {"running": False, "line": "", "what": ""}


def start(tkey: str, pick_id: str) -> str:
    """In the background, so the page stays free; JOB says how far it is."""
    if JOB["running"] or HD.BG["running"]:
        return "A download is already running."
    pick = next((p for p in picks(tkey) if p["id"] == pick_id), None)
    if pick is None:
        return "Unknown model."
    JOB.update(running=True, line="⏳ starting …", what=f"{pick['name']} for {tkey}")

    def work():
        try:
            for line in fetch(tkey, pick_id):
                JOB["line"] = line
        except Exception as e:                           # noqa: BLE001
            JOB["line"] = f"❌ {e}"
        finally:
            JOB["running"] = False
    threading.Thread(target=work, daemon=True, name="modelpicks").start()
    return f"⏳ Downloading {pick['name']} in the background …"
