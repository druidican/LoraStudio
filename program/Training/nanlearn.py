# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""What LoRA Studio learns from runs it stopped for NaN (owner 2026-12-21).

After a run is stopped and its troubleshooting zip is made (<dataset>/nan_reports/<run>.zip, troublezip.make),
`analyse` asks Claude (Anthropic's API, this computer's key in ~/.config/shared-llm/claude_key.txt, shared with
RPGAssistant) why the loss went NaN: it reads the launch script, the NaN steps, the start and end of the run log,
the packages and the dataset summary, and answers with ONE cause from CAUSES, the evidence and setting changes from
KEYS. The answer goes next to the zip (<run>.claude.md), into the run log and into userdata/nanlearn.json.

When the same cause comes back for one LoRA type (SAME_RUNS runs, or SAME_DATASETS different datasets),
`suggestions` offers its setting changes for that type on Home (owner: suggest, one click). *Use* keeps them in
nanlearn.json "use"; `apply_cfg` puts them into every new plan of that type (after the speed test, before a step-9
profile); *Undo* takes them out again. Nothing is changed without the click.
"""
from __future__ import annotations
__version__ = "1.211226"  # LoRA Studio version, see version.py

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import lspaths

FILE = lspaths.USER / "nanlearn.json"
MODEL = "claude-sonnet-5-5"
SAME_RUNS, SAME_DATASETS = 3, 2
MAX_PART = 40_000                     # characters of one file sent to Claude
CAUSES = {
    "lr_too_high": "learning rate too high for this model",
    "te_lr_too_high": "text encoder learning rate too high",
    "precision": "number precision (fp16 overflow, VAE in half precision, mixed precision)",
    "optimizer": "the optimizer or its settings",
    "warmup_scheduler": "no or too short warm-up / the scheduler",
    "noise_timesteps": "noise offset, min SNR, timestep sampling or flow shift",
    "bad_data": "a broken picture or caption in the dataset",
    "library_version": "a library version (PyTorch, transformers, sd-scripts, musubi-tuner)",
    "gpu_driver": "the GPU, its driver or ROCm",
    "other": "something else / not clear",
}
# the settings a fix may change: name -> (where, kind, range, words); "cfg:" = the plan, else the launch script flag
KEYS = {
    "learning_rate":       ("cfg:lr", float, (1e-7, 0.1), "learning rate"),
    "text_encoder_lr":     ("--text_encoder_lr", float, (0.0, 0.1), "text encoder learning rate"),
    "network_train_unet_only": ("--network_train_unet_only", bool, None, "train only the model"),
    "network_alpha":       ("--network_alpha", float, (0.01, 1024), "alpha"),
    "optimizer_type":      ("cfg:optimizer", "word", None, "optimizer"),
    "lr_scheduler":        ("cfg:scheduler", "word", None, "scheduler"),
    "lr_warmup_steps":     ("cfg:warmup", int, (0, 100000), "warm-up steps"),
    "max_grad_norm":       ("--max_grad_norm", float, (0.0, 100.0), "max grad norm"),
    "noise_offset":        ("--noise_offset", float, (0.0, 1.0), "noise offset"),
    "min_snr_gamma":       ("--min_snr_gamma", float, (0.0, 50.0), "min SNR gamma"),
    "mixed_precision":     ("--mixed_precision", "word", None, "mixed precision"),
    "no_half_vae":         ("--no_half_vae", bool, None, "VAE in full precision"),
}
WORD = re.compile(r"^[A-Za-z0-9_.\-]{1,40}$")
_LOCK = threading.Lock()


# ---------------------------------------------------------------- the file
def load() -> dict:
    try:
        d = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d.setdefault("history", [])
    d.setdefault("use", {})
    d.setdefault("dismissed", [])
    return d


def save(d: dict) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(FILE)


def check(key: str, value) -> tuple[object, str]:
    """(the value as used, '') or (None, why it is refused). Values end up in bash scripts: only numbers in range,
    true/false and one plain word."""
    if key not in KEYS:
        return None, "not a setting LoRA Studio changes"
    _, kind, rng, _ = KEYS[key]
    if kind is bool:
        return (value, "") if isinstance(value, bool) else (None, "must be true or false")
    if kind == "word":
        return (value, "") if isinstance(value, str) and WORD.match(value) else (None, "must be one plain name")
    if isinstance(value, bool):
        return None, "must be a number"
    try:
        v = kind(float(value)) if kind is int else float(value)
    except (TypeError, ValueError):
        return None, "must be a number"
    if rng and not (rng[0] <= v <= rng[1]):
        return None, f"must be between {rng[0]:g} and {rng[1]:g}"
    return v, ""


def fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    return f"{v:g}" if isinstance(v, float) else str(v)


def words(settings: dict) -> str:
    return ", ".join(f"{KEYS[k][3]} {fmt(v)}" for k, v in settings.items() if k in KEYS)


# ---------------------------------------------------------------- asking Claude
def has_key() -> bool:
    try:
        import llmlink
        return bool(llmlink.claude_key())
    except Exception:                               # noqa: BLE001
        return False


def _cut(text: str, n: int = MAX_PART) -> str:
    if len(text) <= n:
        return text
    head = n // 3
    return text[:head] + f"\n… [{len(text) - n} characters left out] …\n" + text[-(n - head):]


def _zip_text(zp: Path) -> str:
    import zipfile
    out = []
    with zipfile.ZipFile(zp) as z:
        for name in ("launch_script.sh", "nan_steps.txt", "run.log", "report.md", "packages.txt", "sd-scripts.txt",
                     "gpu.txt", "kernel.txt", "dataset.txt"):
            try:
                t = z.read(name).decode("utf-8", "replace")
            except KeyError:
                continue
            n = 60_000 if name == "run.log" else 12_000 if name in ("dataset.txt", "packages.txt") else MAX_PART
            out.append(f"===== {name} =====\n{_cut(t, n)}")
    return "\n\n".join(out)


PROMPT = """You are an expert in training LoRAs with kohya-ss sd-scripts and musubi-tuner on AMD ROCm and NVIDIA.
LoRA Studio stopped this training run because the loss went NaN ({why}). The LoRA type is {tkey}.
Below are the files collected right after the stop. Find the most likely reason the loss went NaN.

Answer with JSON only, no other words, in this form:
{{"cause_key": one of {causes},
  "cause": "one or two plain sentences for someone who does not code",
  "evidence": ["short quotes or facts from the files that point to it", ...],
  "confidence": "low" | "medium" | "high",
  "fixes": [{{"setting": one of {keys}, "value": the new value (number, true/false or one word), "why": "short"}}],
  "other_steps": ["things to do that are not a setting, e.g. remove picture X, downgrade a package"]}}
Only suggest a setting change when the files support it. Keep fixes to at most 3.

{files}"""


def ask_claude(zp: Path, tkey: str, why: str) -> dict:
    import llmlink
    key = llmlink.claude_key()
    if not key:
        raise RuntimeError("no Claude API key (Settings › AI helpers)")
    prompt = PROMPT.format(why=why, tkey=tkey, causes=json.dumps(list(CAUSES)), keys=json.dumps(list(KEYS)),
                           files=_zip_text(zp))
    req = {"model": MODEL, "max_tokens": 2000, "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request(llmlink.CLAUDE_URL, data=json.dumps(req).encode(), headers={
        "content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(r, timeout=300, context=llmlink._ssl()) as a:
            d = json.loads(a.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Claude answered {e.code}" + (" (the API key was not accepted)" if e.code == 401 else ""))
    text = "".join(b.get("text", "") for b in d.get("content") or [] if b.get("type") == "text")
    return parse(text)


def parse(text: str) -> dict:
    """Claude's answer as a checked dict (unknown causes → other, fixes outside KEYS dropped)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        a = json.loads(m.group(0)) if m else {}
    except ValueError:
        a = {}
    out = {"cause_key": a.get("cause_key") if a.get("cause_key") in CAUSES else "other",
           "cause": str(a.get("cause") or "Claude gave no clear answer.")[:600],
           "evidence": [str(x)[:300] for x in (a.get("evidence") or [])][:6],
           "confidence": a.get("confidence") if a.get("confidence") in ("low", "medium", "high") else "low",
           "fixes": [], "other_steps": [str(x)[:300] for x in (a.get("other_steps") or [])][:5]}
    for f in (a.get("fixes") or [])[:3]:
        if not isinstance(f, dict):
            continue
        v, bad = check(str(f.get("setting")), f.get("value"))
        if not bad:
            out["fixes"].append({"setting": f["setting"], "value": v, "why": str(f.get("why") or "")[:200]})
    return out


def markdown(a: dict, ds: str, tkey: str, log: str) -> str:
    lines = [f"# Why did {ds} ({tkey}) go NaN?", "", f"Run `{log}` · Claude ({MODEL}) · {time.strftime('%Y-%m-%d %H:%M')}",
             "", f"**Likely cause ({a['confidence']} confidence): {CAUSES[a['cause_key']]}.**", "", a["cause"], ""]
    if a["evidence"]:
        lines += ["## What points to it", ""] + [f"- {e}" for e in a["evidence"]] + [""]
    if a["fixes"]:
        lines += ["## Settings to change", ""] + [f"- {KEYS[f['setting']][3]} → {fmt(f['value'])}: {f['why']}"
                                                 for f in a["fixes"]] + [""]
    if a["other_steps"]:
        lines += ["## Other steps", ""] + [f"- {s}" for s in a["other_steps"]] + [""]
    return "\n".join(lines)


def analyse(zp: Path, ds: str, tkey: str, log: str, why: str, done=None) -> None:
    """In a background thread: ask Claude, write <zip>.claude.md, keep it in the history, call done(text line)."""
    def work():
        try:
            a = ask_claude(zp, tkey, why)
        except Exception as e:                      # noqa: BLE001
            line = f"--- Claude could not look at this NaN: {e} ---"
        else:
            md = zp.with_suffix(".claude.md")
            try:
                md.write_text(markdown(a, ds, tkey, log), encoding="utf-8")
            except OSError:
                pass
            with _LOCK:
                d = load()
                d["history"].append({"at": time.strftime("%Y-%m-%d %H:%M"), "dataset": ds, "tkey": tkey, "log": log,
                                     "zip": str(zp), **a})
                d["history"] = d["history"][-200:]
                save(d)
            fx = ("; change " + ", ".join(f"{KEYS[f['setting']][3]} → {fmt(f['value'])}" for f in a["fixes"])) \
                if a["fixes"] else ""
            line = f"--- Claude: {CAUSES[a['cause_key']]} ({a['confidence']}){fx}. Details: {md.name} ---"
        if done:
            done(line)
    threading.Thread(target=work, daemon=True, name="nan-claude").start()


# ---------------------------------------------------------------- learning across runs
def suggestions() -> list[dict]:
    """Per LoRA type: a cause that came back often enough, with the setting changes most often given for it.
    [{id, tkey, cause_key, cause, runs, datasets, settings, latest}]"""
    d = load()
    groups: dict = {}
    for h in d["history"]:
        groups.setdefault((h["tkey"], h["cause_key"]), []).append(h)
    out = []
    for (tkey, ck), hs in groups.items():
        dsets = {h["dataset"] for h in hs}
        if ck == "other" or (len(hs) < SAME_RUNS and len(dsets) < SAME_DATASETS):
            continue
        votes: dict = {}
        for h in hs:
            for f in h.get("fixes") or []:
                votes.setdefault(f["setting"], []).append(json.dumps(f["value"]))
        settings = {}
        for k, vals in votes.items():
            if len(vals) < 2 and len(hs) > 1:
                continue                                 # one run's idea is not a pattern
            if KEYS[k][1] is float and ("lr" in k or "rate" in k):
                settings[k] = min(json.loads(v) for v in vals)      # learning rates: the most careful one
            else:
                settings[k] = json.loads(max(set(vals), key=vals.count))
        if not settings:
            continue
        sid = f"{tkey}|{ck}|{json.dumps(settings, sort_keys=True)}"
        used = d["use"].get(tkey) or {}
        if sid in d["dismissed"] or all(used.get("settings", {}).get(k) == v for k, v in settings.items()):
            continue
        out.append({"id": sid, "tkey": tkey, "cause_key": ck, "cause": CAUSES[ck], "runs": len(hs),
                    "datasets": sorted(dsets), "settings": settings, "latest": hs[-1]["cause"]})
    return out


def use(sid: str) -> str:
    with _LOCK:
        d = load()
        s = next((x for x in suggestions() if x["id"] == sid), None)
        if s is None:
            return "That suggestion is gone."
        old = d["use"].get(s["tkey"]) or {}
        d["use"][s["tkey"]] = {"settings": {**old.get("settings", {}), **s["settings"]}, "cause": s["cause_key"],
                               "since": time.strftime("%Y-%m-%d %H:%M"), "before": old or None}
        save(d)
    return f"✔ New {s['tkey']} plans use {words(s['settings'])}. Undo on Home or Settings › Health."


def undo(tkey: str) -> str:
    with _LOCK:
        d = load()
        cur = d["use"].pop(tkey, None)
        if cur and cur.get("before"):
            d["use"][tkey] = cur["before"]
        save(d)
    return f"↩ {tkey} plans are back to " + ("the settings before." if cur and cur.get("before") else "LoRA Studio's own settings.")


def dismiss(sid: str) -> None:
    with _LOCK:
        d = load()
        d["dismissed"] = (d["dismissed"] + [sid])[-200:]
        save(d)


def auto() -> bool:
    """Ask Claude by itself after every stopped run (Settings › AI helpers; on unless switched off)."""
    return load().get("auto", True)


def set_auto(on: bool) -> None:
    with _LOCK:
        d = load()
        d["auto"] = bool(on)
        save(d)


def in_use() -> dict:
    return load()["use"]


def _set_flag(flags: list, flag: str, v) -> list:
    pat = rf"(?:^|\s){re.escape(flag)}(?:[ =]\S+)?(?=\s|$)"
    flags = [re.sub(pat, " ", f).strip() for f in flags]
    flags = [f for f in flags if f]
    if isinstance(v, bool):
        return flags + ([flag] if v else [])
    return flags + [f"{flag} {fmt(v)}"]


def apply_cfg(tkey: str, cfg: dict) -> tuple[dict, list[str]]:
    """A new plan with the NaN fixes you chose for this LoRA type."""
    u = (load()["use"].get(tkey) or {}).get("settings") or {}
    if not u:
        return cfg, []
    cfg = dict(cfg)
    flags = list(cfg.get("flags", []))
    for k, v in u.items():
        v, bad = check(k, v)
        if bad:
            continue
        where = KEYS[k][0]
        if where.startswith("cfg:"):
            cfg[where[4:]] = fmt(v) if where == "cfg:lr" else v
        else:
            flags = _set_flag(flags, where, v)
    cfg["flags"] = flags
    return cfg, [f"NaN fix for {tkey} (chosen on Home): {words(u)}"]
