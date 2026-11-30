# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""llmlink: the shared local LLM (Lemonade) that LoRA Studio and RPGAssistant both use.

One Lemonade server serves both programs. It is OFF by default: a program starts it the first time it needs an
answer, and it stops by itself when no program has used it for a while (Settings: idle minutes), or when the last
program that uses it closes. Nothing starts at boot.

Shared between the programs (same files, whichever program writes them):
  <config>/shared-llm/settings.json   port, backend, context size, idle minutes, default models, model folder
  <config>/shared-llm/state.json      who started the server (pid), last use, the model list seen last
  <config>/shared-llm/clients/        one small file per running program (the usage counter)
  <config>/shared-llm/lemond.log      the server's log
<config> is ~/.config on Linux and macOS and %APPDATA% on Windows.

Three ways to have the LLM (settings "where" and "share", 30 Nov 2026):
  here          this computer runs it (Ubuntu: the PPA; Windows: the MSI; macOS on Apple silicon: the .pkg, whose
                own always-on service is turned off so the programs start it like on the others; Metal is used)
  here, shared  the same, and other computers on the home network may ask it (host 0.0.0.0); it is then never
                stopped while a program runs here, only emptied when unused (the others can't start it)
  other         the programs ask the LLM of another computer (settings "server", e.g. http://macbook.local:13305);
                nothing is started or stopped here

Lemonade answers Ollama's API (/api/chat, /api/generate, /api/tags …), so the programs keep their requests and only
send them through urlopen() here, which starts the server when a question needs it and never just to list models.
This file is the same in both programs (only the header lines differ); change both together.
Only the Python standard library is used.
"""
from __future__ import annotations
__version__ = "1.301126b"  # LoRA Studio version, see version.py

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WINDOWS = os.name == "nt"
MAC = sys.platform == "darwin"
HOME = Path.home()
CONF = Path(os.environ.get("APPDATA") or HOME / "AppData/Roaming") / "shared-llm" if WINDOWS \
    else Path(os.environ.get("XDG_CONFIG_HOME") or HOME / ".config") / "shared-llm"
SETTINGS_FILE = CONF / "settings.json"
STATE_FILE = CONF / "state.json"
CLIENTS = CONF / "clients"
LOG_FILE = CONF / "lemond.log"
LEMONADE_CONF = HOME / ".config" / "lemonade" / "config.json"   # standalone lemond and Windows use this place

# The default models: the two vision models Ollama had on Odin (huihui_ai/qwen2.5-vl-abliterated and qwen2.5vl:7b),
# as GGUF + vision file. Both write captions, scan pictures and write RPG text; the abliterated one is the default.
DEFAULT_MODELS = [
    {"name": "user.Qwen2.5-VL-7B-abliterated", "role": "vision", "recipe": "llamacpp", "vision": True,
     "checkpoint": "mradermacher/Qwen2.5-VL-7B-Instruct-abliterated-GGUF:Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf",
     "mmproj": "Qwen2.5-VL-7B-Instruct-abliterated.mmproj-f16.gguf", "size_gb": 6.0},
    {"name": "user.Qwen2.5-VL-7B-Instruct", "role": "", "recipe": "llamacpp", "vision": True,
     "checkpoint": "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
     "mmproj": "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf", "size_gb": 6.0},
]
# Ollama names (from an old install or old settings) -> the Lemonade model that replaces them
KNOWN = {
    "huihui_ai/qwen2.5-vl-abliterated": "user.Qwen2.5-VL-7B-abliterated",
    "qwen2.5vl": "user.Qwen2.5-VL-7B-Instruct",
}
DEFAULTS = {
    "port": 13305,
    "backend": "vulkan",          # llama.cpp backend: vulkan (fastest on RDNA4 in 2026 tests) or rocm
    "ctx_size": 8192,             # a fixed context keeps video memory free for ComfyUI and training
    "idle_minutes": 10,           # stop the server after this long without a question (0 = only on close)
    "models": DEFAULT_MODELS,     # pulled when the server is set up
    "roles": {"vision": "user.Qwen2.5-VL-7B-abliterated", "text": "user.Qwen2.5-VL-7B-abliterated"},
    "extra_models_dir": "",       # a folder of GGUF files you already have (read where they are, not copied)
    "where": "here",              # here = this computer runs the LLM; other = ask the one at "server"
    "server": "",                 # another computer's LLM, e.g. http://macbook.local:13305
    "share": False,               # this computer's LLM answers other computers on the home network too
}
ASK_PATHS = ("/api/chat", "/api/generate", "/api/embed", "/api/embeddings", "/v1/chat/completions",
             "/v1/completions", "/v1/load")
_LOCK = threading.RLock()
_HEALTH = {"t": 0.0, "data": None}
_APP = {"name": "", "watch": False}
PULL = {"name": "", "status": "", "done": True, "error": ""}
SETUP = {"running": False, "text": ""}


class LLMError(RuntimeError):
    """A plain-words problem with the shared LLM (not installed, does not start …)."""


# ---- settings and state -------------------------------------------------------------------------------------------
def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def settings() -> dict:
    s = dict(DEFAULTS)
    s.update(_read(SETTINGS_FILE))
    return s


def save_settings(**kw) -> dict:
    with _LOCK:
        s = _read(SETTINGS_FILE)
        s.update(kw)
        _write(SETTINGS_FILE, s)
    return settings()


def _state() -> dict:
    return _read(STATE_FILE)


def _set_state(**kw) -> None:
    with _LOCK:
        s = _read(STATE_FILE)
        s.update(kw)
        _write(STATE_FILE, s)


def remote() -> bool:
    """True when the programs use the LLM of another computer."""
    s = settings()
    return s.get("where") == "other" and bool((s.get("server") or "").strip())


def norm_server(text: str) -> str:
    """'macbook.local' -> 'http://macbook.local:13305' (the scheme and Lemonade's port are added when missing)."""
    t = (text or "").strip().rstrip("/")
    if not t:
        return ""
    if "://" not in t:
        t = "http://" + t
    host = t.split("://", 1)[1]
    if ":" not in host.split("/")[0].replace("]", ""):
        t += f":{DEFAULTS['port']}"
    return t


def url() -> str:
    if remote():
        return norm_server(settings()["server"])
    return f"http://127.0.0.1:{int(settings()['port'])}"


def backend() -> str:
    """The llama.cpp backend: on a Mac always automatic (Metal)."""
    return "auto" if MAC else (settings().get("backend") or "auto")


# ---- is it installed, is it running -------------------------------------------------------------------------------
def server_exe() -> str | None:
    """lemond (Linux) or LemonadeServer.exe (Windows), or None when Lemonade is not installed."""
    if WINDOWS:
        for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles")):
            for sub in ("lemonade_server", "Lemonade Server"):
                p = Path(base or "") / sub / "bin" / "LemonadeServer.exe"
                if base and p.is_file():
                    return str(p)
        return shutil.which("LemonadeServer.exe")
    for p in ("/usr/bin/lemond", "/usr/local/bin/lemond", "/opt/homebrew/bin/lemond"):
        if Path(p).exists() and not shutil.which("lemond"):
            return p
    return shutil.which("lemond")


def installed() -> bool:
    return remote() or server_exe() is not None


def _http(path: str, payload=None, timeout: float = 10.0, method: str | None = None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url() + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
    try:
        return json.loads(body or "{}")
    except ValueError:
        return {}


def health(fresh: bool = False):
    """Lemonade's /v1/health answer, or None when the server is not running. Cached 2 s."""
    with _LOCK:
        if not fresh and time.time() - _HEALTH["t"] < 2.0:
            return _HEALTH["data"]
    try:
        data = _http("/v1/health", timeout=2.0)
    except Exception:                                    # noqa: BLE001
        data = None
    with _LOCK:
        _HEALTH.update(t=time.time(), data=data)
    return data


def alive() -> bool:
    return health() is not None


def ours() -> bool:
    """True when the running server was started by one of the programs (so the programs may stop it)."""
    if remote():
        return False
    pid = _state().get("pid")
    return bool(pid) and _pid_alive(int(pid))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if WINDOWS:
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                                 timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            return str(pid) in out
        except Exception:                                # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


# ---- start and stop -----------------------------------------------------------------------------------------------
def _lemonade_config() -> None:
    """Write our choices into Lemonade's own config.json (a sparse file: only the keys we set)."""
    s = settings()
    c = _read(LEMONADE_CONF)
    c.update(port=int(s["port"]), host="0.0.0.0" if s.get("share") else "localhost", broadcast=False,
             ctx_size=int(s["ctx_size"]), auto_check_model_updates=False, max_loaded_models=1)
    if s.get("extra_models_dir"):
        c["extra_models_dir"] = s["extra_models_dir"]
    c.setdefault("llamacpp", {})
    if isinstance(c["llamacpp"], dict):
        c["llamacpp"]["backend"] = backend()
    _write(LEMONADE_CONF, c)


def start(wait: float = 90.0) -> str:
    """Start the server when it is not running. Returns a short message; raises LLMError when it cannot start."""
    if alive():
        return "The LLM server is running."
    if remote():
        raise LLMError(f"The LLM on the other computer ({url()}) does not answer. Is that computer on, on the same "
                       "network, with RPGAssistant or LoRA Studio open and sharing its LLM?")
    exe = server_exe()
    if not exe:
        raise LLMError("The shared LLM (Lemonade) is not installed. Settings › AI helpers › Install sets it up.")
    with _LOCK:
        if health(fresh=True) is not None:
            return "The LLM server is running."
        _lemonade_config()
        CONF.mkdir(parents=True, exist_ok=True)
        log = open(LOG_FILE, "ab")                       # noqa: SIM115 (kept open by the child)
        if WINDOWS:
            flags = 0x00000008 | 0x00000200 | getattr(subprocess, "CREATE_NO_WINDOW", 0)  # detached, new group
            p = subprocess.Popen([exe, "--silent"], stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                 creationflags=flags, cwd=str(Path(exe).parent))
        else:
            p = subprocess.Popen([exe, "--port", str(int(settings()["port"])), "--no-broadcast"], stdout=log,
                                 stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        _set_state(pid=p.pid, started=time.time(), started_by=_APP["name"] or "?", last_use=time.time())
    end = time.time() + wait
    while time.time() < end:
        if health(fresh=True) is not None:
            return "Started the LLM server."
        if p.poll() is not None:
            break
        time.sleep(0.5)
    raise LLMError("The LLM server did not start. See the log in Settings › AI helpers (" + str(LOG_FILE) + ").")


def stop(force: bool = False) -> str:
    """Stop the server if one of the programs started it. A server started some other way (a system service) is
    only emptied (models unloaded), never stopped, unless force is True."""
    if remote():
        return "This computer uses the LLM of another computer: that one stops it."
    if not alive():
        _set_state(pid=0)
        return "The LLM server is off."
    if not ours() and not force:
        unload_all()
        return "Unloaded the models (the server was not started by these programs, so it keeps running)."
    try:
        _http("/internal/shutdown", {}, timeout=15)
    except Exception:                                    # noqa: BLE001
        pid = int(_state().get("pid") or 0)
        if pid and _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    for _ in range(40):
        if health(fresh=True) is None:
            break
        time.sleep(0.25)
    _set_state(pid=0)
    return "Stopped the LLM server."


def ensure() -> str:
    """Make sure the server runs (start it when needed) and mark it as used now. Returns the address."""
    if health() is None:
        start()
    touch()
    return url()


def touch() -> None:
    st = _state()
    if time.time() - float(st.get("last_use") or 0) > 15:     # write at most every 15 s
        _set_state(last_use=time.time())


# ---- the usage counter and idle stop ------------------------------------------------------------------------------
def register(app: str) -> None:
    """Call once when a program starts: counts it as a user and starts the idle watcher."""
    _APP["name"] = app
    CLIENTS.mkdir(parents=True, exist_ok=True)
    (CLIENTS / f"{app}-{os.getpid()}.json").write_text(json.dumps({"app": app, "pid": os.getpid(),
                                                                   "since": time.time()}), encoding="utf-8")
    import atexit
    atexit.register(unregister)
    try:
        if installed():
            install_menu()
    except Exception:                                    # noqa: BLE001
        pass
    if not _APP["watch"]:
        _APP["watch"] = True
        threading.Thread(target=_watch, daemon=True, name="llmlink-idle").start()
    if settings().get("share") and not remote() and server_exe():   # shared: the others can't start it, so start now
        threading.Thread(target=_start_quietly, daemon=True, name="llmlink-share").start()


def _start_quietly() -> None:
    try:
        start()
    except Exception:                                    # noqa: BLE001  (shown in Settings › AI helpers)
        pass


def clients() -> list[dict]:
    out = []
    for f in CLIENTS.glob("*.json") if CLIENTS.is_dir() else []:
        d = _read(f)
        if d.get("pid") and _pid_alive(int(d["pid"])):
            out.append(d)
        else:
            f.unlink(missing_ok=True)                  # a program that crashed
    return out


def unregister() -> None:
    """Call when a program closes: the last program to close stops a server the programs started."""
    if remote():
        return
    try:
        (CLIENTS / f"{_APP['name']}-{os.getpid()}.json").unlink(missing_ok=True)
        if not clients() and ours():
            stop()
    except Exception:                                    # noqa: BLE001
        pass


def busy() -> bool:
    """A download is running: do not stop the server under it."""
    if not PULL["done"] or SETUP["running"]:
        return True
    try:
        return any(d.get("running") for d in _http("/v1/downloads", timeout=3) or [])
    except Exception:                                    # noqa: BLE001
        return False


def idle_left() -> float | None:
    """Seconds until the idle stop (or, for a shared or not-ours server, the idle unload), or None."""
    mins = float(settings().get("idle_minutes") or 0)
    if mins <= 0 or remote() or not alive():
        return None
    return max(0.0, float(_state().get("last_use") or 0) + mins * 60 - time.time())


_SEEN = {"count": None}


def _activity() -> None:
    """Any request to the server (also from Lemonade's own page) counts as use: /v1/stats counts them."""
    try:
        st = _http("/v1/stats", timeout=3)
    except Exception:                                    # noqa: BLE001
        return
    n = st.get("request_count_total")
    busy_now = ((st.get("live") or {}).get("active_requests") or 0) > 0
    if busy_now or (_SEEN["count"] is not None and n != _SEEN["count"]):
        _set_state(last_use=time.time())
    _SEEN["count"] = n


def _watch() -> None:
    while True:
        time.sleep(30)
        try:
            if alive():
                _activity()
            left = idle_left()
            if left is not None and left <= 0 and alive() and not busy():
                if ours() and not settings().get("share"):
                    stop()
                elif loaded():                            # shared, or a service: only empty it
                    unload_all()
        except Exception:                                # noqa: BLE001
            pass


# ---- the requests of the programs ---------------------------------------------------------------------------------
class _Answer(io.BytesIO):
    """A stand-in for urlopen's answer (used for model lists when the server is off)."""
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _path_of(req) -> str:
    full = req.full_url if hasattr(req, "full_url") else str(req)
    rest = full.split("://", 1)[-1]
    return "/" + rest.split("/", 1)[1] if "/" in rest else "/"


def _to_here(req):
    """Point a request made for any old address (Ollama's 11434) at the shared server."""
    path = _path_of(req)
    if isinstance(req, urllib.request.Request):
        new = urllib.request.Request(url() + path, data=req.data, method=req.get_method(),
                                     headers=dict(req.header_items()))
        return new, path
    return url() + path, path


def model_names() -> list[str]:
    """Names of the downloaded models (from the server, or the last list seen when it is off)."""
    if alive():
        try:
            names = [(m.get("name") or "").removesuffix(":latest") for m in _http("/api/tags", timeout=5)
                     .get("models", [])]
            _set_state(models=names)
            return names
        except Exception:                                # noqa: BLE001
            pass
    return list(_state().get("models") or [])


def key(name: str | None) -> str:
    """A model name for comparing: Lemonade lists 'user.Name:latest', settings may hold 'Name' or 'user.Name'."""
    n = (name or "").strip().lower().removesuffix(":latest")
    return n.removeprefix("user.")


def same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and key(a) == key(b)


def find(name: str | None, names: list[str]) -> str | None:
    """The entry of `names` that is the same model as `name`, or None."""
    return next((n for n in names if same(n, name)), None)


def resolve(name: str | None, images: bool = False) -> str:
    """The model to use for a request that asked for `name` (an old Ollama name is mapped; unknown -> the role's
    default)."""
    s = settings()
    have = model_names()
    n = (name or "").removesuffix(":latest")
    hit = find(n, have)
    if hit:
        return hit
    base = n.split(":")[0]
    if KNOWN.get(base):
        return find(KNOWN[base], have) or KNOWN[base]
    if n and not have:
        return n
    role = s["roles"].get("vision" if images else "text") or s["roles"].get("vision")
    return (find(role, have) or role) if role else n


def _have_or_pull(name: str) -> None:
    """A default model that is not downloaded yet is downloaded first (once), so the first question just waits."""
    spec = next((m for m in settings()["models"] if same(m["name"], name)), None)
    if spec is None or find(name, model_names()):
        return
    if not PULL["done"] and PULL["name"] == name:
        while not PULL["done"]:
            time.sleep(2)
    else:
        pull(spec, wait=True)
    if PULL["error"] and PULL["name"] == name:
        raise LLMError(f"Could not download {name}: {PULL['error']}")


def _generate_as_chat(body: dict, timeout: float):
    """Ollama's /api/generate as a chat: Lemonade runs /api/generate as a plain text completion (no chat template)
    and ignores `system` and `format`, so a one-shot question is sent to /api/chat and answered in generate's form."""
    user = {"role": "user", "content": body["prompt"]}
    if body.get("images"):
        user["images"] = body["images"]
    msgs = ([{"role": "system", "content": body["system"]}] if body.get("system") else []) + [user]
    chat = {k: v for k, v in body.items() if k in ("model", "options", "format", "keep_alive", "ctx_size")}
    chat.update(messages=msgs, stream=False)
    r = urllib.request.Request(url() + "/api/chat", data=json.dumps(chat).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as a:
        d = json.loads(a.read().decode("utf-8", "replace") or "{}")
    out = {"model": d.get("model", body["model"]), "response": (d.get("message") or {}).get("content", ""),
           "done": True, "done_reason": d.get("done_reason", "stop")}
    return _Answer(json.dumps(out).encode())


def urlopen(req, timeout: float = 60.0):
    """Drop-in for urllib.request.urlopen for every LLM request of the programs.
    Questions (chat, generate, embed, load) start the server when needed and get a usable model name;
    model lists answer from the last list seen while the server is off, and never start it."""
    req, path = _to_here(req)
    base = path.split("?")[0]
    if base.startswith(ASK_PATHS):
        ensure()
        if isinstance(req, urllib.request.Request) and req.data:
            try:
                body = json.loads(req.data)
                imgs = bool(body.get("images")) or any(m.get("images") for m in body.get("messages") or [])
                if "model" in body:
                    new = resolve(body.get("model"), imgs)
                    _have_or_pull(new)
                    if new != body.get("model"):
                        body["model"] = new
                        req.data = json.dumps(body).encode()
                        req.remove_header("Content-length")
                if base == "/api/generate" and body.get("prompt") and body.get("stream") is False:
                    return _generate_as_chat(body, timeout)
            except (ValueError, AttributeError):
                pass
    elif not alive():
        if base == "/api/tags":
            return _Answer(json.dumps({"models": [{"name": n, "model": n, "size": 0, "details": {}}
                                                  for n in model_names()]}).encode())
        if base == "/api/ps":
            return _Answer(b'{"models": []}')
        if base == "/api/show":
            body = json.loads(req.data or b"{}") if isinstance(req, urllib.request.Request) else {}
            vis = any(m.get("vision") and same(m["name"], resolve(body.get("model"), True)) for m in settings()["models"])
            return _Answer(json.dumps({"capabilities": ["completion"] + (["vision"] if vis else [])}).encode())
        if base == "/api/version":
            return _Answer(b'{"version": "lemonade (off)"}')
        ensure()                                         # pull, delete … need the server
    return urllib.request.urlopen(req, timeout=timeout)


# ---- models -------------------------------------------------------------------------------------------------------
def loaded() -> list[str]:
    h = health()
    if not h:
        return []
    names = [m.get("model_name") for m in h.get("all_models_loaded") or [] if m.get("model_name")]
    return names or ([h["model_loaded"]] if h.get("model_loaded") else [])


def load(name: str) -> str:
    ensure()
    name = resolve(name)
    _http("/v1/load", {"model_name": name, "llamacpp_backend": backend(),
                       "ctx_size": int(settings()["ctx_size"])}, timeout=600)
    return f"Loaded {name}."


def unload(name: str | None = None) -> str:
    if not alive():
        return "The LLM server is off."
    _http("/v1/unload", {"model_name": name} if name else {}, timeout=60)
    return f"Unloaded {name}." if name else "Unloaded every model."


def unload_all() -> str:
    try:
        return unload(None)
    except Exception as e:                               # noqa: BLE001
        return f"Could not unload: {e}"


def free_vram() -> str:
    """For training and other GPU work: stop the server when the programs started it, else unload its models."""
    if remote():
        return "The LLM runs on another computer."
    return stop() if ours() else unload_all()


def delete(name: str) -> str:
    ensure()
    _http("/v1/delete", {"model_name": name}, timeout=120)
    model_names()
    return f"Removed {name}."


def _spec(name_or_spec) -> dict:
    if isinstance(name_or_spec, dict):
        return name_or_spec
    n = (name_or_spec or "").strip()
    for m in settings()["models"]:
        if same(m["name"], n):
            return m
    if KNOWN.get(n.split(":")[0]):
        return _spec(KNOWN[n.split(":")[0]])
    if "/" in n and not n.startswith("user."):           # a Hugging Face repo, e.g. org/Model-GGUF:Q4_K_M
        repo = n.split(":")[0].split("/")[-1]
        return {"name": "user." + repo, "recipe": "llamacpp", "checkpoint": n}
    return {"name": n}


def pull(name_or_spec, wait: bool = False) -> str:
    """Download a model in the background (a Lemonade name, a Hugging Face repo, or a spec from settings).
    PULL holds the progress; pull_text() describes it."""
    m = _spec(name_or_spec)
    if not m.get("name"):
        return "Type a model name, or a Hugging Face GGUF repository such as org/Model-GGUF:Q4_K_M."
    if not PULL["done"]:
        return f"Already downloading {PULL['name']}."
    PULL.update(name=m["name"], status="starting", done=False, error="")

    def work():
        try:
            ensure()
            body = {"model_name": m["name"], "stream": True, "subscribe": False}
            for k in ("recipe", "checkpoint", "mmproj", "vision", "reasoning", "labels"):
                if m.get(k) not in (None, ""):
                    body[k] = m[k]
            _http("/v1/pull", body, timeout=120)
            while True:
                time.sleep(2)
                touch()
                jobs = [d for d in _http("/v1/downloads", timeout=10) or [] if d.get("model_name") == m["name"]]
                if not jobs:
                    break
                d = jobs[0]
                if d.get("error") or d.get("status") in ("error", "cancelled"):
                    PULL["error"] = d.get("error") or d.get("status")
                    break
                tot = d.get("total_download_size") or 0
                got = d.get("cumulative_bytes_downloaded") or 0
                PULL["status"] = (f"{100 * got / tot:.0f}% of {tot / 1e9:.1f} GB" if tot else
                                  f"file {d.get('file_index') or 0}/{d.get('total_files') or '?'}")
                if d.get("complete") or d.get("status") == "completed":
                    break
            model_names()
        except urllib.error.HTTPError as e:
            PULL["error"] = e.read().decode("utf-8", "replace")[:300]
        except Exception as e:                           # noqa: BLE001
            PULL["error"] = str(e)
        PULL["done"] = True

    if wait:
        work()
        return pull_text()
    threading.Thread(target=work, daemon=True, name="llmlink-pull").start()
    return f"Downloading {m['name']} …"


def pull_text() -> str:
    if not PULL["name"]:
        return ""
    if PULL["error"]:
        return f"✕ {PULL['name']}: {PULL['error']}"
    if PULL["done"]:
        return f"✓ {PULL['name']} downloaded."
    return f"Downloading {PULL['name']}: {PULL['status']}"


def missing_defaults() -> list[dict]:
    have = model_names()
    return [m for m in settings()["models"] if not find(m["name"], have)]


def setup_defaults(background: bool = True) -> str:
    """Download every default model that is not there yet (used right after the install)."""
    todo = missing_defaults()
    if not todo:
        return "The default models are there."
    if SETUP["running"]:
        return SETUP["text"]

    def work():
        SETUP.update(running=True, text="Starting …")
        for m in todo:
            SETUP["text"] = f"Downloading {m['name']} …"
            pull(m, wait=True)
            if PULL["error"]:
                SETUP["text"] = pull_text()
                break
        else:
            SETUP["text"] = "The default models are downloaded."
        SETUP["running"] = False

    if background:
        threading.Thread(target=work, daemon=True, name="llmlink-setup").start()
        return "Downloading the default models …"
    work()
    return SETUP["text"]


# ---- finding models you already have ------------------------------------------------------------------------------
OLLAMA_DIRS = [HOME / ".ollama/models", Path("/usr/share/ollama/.ollama/models"), Path("/var/lib/ollama/models"),
               Path(os.environ.get("OLLAMA_MODELS") or "/nonexistent")]


def discover(folders: list[str] | None = None) -> dict:
    """What is on this computer already: {'ollama': [{'name', 'replacement'}], 'gguf_dirs': [{'path', 'files'}]}.
    Ollama names with a known GGUF replacement are offered as default downloads; folders of .gguf files can be
    used in place (extra_models_dir)."""
    out = {"ollama": [], "gguf_dirs": []}
    seen = set()
    for base in OLLAMA_DIRS:
        man = base / "manifests"
        if not man.is_dir():
            continue
        for f in man.rglob("*"):
            if not f.is_file():
                continue
            parts = f.relative_to(man).parts                # registry/namespace/model/tag
            if len(parts) < 3:
                continue
            ns, model, tag = parts[-3], parts[-2], parts[-1]
            name = (model if ns == "library" else f"{ns}/{model}") + (f":{tag}" if tag != "latest" else "")
            if name in seen:
                continue
            seen.add(name)
            out["ollama"].append({"name": name, "replacement": KNOWN.get(name.split(":")[0])})
    for d in folders or []:
        p = Path(d).expanduser()
        if p.is_dir():
            files = sorted(str(x) for x in p.rglob("*.gguf"))[:200]
            if files:
                out["gguf_dirs"].append({"path": str(p), "files": files})
    return out


# ---- installing Lemonade ------------------------------------------------------------------------------------------
LINUX_INSTALL = ("set -e; command -v add-apt-repository >/dev/null || apt-get install -y software-properties-common; "
                 "add-apt-repository -y ppa:lemonade-team/stable; apt-get update; "
                 "apt-get install -y lemonade-server; "
                 "systemctl disable --now lemond.service 2>/dev/null || true")
WINDOWS_MSI = "https://github.com/lemonade-sdk/lemonade/releases/latest/download/lemonade.msi"
RELEASES = "https://github.com/lemonade-sdk/lemonade/releases"
MAC_DAEMON = "system/ai.lemonadeserver.server"          # the .pkg's always-on service (turned off: the programs start it)
MAC_OFF = (f"launchctl bootout {MAC_DAEMON} 2>/dev/null; launchctl disable {MAC_DAEMON} 2>/dev/null; true")


def mac_pkg_url() -> str:
    """The newest macOS installer: Lemonade-<version>-Darwin.pkg of the latest release."""
    try:
        api = "https://api.github.com/repos/lemonade-sdk/lemonade/releases/latest"
        with urllib.request.urlopen(urllib.request.Request(api, headers={"Accept": "application/vnd.github+json"}),
                                    timeout=30) as r:
            for a in json.loads(r.read().decode()).get("assets", []):
                if a.get("name", "").endswith("-Darwin.pkg"):
                    return a["browser_download_url"]
    except Exception:                                    # noqa: BLE001  (rate limit …: read the redirect instead)
        pass
    tag = ""
    try:
        with urllib.request.urlopen(urllib.request.Request(RELEASES + "/latest", method="HEAD"), timeout=30) as r:
            tag = r.geturl().rstrip("/").rsplit("/", 1)[-1]      # .../releases/tag/v11.9.0
    except Exception:                                    # noqa: BLE001
        pass
    if not tag.startswith("v"):
        raise LLMError("Could not find Lemonade's newest release. Get the .pkg from " + RELEASES)
    return f"{RELEASES}/download/{tag}/Lemonade-{tag[1:]}-Darwin.pkg"


def _mac_admin(script: str) -> subprocess.CompletedProcess:
    """Run a shell script as administrator: macOS asks for the password in its own window."""
    esc = script.replace("\\", "\\\\").replace('"', '\\"')
    return subprocess.run(["osascript", "-e", f'do shell script "{esc}" with administrator privileges'],
                          capture_output=True, text=True)


def install_text() -> str:
    """The commands, for people who want to run them by hand."""
    if WINDOWS:
        return f"Download and run {WINDOWS_MSI}"
    if MAC:
        return (f"Download Lemonade-<version>-Darwin.pkg from {RELEASES}/latest and open it, then in Terminal:\n"
                f"sudo launchctl bootout {MAC_DAEMON}; sudo launchctl disable {MAC_DAEMON}"
                "   # off by default: the programs start it when needed")
    return ("sudo add-apt-repository ppa:lemonade-team/stable\nsudo apt install lemonade-server\n"
            "sudo systemctl disable --now lemond   # off by default: the programs start it when needed")


def install(then_models: bool = True) -> str:
    """Install Lemonade (Ubuntu: apt from the Lemonade PPA, asking for the password with pkexec; Windows: the MSI
    for this user, without autostart), turn its own autostart off, then download the default models."""
    if installed():
        msg = "Lemonade is installed."
    elif WINDOWS:
        tmp = Path(tempfile.gettempdir()) / "lemonade.msi"
        urllib.request.urlretrieve(WINDOWS_MSI, tmp)
        r = subprocess.run(["msiexec", "/i", str(tmp), "/qn", "ADDTOSTARTUP=0", "ADDDESKTOPSHORTCUT=0",
                            "LAUNCHAPP=0"], capture_output=True, text=True)
        if r.returncode != 0 or not installed():
            raise LLMError(f"The Lemonade installer stopped (code {r.returncode}).")
        msg = "Installed Lemonade."
    elif MAC:
        if os.uname().machine != "arm64":
            raise LLMError("Lemonade on a Mac needs Apple silicon (M1 or newer). On an Intel Mac, use the LLM of "
                           "another computer (Settings › AI helpers › Use another computer).")
        tmp = Path(tempfile.gettempdir()) / "lemonade.pkg"
        urllib.request.urlretrieve(mac_pkg_url(), tmp)
        r = _mac_admin(f"installer -pkg '{tmp}' -target / && {MAC_OFF}")
        if r.returncode != 0 or not server_exe():
            raise LLMError("The Lemonade installer stopped" + (f": {r.stderr.strip()[-300:]}" if r.stderr else "")
                           + "\nInstall it by hand instead:\n" + install_text())
        msg = "Installed Lemonade (its own always-on service is off: the programs start it when needed)."
    else:
        if not shutil.which("apt-get"):
            raise LLMError("Install Lemonade by hand (no apt here): " + install_text())
        sudo = ["pkexec"] if shutil.which("pkexec") and os.environ.get("DISPLAY") else ["sudo", "-n"]
        r = subprocess.run(sudo + ["sh", "-c", LINUX_INSTALL], capture_output=True, text=True)
        if r.returncode != 0 or not installed():
            raise LLMError("Could not install Lemonade" + (f": {r.stderr.strip()[-300:]}" if r.stderr else "")
                           + "\nRun these in a terminal instead:\n" + install_text())
        msg = "Installed Lemonade."
    try:
        install_menu()
    except Exception:                                    # noqa: BLE001
        pass
    if then_models:
        msg += " " + setup_defaults()
    return msg


# ---- the menu icon: Lemonade's own page in an app window ----------------------------------------------------------
MENU_VERSION = 1                                         # raise when the icon, the entry or open_page change
HOME_COPY = (Path(os.environ.get("APPDATA") or HOME / "AppData/Roaming") / "shared-llm" if WINDOWS
             else Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local/share") / "shared-llm")
DESKTOP_FILE = Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local/share") / "applications" / "lemonade-llm.desktop"
ICON_FILE = Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local/share") / "icons/hicolor/scalable/apps/lemonade-llm.svg"
ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<circle cx="32" cy="32" r="29" fill="#f2c94c"/><circle cx="32" cy="32" r="24" fill="#fff6c8"/>
<g fill="#f7d96b" stroke="#fff6c8" stroke-width="2">
<path d="M32 32 L32 10 A22 22 0 0 1 51 21 Z"/><path d="M32 32 L51 21 A22 22 0 0 1 51 43 Z"/>
<path d="M32 32 L51 43 A22 22 0 0 1 32 54 Z"/><path d="M32 32 L32 54 A22 22 0 0 1 13 43 Z"/>
<path d="M32 32 L13 43 A22 22 0 0 1 13 21 Z"/><path d="M32 32 L13 21 A22 22 0 0 1 32 10 Z"/></g>
<circle cx="32" cy="32" r="3" fill="#fff6c8"/></svg>
"""


def install_menu(force: bool = False) -> str:
    """Put 'Lemonade (local LLM)' in the app menu (Linux) or the Start menu (Windows). It starts the LLM when it is off
    and opens Lemonade's own page in an app window; the LLM still stops by itself when unused. Uses a copy of this
    file, so it works without either program running."""
    if MAC:
        return "On a Mac, Lemonade's own app is in Applications."
    copy = HOME_COPY / "llmlink.py"
    stamp = HOME_COPY / "menu.json"
    me = Path(__file__).resolve()
    if copy.is_file() and copy.resolve() != me and copy.read_bytes() != me.read_bytes():
        shutil.copyfile(me, copy)                        # a newer program brought a newer llmlink
    if not force and _read(stamp).get("version", 0) >= MENU_VERSION and copy.is_file() and \
            (WINDOWS or DESKTOP_FILE.is_file()):
        return "The menu icon is there."
    HOME_COPY.mkdir(parents=True, exist_ok=True)
    if copy.resolve() != me:
        shutil.copyfile(me, copy)
    if WINDOWS:
        py = Path(sys.executable)
        pyw = py.with_name("pythonw.exe") if py.with_name("pythonw.exe").is_file() else py
        lnk = Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Lemonade (local LLM).lnk"
        ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');$s.TargetPath='{pyw}';"
              f"$s.Arguments='\"{copy}\" open';$s.Description='Lemonade (local LLM): start it and open its page';$s.Save()")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        ICON_FILE.parent.mkdir(parents=True, exist_ok=True)
        ICON_FILE.write_text(ICON_SVG, encoding="utf-8")
        py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else (shutil.which("python3") or sys.executable)
        DESKTOP_FILE.parent.mkdir(parents=True, exist_ok=True)
        DESKTOP_FILE.write_text(f"""[Desktop Entry]
Type=Application
Name=Lemonade (local LLM)
GenericName=Local LLM
Comment=Start the local LLM shared by LoRA Studio and RPGAssistant and open its page
Exec={py} "{copy}" open
Icon={ICON_FILE}
Terminal=false
Categories=Development;Utility;
Keywords=AI;LLM;Lemonade;Ollama;
StartupNotify=true
Actions=stop;

[Desktop Action stop]
Name=Stop the local LLM
Exec={py} "{copy}" stop
""", encoding="utf-8")
        os.chmod(DESKTOP_FILE, 0o755)
        if shutil.which("update-desktop-database"):
            subprocess.run(["update-desktop-database", str(DESKTOP_FILE.parent)], capture_output=True)
    _write(stamp, {"version": MENU_VERSION, "made": time.time()})
    return "Added Lemonade to the app menu."


def _app_window(link: str) -> None:
    """Open a page as an app window (no tabs, no address bar) in a Chromium browser; else the normal browser."""
    if WINDOWS:
        for exe in (Path(os.environ.get("ProgramFiles(x86)") or "") / "Microsoft/Edge/Application/msedge.exe",
                    Path(os.environ.get("ProgramFiles") or "") / "Microsoft/Edge/Application/msedge.exe"):
            if exe.is_file():
                subprocess.Popen([str(exe), f"--app={link}"])
                return
        os.startfile(link)                               # noqa: S606 (Windows only)
        return
    for cmd in (["brave-browser"], ["brave"], ["chromium"], ["chromium-browser"], ["google-chrome"],
                ["microsoft-edge"]):
        if shutil.which(cmd[0]):
            subprocess.Popen(cmd + [f"--app={link}"], start_new_session=True, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
    if shutil.which("flatpak"):
        for app in ("com.brave.Browser", "org.chromium.Chromium", "com.google.Chrome"):
            if subprocess.run(["flatpak", "info", app], capture_output=True).returncode == 0:
                subprocess.Popen(["flatpak", "run", app, f"--app={link}"], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
    import webbrowser
    webbrowser.open(link)


def _notify(text: str) -> None:
    if MAC:
        subprocess.run(["osascript", "-e", f'display notification "{text}" with title "Lemonade (local LLM)"'],
                       capture_output=True)
    elif not WINDOWS and shutil.which("notify-send"):
        subprocess.run(["notify-send", "-i", str(ICON_FILE), "Lemonade (local LLM)", text], capture_output=True)


def open_page() -> str:
    """The menu icon: start the LLM when it is off, open its page, and keep the idle stop going while neither
    program runs (a small watcher that ends when the LLM stops)."""
    if not alive():
        _notify("Starting the local LLM …")
    ensure()
    _app_window(url())
    if not clients():
        flags = {"start_new_session": True} if not WINDOWS else \
            {"creationflags": 0x00000008 | getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watch"], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    return "Opened Lemonade's page."


def watch_alone() -> None:
    """Keep the idle stop going while no program runs (started by open_page); ends when the LLM is off."""
    register("Lemonade page")
    while health(fresh=True) is not None:
        time.sleep(30)


def disable_autostart() -> str:
    """Linux and macOS: turn off the system service the package installs, so nothing runs until a program needs it."""
    if MAC:
        r = _mac_admin(MAC_OFF)
        return "Lemonade no longer starts by itself." if r.returncode == 0 else \
            f"Could not change it; in Terminal: sudo launchctl bootout {MAC_DAEMON}; sudo launchctl disable {MAC_DAEMON}"
    if WINDOWS or not shutil.which("systemctl"):
        return "Nothing to do."
    on = subprocess.run(["systemctl", "is-enabled", "lemond.service"], capture_output=True, text=True).stdout.strip()
    if on not in ("enabled", "enabled-runtime"):
        return "Lemonade does not start by itself."
    sudo = ["pkexec"] if shutil.which("pkexec") and os.environ.get("DISPLAY") else ["sudo", "-n"]
    r = subprocess.run(sudo + ["systemctl", "disable", "--now", "lemond.service"], capture_output=True, text=True)
    return "Lemonade no longer starts by itself." if r.returncode == 0 else \
        "Could not change it; run: sudo systemctl disable --now lemond"


def autostart_on() -> bool:
    if remote():
        return False
    if MAC:
        r = subprocess.run(["launchctl", "print", MAC_DAEMON], capture_output=True, text=True)
        return r.returncode == 0
    if WINDOWS or not shutil.which("systemctl"):
        return False
    r = subprocess.run(["systemctl", "is-enabled", "lemond.service"], capture_output=True, text=True)
    return r.stdout.strip() in ("enabled", "enabled-runtime")


# ---- sharing with other computers, and using another computer's LLM ---------------------------------------------
def lan_address() -> str:
    """This computer's address on the home network (no traffic is sent)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 9))
            return s.getsockname()[0]
    except OSError:
        return ""


def share_text() -> str:
    """The addresses the other computers type in (Use another computer)."""
    import socket
    port = int(settings()["port"])
    name = socket.gethostname().split(".")[0]
    bits = [f"`{name}.local`"]
    ip = lan_address()
    if ip and not ip.startswith("127."):
        bits.append(f"`{ip}`")
    return " or ".join(bits) + (f" (port {port})" if port != DEFAULTS["port"] else "")


def set_share(on: bool) -> str:
    """Let other computers on the home network use this computer's LLM (or stop that). A running server started by
    the programs is restarted so the change applies."""
    save_settings(share=bool(on))
    if remote():
        return "Saved. (This computer uses another computer's LLM, so sharing does nothing until it runs its own.)"
    msg = ("Shared: other computers on the home network can use this LLM at " + share_text() + ". "
           "It keeps running while RPGAssistant or LoRA Studio is open here.") if on else \
        "Not shared any more: only this computer uses its LLM."
    if alive() and ours():
        stop()
        start()
    elif alive():
        msg += " Restart Lemonade for the change to apply (it was not started by these programs)."
    if on and MAC:
        msg += " If macOS asks whether lemond may accept incoming connections, choose Allow."
    return msg


def use_server(where: str, server: str = "") -> str:
    """where = 'here' (this computer runs the LLM) or 'other' (ask the LLM at `server`)."""
    if where == "other":
        addr = norm_server(server)
        if not addr:
            raise LLMError("Type the other computer's address, e.g. macbook.local")
        save_settings(where="other", server=addr)
        h = health(fresh=True)
        if h is None:
            return (f"Saved. {addr} does not answer right now: the other computer must be on, on the same network, "
                    "with RPGAssistant or LoRA Studio open and its LLM shared.")
        model_names()
        return f"✔ Using the LLM on {addr}" + (f" (Lemonade {h['version']})." if h.get("version") else ".")
    save_settings(where="here")
    health(fresh=True)
    return "This computer runs its own LLM again."


# ---- for the status parts of the programs -------------------------------------------------------------------------
def status() -> dict:
    h = health()
    left = idle_left()
    s = settings()
    return {"installed": installed(), "running": h is not None, "ours": ours(), "loaded": loaded(),
            "remote": remote(), "share": bool(s.get("share")) and not remote(), "mac": MAC,
            "version": (h or {}).get("version", ""), "url": url(), "idle_left": left,
            "clients": sorted({c["app"] for c in clients()}), "autostart": autostart_on(),
            "setup": SETUP["text"], "pull": pull_text()}


def status_line() -> str:
    st = status()
    if st["remote"]:
        return (f"LLM: on another computer ({st['url']}), " + (", ".join(st["loaded"]) or "no model loaded")
                if st["running"] else f"LLM: another computer ({st['url']}) does not answer")
    if not st["installed"]:
        return "LLM: not installed"
    if not st["running"]:
        return "LLM: off (starts when needed)"
    on = ", ".join(n for n in st["loaded"]) or "no model loaded"
    idle = ""
    if st["idle_left"] is not None:
        empties = st["share"] or not st["ours"]
        if not (empties and not st["loaded"]):
            idle = f", {'empties' if empties else 'stops'} in {int(st['idle_left'] // 60) + 1} min if unused"
    return f"LLM: on{' and shared' if st['share'] else ''}, {on}{idle}"


def log_tail(lines: int = 80) -> str:
    try:
        with open(LOG_FILE, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 64_000))
            return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:])
    except OSError:
        return "(no log yet)"


if __name__ == "__main__":                 # python llmlink.py [status|start|stop|open|menu|install|discover]
    cmd = (sys.argv[1:] or ["status"])[0]
    if cmd == "start":
        print(start())
    elif cmd == "stop":
        print(stop(force="--force" in sys.argv))
    elif cmd == "install":                             # used by the install scripts: install, models, stop again
        print(install(then_models=False))
        started = not alive()
        print(setup_defaults(background=False))
        if started:
            print(stop())
        if PULL["error"]:
            sys.exit(1)
    elif cmd == "open":                                # the menu icon
        try:
            print(open_page())
        except LLMError as e:
            _notify(str(e))
            print(e)
            sys.exit(1)
    elif cmd == "watch":
        watch_alone()
    elif cmd == "menu":
        print(install_menu(force=True))
    elif cmd == "discover":
        print(json.dumps(discover(sys.argv[2:]), indent=2))
    else:
        print(json.dumps(status(), indent=2))
