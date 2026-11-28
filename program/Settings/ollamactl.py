# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The local LLM's models: which are downloaded, which one is in video memory, load / unload / download / remove.

Since 1.281126d the LLM is the shared Lemonade server of llmlink.py (also used by RPGAssistant), which answers
Ollama's API. It is off until a page asks it a question and stops by itself when it is not used. Only one model is
in video memory at a time. A training run stops the server to free video memory; it starts again the next time a
page needs it. The module keeps its old name and functions, so the callers did not change.
"""
from __future__ import annotations
__version__ = "1.281126d"  # LoRA Studio version, see version.py

import html
import sys

import llmlink as L

DEFAULT_URL = L.url()
PULL = L.PULL


def settings() -> tuple[str, str]:
    """(url, model chosen for pictures) from Settings › AI helpers."""
    import sd_prepare
    url, model = L.url(), ""
    if sys.modules.get("sdgui") is not None:
        try:
            model = sd_prepare.oc_settings()[1]
        except Exception:                                # noqa: BLE001
            pass
    return url, L.resolve(model, images=True) if model else L.settings()["roles"].get("vision", "")


def running(url: str | None = None, fresh: bool = False):
    """[{'name', 'vram'}] of the models in memory now, or None when the server is off."""
    if L.health(fresh=fresh) is None:
        return None
    return [{"name": n, "vram": 0} for n in L.loaded()]


def installed(url: str | None = None) -> list[dict]:
    """[{'name', 'vision', 'size_gb'}] (vision models first). Answers from the last list seen when the server is off."""
    import captioner
    return captioner.list_models(L.url())


def stop(name: str, url: str | None = None) -> str:
    try:
        return L.unload(name)
    except Exception as e:                               # noqa: BLE001
        return f"Could not unload {name}: {e}"


def stop_all(url: str | None = None) -> str:
    """Free the video memory (used when a training run starts): stops the server the programs started."""
    try:
        return L.free_vram()
    except Exception as e:                               # noqa: BLE001
        return f"Could not stop the LLM: {e}"


def start(name: str, url: str | None = None) -> str:
    """Load this model now (the server starts when it is off)."""
    try:
        return L.load(name)
    except Exception as e:                               # noqa: BLE001
        return f"Could not load {name}: {e}"


def delete(name: str, url: str | None = None) -> str:
    try:
        return L.delete(name)
    except Exception as e:                               # noqa: BLE001
        return f"Could not remove {name}: {e}"


def pull(name: str, url: str | None = None):
    """Download a model in the background (a name from Settings, or a Hugging Face GGUF repo); PULL holds progress."""
    return L.pull(name)


def pull_text() -> str:
    return L.pull_text()


def indicator_html() -> str:
    """The LLM part of the top bar: '● LLM: name', '○ LLM: off' …"""
    try:
        import features as FT
        if not FT.have("ollama") and not L.installed():
            return '<span class="ls-oll ls-oll-off" title="The local LLM (Lemonade) is not installed">– LLM missing</span>'
    except ImportError:
        pass
    if not L.installed():
        return '<span class="ls-oll ls-oll-off" title="Settings › AI helpers › Install">– LLM missing</span>'
    if L.health() is None:
        return ('<span class="ls-oll ls-oll-off" title="Off: starts by itself when a page needs it">'
                '○ LLM: off</span>')
    names = L.loaded()
    left = L.idle_left()
    tip = "No model in video memory" if not names else "In video memory"
    if left is not None:
        tip += f"; stops in {int(left // 60) + 1} min if unused"
    if not names:
        return f'<span class="ls-oll ls-oll-off" title="{html.escape(tip)}">○ LLM: on, no model</span>'
    return (f'<span class="ls-oll ls-oll-on" title="{html.escape(tip)}">● LLM: '
            f'{html.escape(", ".join(n.removeprefix("user.") for n in names))}</span>')
