# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""Debug mode (start-debug.sh sets LS_DEBUG=1; everything printed goes into userdata/logs/debug-<time>.log).

Records, each line with the time:
  - every error with its full traceback: uncaught ones (main thread, other threads, asyncio, NiceGUI event handlers)
    AND the ones the program catches and carries on after (sys.monitoring EXCEPTION_HANDLED, only for errors handled
    inside LoRA Studio's own files; the same place is written at most REPEAT times, then counted);
  - the browser connection: every page that connects or disconnects (client id, address, path), and how long it was
    connected.
Nothing is recorded in normal mode. Tokens never get here: the log holds tracebacks and connection lines only.
"""
from __future__ import annotations
__version__ = "1.201226c"  # LoRA Studio version, see version.py

import asyncio
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

ON = bool(os.environ.get("LS_DEBUG"))
REPEAT = 3                                   # a handled error from the same place is written this often, then counted
SKIP = (StopIteration, StopAsyncIteration, GeneratorExit, KeyboardInterrupt, asyncio.CancelledError)
_LOCK = threading.Lock()
_SEEN: dict = {}
_ROOTS: tuple = ()
_CONNECTED: dict = {}


def log(text: str) -> None:
    with _LOCK:
        print(f"[debug {time.strftime('%H:%M:%S')}] {text}", flush=True)


def _trace(e: BaseException) -> str:
    return "".join(traceback.format_exception(type(e), e, e.__traceback__)).rstrip()


def error(where: str, e: BaseException) -> None:
    log(f"ERROR ({where}): {type(e).__name__}: {e}\n{_trace(e)}")


# ---------------------------------------------------------------- errors the program catches itself
def _ours(filename: str) -> bool:
    return filename.startswith(_ROOTS)


def _handled(code, offset, exc):
    try:
        if isinstance(exc, SKIP) or not _ours(code.co_filename):
            return
        key = (code.co_filename, code.co_name, type(exc).__name__)      # one count per place that handles it
        n = _SEEN.get(key, 0) + 1
        _SEEN[key] = n
        where = f"{Path(code.co_filename).name}:{code.co_name}"
        if isinstance(exc, FileNotFoundError):                         # optional files: one short line
            if n == 1:
                log(f"caught in {where}: file not there (normal for optional files): {exc.filename}")
            return
        if n <= REPEAT:
            more = " (from now on only counted)" if n == REPEAT else ""
            log(f"caught and handled in {where}{more}: {type(exc).__name__}: {exc}\n{_trace(exc)}")
        elif n in (10, 100, 1000):
            log(f"caught again ×{n}: {type(exc).__name__} in {where}")
    except Exception:                            # noqa: BLE001  the logger must never break the program
        pass


def _watch_handled():
    mon = getattr(sys, "monitoring", None)
    if mon is None:                              # Python < 3.12
        log("caught errors: not recorded (needs Python 3.12)")
        return
    for tool in (4, 3):
        try:
            mon.use_tool_id(tool, "lorastudio-debug")
        except ValueError:
            continue
        mon.register_callback(tool, mon.events.EXCEPTION_HANDLED, _handled)
        mon.set_events(tool, mon.events.EXCEPTION_HANDLED)
        return
    log("caught errors: not recorded (no free monitoring slot)")


# ---------------------------------------------------------------- uncaught errors
def _excepthook(t, e, tb):
    log(f"UNCAUGHT ERROR: {t.__name__}: {e}\n" + "".join(traceback.format_exception(t, e, tb)).rstrip())


def _thread_hook(args):
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread else "?"
    log(f"UNCAUGHT ERROR in thread {name}: {args.exc_type.__name__}: {args.exc_value}\n"
        + "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)).rstrip())


def _asyncio_hook(loop, ctx):
    e = ctx.get("exception")
    if e is not None:
        error(f"asyncio: {ctx.get('message', '')}", e)
    else:
        log(f"asyncio: {ctx.get('message', ctx)}")


# ---------------------------------------------------------------- the browser connection
def _client_text(client) -> str:
    try:
        req = client.request
        where = f"{req.client.host}" if req is not None and req.client else "?"
        path = req.url.path if req is not None else "?"
    except Exception:                            # noqa: BLE001
        where, path = "?", "?"
    return f"page {str(client.id)[:8]} from {where} {path}"


def _connected(client):
    _CONNECTED[client.id] = time.time()
    log(f"browser CONNECTED: {_client_text(client)} ({len(_CONNECTED)} open)")


def _disconnected(client):
    t = _CONNECTED.pop(client.id, None)
    took = f", was connected {time.time() - t:.0f} s" if t else ""
    log(f"browser DISCONNECTED: {_client_text(client)}{took} ({len(_CONNECTED)} open). A page that stays open "
        f"tries to connect again; if buttons do nothing after this, reload the page.")


def _startup():
    try:
        asyncio.get_running_loop().set_exception_handler(_asyncio_hook)
    except RuntimeError:
        pass
    log("the web server is running")


# ---------------------------------------------------------------- start
def setup(prog: Path, here: Path) -> None:
    """Called by lora_studio.main() before ui.run when LS_DEBUG is set."""
    global _ROOTS
    if not ON:
        return
    _ROOTS = tuple(str(p.resolve()) + os.sep for p in (prog, here) if p) + (str(here / "lora_studio.py"),)
    try:
        import nicegui
        ng = nicegui.__version__
    except Exception:                            # noqa: BLE001
        ng = "?"
    log(f"DEBUG MODE · Python {sys.version.split()[0]} · NiceGUI {ng} · {platform.platform()} · folder {here}")
    sys.excepthook = _excepthook
    threading.excepthook = _thread_hook
    _watch_handled()
    from nicegui import app
    app.on_exception(lambda e: error("in the page (a button, a timer or an event)", e))
    app.on_connect(_connected)
    app.on_disconnect(_disconnected)
    app.on_startup(_startup)
    app.on_shutdown(lambda: log("the program is shutting down"))
