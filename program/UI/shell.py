# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The frame around every page: the header (logo, the four areas, the activity pill, the machine, ?, power), the left
menu (sidemenu.py: each page fills shell.menu.section(<its key>)), the tab panels and the queue drawer on the right.

Each page is a module program/UI/pg_<key>.py with build(shell) -> an object (or None) that may have on_show(**kw): called when
the page is opened with shell.go(key, **kw), e.g. shell.go("datasets", ds="pip", part="results").
The activity pill shows the training run (or the queue's state) and opens the queue drawer (pg_queue.py); shell.go("queue")
opens it too. It is redrawn by a timer only when its text changed. LoRA Studio 2 (1.221226) is dark only.
"""
from __future__ import annotations
__version__ = "1.221226i"  # LoRA Studio version, see version.py

import importlib
from pathlib import Path

from nicegui import app, ui

import lspaths
import version

PAGES = [("home", "Home"), ("datasets", "Datasets"), ("collection", "Collection"), ("settings", "Settings")]
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?'
         'family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">')
CSS = (Path(__file__).with_name("theme.css")).read_text(encoding="utf-8")


class Shell:
    def __init__(self):
        self.tabs = None
        self.pages: dict[str, object] = {}
        self.queue = None
        self.qdrawer = None
        self._going = False

    def open_queue(self, **kw):
        self.qdrawer.show()
        if self.queue is not None:
            self.queue.on_show(**kw)

    def go(self, key: str, **kw):
        """Open a page (and tell it what to show); "queue" opens the queue drawer."""
        if key == "queue":
            return self.open_queue(**kw)
        self._going = True
        self.tabs.value = key
        self._going = False
        self.menu.show(key)
        page = self.pages.get(key)
        if page is not None and hasattr(page, "on_show"):
            page.on_show(**kw)

    def changed(self, e):
        """A tab clicked: the page refreshes what it shows (pages opened with go() are told by go)."""
        if self._going:
            return
        self.menu.show(e.value)
        page = self.pages.get(e.value)
        if page is not None and hasattr(page, "on_show"):
            page.on_show()


def _activity(shell: Shell):
    """The pill in the header: what is training (or the queue's state); a click opens the queue, or after a run its
    Review and export (a failed run: why it failed)."""
    import statusbar
    box = ui.element("div").classes("ls-act ls-st-idle")
    with box:
        run = ui.label("").classes("ls-run")
    machine = ui.html("", sanitize=False).classes("ls-machine")
    last = {"run": None, "machine": None, "state": None, "log": ""}

    def tick():
        line, state = statusbar.run_html()
        import html as _h
        line = _h.unescape(line)
        if line != last["run"]:
            run.text = last["run"] = line
        if state != last["state"]:
            box.classes(remove=f"ls-st-{last['state']}", add=f"ls-st-{state}")
            last["state"] = state
        ev = statusbar.DONE_EVENTS[-1] if statusbar.DONE_EVENTS and state in ("done", "fail") else None
        last["log"] = ev.get("log", "") if ev else ""
        last["ok"] = bool(ev and ev.get("ok"))
        m = statusbar.machine_html() + statusbar.ollama_html()
        if m != last["machine"]:
            machine.content = last["machine"] = m

    def click():
        if last["log"] and last.get("ok"):
            shell.go("datasets", review=last["log"])     # its test pictures: Review and export
        elif last["log"]:
            shell.go("datasets", run=last["log"])        # a failed run: its result
        else:
            shell.open_queue()
    box.on("click", click)
    box.tooltip("What is training; after a run: its test pictures (Review and export), or why it failed")
    qbtn = ui.button("Queue", icon="format_list_numbered", on_click=lambda: shell.open_queue()) \
        .props("flat dense no-caps").classes("ls-qbtn").tooltip("Open the training queue")
    with qbtn:
        qbadge = ui.badge("", color="primary").props("floating rounded")
    qbadge.set_visibility(False)

    def qtick():
        n = statusbar._waiting()
        if n != last.get("q"):
            last["q"] = n
            qbadge.text = str(n)
            qbadge.set_visibility(bool(n))
    tick()
    qtick()
    ui.timer(1.5, tick)
    ui.timer(3, qtick)


def build_page():
    """The whole program for one browser tab."""
    import libcards
    import setup_page
    import studio_css
    ui.add_head_html(f"<style>{libcards.CSS}</style>")          # the cards, tiles and tables drawn as HTML
    import sdgui
    ui.add_head_html(f"<style>{sdgui.CSS}</style>")       # the queue, run and results parts
    ui.add_head_html(f"<style>{studio_css.CSS}</style>")  # the shared page parts (+ your userdata/custom.css)
    ui.add_head_html(f"<style>{CSS}</style>")
    # the older page parts (lora_library's cards) colour themselves with body.dark; NiceGUI sets body--dark
    ui.add_body_html("<script>(function(){var b=document.body;var f=function(){b.classList.toggle('dark',"
                     "b.classList.contains('body--dark'));};new MutationObserver(f).observe(b,{attributes:true,"
                     "attributeFilter:['class']});f();})();</script>")
    ui.add_head_html(BRIDGE_JS)
    shell = Shell()
    setup_page.notice_gate()                              # shown once, before anything else
    ui.on("ls_nav", lambda e: shell.go("settings", group=e.args))
    ui.on("ls_manual", lambda e: getattr(shell, "manual_show", lambda k: None)(str(e.args)))
    ui.on("ls_lora", lambda e: shell.go("collection", lora=str(e.args)))
    import notify
    notify.SHOW = lambda msg, kind: ui.notify(msg, type="warning" if kind == "warning" else "info")
    ui.on("ls_go", lambda e: shell.go("datasets", run=e.args[4:]) if str(e.args).startswith("run|")
          else shell.go(str(e.args)))
    ui.dark_mode(True)
    ui.colors(primary="#f0a92a", secondary="#3fb8a5", accent="#f0a92a", positive="#3fb8a5", negative="#ef6b5f",
              warning="#f0a92a", info="#7fa8d6", dark="#17191c", dark_page="#0f1012")
    ui.add_head_html(FONTS)
    with ui.header(elevated=False).classes("ls-header p-0"):
        with ui.row().classes("ls-bar w-full items-center no-wrap"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                logo = lspaths.PROG / "logo" / "lorastudio_logo_80.png"
                if logo.is_file():
                    ui.image(lspaths.file_url(logo)).classes("ls-logo")
                ui.label("LoRA Studio").classes("ls-title")
                ui.label(version.VERSION).classes("ls-ver")
            shell.tabs = ui.tabs(on_change=shell.changed).props("dense no-caps active-color=white")
            with shell.tabs:
                for key, label in PAGES:
                    ui.tab(key, label)
            ui.space()
            _activity(shell)
            ui.button("?", on_click=lambda: help_dialog(shell)).props("flat round dense").classes("ls-hbtn") \
                .tooltip("The manual for this page")
            ui.button(icon="power_settings_new", on_click=shutdown_dialog).props("flat round dense") \
                .classes("ls-hbtn").tooltip("Shut down LoRA Studio")
    import sidemenu                                       # the left menu: each page fills its own section
    shell.menu = sidemenu.SideMenu(shell)
    with ui.tab_panels(shell.tabs, value=_start_page()) \
            .props("animated=false keep-alive").classes("w-full bg-transparent"):
        for key, label in PAGES:
            with ui.tab_panel(key).classes("p-0"):
                try:
                    mod = importlib.import_module("pg_" + key)
                except ModuleNotFoundError:
                    with ui.column().classes("ls-page"):
                        ui.label(f"{label}: not moved to the new program yet.").classes("ls-note")
                    continue
                shell.pages[key] = mod.build(shell)
    shell.qdrawer = ui.right_drawer(value=False, fixed=True, bordered=False) \
        .props("overlay width=980 behavior=mobile").classes("ls-qdrawer p-0")
    with shell.qdrawer:
        with ui.row().classes("w-full items-center px-6 pt-4"):
            ui.label("Training queue").classes("ls-h grow")
            ui.button(icon="close", on_click=shell.qdrawer.hide).props("flat round dense").tooltip("Close")
        import pg_queue
        shell.queue = pg_queue.build(shell)
    shell.menu.show(_start_page())
    return shell


BRIDGE_JS = """
<script>
// Links inside the HTML parts the program draws (cards, tables, lists) send events to the page's Python side:
// lsSend('<box>', value) -> event ls_<box>; lsSetNav('<settings group>'); lsGoQueue(); lsGoRun('<log>').
window.lsManual = function(k){ emitEvent('ls_manual', k); };
window.lsSend = function(box, v){ emitEvent('ls_' + box, v); };
window.lsSetNav = function(k){ emitEvent('ls_nav', k); };
window.lsGoQueue = function(){ emitEvent('ls_go', 'queue'); };
window.lsGoRun = function(log){ emitEvent('ls_go', 'run|' + log); };
window.lsOpenLora = function(gid){ emitEvent('ls_lora', 'gid:' + gid); };
</script>
"""


def _start_page() -> str:
    import launchopts
    k = launchopts.load().get("start_page") or "home"
    return k if k in dict(PAGES) else "home"


async def shutdown_dialog():
    """The power button (header) and Settings › Start and network: shut the program down. While a training run or the
    queue runs, it says so and stops the run first (like Stop now: the last save point stays)."""
    import asyncio
    import sdgui as S
    import sdqueue
    busy = S.RUN.running() or bool(sdqueue.QUEUE.get("running"))
    with ui.dialog() as d, ui.card().classes("gap-3"):
        ui.label("Shut down LoRA Studio?").classes("text-lg font-semibold")
        ui.label("A training run is going (or the queue is running). Shutting down stops it, like Stop now: the save "
                 "points written so far stay." if busy else
                 "The page stops answering. Start it again from the applications menu or with ./start.sh.") \
            .classes("ls-note")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=lambda: d.submit(False)).props("flat no-caps")
            ui.button("Stop the run and shut down" if busy else "Shut down", on_click=lambda: d.submit(True)) \
                .props("unelevated no-caps color=negative")
    if not await d:
        return
    if busy:
        sdqueue.QUEUE["stop_flag"] = True
        if S.RUN.running():
            S.stop_run()
        n = ui.notification("Stopping the training run …", spinner=True, timeout=None)
        for _ in range(70):                          # stop_run escalates to SIGKILL after 30 s
            if not S.RUN.running():
                break
            await asyncio.sleep(1)
        n.dismiss()
    ui.run_javascript("document.body.innerHTML = '<div style=\"font:16px sans-serif;padding:48px;text-align:center\">"
                      "LoRA Studio is shut down. You can close this tab.</div>'")
    ui.timer(1.0, app.shutdown, once=True)


def help_dialog(shell: Shell):
    """The manual, opened at the chapter of the current page; chapters on the left, pictures from manual/img/."""
    import manual
    key = "training" if shell.qdrawer.value else {"home": "welcome", "datasets": "datasets", "collection": "collection",
                                                   "settings": "settings"}.get(shell.tabs.value, "welcome")
    with ui.dialog().props("maximized") as d, ui.card().classes("w-full ls-page"):
        with ui.row().classes("w-full items-center"):
            ui.label("Manual").classes("text-xl font-bold grow")
            ui.button("Close", on_click=d.close).props("flat no-caps")
        with ui.row().classes("w-full no-wrap items-start gap-6"):
            nav = ui.html("", sanitize=False).classes("w-64 flex-none")
            body = ui.scroll_area().classes("grow h-[calc(100vh-110px)]")
            with body:
                text = ui.html("", sanitize=False).classes("w-full")

    def show(k):
        b, n = manual.page(k)
        text.content, nav.content = b, n
        body.scroll_to(percent=0)
    shell.manual_show = show                             # chapter links: the ls_manual event (build_page)
    show(key)
    d.open()

