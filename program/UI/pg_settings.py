# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""Settings: five groups in the left menu (settings_ui.NAV: Health, Folders and start, Trainers and models, Helpers,
Care); a group shows all its panels one under the other (set_panels.panel_<key>, built when the group is opened). A
panel key (lsSetNav('ai'), shell.go("settings", group="comfy")) opens its group and scrolls to it. The counts in the
menu come from settings_ui.checks()."""
from __future__ import annotations
__version__ = "1.221226"  # LoRA Studio version, see version.py

from nicegui import ui

import settings_ui as SU

ICONS = {"g_health": "health_and_safety", "g_start": "folder", "g_train": "memory", "g_help": "smart_toy",
         "g_care": "backup"}


class Settings:
    def __init__(self, shell):
        self.shell = shell
        self.group = "g_health"
        self.btns = {}

    def open(self, key: str):
        """A group (g_…) shows all its panels; a panel key opens its group and scrolls to the panel."""
        import set_panels as P
        group = key if key in self.btns else SU.GROUP_OF.get(key, "g_health")
        self.group = group
        self.draw_menu()
        self.body.clear()
        _, title, sub, items = next(g for g in SU.NAV if g[0] == group)
        with self.body:
            ui.label(title).classes("ls-h")
            for k, _ in items:
                with ui.column().classes("w-full gap-3").props(f'id="set_{k}"'):
                    if len(items) > 1:
                        ui.label(SU.nav_label(k)).classes("text-lg font-semibold mt-4")
                    try:
                        getattr(P, "panel_" + k)(self)
                    except Exception as e:               # noqa: BLE001
                        ui.label(f"This part could not be built: {e!r}").classes("ls-note")
        if key != group and len(items) > 1:
            ui.timer(0.3, lambda: ui.run_javascript(
                f"document.getElementById('set_{key}')?.scrollIntoView({{behavior:'smooth',block:'start'}})"), once=True)

    def on_show(self, **kw):
        self.open(kw.get("group") or self.group)

    # ------------------------------------------------------------------ the left menu
    def build_menu(self):
        import sidemenu as SM
        with self.shell.menu.section("settings"):
            SM.header("Settings")
            for g, title, sub, _ in SU.NAV:
                self.btns[g] = SM.Item(ICONS[g], title, on_click=lambda g=g: self.open(g), tip=f"{title}: {sub}")

    def draw_menu(self):
        counts = SU.nav_counts()
        for g, title, _, items in SU.NAV:
            n = counts.get("health", 0) if g == "g_health" else sum(counts.get(k, 0) for k, _ in items)
            it = self.btns[g]
            it.set_right(str(n) if n else "")
            it.set_icon(ICONS[g], "warn" if n else ("ok" if g == "g_health" else ""))
            it.active(g == self.group)

    def build(self):
        self.build_menu()
        with ui.column().classes("ls-page w-full gap-3").style("max-width:1100px") as self.body:
            pass
        ui.on("ls_ai_box", lambda e: getattr(self, "on_ai", lambda v: None)(str(e.args)))
        self.open("g_health")


def build(shell):
    s = Settings(shell)
    s.build()
    return s
