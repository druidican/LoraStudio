# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The Settings panels, one function per group (panel_<key>), built when the group is opened. Each uses the logic
of its own module (launchopts, features, lora_library, backup, selfupdate, updater, sd_settings, ollamactl, …)."""
from __future__ import annotations
__version__ = "1.010127b"  # LoRA Studio version, see version.py

import os
from pathlib import Path

from nicegui import run, ui

import lora_library as LL
import libcards
import settings_ui as SU
from widgets import confirm, note

LIB = LL.LIB


def card():
    return ui.card().props("flat bordered").classes("ls-card w-full gap-2")


def restart_soon(msg_el, text: str):
    """Restart LoRA Studio; the page reloads itself when the program answers again."""
    msg_el.content = text
    ui.run_javascript("setTimeout(function wait(){ fetch(location.href, {cache: 'no-store'}).then(function(r){ "
                      "if (r.ok) location.reload(); else setTimeout(wait, 2000); }).catch(function(){ "
                      "setTimeout(wait, 2000); }); }, 6000);")


# --------------------------------------------------------------------------- Health check
def panel_health(page):
    html_ = ui.html(SU.health_html(), sanitize=False).classes("w-full")
    msg = ui.markdown("")

    def setup_again():
        try:
            import launchopts
            launchopts.restart(extra=["--setup"])
            restart_soon(msg, "Restarting on the setup page … this page reloads by itself.")
        except Exception as e:                           # noqa: BLE001
            msg.content = f"Could not restart: {e!r}. Run ./start.sh --setup."
    with ui.row().classes("gap-2"):
        ui.button("Check again", on_click=lambda: setattr(html_, "content", SU.health_html())).props("outline dense no-caps")
        ui.button("Run the setup page again", on_click=setup_again).props("flat dense no-caps")
    note("Run the setup page again walks through folders, trainers, models and AI helpers in order; LoRA Studio "
         "restarts on the setup page.")


# --------------------------------------------------------------------------- Start and network
def panel_start(page):
    import features as FT
    import launchopts as LO
    v = LO.load()
    note("How LoRA Studio starts. Saved in launch_settings.json (readable only by you); used by ./start.sh and the "
         "desktop shortcut from the next start. An option typed on the command line still wins.")
    with card():
        with ui.grid(columns=2).classes("w-full gap-3"):
            net = ui.checkbox("Reachable on the network (other computers can open LoRA Studio; needs a login)",
                              value=v["network"])
            port = ui.number("Port", value=v["port"], min=1024, max=65535, precision=0).props("outlined dense")
            user = ui.input("Login: user name", value=v["user"]).props("outlined dense")
            pw = ui.input("Login: password", value=v["password"], password=True, password_toggle_button=True) \
                .props("outlined dense")
            browser = ui.checkbox("Open the browser at start", value=v["browser"])
            start = ui.select(dict((k, lab) for lab, k in LO.START_PAGES), value=v["start_page"], label="Start page") \
                .props("outlined dense")
            upd = ui.checkbox("Check for trainer updates at start (only looks)", value=v["check_updates"])
            resume = ui.checkbox("Resume the queue after a restart", value=v["resume_queue"])
            notify_ = ui.checkbox("Notice when a run finishes (a browser notification)", value=v["notify"])
        import mobile
        ui.markdown(mobile.phone_text(v)).classes("ls-note")
        msg = ui.markdown("")

        def collect():
            return {"network": bool(net.value), "port": int(port.value or 7860), "browser": bool(browser.value),
                    "user": (user.value or "").strip(), "password": pw.value or "", "start_page": start.value or "home",
                    "check_updates": bool(upd.value), "resume_queue": bool(resume.value), "notify": bool(notify_.value),
                    "queue_autostart": LO.load().get("queue_autostart", True)}

        def check(d) -> str:
            if d["network"] and not (d["user"] and d["password"]):
                return ("❌ Not saved: reachable on the network needs a user name and password, otherwise anyone on "
                        "the network could run commands through LoRA Studio.")
            if bool(d["user"]) != bool(d["password"]):
                return "❌ Not saved: give both a user name and a password, or neither."
            return ""

        def save(and_restart: bool):
            d = collect()
            err = check(d)
            if err:
                msg.content = err
                return
            LO.save(d)
            if and_restart:
                LO.restart()
                restart_soon(msg, f"✔ Saved. Restarting at port {d['port']} … this page reloads by itself when the port "
                                  "stays the same; after a port change, open the new address.")
            else:
                msg.content = "✔ Saved. Used from the next start."
        with ui.row().classes("gap-2"):
            ui.button("Save", on_click=lambda: save(False)).props("outline dense no-caps")
            ui.button("Save and restart", on_click=lambda: save(True)).props("unelevated dense no-caps color=primary")
    with card():
        ui.label("What is installed").classes("font-semibold")
        note("A part that is not installed has its buttons hidden, so nothing can be started by mistake; its steps and "
             "pages stay, greyed out with (… missing). Change it here when you add or remove a part, then restart.")
        boxes = {k: ui.checkbox(f"{name} is installed (needed for {FT.WHAT[k]})", value=FT.have(k))
                 for k, name in FT.PARTS.items()}
        note("The local LLM (Lemonade): " + (
            f"install it in Windows ({FT.ollama_guide()}); LoRA Studio in WSL uses it while it runs there."
            if FT.is_wsl() else "Settings › AI helpers › Install Lemonade sets it up."))
        fmsg = ui.markdown("")

        def fsave():
            cur = FT.load()
            new = {}
            for key, b in boxes.items():
                old = cur.get(key, "")
                new[key] = (old if old and old != "none" else "installed") if b.value else "none"
            FT.save(**new)
            fmsg.content = "✔ Saved. Restart LoRA Studio to apply it."

        def frestart():
            import selfupdate
            restart_soon(fmsg, selfupdate.restart())
        with ui.row().classes("gap-2"):
            ui.button("Save", on_click=fsave).props("unelevated dense no-caps color=primary")
            ui.button("Restart LoRA Studio", on_click=frestart).props("outline dense no-caps")
    _shortcut_card()


def _shortcut_card():
    import shortcut as SC
    ok, why = SC.possible()
    with card():
        ui.label("Shortcut in the applications menu").classes("font-semibold")
        if not ok:
            note(why)
            return
        note("LoRA Studio with its icon in your applications menu (and, pinned, in the dock). Clicking it opens the page; "
             "when LoRA Studio is not running it is started first, quietly: no terminal window (the output goes to "
             "userdata/logs/shortcut-start.log); shut it down with the ⏻ button at the top right.")
        msg = ui.markdown("")

        def tick(e):
            msg.content = SC.make() if e.value else SC.remove()
        ui.checkbox("Show LoRA Studio in the applications menu", value=SC.exists(), on_change=tick)

        import shell
        ui.button("Shut down LoRA Studio", on_click=shell.shutdown_dialog).props("outline dense no-caps color=negative")


# --------------------------------------------------------------------------- Folders
def _lines(v) -> str:
    return "\n".join(v or [])


def save_library_settings(**changes) -> str:
    """Write library_settings.txt with the changed values (the rest as they are) and read the folders again."""
    s = LL.load_settings()
    s.update(changes)
    LL.write_settings(s["sd_scripts_dir"], _lines(s["dataset_dirs"]), _lines(s["lora_dirs"]), _lines(s["script_dirs"]),
                      s["sample_dir"], s["models_dir"], "\n".join(f"{b} = {', '.join(k)}" for b, k in s["bases"])
                      if isinstance(s["bases"], list) else s["bases"], s["expected_bases"], s["style"],
                      s["nsfw_blur"], next((k for k, v in LL.NSFW_LEVELS.items() if v == s["nsfw_level"]), "X (8)")
                      if isinstance(s["nsfw_level"], int) else s["nsfw_level"], s["blur_unknown_nsfw"], s["pictures_dir"])
    LIB.settings = LL.load_settings()
    for fn in LL.ON_SETTINGS_SAVED:
        fn(LIB.settings)
    LIB.scan()
    return "✔ Settings saved and folders read again."


def panel_folders(page):
    s = LIB.settings
    note(f"Where your own data is: datasets, LoRAs, model files and ComfyUI pictures. Saved to {LL.SETTINGS_FILE.name} "
         "(you can also edit that file). One folder per line.")
    with card():
        with ui.row().classes("w-full no-wrap gap-3"):
            ds = ui.textarea("Dataset folders (the FIRST one is where new datasets are made)",
                             value=_lines(s["dataset_dirs"])).props("outlined").classes("grow")
            lora = ui.textarea("LoRA folders (with LoRA Manager's files; read by Personal sync)",
                               value=_lines(s["lora_dirs"])).props("outlined").classes("grow")
        scripts = ui.textarea("Extra launch script folders (optional)", value=_lines(s["script_dirs"])) \
            .props("outlined").classes("w-full")
        models = ui.input("Model folder (optional): default folder for model files of a LoRA type without its own",
                          value=s["models_dir"]).props("outlined dense").classes("w-full")
        pics = ui.input("ComfyUI picture folder (optional): its output folder, with a folder per LoRA type",
                        value=s.get("pictures_dir", "")).props("outlined dense").classes("w-full")
        msg = ui.markdown("")

        async def save():
            msg.content = "Saving and reading the folders …"
            msg.content = await run.io_bound(lambda: save_library_settings(
                dataset_dirs=[x.strip() for x in ds.value.splitlines() if x.strip()],
                lora_dirs=[x.strip() for x in lora.value.splitlines() if x.strip()],
                script_dirs=[x.strip() for x in scripts.value.splitlines() if x.strip()],
                models_dir=models.value.strip(), pictures_dir=pics.value.strip()))
        ui.button("Save folders and rescan", on_click=save).props("unelevated no-caps color=primary")


# --------------------------------------------------------------------------- Look and base models
def panel_look(page):
    s = LIB.settings
    note("How the Collection looks and how it tells which base model a LoRA was trained on.")
    with card():
        bases = ui.textarea("Base models: Name = keywords (checked top to bottom)",
                            value="\n".join(f"{b} = {', '.join(k)}" for b, k in s["bases"])).props("outlined") \
            .classes("w-full")
        expected = ui.select(LIB.base_names(), multiple=True, label="Expected bases per character",
                             value=[b for b in s["expected_bases"] if b in LIB.base_names()]) \
            .props("outlined dense use-chips").classes("w-full")
        with ui.row().classes("items-center gap-4"):
            blur = ui.checkbox("Blur NSFW previews (hover to show)", value=s["nsfw_blur"])
            level = ui.select(list(LL.NSFW_LEVELS), label="Blur at level and above",
                              value=next((k for k, v in LL.NSFW_LEVELS.items() if v == s["nsfw_level"]), "X (8)")) \
                .props("outlined dense").classes("w-48")
            unknown = ui.checkbox("Also blur unknown level when the model is marked NSFW", value=s["blur_unknown_nsfw"])
        msg = ui.markdown("")

        async def save():
            b = []
            for line in bases.value.splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, val = line.split("=", 1)
                    b.append((k.strip(), [x.strip() for x in val.split(",") if x.strip()]))
            msg.content = "Saving …"
            msg.content = await run.io_bound(lambda: save_library_settings(
                bases=b, expected_bases=list(expected.value or []), nsfw_blur=blur.value,
                nsfw_level=LL.NSFW_LEVELS.get(level.value, 8), blur_unknown_nsfw=unknown.value))
        ui.button("Save settings and rescan", on_click=save).props("unelevated no-caps color=primary")
    with card():
        pc = libcards.purpose_colors(LIB)
        on = ui.checkbox("Colour the Collection cards by purpose (border and label; off = all white)", value=pc["on"])
        picks = {}
        with ui.row().classes("gap-4"):
            for k, lab in libcards.PURPOSES:
                with ui.column().classes("gap-0 items-center"):
                    ui.label(lab).classes("ls-note")
                    picks[k] = ui.color_input(value=pc[k]).props("dense outlined").classes("w-36")
        pmsg = ui.markdown("")

        def store():
            LIB.data["purpose_colors"] = {"on": bool(on.value),
                                          **{k: (w.value or libcards.PURPOSE_COLORS[k]) for k, w in picks.items()}}
            LIB.save_data()
            pmsg.content = "✔ Saved: the cards are coloured by purpose." if on.value else "✔ Saved: the cards are white."
        with ui.row().classes("gap-2"):
            ui.button("Save colours", on_click=store).props("unelevated dense no-caps color=primary")
            ui.button("Default colours", on_click=lambda: [w.set_value(libcards.PURPOSE_COLORS[k]) for k, w in picks.items()]) \
                .props("flat dense no-caps")


# --------------------------------------------------------------------------- Backup
def panel_backup(page):
    import backup as B
    note("A backup is one zip with your settings and LoRA Studio's own databases: folders, model files per LoRA type, "
         "Completed marks, your edits on LoRA pages, old LoRA names, the picture index, file hashes and training logs. "
         "Your datasets, models, LoRAs and pictures are not in it. Restore it here or on the setup page of a new install.")
    with card():
        with ui.row().classes("w-full items-end gap-3"):
            folder = ui.input("Backup folder (remembered)", value=B.tilde(B.backup_dir())).props("outlined dense") \
                .classes("grow")
            tok = ui.checkbox("Include the Hugging Face token (keep the backup private)", value=True)
        msg = ui.markdown("")

        async def go():
            d = os.path.expanduser((folder.value or "").strip()) or str(B.DEFAULT_DIR)
            try:
                out, man = await run.io_bound(B.make_backup, d, bool(tok.value))
            except Exception as e:                       # noqa: BLE001
                msg.content = f"❌ Could not write the backup to {d}: {e}"
                return
            B.remember_dir(Path(d))
            msg.content = (f"✔ Saved {out} ({out.stat().st_size / 1024:,.0f} KB, {len(man['files'])} files"
                           f"{', with your Hugging Face token: keep it private' if man['token'] else ''}).")
            pick.options = B.find_backups([d])
            pick.update()
        ui.button("Back up now", on_click=go).props("unelevated no-caps color=primary")
    with ui.expansion("Restore from a backup").classes("w-full ls-card"):
        pick = ui.select(B.find_backups(), label="Backups found", on_change=lambda e: setattr(
            info, "content", B.describe(e.value) if e.value else "")).props("outlined dense").classes("w-full")
        path = ui.input("Or the path of a backup .zip", on_change=lambda e: setattr(
            info, "content", B.describe(e.value.strip()) if (e.value or "").strip() else "")).props("outlined dense") \
            .classes("w-full")
        info = ui.markdown("")
        rmsg = ui.markdown("")

        async def restore():
            src = (path.value or "").strip() or pick.value
            if not src:
                rmsg.content = "Pick a backup or enter its path."
                return
            if not await confirm("Replace the current settings with this backup (they are kept in restore_backups/ "
                                 "first)? LoRA Studio restarts.", "Restore"):
                return
            try:
                text = B.restore(src)
            except Exception as e:                       # noqa: BLE001
                rmsg.content = f"❌ {e}"
                return
            B.restart_program()
            restart_soon(rmsg, text + "\n\nLoRA Studio restarts now; this page reloads by itself.")
        ui.button("Restore", on_click=restore).props("unelevated dense no-caps color=negative")


# --------------------------------------------------------------------------- helpers for long jobs
def log_box(label: str, rows: int = 10):
    return ui.textarea(label).props(f"readonly outlined rows={rows} input-style='font-family:monospace;font-size:12px'") \
        .classes("w-full")


async def thread_lines(work, box):
    """Run work(say) in a thread; every line it says shows in the box (refreshed twice a second)."""
    import asyncio
    lines: list[str] = []
    task = asyncio.ensure_future(run.io_bound(work, lines.append))
    while not task.done():
        box.value = "\n".join(lines)
        await asyncio.sleep(0.5)
    box.value = "\n".join(lines)
    return task.result()


async def saved_upload(e) -> str:
    """An uploaded file, saved to a temporary file; its path."""
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="lorastudio_up_"))
    p = d / Path(e.file.name).name
    await e.file.save(p)
    return str(p)


# --------------------------------------------------------------------------- Version
def panel_version(page):
    from widgets import stream
    out = ui.html(SU.version_html(), sanitize=False).classes("w-full")
    ui.button("Check again", on_click=lambda: setattr(out, "content", SU.version_html())).props("flat dense no-caps")
    with card():
        note("Check this machine. Looks at your GPU, the trainers and their venv, the model files of every LoRA type, "
             "The LLM, ComfyUI and the picture tools, and can train a tiny LoRA (10 steps at 512 px on 8 made-up "
             "pictures, in a temporary folder that is deleted afterwards) to see that a real run starts, uses the GPU "
             "and saves a file. Nothing of yours is changed. The report (userdata/lorastudio_check_<time>.md; no token, "
             "home folder as ~, no dataset names) is the file to upload when something is not right.")
        log = log_box("Machine check", 14)

        async def check(train: bool):
            await stream(SU.machine_check(train), lambda t: setattr(log, "value", t))
        with ui.row().classes("gap-2"):
            ui.button("Check (no training, about a minute)", on_click=lambda: check(False)).props("outline dense no-caps")
            ui.button("Check + tiny training (a few minutes)", on_click=lambda: check(True)) \
                .props("unelevated dense no-caps color=primary")
    import notice
    with ui.expansion("Licences and credits").classes("w-full ls-card"):
        ui.markdown(f"### {notice.TITLE}\n\n{notice.TEXT}\n\nThe full GPL-3.0 text is in LICENSE, this text in NOTICE, "
                    "both in the program folder.")
    with card():
        note("Report for Claude. One file with the version, the machine and the newest machine check (token and home "
             "folder removed), copied so you can paste it into a chat. For a failed run, use the button on that run in "
             "its dataset's Results.")
        rnote = ui.input("What do you see? (optional)").props("outlined dense").classes("w-full")
        rmsg = ui.markdown("")

        def report():
            import report as R
            path, text = R.make("", rnote.value or "")
            ui.clipboard.write(text)
            rmsg.content = f"✔ Made and copied: userdata/reports/{path.name}."
        ui.button("Report for Claude", on_click=report).props("outline dense no-caps")


# --------------------------------------------------------------------------- Updates
# One list of what can be updated (LoRA Studio, the trainers, PyTorch / ROCm), each with its state and one button,
# one Check for updates, one log, and the rest folded under More (owner's mockup, 2026-12-25, canvas artboard 7).
def _pill(kind: str, text: str) -> str:
    import html
    return f'<span class="up-pill up-{kind}">{html.escape(text)}</span>'


def panel_updates(page):
    import html
    import time
    import features as FT
    import ghupdate as GH
    import selfupdate as SUP
    import venvcheck as VC
    import version as V
    from widgets import stream
    trainers = FT.have("sd_scripts") or FT.have("musubi")
    st = {"gh": None, "checked": "", "zip": "", "busy": False}

    with ui.row().classes("w-full items-end gap-4"):
        note("Nothing is installed until you press a button. Your settings, datasets and tokens are never touched, and "
             "when the test after an update fails, the old version comes back by itself.").classes("up-optt")
        when = ui.label("").classes("ls-note whitespace-nowrap")
        check_b = ui.button("Check for updates").props("outline dense no-caps").classes("whitespace-nowrap")

    rows = ui.column().classes("up-list w-full gap-0")
    with card():
        with ui.row().classes("w-full items-center gap-3"):
            ui.label("Last update").classes("up-lbl")
            last = ui.label("").classes("grow")
            log_b = ui.button("Show the log").props("flat dense no-caps")
        log = log_box("Log", 14)
        log.set_visibility(False)
        rmsg = ui.markdown("")

    def show_log(on: bool = True):
        log.set_visibility(on)
        log_b.text = "Hide the log" if on else "Show the log"
    log_b.on_click(lambda: show_log(not log.visible))

    def draw_last():
        b = SUP.backups()
        if b:
            m = b[0]
            last.text = f"LoRA Studio {m.get('to', '?')} installed {m.get('at', '')} (from {m.get('from', '?')})"
        else:
            last.text = f"LoRA Studio {V.VERSION} · no update installed from here yet"

    async def busy(work):
        if st["busy"]:
            return None
        st["busy"] = True
        show_log(True)
        try:
            return await work()
        finally:
            st["busy"] = False
            draw_rows()
            draw_last()

    # --- the three rows
    def row(icon, name, kind, state, have, txt, btn="", act=None):
        with ui.row().classes("up-row w-full items-center gap-4"):
            ui.icon(icon).classes(f"up-ico up-ico-{kind}")
            with ui.column().classes("grow gap-1 min-w-0"):
                ui.html(f'<span class="up-name">{html.escape(name)}</span>' + _pill(kind, state), sanitize=False)
                ui.label(have).classes("up-have")
                if txt:
                    ui.markdown(txt).classes("up-txt")
            if btn and act:
                ui.button(btn, on_click=act).props("unelevated dense no-caps color=primary")
            elif kind == "ok":
                ui.label("up to date").classes("up-fine")

    def ls_row():
        g = st["gh"]
        if g is None:
            row("system_update_alt", "LoRA Studio", "idle", "not checked", f"installed {V.VERSION}",
                "Press *Check for updates* to ask GitHub.")
        elif not g.get("ok"):
            row("system_update_alt", "LoRA Studio", "bad", "check failed", f"installed {V.VERSION}", g.get("text", ""))
        elif g.get("same"):
            row("system_update_alt", "LoRA Studio", "ok", "up to date", f"installed {V.VERSION} · newest {g['version']}",
                "")
        else:
            label = "newer version" if g.get("newer") else ("older on GitHub" if g.get("older") else "new upload")
            row("system_update_alt", "LoRA Studio", "new" if g.get("newer") else "warn", label,
                f"installed {V.VERSION} · on GitHub {g['version']} ({g.get('date', '')})",
                (f"What changes: *{g['message']}*" if g.get("message") else ""),
                f"Update to {g['version']}" if g.get("newer") else f"Install {g['version']}", gh_install)

    def tr_row():
        import updater as UP
        rs = UP.STATUS.get("repos") or []
        have = "  ·  ".join(f"{r['name']} {r.get('branch', '')} {r.get('head', '')}".strip() for r in rs) \
            or "not checked yet"
        bad = [r for r in rs if r.get("error")]
        behind = sum(r.get("behind", 0) for r in rs)
        if UP.STATUS.get("running"):
            row("view_list", "Trainers", "idle", "checking …", have, "")
        elif bad:
            row("view_list", "Trainers", "bad", "check failed", have, "; ".join(f"{r['name']}: {r['error']}" for r in bad))
        elif behind:
            row("view_list", "Trainers", "new", f"{behind} new change{'s' if behind > 1 else ''}", have,
                "sd-scripts / musubi-tuner from GitHub. PyTorch is never changed, and a failing test puts them back.",
                "Update the trainers", tr_update)
        elif rs:
            row("view_list", "Trainers", "ok", "up to date", have, "Checked quietly at every start. Never changes PyTorch.")
        else:
            row("view_list", "Trainers", "idle", "not checked", have, "")

    def pt_row():
        r = VC.LAST or {}
        have = VC.summary(r) if r else "not looked at yet"
        n = VC.NEWER or {}
        more = "A newer build exists: *More › Another PyTorch / ROCm build*." if n.get("newer") else ""
        rn = VC.rocm_notice(r or None) if r else {"show": False}
        if rn.get("show"):
            more = (more + " " if more else "") + f"ROCm on the system is newer: {rn['text']} (*More*)."
        if not r.get("torch"):
            row("bolt", "PyTorch / ROCm (training)", "idle", "no training venv", have, r.get("text", ""))
        elif r.get("ok"):
            row("bolt", "PyTorch / ROCm (training)", "ok", "fits", have, more)
        elif r.get("managed"):
            row("bolt", "PyTorch / ROCm (training)", "bad", "parts do not fit", have,
                "A ROCm or CUDA part is not the version PyTorch is built for: Fix puts it back. " + more,
                "Fix the training venv", pt_fix)
        else:
            row("bolt", "PyTorch / ROCm (training)", "bad", "parts do not fit", have,
                "Your own venv: run these commands yourself:\n\n```\n" + "\n".join(VC.commands(r)) + "\n```")

    def draw_rows():
        rows.clear()
        with rows:
            ls_row()
            if trainers:
                tr_row()
                pt_row()
        when.text = f"checked {st['checked']}" if st["checked"] else ""

    # --- actions
    async def check_all():
        async def work():
            check_b.disable()
            try:
                log.value = "Checking GitHub, the trainers and the training venv …"
                st["gh"] = await run.io_bound(GH.check)
                if trainers:
                    import updater as UP
                    if not (UP.STATUS["running"] or UP.LOCK.locked()):
                        await run.io_bound(UP.check)
                    await run.io_bound(VC.inspect)
                    try:
                        await run.io_bound(VC.look)
                    except Exception:                    # noqa: BLE001
                        pass
                st["checked"] = time.strftime("%H:%M")
                log.value += "\n✔ done."
            finally:
                check_b.enable()
        await busy(work)
        show_log(False)
    check_b.on_click(check_all)

    async def gh_install():
        async def work():
            await thread_lines(lambda say: GH.install(say=say), log)
            st["gh"] = None
        await busy(work)

    async def tr_update():
        import updater as UP

        async def work():
            await stream(UP.update(), lambda r: setattr(log, "value", r[0]))
        await busy(work)

    async def pt_fix():
        async def work():
            await stream(VC.fix(), lambda t: setattr(log, "value", t))
            VC.inspect()
        await busy(work)

    # --- More
    with ui.expansion("More", caption="zip file, betas, GitHub token, roll back, another PyTorch") \
            .classes("w-full ls-card up-more"):
        with ui.row().classes("up-opt w-full items-start gap-4"):
            with ui.column().classes("up-optt gap-0"):
                ui.label("Updates from").classes("font-semibold")
                note("Releases only: the published, tested versions. Betas too: also every newer upload in between, "
                     "which may still have rough edges.")
            ui.radio(dict(GH.CHANNELS), value=GH.channel(),
                     on_change=lambda e: (GH.set_channel(GH.CHANNELS[e.value]), st.update(gh=None), draw_rows())) \
                .props("inline")

        with ui.row().classes("up-opt w-full items-start gap-4"):
            with ui.column().classes("up-optt gap-0"):
                ui.label("GitHub token").classes("font-semibold")
                tnote = note(f"Saved · {GH.mask(GH.read_token())}" if GH.read_token() else
                             "None saved. Needed while the repository is private: a fine-grained token for "
                             f"{GH.repo()} with Contents: Read-only.")
                tmd = ui.markdown("")
            with ui.column().classes("gap-2"):
                tok = ui.input("New token", password=True, placeholder="github_pat_…").props("outlined dense") \
                    .classes("w-72")
                with ui.row().classes("gap-2"):
                    def save_tok():
                        tmd.content = GH.save_token(tok.value)
                        tok.value = ""
                        tnote.text = f"Saved · {GH.mask(GH.read_token())}" if GH.read_token() else "None saved."
                    ui.button("Save", on_click=save_tok).props("outline dense no-caps")
                    ui.button("Test", on_click=lambda: setattr(tmd, "content", GH.test_token())) \
                        .props("flat dense no-caps")

        with ui.row().classes("up-opt w-full items-start gap-4"):
            with ui.column().classes("up-optt gap-1"):
                ui.label("Install from a zip file").classes("font-semibold")
                note("A LoraStudio.zip you were sent: shows what changes before you install it.")
                zplan = ui.html("", sanitize=False).classes("w-full")
            with ui.column().classes("gap-2"):
                async def got_zip(e):
                    st["zip"] = await saved_upload(e)
                    zplan.content = SU.selfupdate_plan_html(st["zip"])
                    try:
                        ok = any(r["state"] in ("changed", "new") for r in SUP.plan(st["zip"])["rows"])
                    except Exception:                    # noqa: BLE001
                        ok = False
                    zinst.set_enabled(ok)
                ui.upload(label="LoraStudio.zip", auto_upload=True, on_upload=got_zip) \
                    .props("accept=.zip flat bordered").classes("w-72")

                async def zip_install():
                    async def work():
                        await thread_lines(lambda say: SUP.install(st["zip"], say=say), log)
                    await busy(work)
                zinst = ui.button("Install this zip", on_click=zip_install) \
                    .props("unelevated dense no-caps color=primary")
                zinst.set_enabled(False)

        if trainers:
            with ui.row().classes("up-opt w-full items-start gap-4"):
                with ui.column().classes("up-optt gap-1"):
                    ui.label("Another PyTorch / ROCm build").classes("font-semibold")
                    note("Every stable build AMD (ROCm) or PyPI (CUDA) offers, newest first. The old versions are kept "
                         "in update_backups/; the GPU is tested, and a failing test puts them back.")
                    bmd = ui.markdown("")
                    rn = VC.rocm_notice(VC.LAST or None)
                    if rn["show"]:
                        with ui.row().classes("items-center gap-2") as rrow:
                            ui.markdown("**ROCm on the system is newer:** " + rn["text"] + ".").classes("ls-note")

                            def keep():
                                VC.remember_rocm(rn["system"])
                                rrow.set_visibility(False)
                                draw_rows()
                            ui.button(f"Keep ROCm {rn['training']} for training", on_click=keep) \
                                .props("flat dense no-caps")
                with ui.column().classes("gap-2"):
                    pick = ui.select({}, label="Build").props("outlined dense").classes("w-72")
                    with ui.row().classes("gap-2"):
                        show_b = ui.button("Show the builds").props("outline dense no-caps")
                        up = ui.button("Install").props("unelevated dense no-caps color=primary")
                        up.set_enabled(False)

                async def look():
                    bmd.content = "Asking the server …"
                    n = await run.io_bound(VC.look)
                    md = f"**{n['text']}**" if n["newer"] else n["text"]
                    if n["newer"] and not n["managed"]:
                        md += ("\n\nYour own venv: LoRA Studio shows the command, it does not change it:\n\n```\n"
                               + VC._upgrade_cmd(VC.LAST, n["newest"]) + "\n```")
                    bmd.content = md
                    opts = {}
                    for b in n.get("builds") or []:
                        t, _, rv = b.partition("+rocm")
                        lab = f"torch {t}" + (f" · ROCm {rv}" if rv else "")
                        lab += "  (installed)" if b == n["have"] else ("  (newest)" if b == n["newest"] else "")
                        opts[b] = lab
                    pick.options = opts
                    pick.value = n["newest"] if n["newest"] in opts else None
                    pick.update()
                    pick.set_enabled(bool(opts) and n["managed"])
                    chosen()
                    draw_rows()

                def chosen(*_):
                    v = pick.value
                    up.text = f"Install torch {v}" if v else "Install"
                    up.set_enabled(bool(v) and v != VC.NEWER.get("have"))
                pick.on_value_change(chosen)
                show_b.on_click(look)

                async def upgrade():
                    tgt = pick.value
                    if not tgt or not await confirm(f"Install PyTorch {tgt} and its ROCm (several GB; no training "
                                                    "until it has finished)?", "Install"):
                        return

                    async def work():
                        await stream(VC.upgrade(tgt), lambda t: setattr(log, "value", t))
                        VC.inspect()
                    await busy(work)
                    await show_back()
                up.on_click(upgrade)

        with ui.row().classes("up-opt w-full items-start gap-4"):
            with ui.column().classes("up-optt gap-0"):
                ui.label("Go back").classes("font-semibold")
                gnote = note("")
            with ui.row().classes("gap-2"):
                async def rollback():
                    if not await confirm("Put the LoRA Studio version from before the last update back?", "Roll back"):
                        return

                    async def work():
                        await thread_lines(lambda say: SUP.rollback(say=say), log)
                    await busy(work)
                rb = ui.button("Roll back LoRA Studio", on_click=rollback).props("outline dense no-caps")
                pt_back = ui.button("Go back").props("outline dense no-caps color=negative")
                pt_back.set_visibility(False)
                ui.button("Restart LoRA Studio", on_click=lambda: restart_soon(rmsg, SUP.restart())) \
                    .props("flat dense no-caps")

        async def pt_go_back():
            bk = await run.io_bound(VC.last_backup)
            if not bk or not await confirm(f"Go back to PyTorch {bk['torch']} (several GB; no training until it has "
                                           "finished)?", "Go back"):
                return

            async def work():
                await stream(VC.go_back(), lambda t: setattr(log, "value", t))
                VC.inspect()
            await busy(work)
            await show_back()
        pt_back.on_click(pt_go_back)

        async def show_back():
            b = SUP.backups()
            bits = [f"LoRA Studio {b[0].get('from', '?')} (from before the last update)"] if b else []
            rb.set_visibility(bool(b))
            bk = await run.io_bound(VC.last_backup) if trainers else None
            pt_back.set_visibility(bool(bk))
            if bk:
                pt_back.text = f"Go back to torch {bk['torch']}"
                bits.append(f"PyTorch {bk['torch']}")
            gnote.text = ("Puts back: " + " and ".join(bits) + ".") if bits else "Nothing to go back to yet."

    draw_rows()
    draw_last()
    ui.timer(0.5, show_back, once=True)
    if trainers and not VC.LAST:
        async def first_look():
            await run.io_bound(VC.inspect)
            draw_rows()
        ui.timer(0.2, first_look, once=True)


# --------------------------------------------------------------------------- Test pictures (ComfyUI)
def panel_comfy(page):
    import comfytest as CT
    import comfyupscale as U
    s = CT.settings()
    note("After a training run, LoRA Studio can make the same test pictures with each save point in your ComfyUI, "
         "side by side in a dataset's Results, to pick the best epoch (after a queue: Home › Just trained). It reads "
         "your own workflow for the model, sampler, steps, CFG, size and negative prompt, and sends ComfyUI a small "
         "graph of its own nodes with those settings. Saved in comfy_settings.json; your workflows are kept in "
         "comfy_workflows/.")
    with card():
        with ui.row().classes("w-full items-end gap-2"):
            url = ui.input("ComfyUI address", value=s["url"]).props("outlined dense").classes("grow")
            tmsg = ui.markdown("")

            async def test():
                u = (url.value or "").strip() or CT.DEFAULTS["url"]
                tmsg.content = "Asking ComfyUI …"
                ok = await run.io_bound(CT.alive, u)
                tmsg.content = (f"✔ ComfyUI answers at {u} ({len(await run.io_bound(CT.lora_names, u))} LoRAs in its "
                                "list)." if ok else f"❌ ComfyUI does not answer at {u}. Start it, then press Test again.")
            ui.button("Test", on_click=test).props("outline dense no-caps")
        lora_dir = ui.input("The LoRA folder ComfyUI reads (empty = your first LoRA folder)", value=s["lora_dir"]) \
            .props("outlined dense").classes("w-full")
        with ui.row().classes("gap-3"):
            n = ui.number("Test prompts per LoRA", value=s["prompts"], min=1, max=24, precision=0).props("outlined dense")
            around = ui.number("Save points on each side of the one to try first", value=s["around"], min=0, max=6,
                               precision=0).props("outlined dense").classes("w-80")
        auto = ui.checkbox("Make them by themselves right after each run, before the next one in the queue starts "
                           "(the save point to try first and the final file; then ComfyUI's memory is freed)",
                           value=s["auto"])
    fams = {}
    import dsflow
    import sd_script
    shown = {CT.family(k) for _, k in sd_script.shown_choices(keep=dsflow.types_in_use())}
    for fam, lab in CT.FAMILIES.items():
        if fam not in shown:                             # every type of this family is hidden (LoRA types you use)
            continue
        with card():
            ui.label(lab).classes("font-semibold")
            info = ui.markdown(_wf_summary(CT, fam))
            fixed = ui.textarea("Fixed tags in front of every test prompt (e.g. quality tags)",
                                value=s["fixed"].get(fam, "")).props("outlined autogrow").classes("w-full")
            wmsg = ui.markdown("")

            async def got(e, fam=fam, info=info, wmsg=wmsg):
                path = await saved_upload(e)
                try:
                    _, note_ = await run.io_bound(CT.import_workflow, fam, path)
                except Exception as ex:                  # noqa: BLE001
                    wmsg.content = f"❌ Could not read that workflow: {ex}"
                    return
                info.content = _wf_summary(CT, fam)
                wmsg.content = note_
            ui.upload(label="Your workflow (ComfyUI › Workflow › Save, Export or Export (API): the .json file)", auto_upload=True,
                      on_upload=got).props("accept=.json flat bordered").classes("w-full")
            if fam in CT.BUILTIN:
                def builtin(fam=fam, info=info, wmsg=wmsg, fixed=fixed):
                    try:
                        _, note_ = CT.use_builtin(fam)
                    except Exception as ex:              # noqa: BLE001
                        wmsg.content = f"❌ {ex}"
                        return
                    info.content = _wf_summary(CT, fam)
                    fixed.value = CT.settings()["fixed"].get(fam, "")
                    wmsg.content = note_
                with ui.row().classes("items-center gap-2"):
                    ui.button("Use LoRA Studio's workflow", on_click=builtin) \
                        .props("outline dense no-caps color=primary")
                    note(CT.BUILTIN_NOTE[fam] + ("." if "×" in CT.BUILTIN_NOTE[fam] else
                                                 ", 832×1216 (the model card's advice).") + (
                        " The file is also in LoRA Studio's Training/workflows/ folder to open in ComfyUI."
                        if CT.BUILTIN[fam] else ""))
            fams[fam] = fixed
    msg = ui.markdown("")

    def save():
        CT.save_settings(url=(url.value or "").strip() or CT.DEFAULTS["url"], lora_dir=(lora_dir.value or "").strip(),
                         prompts=int(n.value or 8), around=int(around.value or 0), auto=bool(auto.value),
                         fixed={f: w.value for f, w in fams.items()})
        msg.content = "✔ Saved."
    ui.button("Save", on_click=save).props("unelevated no-caps color=primary")
    with card():
        ui.label("Upscale workflow (dataset pictures)").classes("font-semibold")
        note("Used by the Detailed scan (Datasets › Sort, characters) to upscale small pictures, sharpen soft ones and "
             "enlarge detail crops. Give it your own upscale workflow (for example SeedVR2) saved from ComfyUI. It runs "
             "as it is, with your models; LoRA Studio only puts the picture into its Load Image node and, in a SeedVR2 "
             "node, sets the size and the noise. The originals stay in _originals/.")
        us = U.settings()
        uinfo = ui.markdown(f"Workflow: {us['name']} · {us['note']}" if U.ready() else "No upscale workflow yet.")
        umsg = ui.markdown("")

        async def uget(e):
            path = await saved_upload(e)
            try:
                umsg.content = U.import_workflow(path)
            except Exception as ex:                      # noqa: BLE001
                umsg.content = f"❌ Could not use that workflow: {ex}"
                return
            s2 = U.settings()
            uinfo.content = f"Workflow: {s2['name']} · {s2['note']}"
        ui.upload(label="Your upscale workflow (.json)", auto_upload=True, on_upload=uget) \
            .props("accept=.json flat bordered").classes("w-full")
        ui.radio(dict((v, lab) for lab, v in U.NOISE_CHOICES), value=us["noise"],
                 on_change=lambda e: (U.save_settings(noise=e.value), setattr(umsg, "content", "✔ Saved."))).props("inline")
    import comfyinpaint as CI
    with card():
        ui.label("Inpaint workflow (removing watermarks)").classes("font-semibold")
        note("Used by Datasets › Watermarks and size: Remove and Paint over it yourself fill in the marks with it "
             "while ComfyUI runs (else the picture tools do it). It needs one Load Image node whose MASK output says "
             "what to fill in, for example the SDXL / Illustrious workflow lorastudio_inpaint_sdxl.json. LoRA Studio "
             "sends a window of about 1024 px around each mark, with the mark as the mask, and pastes back only the "
             "filled-in part; the rest of the picture stays as it was.")
        cs = CI.settings()
        cinfo = ui.markdown(f"Workflow: `{cs['name']}` · {cs['note']}" if CI.ready() else "No inpaint workflow yet.")
        cmsg = ui.markdown("")

        async def cget(e):
            path = await saved_upload(e)
            try:
                cmsg.content = await run.io_bound(CI.import_workflow, path)
            except Exception as ex:                      # noqa: BLE001
                cmsg.content = f"❌ Could not use that workflow: {ex}"
                return
            c2 = CI.settings()
            cinfo.content = f"Workflow: `{c2['name']}` · {c2['note']}"

        def cforget():
            cmsg.content = CI.forget()
            cinfo.content = "No inpaint workflow yet."
        ui.upload(label="Your inpaint workflow (.json)", auto_upload=True, on_upload=cget) \
            .props("accept=.json flat bordered").classes("w-full")
        ui.button("Stop using it", on_click=cforget).props("flat dense no-caps color=negative")


def _wf_summary(CT, fam) -> str:
    cfg = CT.settings()
    wf, ffam = CT.workflow(cfg, fam)
    if not wf:
        return "No workflow yet."
    if ffam != fam:
        return (f"No workflow of its own yet: uses your {CT.FAMILIES[ffam]} workflow (and its fixed tags) until you add "
                "one here.")
    model = wf["ckpt"] or wf["unet"]
    return (f"Model `{model}` · `{wf['sampler']}` / {wf['scheduler']} · {wf['steps']} steps · CFG {wf['cfg']} · "
            f"{wf['width']}×{wf['height']}" + (f" · CLIP skip {abs(wf['clip_skip'])}" if wf.get("clip_skip") else "")
            + (" · v-prediction" if wf.get("vpred") else ""))


# --------------------------------------------------------------------------- AI helpers (the local LLM, Hugging Face token)
def nan_card():
    """Claude looks at runs stopped for NaN (Training/nanlearn.py): the switch, and on Linux the key."""
    import llmlink as L
    import nanlearn as NL
    with card():
        ui.label("Claude: why a run went NaN").classes("font-semibold")
        note("When LoRA Studio stops a run because the loss went NaN, it makes a troubleshooting zip in the dataset's "
             "nan_reports/ folder. With this on, Claude (Anthropic's AI, on the internet) reads that zip: the launch "
             "script, the NaN steps, the log and the packages, never your pictures. Its answer goes into the run log "
             "and next to the zip. When the same reason comes back for a LoRA type, Home offers its setting changes. "
             "Each look costs a little on your API key.")
        ui.switch("Ask Claude after every run stopped for NaN", value=NL.auto(),
                  on_change=lambda e: NL.set_auto(e.value))
        msg = ui.label("Key saved." if L.claude_key() else "No Claude API key yet.").classes("ls-note")
        if not L.CLAUDE:                     # on macOS / Windows the key is in the LLM card below
            with ui.row().classes("w-full items-end gap-2"):
                key = ui.input("Claude API key (shared with RPGAssistant)", password=True, password_toggle_button=True,
                               placeholder="saved (paste a new one to replace it)" if L.claude_key() else "sk-ant-…") \
                    .props("outlined dense").classes("w-96")

                def save(v):
                    if not (v or "").strip():
                        return
                    try:
                        msg.text = L.save_claude_key(v) or "Key saved."
                    except Exception as e:           # noqa: BLE001
                        msg.text = str(e)
                    key.set_value("")
                ui.button("Save key", on_click=lambda: save(key.value)).props("unelevated dense no-caps color=primary")
                ui.link("Get a key (console.anthropic.com)", "https://console.anthropic.com/settings/keys", new_tab=True)


def panel_ai(page):
    import asyncio
    import llmlink as L
    import sdgui as S
    import sd_settings
    import sd_prepare
    oc = S.ollama_ctl()
    nan_card()
    with card():
        ui.label("Local LLM: reads pictures and writes captions").classes("font-semibold")
        s0 = L.settings()
        if L.CLAUDE:
            note("On macOS and Windows the LLM is Claude (Anthropic's AI, on the internet) with this computer's own API "
                 "key: questions and pictures are sent to Anthropic, and each costs a little. The key is shared with "
                 "RPGAssistant on this computer.")
            with ui.row().classes("w-full items-end gap-2"):
                key = ui.input("Claude API key", password=True, password_toggle_button=True,
                               placeholder="saved (paste a new one to replace it)" if L.claude_key() else "sk-ant-…") \
                    .props("outlined dense").classes("w-96")
                ui.button("Save key", on_click=lambda: (do(lambda v=key.value: L.save_claude_key(v)),
                                                        key.set_value(""))[0]) \
                    .props("unelevated dense no-caps color=primary")
                ui.button("Remove key", on_click=lambda: do(lambda: L.save_claude_key(""))) \
                    .props("flat dense no-caps color=negative")
                ui.link("Get a key (console.anthropic.com)", "https://console.anthropic.com/settings/keys", new_tab=True)
        else:
            note("On Linux, LoRA Studio and RPGAssistant share one local LLM (Lemonade). It is off until a step needs it, "
                 "starts by itself, and stops again when nothing has used it for the idle time below, or when the last "
                 "of the two programs closes. A training run stops it to free video memory.")
        status = ui.markdown("")
        with ui.row().classes("w-full items-center gap-2"):
            b_install = ui.button("Install Lemonade", on_click=lambda: do_install()).props("unelevated dense no-caps color=primary")
            b_start = ui.button("Start now", on_click=lambda: do(L.start)).props("outline dense no-caps")
            b_stop = ui.button("Stop now", on_click=lambda: do(lambda: L.stop(force=True))) \
                .props("flat dense no-caps color=negative")
            b_auto = ui.button("Stop Lemonade starting at boot", on_click=lambda: do(L.disable_autostart)) \
                .props("flat dense no-caps")
            b_page = ui.link("Lemonade's own page (models, logs)", L.url(), new_tab=True)
        with ui.row().classes("w-full items-end gap-2") as tune_row:
            idle = ui.number("Stop when unused for (minutes, 0 = only when closing)", value=s0["idle_minutes"], min=0,
                             step=5, format="%.0f").props("outlined dense").classes("w-80")
            backend = ui.select({"vulkan": "Vulkan (fastest on RX 9000 in tests)", "rocm": "ROCm", "auto": "Automatic"},
                                value=s0["backend"], label="GPU backend").props("outlined dense").classes("w-72")
            ctx = ui.select([4096, 8192, 16384, 32768], value=int(s0["ctx_size"]), label="Context size") \
                .props("outlined dense").classes("w-40")
            ui.button("Save", on_click=lambda: save()).props("outline dense no-caps")
        tune_note = note("A bigger context uses more video memory. Backend and context apply the next time the LLM starts.")
        model = ui.select([], value=None, label="Default model (captions, sorting and picture checks)",
                          on_change=lambda e: set_default(e.value)).props("outlined dense").classes("w-full")
        note("Only models that can read pictures are listed. Load below only puts it in video memory ahead of time.")
        table = ui.html("", sanitize=False).classes("w-full").props('id="ai_models"')
        msg = ui.markdown("")
        with ui.expansion("Get another model").classes("w-full") as ex1:
            with ui.row().classes("w-full items-end gap-2"):
                pname = ui.input("Model", placeholder="a Lemonade model name, or a Hugging Face GGUF repo: "
                                 "org/Model-GGUF:Q4_K_M").props("outlined dense").classes("grow")
                pmd = ui.markdown("")

                async def pull():
                    pmd.content = oc.pull(pname.value)
                    while not oc.PULL.get("done"):
                        await asyncio.sleep(2)
                        pmd.content = oc.pull_text()
                    pmd.content = oc.pull_text()
                    refresh()
                ui.button("Download", on_click=pull).props("outline dense no-caps")
                ui.button("Download the default models", on_click=lambda: do(L.setup_defaults)) \
                    .props("flat dense no-caps")
            with ui.row().classes("w-full items-end gap-2"):
                rm = ui.select([], label="Model to remove").props("outlined dense").classes("grow")

                async def remove():
                    if rm.value and await confirm(f"Remove {rm.value}? Its files are deleted.", "Remove"):
                        refresh(oc.delete(rm.value))
                ui.button("Remove", on_click=remove).props("flat dense no-caps color=negative")
        with ui.expansion("Models you already have").classes("w-full") as ex2:
            note("Old Ollama models with a known replacement are listed; a folder of .gguf files is used where it is "
                 "(nothing is copied).")
            found = ui.markdown("")
            with ui.row().classes("w-full items-end gap-2"):
                gdir = ui.input("Folder of .gguf files", value=s0.get("extra_models_dir") or "") \
                    .props("outlined dense").classes("grow")
                ui.button("Look", on_click=lambda: look()).props("outline dense no-caps")
                ui.button("Use this folder", on_click=lambda: use_dir()).props("flat dense no-caps")
        with ui.expansion("Log").classes("w-full") as ex3:
            logbox = ui.markdown("").classes("w-full text-xs")
            ui.button("Refresh", on_click=lambda: logbox.set_content("```\n" + L.log_tail() + "\n```")) \
                .props("flat dense no-caps")
        for el in (tune_note, table, ex1, ex2, ex3):     # Claude (macOS, Windows): no Lemonade models to manage
            el.set_visibility(not L.CLAUDE)

    def draw_status():
        st = L.status()
        b_install.set_visibility(not st["installed"])
        b_start.set_visibility(st["installed"] and not st["running"] and not st["claude"])
        b_stop.set_visibility(st["running"] and not st["claude"])
        b_auto.set_visibility(st["autostart"])
        b_page.set_visibility(st["running"] and not st["claude"])
        b_page.props(f"href={st['url']}")
        tune_row.set_visibility(not st["claude"])
        b_install.set_visibility(not st["installed"] and not st["claude"])
        bits = [L.status_line()]
        if st["clients"]:
            bits.append("Used by: " + ", ".join(st["clients"]))
        if st["setup"]:
            bits.append(st["setup"])
        if st["pull"]:
            bits.append(st["pull"])
        if not st["installed"] and not st["claude"]:
            bits.append("Install asks for your password, then downloads the default model (about "
                        f"{sum(m.get('size_gb', 0) for m in L.settings()['models']):.0f} GB). By hand:\n```\n"
                        + L.install_text() + "\n```")
        status.content = "  \n".join(bits)
    ui.timer(3.0, draw_status)

    async def do(fn):
        try:
            text = await run.io_bound(fn)
        except Exception as e:                           # noqa: BLE001
            text = f"✕ {e}"
        draw_status()
        refresh(text)

    async def do_install():
        msg.content = "Installing Lemonade … (a password window may open)"
        await do(L.install)

    def save():
        L.save_settings(idle_minutes=float(idle.value or 0), backend=backend.value, ctx_size=int(ctx.value))
        msg.content = "✔ Saved (for both programs)."

    def look():
        d = L.discover([gdir.value] if (gdir.value or "").strip() else [])
        lines = [f"- Ollama: `{o['name']}` → " + (f"`{o['replacement']}`" if o["replacement"] else "no known replacement")
                 for o in d["ollama"]]
        lines += [f"- `{g['path']}`: {len(g['files'])} .gguf file(s)" for g in d["gguf_dirs"]]
        found.content = "\n".join(lines) or "Nothing found."

    def use_dir():
        L.save_settings(extra_models_dir=(gdir.value or "").strip())
        msg.content = "✔ The folder is read the next time the LLM starts."

    def refresh(text=""):
        try:
            ms = oc.installed()
        except Exception:                                # noqa: BLE001
            ms = []
        _, use = oc.settings()
        vision = [m["name"] for m in ms if m.get("vision")]
        table.content = S.ai_models_html(oc.DEFAULT_URL)
        msg.content = text or ""
        model.options = vision + ([use] if use and use not in vision else [])
        model.set_value(use or None)
        model.update()
        rm.options = [m["name"] for m in ms]
        rm.update()

    def set_default(name):
        _, use = oc.settings()
        if name and name != use:
            sd_prepare.oc_save_settings(oc.DEFAULT_URL, name)
            L.save_settings(roles={**L.settings()["roles"], "vision": name})
            refresh(f"✔ {name} is now the default: used for captions, sorting and picture checks.")

    def action(v):
        act, _, name = (v or "").partition("|")
        if act == "use":
            set_default(name)
        elif act == "start":
            refresh(oc.start(name))
        elif act == "stop":
            refresh(oc.stop(name))
    page.on_ai = action
    draw_status()
    refresh()
    with card():
        ui.label("Hugging Face token").classes("font-semibold")
        note(f"Kept in {sd_settings.hf_path()} (readable only by you). It is never written into a launch script (they sit in "
             "your dataset folders, which may be synced): LoRA Studio passes it when it runs a script, and a script run "
             "in a terminal reads it from this file. The token is masked in the run log.")
        cur = ui.input("Current token", value=sd_settings.read_hf_token(), password=True, password_toggle_button=True) \
            .props("outlined dense readonly").classes("w-full")
        with ui.row().classes("w-full items-end gap-2"):
            new = ui.input("Paste a new token", password=True, placeholder="hf_...").props("outlined dense").classes("grow")
            hmsg = ui.markdown("")

            def save_tok():
                m, _, _ = S.save_hf_token(new.value)
                hmsg.content = m
                new.value = ""
                cur.value = sd_settings.read_hf_token()
            ui.button("Save token", on_click=save_tok).props("unelevated dense no-caps color=primary")


# --------------------------------------------------------------------------- Trainers and GPU
def panel_trainers(page):
    import html as _h
    import sd_settings as SSET
    import sdgui as S
    import sd_settings
    note(f"The two trainers and the GPU they run on. Saved in {Path(sd_settings.settings_path()).name} under [general].")
    wd, venv, trace, sd, mu = S.runner_load()
    with card():
        with ui.row().classes("w-full no-wrap gap-3"):
            rn_sd = ui.input("sd-scripts folder (Illustrious, SDXL, Pony, Anima, FLUX.1, SD 1.5 …)",
                             value=sd or str(S.ROOT)).props("outlined dense").classes("grow")
            rn_mu = ui.input("musubi-tuner folder (Z-Image, Qwen-Image, FLUX.2 klein; empty = ~/musubi-tuner)",
                             value=mu).props("outlined dense").classes("grow")
        facts = ui.html(S.trainer_facts_html(), sanitize=False).classes("w-full").props('id="tr_facts"')
    with card():
        ui.label("Picture tools").classes("font-semibold")
        note("Quality rating, look-alikes, crops around the person, watermark removal (LaMa) and gentle upscaling "
             "(Real-ESRGAN). They run in the sd-scripts venv on your GPU, never during a training run, and stop after 5 "
             "idle minutes.")
        pt = ui.html("", sanitize=False)
        pmsg = ui.markdown("")

        def pt_draw(fresh=False):
            try:
                import pictools
                st = pictools.status(fresh)
            except Exception as e:                       # noqa: BLE001
                pt.content = f'<div class="ls-note">✕ {_h.escape(str(e))}</div>'
                return
            have = sorted(p.name for p in pictools.MODELS_DIR.glob("*") if p.suffix in (".pt", ".pth"))
            models = (f" · model files here: {_h.escape(', '.join(have))}" if have else
                      " · the model files (about 2.5 GB) download the first time a tool is used")
            line = ("● ready" + models if st["ok"] else "○ " + _h.escape(st["text"]))
            pt.content = f'<div class="ls-note">{line}<br><span class="rs-mono">{_h.escape(st["python"] or "")}</span></div>'
            inst.set_visibility(not st["ok"])

        async def install():
            import pictools
            pmsg.content = "Installing spandrel into the sd-scripts venv (PyTorch is left as it is) …"
            pmsg.content = await run.io_bound(pictools.install)
            pt_draw(True)
        with ui.row().classes("gap-2"):
            inst = ui.button("Install the picture tools", on_click=install).props("unelevated dense no-caps color=primary")
            ui.button("Check again", on_click=lambda: pt_draw(True)).props("flat dense no-caps")
        pt_draw()
    with ui.expansion("Advanced: low-level trainer and GPU values").classes("w-full ls-card"):
        with ui.row().classes("w-full no-wrap gap-3"):
            rn_wd = ui.input("Working folder (scripts run from here)", value=wd).props("outlined dense").classes("grow")
            rn_venv = ui.input("Venv to activate first (optional)", value=venv).props("outlined dense").classes("grow")
        rn_trace = ui.checkbox("Write a full trace to the log (set -x; for bug reports)", value=bool(trace))
        nv = S.S_NVIDIA()
        note("GPU and CUDA environment (NVIDIA): the AMD ROCm values are not needed and are left out." if nv else
             "GPU and ROCm environment. Change the GFX version when you change GPU. Used by the program, put into every "
             "new launch script, and written into existing scripts with the button below.")
        g = SSET.gfx_load()
        with ui.row().classes("w-full items-end gap-2") as gx_row:
            ui.select({val: f"{lab}: {val}" for lab, val in SSET.KNOWN_GFX}, value=g[1], label="Known GPUs",
                             on_change=lambda e: e.value and gx.set_value(e.value)).props("outlined dense").classes("grow")
            gx = ui.input("GFX version override", value=g[0], placeholder="e.g. 12.0.1").props("outlined dense") \
                .classes("w-40")

            def detect():
                v, m = SSET.detect_gfx()
                if v:
                    gx.value = v
                gmsg.content = m
            ui.button("Detect GPU", on_click=detect).props("outline dense no-caps")
        gx_row.set_visibility(not nv)
        extra = [ui.input(lab, value=g[3 + i], placeholder=f"empty = preset default ({d})").props("outlined dense")
                 .classes("w-full") for i, (_, lab, d) in enumerate(SSET.ENV_EXTRA)]
        gmsg = ui.markdown(g[2])

        def env_save():
            gmsg.content = SSET.env_save(gx.value, *[w.value for w in extra])[0]

        async def env_update():
            if await confirm("Rewrite the export line in all your launch scripts (a .bak is kept)?", "Update"):
                gmsg.content = SSET.env_update_scripts(True)
        with ui.row().classes("gap-2"):
            ui.button("Save environment", on_click=env_save).props("outline dense no-caps")
            ui.button("Update all launch scripts", on_click=env_update).props("flat dense no-caps")
    msg = ui.markdown("")

    def save():
        m, _ = S.runner_save(rn_wd.value, rn_venv.value, rn_trace.value, rn_sd.value, rn_mu.value)
        sdp = (rn_sd.value or "").strip()
        if sdp and m.startswith("Saved to") and Path(os.path.expanduser(sdp)).is_dir():
            for cb in S.ON_SD_DIR:
                try:
                    cb(sdp)
                except Exception as e:                   # noqa: BLE001
                    m += f" (could not update the folder list: {e})"
        msg.content = m
        facts.content = S.trainer_facts_html()
    ui.button("Save", on_click=save).props("unelevated no-caps color=primary")


# --------------------------------------------------------------------------- Find on this computer
def panel_find(page):
    import scan_panel
    scan_panel.build(with_files=True)


# --------------------------------------------------------------------------- Model files
def _file_opts(files, current=None, old=None) -> dict:
    """{full path: 'name (size)'} for a file picker: the value is always the path, never the (label, path) pair."""
    out = {}
    if current:
        out[str(current)] = next((lab for lab, f in files if f == str(current)), Path(str(current)).name)
    out.update({f: lab for lab, f in files})
    if isinstance(old, dict):
        out.update({k: v for k, v in old.items() if k not in out})
    return out


def _path(v) -> str:
    """A picker's value as a path (also an old (label, path) pair)."""
    if isinstance(v, (list, tuple)):
        v = v[-1] if v else ""
    return str(v or "")


def picks_card():
    """Recommended models to train on, per LoRA type (Settings/modelpicks.py): one click downloads every file the
    type needs into <dataset folder>/_models/ and sets the type's model files."""
    import dsflow
    import modelpicks as MP
    import hfdownload as HD
    import sd_script
    labels = dsflow.type_labels()
    used = dsflow.types_in_use()
    hid = sd_script.hidden_types() - set(used)
    order = used + [t for t in MP.PICKS if t not in used] + [t for t in labels if t not in used and t not in MP.PICKS]
    order = [t for t in order if t not in hid]
    with card():
        ui.label("Recommended models to train on").classes("font-semibold")
        st = HD.store_root()
        note("Per LoRA type, the models worth training a LoRA on: for photo LoRAs the picks of the photorealism guide "
             "(insiderllm.com, December 2026), else the type's own base model. Download and use fetches every file "
             "the type needs (checkpoint, or diffusion model + text encoder + VAE) into "
             + (f"`{st}`" if st else "the `_models` folder of your dataset folder") + ", so a reinstall never loses "
             "them, links them into your models folder for ComfyUI, and sets this type's model files: new launch "
             "scripts train on it. Your types (in your datasets) come first.")
        with ui.row().classes("w-full items-end gap-2"):
            key = ui.input("Civitai API key (for the models on Civitai)", password=True, password_toggle_button=True,
                           placeholder="saved (paste a new one to replace it)" if MP.civitai_key() else "") \
                .props("outlined dense").classes("w-96")
            kmsg = ui.label("").classes("ls-note")

            def save_key():
                if (key.value or "").strip():
                    kmsg.text = MP.save_civitai_key(key.value)
                    key.set_value("")
            ui.button("Save key", on_click=save_key).props("outline dense no-caps")
            ui.link("Get a key (civitai.com › Account settings › API keys)", "https://civitai.com/user/account",
                    new_tab=True)
        prog = ui.markdown("")
        box = ui.column().classes("w-full gap-1")

        def draw():
            box.clear()
            with box:
                for t in order:
                    ps = MP.picks(t)
                    if not ps:
                        continue
                    cur = MP.chosen(t)
                    with ui.expansion(f"{labels.get(t, t)}" + ("  · in your datasets" if t in used else "")
                                      + (f"  · trains on {next((p['name'] for p in ps if p['id'] == cur), '')}" if cur else ""),
                                      value=t in used[:2]).classes("w-full"):
                        for p in ps:
                            with ui.row().classes("w-full items-center gap-3 no-wrap"):
                                with ui.column().classes("grow min-w-0 gap-0"):
                                    ui.label(p["name"] + (f"  ({p['size']})" if p["size"] else "")).classes("font-semibold")
                                    ui.label(p["why"] + (f" Licence: {p['licence']}." if p["licence"] else "")) \
                                        .classes("ls-note")
                                if p["id"] == cur:
                                    ui.label("✓ in use").style("color:#3fb8a5;font-weight:600")
                                else:
                                    ui.button("Download and use", on_click=lambda t=t, i=p["id"]: go(t, i)) \
                                        .props("unelevated dense no-caps color=primary")

        def go(t, i):
            prog.content = MP.start(t, i)

        def tick():
            if MP.JOB["running"] or MP.JOB["line"]:
                line = f"**{MP.JOB['what']}**\n\n{MP.JOB['line']}"
                if prog.content != line:
                    prog.content = line
                if not MP.JOB["running"] and MP.JOB["line"]:
                    MP.JOB["line"] = ""
                    draw()
        with ui.row().classes("gap-2"):
            ui.button("Stop the download", on_click=HD.STOP.set).props("flat dense no-caps color=negative")
        draw()
        ui.timer(1.5, tick)


def panel_types(page):
    """LoRA types you use: untick the ones you never train, and they leave every list (dataset setup, model files,
    recommended models, test pictures, the health check). A type a dataset already uses stays there."""
    import dsflow
    import sd_script
    used = set(dsflow.types_in_use())
    hid = sd_script.hidden_types()
    note("Untick the types you never train: they leave the lists in dataset setup, Model files, the recommended models, "
         "the test-picture workflows and the health check. A type one of your datasets already uses stays wherever "
         "that dataset needs it, and keeps training.")
    boxes = {}
    with ui.element("div").classes("ls-types w-full"):
        for lab, k in sd_script.type_choices():
            extra = "  · used by a dataset" if k in used else ""
            boxes[k] = ui.checkbox(lab.replace("  [template]", "") + extra, value=k not in hid).props("dense")
    msg = ui.label("").classes("ls-note")

    def save():
        sd_script.set_hidden([k for k, b in boxes.items() if not b.value])
        n = sum(1 for b in boxes.values() if not b.value)
        msg.text = (f"✔ Saved: {n} type{'s' if n != 1 else ''} hidden. " if n else "✔ Saved: every type shown. ") + \
            "Lists you open from now on leave them out."
    with ui.row().classes("gap-2"):
        ui.button("Save", on_click=save).props("unelevated dense no-caps color=primary")
        ui.button("Show all", on_click=lambda: [setattr(b, "value", True) for b in boxes.values()]) \
            .props("flat dense no-caps")


def panel_models(page):
    picks_card()
    import sd_settings as SSET
    import sdgui as S
    import sd_settings
    import sd_script
    from widgets import stream
    HD = SSET._hd()
    import dsflow
    types = dict((v, lab) for lab, v in sd_script.shown_choices(keep=dsflow.types_in_use()))
    st = {"tkey": next(iter(types), ""), "flags": [], "slots": []}
    note(f"Model, VAE and text-encoder files for each LoRA type, saved in {Path(sd_settings.settings_path()).name}. Pick the type, "
         "then for every file type paste a folder (press Enter) and pick a file. New launch scripts use these files "
         "instead of the preset defaults.")
    with ui.row().classes("w-full items-end gap-3"):
        tsel = ui.select(types, value=st["tkey"], label="LoRA type", on_change=lambda e: load(e.value)) \
            .props("outlined dense").classes("w-72")
        rec = ui.checkbox("Also list files in subfolders (2 levels)", value=True, on_change=lambda: refresh_lists())
        ui.button("Refresh file lists", on_click=lambda: refresh_lists()).props("flat dense no-caps")
    info = ui.markdown("")
    slots_box = ui.column().classes("w-full gap-2")
    dl_md = ui.markdown("")
    msg = ui.markdown("")

    def gather(tkey, recursive):
        """Everything load() shows, read from disk (slow on big model folders: runs in a thread)."""
        saved = SSET.read_settings().get(tkey, {})
        kn = HD.known(tkey)
        rows = []
        for key, default in SSET.type_slots(tkey):
            path = saved.get(key) or default
            d = SSET._slot_dir(path, saved.get(key + ".dir"))
            opts = _file_opts(SSET.list_model_files(d, recursive), path)
            rows.append((key, path, d, opts, key in kn and HD.is_missing(path or "")))
        return saved, rows, SSET.settings_path().is_file()

    async def load(tkey):
        st["tkey"] = tkey
        st["slots"].clear()
        st["flags"] = []
        st["gen"] = st.get("gen", 0) + 1
        gen = st["gen"]
        slots_box.clear()
        if not tkey:
            return
        with slots_box:
            note("Reading the model folders …")
        saved, rows, have = await run.io_bound(gather, tkey, rec.value)
        if gen != st["gen"]:
            return                                       # another type was picked meanwhile
        slots_box.clear()
        with slots_box:
            for key, path, d, opts, missing in rows:
                lab = SSET.slot_label(key)
                with ui.row().classes("w-full items-end gap-2 no-wrap"):
                    din = ui.input(f"{lab}: folder", value=d).props("outlined dense").classes("w-80")
                    fsel = ui.select(opts, value=path or None, label=f"{lab}: file (--{key})", with_input=True,
                                     new_value_mode="add-unique").props("outlined dense").classes("grow")
                    b = ui.button("⬇ From Hugging Face").props("outline dense no-caps")
                    b.set_visibility(missing)
                slot = {"key": key, "dir": din, "file": fsel, "btn": b}
                din.on("keydown.enter", lambda _, s=slot: relist(s))
                din.on("blur", lambda _, s=slot: relist(s))
                b.on_click(lambda _, s=slot: download_one(s))
                st["slots"].append(slot)
                st["flags"].append(key)
        info.content = (f"Settings for this type are read from {SSET.settings_path()}." if saved else
                        "No saved settings for this type yet: showing the defaults from your preset. Save writes them"
                        + (" (the file is created)." if not have else "."))
        dl_all.set_visibility(sum(1 for s in st["slots"] if s["btn"].visible) >= 2)
        link_slot.options = {s["key"]: SSET.slot_label(s["key"]) for s in st["slots"]}
        link_slot.value = st["flags"][0] if st["flags"] else None
        link_slot.update()
        await suggest()

    async def relist(s):
        cur = _path(s["file"].value)
        files = await run.io_bound(SSET.list_model_files, s["dir"].value, rec.value)
        s["file"].options = _file_opts(files, cur)
        s["file"].update()

    async def refresh_lists():
        for s in list(st["slots"]):
            await relist(s)

    def set_slot(key, path):
        s = next((x for x in st["slots"] if x["key"] == key), None)
        if s is None or path is None:
            return
        p = Path(path)
        s["dir"].value = str(p.parent.parent if HD.GENERIC.match(p.name) else p.parent)
        s["file"].options = _file_opts([], str(p), s["file"].options)
        s["file"].value = str(p)
        s["file"].update()
        s["btn"].set_visibility(False)

    async def download_one(s):
        res = await stream(HD.fetch(st["tkey"], s["key"], slot_dir=s["dir"].value or ""),
                           lambda line: setattr(dl_md, "content", line))
        set_slot(s["key"], res)

    async def download_all():
        todo = HD.missing(st["tkey"])
        if not todo:
            dl_md.content = "✔ Every model file of this LoRA type is on this computer."
            return
        log, n = [], 0
        for key in todo:
            s = next((x for x in st["slots"] if x["key"] == key), None)
            last = {"t": ""}

            def show(line):
                last["t"] = line
                dl_md.content = "\n\n".join(log + [line])
            res = await stream(HD.fetch(st["tkey"], key, slot_dir=(s["dir"].value if s else "") or ""), show)
            if res is not None:
                n += 1
                set_slot(key, res)
            log.append(last["t"])
            if HD.STOP.is_set():
                break
        dl_md.content = "\n\n".join(log + [f"**{n} of {len(todo)} files downloaded.**"])

    def save():
        args = [s["dir"].value for s in st["slots"]] + [_path(s["file"].value) for s in st["slots"]]
        n = len(st["slots"])
        S.ST_N = max(S.ST_N, n)
        pad = S.ST_N - n
        dirs, files = args[:n] + [""] * pad, args[n:] + [""] * pad
        msg.content = SSET.st_save(st["tkey"], st["flags"] + [""] * pad, *dirs, *files)[0]
        raw.value = SSET.st_raw()
    with ui.row().classes("gap-2"):
        ui.button(f"Save to {Path(sd_settings.settings_path()).name}", on_click=save).props("unelevated no-caps color=primary")
        dl_all = ui.button("⬇ Download all missing files", on_click=download_all).props("outline no-caps")
        ui.button("Stop download", on_click=SSET.st_download_stop).props("flat no-caps color=negative")
    with ui.expansion("Download any file from Hugging Face (paste its link)").classes("w-full ls-card"):
        note("For a file that is not in the built-in list, or another version of it: open the file on huggingface.co and "
             "copy the link (…/blob/main/… or …/resolve/main/…). Your Hugging Face token is used, so gated repos work "
             "once you have accepted their licence. A file in several parts is fetched whole.")
        with ui.row().classes("w-full items-end gap-2"):
            link_slot = ui.select({}, label="For the slot").props("outlined dense").classes("w-56")
            link = ui.input("Hugging Face file link",
                            placeholder="https://huggingface.co/<owner>/<repo>/blob/main/<file>.safetensors") \
                .props("outlined dense").classes("grow")

            async def by_link():
                s = next((x for x in st["slots"] if x["key"] == link_slot.value), None)
                if not link_slot.value or not (link.value or "").strip():
                    dl_md.content = "Pick the slot and paste the link of the file first."
                    return
                res = await stream(HD.fetch(st["tkey"], link_slot.value, slot_dir=(s["dir"].value if s else "") or "",
                                            link=link.value), lambda line: setattr(dl_md, "content", line))
                set_slot(link_slot.value, res)
            ui.button("⬇ Download", on_click=by_link).props("unelevated dense no-caps color=primary")
    with ui.expansion("Suggestions: which files fit this LoRA type and base model", value=True).classes("w-full ls-card"):
        note("Every model file in the slot folders (and the models folder above them) is identified from its header: "
             "model family, text encoder / VAE kind, fp16 / fp8. The best match for each slot is marked ★. Apply "
             "suggestions fills the empty or unsuitable slots; nothing is saved until you press Save.")
        sug_md = ui.markdown("")
        sug = {"picks": {}}
        all_ = ui.checkbox("Also replace files that already fit")
        online_md = ui.markdown("")

        async def suggest():
            args = [s["dir"].value for s in st["slots"]] + [_path(s["file"].value) for s in st["slots"]]
            n = len(st["slots"])
            S.ST_N = max(S.ST_N, n)
            pad = S.ST_N - n
            gen = st.get("gen", 0)
            sug_md.content = "Reading the file headers …"
            md, picks = await run.io_bound(SSET.st_suggest, st["tkey"], st["flags"] + [""] * pad,
                                           *(args[:n] + [""] * pad), *(args[n:] + [""] * pad))
            if gen == st.get("gen", 0):
                sug_md.content, sug["picks"] = md, picks

        def apply():
            req = S.GUIDE.requirements_for(st["tkey"], SSET._type_base(st["tkey"])) if S.GUIDE else {}
            changed = []
            for s in st["slots"]:
                cur = os.path.expanduser(_path(s["file"].value).strip())
                new = (sug["picks"] or {}).get(s["key"])
                fits = bool(cur) and "/PATH/TO" not in cur and Path(cur).is_file() and S.GUIDE is not None \
                    and not S.GUIDE.problems(S.GUIDE.identify(cur), s["key"], req.get(s["key"], []))
                if new and (all_.value or not fits) and new != cur:
                    set_slot(s["key"], new)
                    changed.append(f"{SSET.slot_label(s['key'])}: {Path(new).name}")
            msg.content = ("Filled " + "; ".join(changed) + ". Press Save to keep them.") if changed else \
                "Nothing to change: the slots already hold fitting files."

        async def online():
            base = _path(st["slots"][0]["file"].value) if st["slots"] else ""
            online_md.content = "Asking Hugging Face and Civitai …"
            online_md.content = await run.io_bound(SSET.st_online, st["tkey"], base, lambda *a, **k: None)
        with ui.row().classes("gap-2"):
            ui.button("Apply suggestions", on_click=apply).props("outline dense no-caps")
            ui.button("Check again", on_click=suggest).props("flat dense no-caps")
            ui.button("Look up online (Hugging Face, Civitai)", on_click=online).props("flat dense no-caps")
    with ui.expansion("LoRA subtypes (for example Pony: its own model files and file tag)").classes("w-full ls-card"):
        note("A subtype trains exactly like its base type (same trainer, flags and recommended settings) but has its own "
             "model files and file tag. Saved as a section such as [pony] with base = sdxl, label and tag.")
        sub_md = ui.markdown(SSET.sub_list_md())
        with ui.row().classes("w-full items-end gap-2"):
            sname = ui.input("Name (e.g. Pony)").props("outlined dense")
            sbase = ui.select({"sdxl": "SDXL", "anima": "Anima"}, value="sdxl", label="Based on").props("outlined dense")
            stag = ui.input("File tag (empty = the name in capitals)").props("outlined dense")

            def add():
                r = SSET.sub_add(sname.value, sbase.value, stag.value)
                smsg.content, sub_md.content = r, SSET.sub_list_md()
                after_subs()
            ui.button("Add subtype", on_click=add).props("unelevated dense no-caps color=primary")
        with ui.row().classes("w-full items-end gap-2"):
            srm = ui.select(dict((v, lab) for lab, v in SSET.sub_choices()), label="Subtype to remove") \
                .props("outlined dense").classes("w-72")

            async def remove():
                if srm.value and await confirm(f"Remove the subtype {srm.value} from settings.txt?", "Remove"):
                    smsg.content = SSET.sub_remove(srm.value, True)
                    sub_md.content = SSET.sub_list_md()
                    after_subs()
            ui.button("Remove subtype", on_click=remove).props("flat dense no-caps color=negative")
        smsg = ui.markdown("")

        def after_subs():
            tsel.options = dict((v, lab) for lab, v in sd_script.shown_choices(keep=dsflow.types_in_use()))
            tsel.update()
            srm.options = dict((v, lab) for lab, v in SSET.sub_choices())
            srm.update()
    with ui.expansion(f"{Path(sd_settings.settings_path()).name} as it is on disk").classes("w-full ls-card"):
        raw = ui.textarea(value=SSET.st_raw()).props("readonly outlined rows=14 input-style='font-family:monospace'") \
            .classes("w-full")
    async def first():
        await load(st["tkey"])
    ui.timer(0, first, once=True)
