# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""The troubleshooting zip of a run that LoRA Studio stopped for NaN: everything needed to find out why, in one file.

make(run) -> path of <dataset>/nan_reports/<run log>.zip (userdata/reports/nan_<run log>.zip when the dataset is not
found) with
  README.txt        what is in it
  report.md         the normal Report for Claude (program, machine, the run, its launch script, the end of the log)
  run.log           the whole run log (progress bars thinned out)
  launch_script.sh  the script as it ran (the copy kept with the log when there is one)
  nan_steps.txt     the steps where the loss went NaN, with the learning rate and the loss around them
  tensorboard/      the run's TensorBoard files
  packages.txt      the trainer venv's packages (pip freeze) and PyTorch / ROCm / GPU as PyTorch sees them
  sd-scripts.txt    the trainers' versions (git commit, changed files)
  gpu.txt           amd-smi / rocm-smi / nvidia-smi
  kernel.txt        the kernel's GPU messages since the run started (when the system lets us read them)
  dataset.txt       the dataset: per picture its size and caption length, and problems (no pictures, no captions)
Every text goes through report.redact (tokens removed, the home folder shown as ~). The newest 10 zips of a folder are
kept. Training/nanlearn.py then asks Claude why and writes <run log>.claude.md next to the zip.
"""
from __future__ import annotations
__version__ = "1.211226"  # LoRA Studio version, see version.py

import math
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import report

OUT_DIR = report.OUT_DIR
KEEP = 10
MAX_LOG = 30_000_000            # bytes of the run log read (the progress bars make logs long)


def shown(p: Path) -> str:
    return report.redact(str(p))


def _sg():
    return sys.modules.get("sdgui")


def _run(cmd, timeout=60, cwd=None) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr.strip() else "")
        return f"$ {' '.join(str(c) for c in cmd)}  (exit {r.returncode})\n{out.strip()}\n"
    except FileNotFoundError:
        return f"$ {' '.join(str(c) for c in cmd)}: not installed\n"
    except Exception as e:                              # noqa: BLE001
        return f"$ {' '.join(str(c) for c in cmd)}: {e}\n"


def clean_log(path: Path) -> str:
    """The run log without colour codes, with each progress bar only when its percentage changes."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - MAX_LOG))
            raw = fh.read().decode("utf-8", "replace")
    except (OSError, TypeError):
        return ""
    raw = report.ANSI_RE.sub("", raw).replace("\r", "\n")
    out, last = [], None
    for line in raw.splitlines():
        m = re.match(r"^\s*steps:\s*(\d+)%", line)
        if m:
            if m.group(1) == last:
                continue
            last = m.group(1)
        if line.strip():
            out.append(line)
    return "\n".join(out) + "\n"


def tb_files(run) -> list[Path]:
    import sdloss
    return sdloss.run_tb_files(run)


def nan_steps(files: list[Path]) -> str:
    import lora_library as LL
    sc: dict = {}
    for f in files:
        for tag, pts in LL.read_tb_scalars(f).items():
            sc.setdefault(tag, []).extend(pts)
    if not sc:
        return "No TensorBoard values were found for this run (no --logging_dir, or nothing written yet).\n"
    cur = sorted(sc.get("loss/current") or sc.get("loss/average") or [])
    lr = {s: v for s, v in sorted(next((sc[t] for t in sc if t.startswith("lr/unet")), next((sc[t] for t in sc if t.startswith("lr")), [])))}
    bad = [s for s, v in cur if not math.isfinite(v)]
    lines = [f"Steps logged: {len(cur)} (last {cur[-1][0] if cur else '-'}). NaN/inf at {len(bad)} step(s): "
             + ", ".join(str(s) for s in bad[:200]) + (" …" if len(bad) > 200 else ""), ""]
    by = dict(cur)
    for s in bad[:20]:
        around = [(t, by[t]) for t in range(s - 3, s + 4) if t in by]
        lines.append(f"step {s}: lr {lr.get(s, float('nan')):.3g} · loss around it: "
                     + ", ".join(f"{t}={v:.4g}" for t, v in around))
    lines += ["", "Tags in the log: " + ", ".join(sorted(sc))]
    return "\n".join(lines) + "\n"


def trainer_python() -> Path:
    sg = _sg()
    try:
        p = sg.sd_root() / "venv" / "bin" / "python"
        if p.exists():
            return p
    except Exception:                                   # noqa: BLE001
        pass
    import updater
    return updater.venv_python()


def packages() -> str:
    py = trainer_python()
    torch_info = ("import torch,platform;print('python',platform.python_version());print('torch',torch.__version__);"
                  "print('hip',getattr(torch.version,'hip',None),'cuda',torch.version.cuda);"
                  "print('gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
    return (f"Trainer Python: {py}\n\n" + _run([str(py), "-c", torch_info], timeout=120) + "\n"
            + _run([str(py), "-m", "pip", "freeze"], timeout=120))


def trainers() -> str:
    sg = _sg()
    out = []
    roots = []
    try:
        roots.append(("sd-scripts", sg.sd_root()))
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import updater
        roots += [r for r in updater.repos() if r[0] != "sd-scripts"]
    except Exception:                                   # noqa: BLE001
        pass
    for name, root in roots:
        if not root or not Path(root).is_dir():
            continue
        out.append(f"== {name}: {root}")
        out.append(_run(["git", "log", "-3", "--format=%h %ad %s", "--date=short"], cwd=root))
        out.append(_run(["git", "status", "--short"], cwd=root))
    return "\n".join(out) or "No trainer folder found.\n"


def gpu() -> str:
    return (_run(["amd-smi", "version"]) + "\n" + _run(["amd-smi", "static"], timeout=90) + "\n"
            + _run(["amd-smi", "metric"], timeout=90) + "\n" + _run(["rocm-smi", "--showproductname"]) + "\n"
            + _run(["nvidia-smi"]))


def kernel(run) -> str:
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((run.started or time.time()) - 60))
    txt = _run(["journalctl", "-k", "--no-pager", "--since", since], timeout=60)
    keep = [l for l in txt.splitlines() if l.startswith("$") or re.search(r"amdgpu|drm|gpu|hsa|kfd|nvidia|oom|segfault", l, re.I)]
    return "\n".join(keep[-400:]) + "\n"


def dataset(run) -> str:
    try:
        import training_ui as T
        import sd_script
        info = T.script_info(run.script)
        st = sd_script.dataset_stats(info["dataset"])
    except Exception as e:                              # noqa: BLE001
        return f"The dataset could not be read: {e}\n"
    from PIL import Image
    lines = [f"Dataset {info['dataset']} · type {info.get('type') or info.get('tkey')} · output {info.get('out_name')}"]
    ext = "".join(re.findall(r'--caption_extension[ =]+"?([^"\s]+)', info.get("text") or "")[-1:]) or ".txt"
    for row in st["rows"]:
        folder = Path(row["folder"])
        lines += ["", f"== {folder.name}: {row['n']} pictures, {row['captioned']} captions (extension {ext})"]
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                continue
            try:
                with Image.open(p) as im:
                    size = f"{im.width}x{im.height} {im.mode}"
            except Exception as e:                      # noqa: BLE001
                size = f"UNREADABLE ({e.__class__.__name__})"
            cap = p.parent / (p.stem + ext)
            try:
                words = len(cap.read_text(encoding="utf-8", errors="replace").replace(",", " ").split())
                cw = f"caption {words} words" + (" (EMPTY)" if words == 0 else "")
            except OSError:
                cw = "NO CAPTION"
            lines.append(f"{p.name}: {size}, {p.stat().st_size // 1024} KB, {cw}")
    return "\n".join(lines) + "\n"


def where(run) -> tuple[Path, str]:
    """(folder for the zip, the dataset's name): <dataset>/nan_reports, else userdata/reports."""
    try:
        import training_ui as T
        import dsflow
        name = T.script_info(run.script)["dataset"]
        root = dsflow.root(name)
        if root and Path(root).is_dir():
            return Path(root) / "nan_reports", name
    except Exception:                                   # noqa: BLE001
        pass
    return OUT_DIR, ""


def make(run) -> Path:
    sg = _sg()
    logname = Path(run.logfile).name if run.logfile else ""
    out, _ = where(run)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(logname).stem or time.strftime('%Y%m%d_%H%M%S')
    path = out / (f"{stem}.zip" if out != OUT_DIR else f"nan_{stem}.zip")
    files = tb_files(run)
    parts: dict[str, str] = {}
    note = (f"LoRA Studio stopped this run by itself: {run.nan_stop}. Please find out why the loss goes NaN "
            "(the files in this zip were collected right after the stop).")
    for name, fn in (("report.md", lambda: report.make(logname, note)[1]),
                     ("run.log", lambda: clean_log(run.logfile)),
                     ("nan_steps.txt", lambda: nan_steps(files)),
                     ("packages.txt", packages), ("sd-scripts.txt", trainers), ("gpu.txt", gpu),
                     ("kernel.txt", lambda: kernel(run)), ("dataset.txt", lambda: dataset(run))):
        try:
            parts[name] = fn()
        except Exception as e:                          # noqa: BLE001
            parts[name] = f"Could not be collected: {e}\n"
    script = ""
    for cand in ((sg.LOG_DIR / (Path(logname).stem + ".sh")) if sg and logname else None, run.script):
        if cand and Path(cand).is_file():
            script = Path(cand).read_text(encoding="utf-8", errors="replace")
            break
    parts["launch_script.sh"] = script or "(not found)\n"
    readme = (__doc__ or "").split("make(run)")[0].strip() + "\n\nWhat is in this zip:\n" + \
        "\n".join(l for l in (__doc__ or "").splitlines() if l.startswith("  ")) + "\n"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", readme)
        for name, text in parts.items():
            z.writestr(name, report.redact(text))
        for f in files:
            z.write(f, f"tensorboard/{f.name}")
    for old in sorted(out.glob("*.zip"), key=lambda p: p.stat().st_mtime)[:-KEEP]:
        old.unlink(missing_ok=True)
        old.with_suffix(".claude.md").unlink(missing_ok=True)
    return path
