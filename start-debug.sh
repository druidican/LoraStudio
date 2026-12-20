#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
# LoRA Studio version 1.201226c
# Start LoRA Studio in debug mode: the same as ./start.sh, but everything is also written to a log file,
# userdata/logs/debug-<date>-<time>.log, with every error and its full traceback (also the errors the program catches
# and carries on after) and every browser page that connects or disconnects.
# Use it when something goes wrong and keeps going wrong; send the log file with the problem.
# Options are passed on to start.sh, e.g.  ./start-debug.sh --no-browser
# Close LoRA Studio first if it is already running (the port is in use otherwise).
cd "$(dirname "$0")" && cd "$(pwd -P)" || exit 1
mkdir -p userdata/logs
LOG="userdata/logs/debug-$(date +%Y%m%d-%H%M%S).log"
ls -1t userdata/logs/debug-*.log 2>/dev/null | tail -n +20 | xargs -r rm -f     # keep the newest 20 debug logs
echo "Debug mode: everything goes to $(pwd)/$LOG too"
{
    echo "== LoRA Studio debug start $(date '+%Y-%m-%d %H:%M:%S')"
    echo "== $(uname -srm) · $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")"
    echo "== version $(sed -n 's/^VERSION *= *"\(.*\)".*/\1/p' version.py)"
} > "$LOG"
export LS_DEBUG=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
./start.sh "$@" 2>&1 | tee -a "$LOG"
echo "LoRA Studio stopped. The log: $(pwd)/$LOG"
