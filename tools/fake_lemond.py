#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only · Copyright (C) 2026 L. G. H. Druidican · see LICENSE
"""A pretend Lemonade server (lemond) for tests: answers the endpoints llmlink and the programs use."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 13305
MODELS = {"user.Qwen2.5-VL-7B-abliterated": True}
LOADED = []
JOBS = {}
COUNT = [0]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        sys.stderr.write("fake-lemond " + (a[0] % a[1:]) + "\n")

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path.startswith("/v1/health"):
            return self._send(200, {"status": "ok", "version": "fake", "model_loaded": LOADED[-1] if LOADED else None,
                                    "all_models_loaded": [{"model_name": m} for m in LOADED]})
        if self.path.startswith("/v1/stats"):
            return self._send(200, {"request_count_total": COUNT[0], "live": {"active_requests": 0}})
        if self.path.startswith("/api/tags"):
            return self._send(200, {"models": [{"name": m + ":latest", "model": m + ":latest", "size": 6e9}
                                               for m in MODELS]})
        if self.path.startswith("/api/ps"):
            return self._send(200, {"models": [{"name": m + ":latest", "size_vram": 0} for m in LOADED]})
        if self.path.startswith("/v1/downloads"):
            for j in JOBS.values():
                if time.time() > j["t"]:
                    j.update(status="completed", complete=True, running=False)
                    MODELS[j["model_name"]] = True
            return self._send(200, list(JOBS.values()))
        self._send(404, {"error": "no"})

    def do_POST(self):
        d = self._body()
        p = self.path
        COUNT[0] += 1
        if p.startswith("/api/chat") or p.startswith("/api/generate"):
            m = d.get("model", "").removesuffix(":latest")
            if m not in MODELS:
                return self._send(404, {"error": f"model {m} not found"})
            if m not in LOADED:
                LOADED[:] = [m]
            imgs = bool(d.get("images")) or any(x.get("images") for x in d.get("messages") or [])
            txt = '{"ok": true}' if d.get("format") == "json" else f"answer from {m} images={imgs}"
            if p.startswith("/api/chat"):
                return self._send(200, {"model": m, "message": {"role": "assistant", "content": txt}, "done": True})
            return self._send(200, {"model": m, "response": txt, "done": True})
        if p.startswith("/api/show"):
            return self._send(200, {"capabilities": ["completion", "vision"]})
        if p.startswith("/v1/load"):
            LOADED[:] = [d["model_name"]]
            return self._send(200, {"status": "success", "model_name": d["model_name"]})
        if p.startswith("/v1/unload"):
            if d.get("model_name"):
                LOADED[:] = [m for m in LOADED if m != d["model_name"]]
            else:
                LOADED.clear()
            return self._send(200, {"status": "success"})
        if p.startswith("/v1/pull"):
            JOBS[d["model_name"]] = {"model_name": d["model_name"], "status": "downloading", "running": True,
                                     "total_download_size": 6e9, "cumulative_bytes_downloaded": 3e9, "t": time.time() + 3}
            return self._send(200, JOBS[d["model_name"]])
        if p.startswith("/v1/delete"):
            MODELS.pop(d.get("model_name"), None)
            return self._send(200, {"status": "success"})
        if p.startswith("/internal/shutdown"):
            self._send(200, {"status": "success"})
            threading.Thread(target=lambda: (time.sleep(0.1), srv.shutdown()), daemon=True).start()
            return
        self._send(404, {"error": "no"})


srv = ThreadingHTTPServer(("127.0.0.1", port), H)
srv.serve_forever()
