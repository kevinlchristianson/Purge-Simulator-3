"""
Local web server for the standalone app.

Serves the single-page UI and a small JSON API over the Workspace and the
Assistant. Standard library only. It binds to 127.0.0.1, checks the Host header
(no DNS rebinding) and requires a per-launch token on every API call, so other
web pages open in the same browser can't drive the simulator or spend the
user's Claude API credit.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

from .. import branding
from . import paths, settings
from ..data.elevation import DEFAULT_SPACING_FT
from .assistant import Assistant
from .importers import ElevationConfirmNeeded
from .workspace import InputError, Workspace, inputs_summary, results_series, results_summary

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
PLAY_FRAMES = 240     # Pipeline profile / Map slider positions, evenly spaced in elapsed time
STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".png": "image/png", ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8"}

_META_FIELDS = ("name", "client", "pipeline", "details", "notes")


def _meta_args(d: dict) -> dict:
    """The scenario name/filing/notes fields present in a request body, as strings."""
    out = {}
    for k in _META_FIELDS:
        if d.get(k) is not None:
            if not isinstance(d[k], str):
                raise InputError(f"{k} must be text")
            out[k] = d[k]
    return out


class App:
    def __init__(self, assistant_client_factory=None):
        self.ws = Workspace()
        self.assistant = Assistant(self.ws, client_factory=assistant_client_factory)
        self.token = secrets.token_urlsafe(24)
        self.httpd: Optional[ThreadingHTTPServer] = None

    # ---- API dispatch -----------------------------------------------------------

    def handle(self, method: str, path: str, query: dict, body: bytes) -> Tuple[int, object]:
        ws, asst = self.ws, self.assistant
        q = {k: v[0] for k, v in query.items()}

        def j() -> dict:
            if not body:
                return {}
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise InputError("expected a JSON object")
            return data

        route = (method, path)
        if route == ("GET", "/api/state"):
            return 200, {**ws.state(), "assistant_busy": asst.busy,
                         "assistant_entries": len(asst.transcript)}
        if route == ("GET", "/api/scenarios"):
            return 200, {"scenarios": ws.list_scenarios(),
                         "hidden": len(settings.hidden_scenarios()),
                         "user_dir": paths.user_scenarios_dir()}
        if route == ("POST", "/api/scenario/delete"):
            return 200, ws.delete_scenario(j().get("id", ""))
        if route == ("POST", "/api/scenario/restore_hidden"):
            return 200, ws.restore_hidden_scenarios()
        if route == ("POST", "/api/scenario/load"):
            return 200, ws.load(j().get("id", ""))
        if route == ("GET", "/api/scenario"):
            return 200, inputs_summary(ws.require())
        if route == ("POST", "/api/scenario/update"):
            return 200, {"changed": ws.update_inputs(j().get("changes") or {})}
        if route == ("POST", "/api/scenario/meta"):
            ws.update_meta(**_meta_args(j()))
            return 200, {"ok": True}
        if route == ("POST", "/api/scenario/save"):
            d = j()
            return 200, ws.save_as(overwrite=bool(d.get("overwrite")), **{"name": "", **_meta_args(d)})
        if route == ("POST", "/api/scenario/save_current"):
            d = j()
            return 200, ws.save(overwrite=bool(d.get("overwrite")), **_meta_args(d))
        if route == ("POST", "/api/scenario/import"):
            return self._import(q, body)
        if route == ("POST", "/api/import/stage"):
            return self._stage_import(q, body)
        if route == ("POST", "/api/import/plan"):
            d = j()
            return 200, ws.plan_import(d.get("token", ""), d.get("choices") or {})
        if route == ("POST", "/api/import/cancel"):
            return 200, ws.cancel_import(j().get("token", ""))
        if route == ("POST", "/api/import/create"):
            d = j()
            fetch = d.get("fetch_elevation")
            try:
                return 200, ws.new_from_setup(d.get("token", ""), d.get("choices") or {}, d.get("name", ""),
                                              fetch_elevation=None if fetch is None else bool(fetch),
                                              spacing_ft=float(d.get("spacing_ft") or DEFAULT_SPACING_FT),
                                              client=d.get("client", ""), pipeline=d.get("pipeline", ""))
            except ElevationConfirmNeeded as e:
                return 409, {"error": str(e), "needs_elevation_confirm": True,
                             "points": e.points, "length_mi": round(e.length_mi, 2)}
        if route == ("GET", "/api/intake"):
            return 200, ws.intake_view()
        if route == ("POST", "/api/intake"):
            return 200, ws.apply_intake(j().get("answers") or {})
        if route == ("GET", "/api/precheck"):
            return 200, ws.precheck()
        if route == ("GET", "/api/elevation"):
            return 200, ws.elevation_view(max_points=int(q.get("max_points", 800)))
        if route == ("POST", "/api/elevation/fetch"):
            d = j()
            return 200, ws.fetch_elevation(float(d.get("spacing_ft") or DEFAULT_SPACING_FT),
                                           bool(d.get("reverse")))
        if route == ("GET", "/api/map"):
            return 200, ws.map_view()
        if route == ("POST", "/api/route/import"):
            return self._upload(q, body, lambda tmp: ws.attach_route(tmp, q.get("direction") or "auto"))
        if route == ("POST", "/api/run"):
            ws.start_run()
            return 200, {"ok": True}
        if route == ("POST", "/api/rate_plan"):
            ws.start_rate_plan(int(j().get("max_steps") or 4))
            return 200, {"ok": True}
        if route == ("POST", "/api/rate_plan/apply"):
            return 200, {"changed": ws.apply_rate_schedule()}
        if route == ("GET", "/api/results"):
            res = ws.require_results()
            return 200, {"summary": results_summary(res), "series": results_series(res),
                         "play_steps": res.time_frame_indices(PLAY_FRAMES)}
        if route == ("GET", "/api/results/table"):
            return 200, ws.purge_table_view()
        if route == ("GET", "/api/results/profile"):
            return 200, ws.profile_at(int(q.get("step", 0)))
        if route == ("POST", "/api/export"):
            b = j()
            out = ws.export(b.get("kind", ""), include_notes=bool(b.get("include_notes")),
                            include_gif=bool(b.get("include_gif", True)),
                            include_features=bool(b.get("include_features")))
            return 200, {"path": out, "url": f"/api/download?path={quote(out)}&token={self.token}"}
        if route == ("GET", "/api/guide"):
            with open(paths.guide_path(), "r", encoding="utf-8") as f:
                return 200, {"markdown": f.read()}
        if route == ("GET", "/api/settings"):
            return 200, settings.public_view()
        if route == ("POST", "/api/settings"):
            d = j()
            try:
                return 200, settings.update(d.get("api_key"), d.get("model"), bool(d.get("clear_key")),
                                            d.get("elevation_ask_first"), d.get("brand"))
            except ValueError as e:
                raise InputError(str(e))
        if route == ("POST", "/api/brand/logo"):
            try:
                branding.save_logo(q.get("filename", ""), body)
            except ValueError as e:
                raise InputError(str(e))
            return 200, settings.public_view()
        if route == ("POST", "/api/brand/logo/remove"):
            branding.remove_logo()
            return 200, settings.public_view()
        if route == ("GET", "/api/chat"):
            return 200, asst.view()
        if route == ("POST", "/api/chat"):
            asst.send(j().get("message", ""))
            return 200, asst.view()
        if route == ("POST", "/api/chat/reset"):
            asst.reset()
            return 200, asst.view()
        if route == ("POST", "/api/shutdown"):
            threading.Thread(target=self.shutdown, daemon=True).start()
            return 200, {"ok": True}
        return 404, {"error": f"no route {method} {path}"}

    def _upload(self, q: dict, body: bytes, use) -> Tuple[int, object]:
        """Write an uploaded file to a temp folder under its own name, hand it to use(path)."""
        filename = os.path.basename(q.get("filename", "upload")) or "upload"
        if not body:
            raise InputError("no file received")
        tmp_dir = tempfile.mkdtemp(prefix="purge_upload_")
        tmp = os.path.join(tmp_dir, filename)
        with open(tmp, "wb") as f:
            f.write(body)
        try:
            return 200, use(tmp)
        finally:
            try:
                os.remove(tmp)
                os.rmdir(tmp_dir)
            except OSError:
                pass

    def _split_files(self, q: dict, body: bytes, tmp_dir: str):
        """Several files go in one body, back to back, with ?sizes=n1,n2,... and
        ?filenames=a|b|...; one file with ?filename=. Writes each to tmp_dir; returns
        (paths, names)."""
        if not body:
            raise InputError("no file received")
        if q.get("sizes"):
            try:
                sizes = [int(n) for n in q["sizes"].split(",")]
            except ValueError:
                raise InputError("bad sizes")
            names = [os.path.basename(n) for n in (q.get("filenames") or "").split("|")]
            if len(names) != len(sizes) or sum(sizes) != len(body) or min(sizes) <= 0 or len(sizes) > 20:
                raise InputError("the uploaded files don't match their sizes")
        else:
            names, sizes = [os.path.basename(q.get("filename", "upload"))], [len(body)]
        paths, at = [], 0
        for i, (filename, n) in enumerate(zip(names, sizes)):
            filename = filename or "upload"
            if not os.path.splitext(filename)[1]:
                filename += ".dat"
            sub = os.path.join(tmp_dir, str(i))   # same name twice can't collide
            os.mkdir(sub)
            tmp = os.path.join(sub, filename)
            with open(tmp, "wb") as f:
                f.write(body[at:at + n])
            at += n
            paths.append(tmp)
        return paths, names

    def _import(self, q: dict, body: bytes) -> Tuple[int, object]:
        """?fetch_elevation=1 confirms a USGS lookup the user was asked about (409 below).
        The first file is the main one; the rest are read with it, KMZ/KML only."""
        kind = q.get("kind", "") or "auto"
        fetch = {"1": True, "0": False}.get(q.get("fetch_elevation", ""))
        tmp_dir = tempfile.mkdtemp(prefix="purge_import_")
        try:
            paths, names = self._split_files(q, body, tmp_dir)
            return 200, self.ws.new_from_import(paths[0], kind, q.get("name") or os.path.splitext(names[0])[0],
                                                fetch_elevation=fetch,
                                                spacing_ft=float(q.get("spacing_ft") or DEFAULT_SPACING_FT),
                                                extra_paths=paths[1:])
        except ElevationConfirmNeeded as e:
            return 409, {"error": str(e), "needs_elevation_confirm": True,
                         "points": e.points, "length_mi": round(e.length_mi, 2)}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _stage_import(self, q: dict, body: bytes) -> Tuple[int, object]:
        """KMZ / KML files for the import setup page; they are read here and kept in memory."""
        tmp_dir = tempfile.mkdtemp(prefix="purge_stage_")
        try:
            paths, names = self._split_files(q, body, tmp_dir)
            return 200, self.ws.stage_import(paths, names)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def static_path(self, rel: str) -> Optional[str]:
        root = os.path.realpath(paths.static_dir())
        p = os.path.realpath(os.path.join(root, unquote(rel or "")))
        return p if p.startswith(root + os.sep) and os.path.isfile(p) else None

    def download_path(self, raw: str) -> Optional[str]:
        """Only files under the outputs folder can be downloaded."""
        root = os.path.realpath(paths.outputs_dir())
        p = os.path.realpath(raw or "")
        return p if p.startswith(root + os.sep) and os.path.isfile(p) else None

    def scenario_file(self, scenario_id: str) -> Optional[str]:
        """A library scenario's JSON file, as saved on disk (bundled or the user's own)."""
        try:
            p = self.ws.scenario_path(scenario_id)
        except InputError:
            return None
        return p if p.lower().endswith(".json") else None

    # ---- serving ---------------------------------------------------------------------

    def serve(self, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
        app = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "PurgeSimulator"

            def log_message(self, fmt, *args):   # keep the console quiet
                pass

            def _host_ok(self) -> bool:
                h = (self.headers.get("Host") or "").lower()
                port_s = str(self.server.server_address[1])
                return h in (f"127.0.0.1:{port_s}", f"localhost:{port_s}")

            def _send(self, code: int, payload: object, ctype="application/json") -> None:
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)

            def _dispatch(self, method: str) -> None:
                if not self._host_ok():
                    return self._send(403, {"error": "bad host"})
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if url.path in ("/", "/index.html"):
                    return self._index()
                if url.path.startswith("/static/") and method == "GET":
                    return self._static(url.path[len("/static/"):])
                if not url.path.startswith("/api/"):
                    return self._send(404, {"error": "not found"})
                token = self.headers.get("X-App-Token") or query.get("token", [""])[0]
                if not secrets.compare_digest(token, app.token):
                    return self._send(403, {"error": "missing or bad app token"})
                if url.path == "/api/download" and method == "GET":
                    return self._download(app.download_path(query.get("path", [""])[0]))
                if url.path == "/api/scenario/download" and method == "GET":
                    return self._download(app.scenario_file(query.get("id", [""])[0]))
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_UPLOAD_BYTES:
                    return self._send(413, {"error": "file too large"})
                body = self.rfile.read(length) if length else b""
                try:
                    code, payload = app.handle(method, url.path, query, body)
                except InputError as e:
                    code, payload = 400, {"error": str(e)}
                except (ValueError, KeyError) as e:
                    code, payload = 400, {"error": f"{type(e).__name__}: {e}"}
                except Exception as e:
                    traceback.print_exc()
                    code, payload = 500, {"error": f"{type(e).__name__}: {e}"}
                self._send(code, payload)

            def _index(self) -> None:
                with open(os.path.join(paths.static_dir(), "index.html"), "rb") as f:
                    html = f.read().replace(b"__APP_TOKEN__", app.token.encode())
                self._send(200, html, "text/html; charset=utf-8")

            def _static(self, rel: str) -> None:
                """Bundled UI assets (the vendored map library). Nothing outside static/."""
                p = app.static_path(rel)
                if not p:
                    return self._send(404, {"error": "not found"})
                with open(p, "rb") as f:
                    data = f.read()
                ext = os.path.splitext(p)[1].lower()
                self._send(200, data, STATIC_TYPES.get(ext, "application/octet-stream"))

            def _download(self, p: Optional[str]) -> None:
                if not p:
                    return self._send(404, {"error": "file not found"})
                with open(p, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(p).replace(chr(34), "")}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._dispatch("GET")

            def do_POST(self):
                self._dispatch("POST")

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        return self.httpd

    @property
    def url(self) -> str:
        assert self.httpd is not None
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/"

    def shutdown(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
