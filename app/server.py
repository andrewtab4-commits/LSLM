"""Local web app: chat UI + small JSON API. Python standard library only.

API
  GET  /api/status                      model + packs
  POST /api/chat                        {history, message} -> text/event-stream of events
  POST /api/packs/<id>                  {enabled}
  POST /api/packs/new                   {name, description} -> empty pack
  DELETE /api/packs/<id>
  GET  /api/packs/<id>/export           pack as .zip
  POST /api/upload?file=..&pack=..&name=..   raw file body -> background import job
  GET  /api/jobs
  POST /api/web                         {enabled?, key?, clear_key?} -> web search status (never the key)
"""
import datetime
import json
import os
import re
import threading
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.ingest import export_pack_zip, kind_of
from app.packs import PackWriter

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_UPLOAD = 64 * 2**30


def make_handler(agent, packs, llm, model_name, jobs, on_quit=None, web=None):
    lock = threading.Lock()  # one answer at a time: the model is a single local process
    uploads = os.path.join(packs.root, "_uploads")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _route(self):
            u = urllib.parse.urlparse(self.path)
            return u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}

        def do_GET(self):
            path, q = self._route()
            if path in ("/", "/index.html"):
                with open(os.path.join(WEB, "index.html"), "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/favicon.png":
                with open(os.path.join(ROOT, "assets", "lslm.png"), "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._json({"app": "LSLM", "model": model_name, "model_ready": llm.alive(), "packs": packs.list(),
                            "web": web.status() if web else None})
            elif path == "/api/jobs":
                self._json(jobs.list())
            elif m := re.fullmatch(r"/api/packs/([\w\-]+)/export", path):
                p = packs.packs.get(m.group(1))
                if not p:
                    return self._json({"error": "unknown pack"}, 404)
                tmp = os.path.join(uploads, f"export-{uuid.uuid4().hex}.zip")
                os.makedirs(uploads, exist_ok=True)
                try:
                    with open(tmp, "wb") as f:
                        export_pack_zip(p.folder, f)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{p.id}.lslm.zip"')
                    self.send_header("Content-Length", str(os.path.getsize(tmp)))
                    self.end_headers()
                    with open(tmp, "rb") as f:
                        while chunk := f.read(1 << 20):
                            self.wfile.write(chunk)
                finally:
                    os.remove(tmp)
            else:
                self._json({"error": "not found"}, 404)

        def do_DELETE(self):
            path, _ = self._route()
            m = re.fullmatch(r"/api/packs/([\w\-]+)", path)
            if not m:
                return self._json({"error": "not found"}, 404)
            try:
                packs.delete(m.group(1))
                self._json(packs.list())
            except KeyError:
                self._json({"error": "unknown pack"}, 404)

        def do_POST(self):
            path, q = self._route()
            if path == "/api/packs/new":
                req = self._body()
                name = (req.get("name") or "").strip() or "My documents"
                pid = packs.new_id(name)
                PackWriter(os.path.join(packs.root, pid), {
                    "id": pid, "name": name, "description": req.get("description") or "",
                    "license": "your own files", "source": "uploads",
                    "created": datetime.date.today().isoformat()}).close()
                packs.refresh(pid)
                self._json({"id": pid, "packs": packs.list()})
            elif path == "/api/upload":
                self._upload(q)
            elif m := re.fullmatch(r"/api/packs/([\w\-]+)", path):
                try:
                    packs.set_enabled(m.group(1), bool(self._body().get("enabled")))
                    self._json(packs.list())
                except KeyError:
                    self._json({"error": "unknown pack"}, 404)
            elif path == "/api/chat":
                self._chat()
            elif path == "/api/web":
                # JSON only, like /api/quit: another website cannot change this without the browser asking first
                if not web or not (self.headers.get("Content-Type") or "").startswith("application/json"):
                    return self._json({"error": "not allowed"}, 403)
                req = self._body()
                change = {}
                if "enabled" in req:
                    change["web_enabled"] = bool(req["enabled"])
                if (req.get("key") or "").strip():
                    change["tavily_key"], change["web_enabled"] = req["key"].strip(), True
                if req.get("clear_key"):
                    change["tavily_key"] = None
                web.settings.update(**change)
                self._json(web.status())
            elif path == "/api/quit":
                # JSON only: a browser cannot send that from another site without asking first (CORS)
                if not (self.headers.get("Content-Type") or "").startswith("application/json") or not on_quit:
                    return self._json({"error": "not allowed"}, 403)
                self._json({"ok": True})
                threading.Thread(target=on_quit, daemon=True).start()
            else:
                self._json({"error": "not found"}, 404)

        def _upload(self, q):
            filename = os.path.basename(q.get("file", "")).strip()
            n = int(self.headers.get("Content-Length") or 0)
            if not filename or not kind_of(filename):
                self.rfile.read(n)
                return self._json({"error": "This file type is not supported. Use txt, md, html, pdf, docx, "
                                            "csv, json, a Wikipedia dump (.xml.bz2) or a pack (.zip)."}, 400)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json({"error": "empty or too large"}, 400)
            pack_id = q.get("pack") or None
            if pack_id and pack_id not in packs.packs:
                self.rfile.read(n)
                return self._json({"error": "unknown pack"}, 404)
            os.makedirs(uploads, exist_ok=True)
            safe = re.sub(r"[^\w.\-]+", "_", filename)
            dest = os.path.join(uploads, f"{uuid.uuid4().hex[:8]}-{safe}")
            left = n
            with open(dest, "wb") as f:  # stream to disk: big dumps never sit in memory
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                os.remove(dest)
                return self._json({"error": "upload interrupted"}, 400)
            jid = jobs.start(dest, filename, pack_id=pack_id, pack_name=q.get("name") or None)
            self._json({"job": jid})

        def _chat(self):
            req = self._body()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send(ev):
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()

            with lock:
                try:
                    for ev in agent.run(req.get("history", []), req.get("message", "")):
                        send(ev)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the user pressed Stop
                except Exception as e:  # show the problem in the chat instead of hanging
                    traceback.print_exc()
                    try:
                        send({"type": "error", "message": str(e)})
                    except OSError:
                        pass

    return Handler


def serve(agent, packs, llm, model_name, jobs, port=8765, web=None):
    """Bind the page's port. The "Quit LSLM" button stops serve_forever (and with it the app)."""
    holder = []
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(agent, packs, llm, model_name, jobs,
                                                                  on_quit=lambda: holder[0].shutdown(), web=web))
    holder.append(httpd)
    httpd.daemon_threads = True
    return httpd
