"""Loopback preview: expose only the two generated page entry points."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path not in ["/", "/index.html", "/fragment.html"]:
            self.send_error(404)
            return
        page = (ROOT / ("fragment.html" if path == "/fragment.html" else "index.html")).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print("Preview: http://127.0.0.1:%d/" % server.server_port, flush=True)
    server.serve_forever()
