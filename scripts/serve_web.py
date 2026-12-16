"""Serve the dashboard (web/) locally the way Netlify does.

    python scripts/serve_web.py            # http://127.0.0.1:8765, sample data at /?demo

Sport sections (/nba and anything under it) get index.html, as the rewrites in
netlify.toml do, and missing pages get 404.html.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
SPORTS = re.compile(r"^/(nba)(/.*)?$")       # keep in step with the redirects in netlify.toml


class Handler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        if SPORTS.match(path):
            self.path = "/index.html"
        elif not (WEB / path.lstrip("/")).exists():
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            body = (WEB / "404.html").read_bytes()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return None
        return super().send_head()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    handler = functools.partial(Handler, directory=str(WEB))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Dashboard on http://127.0.0.1:{args.port} (sample data: /?demo)")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
