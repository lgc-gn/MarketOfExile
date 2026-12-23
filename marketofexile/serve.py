"""Serve the price page at http://localhost:8000 (refreshes the JSON first).

    python -m marketofexile.serve                 # export prices, then serve site/
    python -m marketofexile.serve --no-export     # serve the JSON already in site/data
    python -m marketofexile.serve --port 8080 --no-browser

The page is plain static files (site/index.html + site/data/*.json), so the same folder can
later be published to GitHub Pages as is. This server is only for local viewing.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import logging
import sys
import webbrowser
from pathlib import Path

from . import config, export

log = logging.getLogger("moe.serve")


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Always re-read the JSON so a fresh export shows up on reload.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        log.debug(fmt, *args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-export", action="store_true", help="don't rebuild site/data from prices.parquet")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--hours", type=int, default=export.DEFAULT_HOURS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    site = export.SITE_DIR
    if not args.no_export:
        rc = export.main(["--data-dir", str(args.data_dir), "--hours", str(args.hours)])
        if rc and not (site / "data" / "index.json").exists():
            return rc

    handler = functools.partial(Handler, directory=str(site))
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        url = f"http://localhost:{args.port}/" if args.host in ("127.0.0.1", "localhost") else f"http://{args.host}:{args.port}/"
        log.info("serving %s at %s (Ctrl+C to stop)", site, url)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
