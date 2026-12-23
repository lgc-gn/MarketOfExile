"""Resumable fetcher for the PoE2 currency-exchange hourly summaries.

Walks next_change_id hour by hour, saves every raw response gzipped (one file per hour),
and keeps a resume pointer in data/fetch_state.json. The same command does the local
backfill and the hourly GitHub Actions run:

    python -m marketofexile.fetch                 # resume until caught up
    python -m marketofexile.fetch --max-hours 24  # stop after 24 new hours
    python -m marketofexile.fetch --start 1797537600
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import ssl
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .storage import atomic_write_bytes, raw_path, write_raw

log = logging.getLogger("moe.fetch")

RETRY_STATUSES = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    pass


@dataclass
class Response:
    change_id: int
    body: bytes
    data: dict
    not_published: bool = False

    @property
    def next_change_id(self) -> int:
        return int(self.data["next_change_id"])

    @property
    def markets(self) -> list:
        return self.data.get("markets") or []


def load_state(state_file: Path) -> dict:
    if state_file.exists():
        return json.loads(state_file.read_text())
    return {}


def save_state(state_file: Path, state: dict) -> None:
    atomic_write_bytes(state_file, (json.dumps(state, indent=2) + "\n").encode())


def _ssl_context() -> ssl.SSLContext:
    """Use certifi's CA bundle when installed; some Windows Pythons lack usable root certs."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL_CTX = _ssl_context()


def http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": config.USER_AGENT,
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
        return resp.read()


def fetch_hour(change_id: int, *, retries: int = 5, getter=http_get) -> Response:
    url = config.API_URL.format(change_id=change_id)
    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            body = getter(url)
            data = json.loads(body)
            if "next_change_id" not in data:
                raise FetchError(f"{change_id}: response has no next_change_id")
            return Response(change_id, body, data)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                # Verified Dec 19 2026: an hour that isn't published yet comes back as HTTP 404
                # with a JSON body {"next_change_id": <latest unpublished id>, "markets": []}.
                body = e.read() if e.fp else b""
                try:
                    data = json.loads(body)
                except json.JSONDecodeError:
                    data = {}
                if "next_change_id" in data:
                    return Response(change_id, body, data, not_published=True)
                raise FetchError(f"{change_id}: HTTP 404 without a change id") from e
            if e.code not in RETRY_STATUSES or attempt == retries:
                raise FetchError(f"{change_id}: HTTP {e.code}") from e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise FetchError(
                    f"{change_id}: TLS certificate check failed ({reason}). "
                    "Run `pip install certifi` and try again."
                ) from e
            if attempt == retries:
                raise FetchError(f"{change_id}: {type(e).__name__}: {e}") from e
            wait = delay
            err = f"{type(e).__name__}: {e}"
        wait += random.uniform(0, 1)
        log.warning("attempt %d for %d failed (%s), retrying in %.1fs", attempt, change_id, err, wait)
        time.sleep(wait)
        delay = min(delay * 2, 120)
    raise FetchError(f"{change_id}: gave up")  # unreachable


def fmt(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def run(
    *,
    start: int | None = None,
    max_hours: int | None = None,
    min_interval: float = 1.0,
    data_dir: Path | None = None,
    getter=http_get,
    sleep=time.sleep,
) -> int:
    """Fetch until caught up (or max_hours). Returns the number of hours saved."""
    data_dir = data_dir or config.DATA_DIR
    raw_dir = data_dir / "raw"
    state_file = data_dir / "fetch_state.json"

    state = load_state(state_file)
    change_id = start if start is not None else state.get("next_change_id", config.FIRST_CHANGE_ID)
    saved = 0
    last_request = 0.0

    while max_hours is None or saved < max_hours:
        wait = min_interval - (time.monotonic() - last_request)
        if wait > 0:
            sleep(wait)
        last_request = time.monotonic()

        resp = fetch_hour(change_id, getter=getter)
        nxt = resp.next_change_id

        if resp.not_published or nxt == change_id:
            # Caught up: this hour isn't published yet (404 echoing the id). Don't save it and
            # keep the pointer here. An hour appears shortly after it ends.
            log.info("caught up at %d (%s)", change_id, fmt(change_id))
            break

        path = raw_path(raw_dir, change_id)
        if not path.exists():
            write_raw(raw_dir, change_id, resp.body)
        saved += 1
        log.info("%d (%s): %d markets -> next %d", change_id, fmt(change_id), len(resp.markets), nxt)

        if nxt < change_id:
            raise FetchError(f"next_change_id went backwards: {change_id} -> {nxt}")

        change_id = nxt
        state = {
            "next_change_id": change_id,
            "last_saved_id": resp.change_id,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        save_state(state_file, state)  # pointer only advances after the raw file is on disk

    return saved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, help="change id to start from (ignores the saved pointer)")
    ap.add_argument("--max-hours", type=int, help="stop after saving this many hours")
    ap.add_argument("--interval", type=float, default=1.0, help="minimum seconds between requests")
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        n = run(start=args.start, max_hours=args.max_hours, min_interval=args.interval, data_dir=args.data_dir)
    except FetchError as e:
        log.error("%s (progress so far is saved; rerun to resume)", e)
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted; rerun to resume")
        return 130
    log.info("saved %d new hour(s)", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
