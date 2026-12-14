"""Privacy-respecting, server-side usage analytics for the dashboard.

Records lightweight events when plots are viewed or downloaded so we can report
which visualisations are actually used, per version and format. Deliberately
minimal and privacy-preserving:

* No cookies, no client-side trackers, no third-party services.
* No IP addresses, user agents, sessions, or any personal data is stored.
* Only: a timestamp, the UTC day, the event kind, and the (plot, version,
  format, route) that was requested.

The plot, version and format come from the request, so they are checked before
they are stored and again before ``/api/usage`` returns them (#278): only known
formats, ``YYYY-MM-DD`` versions and plain identifiers are kept or listed by
name. A format or name that fails is stored as ``invalid`` and a version that
fails is dropped; neither is ever echoed back.

Events are written to a small SQLite database (rollback-journal mode, short-lived
connections) so it tolerates the multi-worker gunicorn deployment. Not WAL: in
production the file lives on GlusterFS, and WAL's shared-memory index (the -shm
file) is not safe on a network filesystem; it corrupted the database in 2026-08
(#159). Writes never raise into the
request path — analytics failures are logged and swallowed. The whole feature is
gated behind ``Config.ENABLE_USAGE_ANALYTICS``.

Author:
    Marvin Martens
"""
from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import time
from datetime import date

from config import Config

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_initialized = False

VALID_EVENTS = ("page", "download")

# The formats the /download routes serve, in the order a multi-format value is
# stored, so each choice of formats is one key ("csv,png,svg", "png,svg", ...).
KNOWN_FORMATS = ("csv", "png", "svg")
# Stored in place of a format or name that fails the checks below.
INVALID = "invalid"
# The /api/usage by_format key that every unrecognised stored format is summed into.
OTHER = "other"

_MAX_FORMAT_LEN = 64
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,100}")


def normalise_format(fmt: str | None) -> str | None:
    """The canonical form of a ``format``/``formats`` query value (#278).

    None or blank stays None (no format given). A comma list whose non-empty
    tokens are all known formats, in any case or order and with repeats,
    becomes those formats de-duplicated in KNOWN_FORMATS order
    (``" SVG,csv"`` -> ``"csv,svg"``). Anything else is INVALID, so the raw
    string is never stored or shown.
    """
    if fmt is None:
        return None
    if not isinstance(fmt, str) or len(fmt) > _MAX_FORMAT_LEN:
        return INVALID
    tokens = {t.strip().lower() for t in fmt.split(",")} - {""}
    if not tokens:
        return None
    if not tokens <= set(KNOWN_FORMATS):
        return INVALID
    return ",".join(f for f in KNOWN_FORMATS if f in tokens)


def normalise_version(version: str | None) -> str | None:
    """``version`` if it is a real ``YYYY-MM-DD`` date, else None (#278)."""
    if not isinstance(version, str) or not _DATE_RE.fullmatch(version):
        return None
    try:
        date.fromisoformat(version)
    except ValueError:
        return None
    return version


def normalise_name(name: str | None) -> str | None:
    """A plot or page name if it is a plain identifier, else INVALID (#278).

    Names come from the request path. A download only answers 200 for a plot
    with cached data, but snapshot cache keys end in the requested version,
    which the routes do not validate, so the name is checked here as well.
    """
    if name is None or name == "":
        return None
    if isinstance(name, str) and _NAME_RE.fullmatch(name):
        return name
    return INVALID


def _listable_name(name: str | None) -> bool:
    return normalise_name(name) not in (None, INVALID)


def _listable_version(version: str | None) -> bool:
    return normalise_version(version) is not None


def _is_invalid_event(event, plot, version, fmt) -> bool:
    """True when any stored field of an event fails the checks above."""
    return (
        event not in VALID_EVENTS
        or normalise_name(plot) == INVALID
        or (bool(version) and normalise_version(version) is None)
        or normalise_format(fmt) == INVALID
    )


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(Config.USAGE_DB_PATH, timeout=5.0)
    # DELETE (rollback journal) relies only on file locks, which GlusterFS
    # supports. Setting it also converts a database left in WAL mode.
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=FULL")
    return conn


def init_db() -> None:
    """Create the events table and indexes once (idempotent, thread-safe)."""
    global _initialized
    if _initialized:
        return
    with _init_lock:
        if _initialized:
            return
        os.makedirs(os.path.dirname(os.path.abspath(Config.USAGE_DB_PATH)), exist_ok=True)
        with _connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage_events (
                    id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts      REAL NOT NULL,
                    day     TEXT NOT NULL,
                    event   TEXT NOT NULL,
                    plot    TEXT,
                    version TEXT,
                    fmt     TEXT,
                    route   TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_plot ON usage_events(plot)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_day ON usage_events(day)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_event ON usage_events(event)")
        _initialized = True


def record_event(event: str, *, plot: str | None = None, version: str | None = None,
                 fmt: str | None = None, route: str | None = None) -> None:
    """Record a single usage event. Never raises into the caller.

    ``plot``, ``version`` and ``fmt`` may be raw request values: they are
    normalised first (see normalise_name, normalise_version, normalise_format).
    """
    if not Config.ENABLE_USAGE_ANALYTICS:
        return
    if event not in VALID_EVENTS:
        return
    try:
        plot = normalise_name(plot)
        version = normalise_version(version)
        fmt = normalise_format(fmt)
        init_db()
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        with _connect() as conn:
            conn.execute(
                "INSERT INTO usage_events (ts, day, event, plot, version, fmt, route) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (now, day, event, plot, version, fmt, route),
            )
    except Exception as exc:  # analytics must never break a request
        logger.warning("usage analytics write failed: %s", exc)


def get_summary(limit: int = 25) -> dict:
    """Return aggregated usage counts for the /api/usage endpoint.

    Only values that pass the record_event checks are listed by name, so rows
    stored before those checks existed are not echoed back (#278). Unknown
    formats are summed into one ``other`` key of ``by_format``; invalid plot,
    page and version names are left out of their lists. ``invalid_events``
    counts the events with any such value.
    """
    if not Config.ENABLE_USAGE_ANALYTICS:
        return {"enabled": False}
    try:
        init_db()
        with _connect() as conn:
            conn.row_factory = sqlite3.Row
            total = conn.execute("SELECT COUNT(*) AS n FROM usage_events").fetchone()["n"]
            by_event = {
                r["event"]: r["n"]
                for r in conn.execute(
                    "SELECT event, COUNT(*) AS n FROM usage_events GROUP BY event"
                )
                if r["event"] in VALID_EVENTS
            }
            by_format: dict[str, int] = {}
            for r in conn.execute(
                "SELECT fmt, COUNT(*) AS n FROM usage_events "
                "WHERE event='download' GROUP BY fmt"
            ):
                fmt = normalise_format(r["fmt"])
                key = "n/a" if fmt is None else OTHER if fmt == INVALID else fmt
                by_format[key] = by_format.get(key, 0) + r["n"]
            top_downloads = [
                {"plot": r["plot"], "count": r["n"]}
                for r in conn.execute(
                    "SELECT plot, COUNT(*) AS n FROM usage_events "
                    "WHERE event='download' AND plot IS NOT NULL "
                    "GROUP BY plot ORDER BY n DESC"
                )
                if _listable_name(r["plot"])
            ][:limit]
            page_views = [
                {"page": r["plot"], "count": r["n"]}
                for r in conn.execute(
                    "SELECT plot, COUNT(*) AS n FROM usage_events "
                    "WHERE event='page' AND plot IS NOT NULL "
                    "GROUP BY plot ORDER BY n DESC"
                )
                if _listable_name(r["plot"])
            ][:limit]
            by_version = [
                {"version": r["version"], "count": r["n"]}
                for r in conn.execute(
                    "SELECT version, COUNT(*) AS n FROM usage_events "
                    "WHERE version IS NOT NULL GROUP BY version ORDER BY n DESC"
                )
                if _listable_version(r["version"])
            ][:limit]
            invalid_events = sum(
                r["n"]
                for r in conn.execute(
                    "SELECT event, plot, version, fmt, COUNT(*) AS n FROM usage_events "
                    "GROUP BY event, plot, version, fmt"
                )
                if _is_invalid_event(r["event"], r["plot"], r["version"], r["fmt"])
            )
            by_day = [
                {"day": r["day"], "count": r["n"]}
                for r in conn.execute(
                    "SELECT day, COUNT(*) AS n FROM usage_events "
                    "GROUP BY day ORDER BY day DESC LIMIT 90"
                )
            ]
        return {
            "enabled": True,
            "total_events": total,
            "by_event": by_event,
            "by_format": by_format,
            "top_downloads": top_downloads,
            "page_views": page_views,
            "by_version": by_version,
            "by_day": by_day,
            "invalid_events": invalid_events,
        }
    except Exception as exc:
        logger.error("usage analytics summary failed: %s", exc)
        return {"enabled": True, "error": str(exc)}
