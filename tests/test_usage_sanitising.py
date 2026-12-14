"""Usage analytics keep and republish only known values (#278).

Scanners sent SQL-injection payloads as ``/download/bulk?formats=...``; the raw
strings were stored and listed under ``by_format`` in /api/usage. These tests
cover both sides: what record_event stores and what get_summary returns,
including rows stored before the checks existed.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(_DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_ROOT))

# The two payloads quoted in #278, as they reached /download/bulk?formats=.
PAYLOADS = (
    "png,EXTRACTVALUE(7792,CONCAT(0x5c,0x717a6b7671,(SELECT (ELT(7792=7792,1))),0x7178627171))",
    "png,(CAST((CHR(113)||CHR(122)||CHR(107)||CHR(118)||CHR(113))||(SELECT "
    "(CASE WHEN (5463=5463) THEN 1 ELSE 0 END))::text||(CHR(113)||CHR(120)||CHR(98)) AS NUMERIC))",
)
JUNK_VERSIONS = ("2026-01-01' AND 1=1-- -", "<script>alert(1)</script>", "2026-13-45", "latest")


@pytest.fixture
def usage(tmp_path, monkeypatch):
    """Fresh usage_analytics module bound to a temp DB (as test_usage_analytics)."""
    monkeypatch.setenv("USAGE_DB_PATH", str(tmp_path / "usage.sqlite"))
    monkeypatch.setenv("ENABLE_USAGE_ANALYTICS", "True")
    for mod in ("usage_analytics", "config"):
        sys.modules.pop(mod, None)
    return importlib.import_module("usage_analytics")


def _stored(usage, column):
    conn = sqlite3.connect(usage.Config.USAGE_DB_PATH)
    return [r[0] for r in conn.execute(f"SELECT {column} FROM usage_events ORDER BY id")]


def _insert_raw(usage, rows):
    """Insert legacy rows as the unchecked record_event used to store them."""
    usage.init_db()
    with sqlite3.connect(usage.Config.USAGE_DB_PATH) as conn:
        conn.executemany(
            "INSERT INTO usage_events (ts, day, event, plot, version, fmt, route) "
            "VALUES (0, '2026-11-30', ?, ?, ?, ?, '/download/bulk')",
            rows,
        )


@pytest.mark.parametrize("raw, expected", [
    (None, None), ("", None), (" , ", None),
    ("csv", "csv"), ("PNG", "png"), (" svg ", "svg"),
    ("csv,png,svg", "csv,png,svg"), ("svg,csv", "csv,svg"), ("png,png,CSV,", "csv,png"),
    ("pdf", "invalid"), ("csv,pdf", "invalid"), ("ｃｓｖ", "invalid"), ("csv," * 40, "invalid"),
    *((p, "invalid") for p in PAYLOADS),
])
def test_normalise_format(usage, raw, expected):
    assert usage.normalise_format(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("2026-01-01", "2026-01-01"), ("2018-04-01", "2018-04-01"),
    (None, None), ("", None), ("2026-01-01\n", None), ("٢٠٢٦-٠١-٠١", None),
    *((v, None) for v in JUNK_VERSIONS),
])
def test_normalise_version(usage, raw, expected):
    assert usage.normalise_version(raw) == expected


def _app_page_labels() -> set[str]:
    """The values of app.PAGE_LABELS, read from the source (importing app runs the startup)."""
    for node in ast.parse((_DASHBOARD_ROOT / "app.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PAGE_LABELS" for t in node.targets):
            return set(ast.literal_eval(node.value).values())
    raise AssertionError("PAGE_LABELS not found in app.py")


def test_every_plot_and_page_name_the_app_logs_passes(usage):
    from plots import registry
    pages = _app_page_labels()
    assert {"home", "snapshot", "trends", "network", "about"} <= pages
    names = set(registry.BY_ID) | set(registry.DOWNLOAD_ALIASES) | pages | {"network_metrics", "network_graph"}
    assert {n for n in names if usage.normalise_name(n) != n} == set()
    assert usage.normalise_name("x<script>") == usage.INVALID
    assert usage.normalise_name("a" * 101) == usage.INVALID


def test_record_event_stores_only_checked_values(usage):
    usage.record_event("download", plot=None, version=JUNK_VERSIONS[0], fmt=PAYLOADS[0], route="/download/bulk")
    usage.record_event("download", plot="latest_entity_counts", version="2026-04-01", fmt="SVG,csv",
                       route="/download/latest_entity_counts")
    usage.record_event("download", plot="x'); DROP TABLE usage_events;--", fmt="csv", route="/download/x")
    assert _stored(usage, "fmt") == ["invalid", "csv,svg", "csv"]
    assert _stored(usage, "version") == [None, "2026-04-01", None]
    assert _stored(usage, "plot") == [None, "latest_entity_counts", "invalid"]


def test_valid_formats_are_counted_by_canonical_name(usage):
    for fmt in ("csv", "png", "svg", "csv", "csv,png,svg", "svg,png,csv", "svg,csv", None):
        usage.record_event("download", plot="latest_entity_counts", fmt=fmt)
    s = usage.get_summary()
    assert s["by_format"] == {"csv": 2, "png": 1, "svg": 1, "csv,png,svg": 2, "csv,svg": 1, "n/a": 1}
    assert s["invalid_events"] == 0
    assert {d["plot"]: d["count"] for d in s["top_downloads"]} == {"latest_entity_counts": 8}


def test_payloads_never_reach_the_summary(usage):
    for payload in PAYLOADS:
        usage.record_event("download", plot=None, version=JUNK_VERSIONS[0], fmt=payload, route="/download/bulk")
    usage.record_event("download", plot="latest_entity_counts", fmt="png")
    s = usage.get_summary()
    dumped = json.dumps(s)
    for payload in (*PAYLOADS, JUNK_VERSIONS[0], "EXTRACTVALUE", "CHR(113)"):
        assert payload not in dumped
    assert s["by_format"] == {"other": 2, "png": 1}
    assert s["by_version"] == []
    assert s["invalid_events"] == 2


def test_legacy_junk_rows_are_folded_into_other(usage):
    _insert_raw(usage, [
        ("download", None, None, PAYLOADS[0]),
        ("download", None, None, PAYLOADS[1]),
        ("download", None, "<script>alert(1)</script>", "csv"),
        ("download", "<img src=x onerror=alert(1)>", "2026-01-01", "png"),
        ("download", "latest_entity_counts", "2026-01-01", "CSV, png"),   # valid, not canonical
        ("download", "latest_entity_counts", "", ""),                     # empty, not junk
        ("page", "about", "2026-13-45", None),
        ("page", "trends", None, None),
    ])
    s = usage.get_summary()
    dumped = json.dumps(s)
    for junk in (*PAYLOADS, "<script>", "<img", "2026-13-45", "CSV, png"):
        assert junk not in dumped
    assert s["total_events"] == 8
    assert s["by_format"] == {"other": 2, "csv": 1, "png": 1, "csv,png": 1, "n/a": 1}
    assert s["by_version"] == [{"version": "2026-01-01", "count": 2}]
    assert {d["plot"]: d["count"] for d in s["top_downloads"]} == {"latest_entity_counts": 2}
    assert {d["page"]: d["count"] for d in s["page_views"]} == {"about": 1, "trends": 1}
    assert s["invalid_events"] == 5


def test_limit_applies_after_junk_is_dropped(usage):
    _insert_raw(usage, [("download", None, f"junk-{i}", "csv") for i in range(3) for _ in range(5)])
    for _ in range(2):
        usage.record_event("download", plot="latest_entity_counts", version="2026-01-01", fmt="csv")
    assert usage.get_summary(limit=1)["by_version"] == [{"version": "2026-01-01", "count": 2}]


_APP_SCRIPT = textwrap.dedent("""
    import json, sys
    sys.path.insert(0, sys.argv[1])
    import app
    app.create_bulk_download = lambda *a, **k: b"PK"  # no plots offline; the route itself is real
    client = app.app.test_client()
    statuses = []
    for payload in json.loads(sys.argv[2]):
        r = client.get("/download/bulk", query_string={"plots": "latest_entity_counts",
                                                       "formats": payload})
        statuses.append(r.status_code)
    # A junk ?version= is refused before any route runs (#286), so it is never tracked.
    statuses.append(client.get("/download/bulk", query_string={"plots": "latest_entity_counts", "formats": "png",
                                                               "version": "<script>x</script>"}).status_code)
    statuses.append(client.get("/about", query_string={"version": "2026-01-01' AND 1=1"}).status_code)
    usage = client.get("/api/usage").get_data(as_text=True)
    with open(sys.argv[3], "w") as fh:  # not stdout: startup stragglers may still log there
        json.dump({"statuses": statuses, "usage": usage}, fh)
""")


def test_bulk_download_payload_does_not_leak_through_the_app(tmp_path):
    """The whole path: /download/bulk answers 200 and /api/usage shows no payload.

    A junk ?version= no longer reaches the tracker at all: the version check
    (#286) answers 400 on data routes and redirects pages without it.

    Runs the app in a subprocess with an unreachable endpoint, as
    tests/e2e/serve.py does, so importing it does not touch the network or the
    module state of the other tests.
    """
    env = {
        **os.environ,
        "SPARQL_ENDPOINT": "http://127.0.0.1:9/sparql",
        "SPARQL_MAX_RETRIES": "1",
        "STARTUP_READY_TIMEOUT": "0",
        "STARTUP_BUDGET": "5",
        "STARTUP_MIN_PRECOMPUTE": "1",
        "QUERY_STORE_DIR": "",
        "ENABLE_USAGE_ANALYTICS": "True",
        "USAGE_DB_PATH": str(tmp_path / "usage.sqlite"),
        "LOG_LEVEL": "WARNING",
    }
    result_path = tmp_path / "result.json"
    out = subprocess.run(
        [sys.executable, "-c", _APP_SCRIPT, str(_DASHBOARD_ROOT), json.dumps(PAYLOADS), str(result_path)],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(result_path.read_text())
    assert result["statuses"] == [200, 200, 400, 302]  # payloads served and tracked; junk versions refused
    body = result["usage"]
    for junk in (*PAYLOADS, "EXTRACTVALUE", "<script>", "AND 1=1"):
        assert junk not in body
    summary = json.loads(body)
    assert summary["by_format"] == {"other": 2}
    assert summary["by_event"] == {"download": 2}
    assert summary["by_version"] == []
