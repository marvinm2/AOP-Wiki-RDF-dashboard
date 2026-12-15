"""Request-supplied versions are checked against the version registry (#286).

The app is imported the way tests/e2e/serve.py does it: no SPARQL endpoint,
fail-fast startup. The registry and the plot functions are stubbed, so these
tests never touch the network.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Set before anything imports config.py, which reads the environment once:
# no endpoint, fail-fast startup (as tests/e2e/serve.py does). setdefault keeps
# whatever an earlier test module already configured.
for _k, _v in {
    "SPARQL_ENDPOINT": "http://127.0.0.1:9/sparql",
    "SPARQL_MAX_RETRIES": "1",
    "STARTUP_READY_TIMEOUT": "0",
    "STARTUP_BUDGET": "5",
    "STARTUP_MIN_PRECOMPUTE": "1",
    "QUERY_STORE_DIR": "",
    "ENABLE_USAGE_ANALYTICS": "False",
    "LOG_LEVEL": "WARNING",
}.items():
    os.environ.setdefault(_k, _v)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plots.latest_plots import _build_graph_filter  # noqa: E402
from plots.versions import graph_iri, is_version_string  # noqa: E402

INJECTION = "2026-10-01> } ?s ?p ?o { <x"
KNOWN = ["2026-10-01", "2026-07-01", "2026-04-01"]
UNKNOWN_DATE = "2019-02-30"


# --- defensive format check in every graph IRI builder ----------------------

def test_graph_iri_accepts_dates():
    assert graph_iri("2026-10-01") == "http://aopwiki.org/graph/2026-10-01"


@pytest.mark.parametrize("bad", [INJECTION, "latest", "", None, "2026-10-01\n", "visit-spam.example.com_2026-01-01",
                                 "\u0662\u0660\u0662\u0666-01-01"])
def test_graph_iri_rejects_non_dates(bad):
    assert not is_version_string(bad)
    with pytest.raises(ValueError):
        graph_iri(bad)


def test_build_graph_filter_rejects_injection():
    with pytest.raises(ValueError):
        _build_graph_filter(INJECTION)
    assert _build_graph_filter("2026-10-01")[0] == "FILTER(?graph = <http://aopwiki.org/graph/2026-10-01>)"
    assert _build_graph_filter(None) == ("", "ORDER BY DESC(?graph) LIMIT 1")


# --- request boundary --------------------------------------------------------

@pytest.fixture(scope="module")
def dashboard():
    # config.py may already have been imported by an earlier test module with
    # the production defaults (a 300 s readiness wait): shorten startup here too.
    # Patch the Config class plots.shared actually reads, and the one in
    # sys.modules["config"]: test_usage_analytics re-imports config, so the two
    # can differ.
    import config
    from plots import shared
    fast = {"STARTUP_READY_TIMEOUT": 0, "STARTUP_BUDGET": 5, "STARTUP_MIN_PRECOMPUTE": 1,
            "SPARQL_MAX_RETRIES": 1, "SPARQL_ENDPOINT": "http://127.0.0.1:9/sparql"}
    classes = {id(c): c for c in (shared.Config, config.Config)}.values()
    saved = [(c, k, getattr(c, k)) for c in classes for k in fast]
    saved_shared = (shared.SPARQL_ENDPOINT, shared.MAX_RETRIES)
    for c in classes:
        for k, v in fast.items():
            setattr(c, k, v)
    shared.SPARQL_ENDPOINT, shared.MAX_RETRIES = fast["SPARQL_ENDPOINT"], 1
    try:
        import app as dashboard
    finally:
        for c, k, v in saved:
            setattr(c, k, v)
        shared.SPARQL_ENDPOINT, shared.MAX_RETRIES = saved_shared
    return dashboard


@pytest.fixture
def client(dashboard, monkeypatch):
    from plots import shared
    registry = shared.get_version_registry()
    monkeypatch.setattr(registry, "versions", lambda: list(KNOWN))
    calls = []

    def fake_plot(version=None, **kwargs):
        calls.append(version)
        return "<div>plot</div>"

    monkeypatch.setitem(dashboard.LATEST_PLOT_FUNCTIONS, "latest_entity_counts", fake_plot)
    c = dashboard.app.test_client()
    c.plot_calls = calls
    return c


DATA_URLS = [
    "/api/plot/latest_entity_counts?version={v}",
    "/api/plot-data/latest_entity_counts?version={v}",
    "/api/v2/data/latest_entity_counts?version={v}",
    "/download/latest/entity_counts?version={v}&format=csv",
    "/download/latest_entity_counts?version={v}&format=csv",
    "/download/bulk?plots=latest_entity_counts&formats=csv&version={v}",
    "/api/plot/latest_version_diff?against={v}",
]


@pytest.mark.parametrize("url", DATA_URLS)
@pytest.mark.parametrize("bad", [INJECTION, UNKNOWN_DATE, "latest"])
def test_data_routes_reject_unknown_versions(client, url, bad):
    resp = client.get(url.format(v=bad))
    assert resp.status_code == 400
    assert resp.get_json()["error"].startswith("Unknown version")
    assert client.plot_calls == []


@pytest.mark.parametrize("version", KNOWN)
def test_every_registry_version_passes(client, version):
    resp = client.get(f"/api/plot/latest_entity_counts?version={version}")
    assert resp.status_code == 200
    assert client.plot_calls == [version]


def test_against_previous_keyword_still_allowed(client, dashboard):
    with dashboard.app.test_request_context("/api/plot/latest_version_diff?against=previous&version=2026-10-01"):
        assert dashboard._invalid_version_args() == []
    with dashboard.app.test_request_context(f"/api/plot/x?against={KNOWN[-1]}"):
        assert dashboard._invalid_version_args() == []


def test_pages_drop_bad_version_and_fall_back_to_latest(client):
    resp = client.get(f"/diff?version={INJECTION}&against={KNOWN[1]}")
    assert resp.status_code == 302
    location = resp.headers["Location"]
    assert "version=" not in location and f"against={KNOWN[1]}" in location

    resp = client.get(f"/diff?a={UNKNOWN_DATE}&b={KNOWN[0]}")
    assert resp.status_code == 302
    assert "a=" not in resp.headers["Location"].split("?", 1)[-1].replace("b=", "")


def test_requests_without_version_are_untouched(client):
    with client.application.test_request_context("/api/plot/latest_entity_counts"):
        assert client.application.preprocess_request() is None


def test_pages_keep_wellformed_versions_when_registry_is_empty(client, monkeypatch):
    """With no registry (endpoint down, offline browser tests), pages keep a
    well-formed version for the browser but still drop a crafted one; data
    routes stay strict."""
    from plots import shared
    monkeypatch.setattr(shared.get_version_registry(), "versions", lambda: [])

    resp = client.get(f"/diff?version={KNOWN[0]}&against={KNOWN[2]}")
    assert resp.status_code == 200

    # /diff itself maps ?a=/?b= onto ?against=/?version=; the values survive.
    resp = client.get(f"/diff?a={KNOWN[2]}&b={KNOWN[0]}")
    location = resp.headers["Location"]
    assert f"against={KNOWN[2]}" in location and f"version={KNOWN[0]}" in location

    resp = client.get(f"/diff?version={INJECTION}&a={KNOWN[2]}")
    assert resp.status_code == 302
    location = resp.headers["Location"]
    assert "version=" not in location and f"a={KNOWN[2]}" in location

    resp = client.get(f"/api/plot/latest_entity_counts?version={KNOWN[0]}")
    assert resp.status_code == 400
    assert client.plot_calls == []


# --- /download/bulk filename parameters (#292) -------------------------------

@pytest.mark.parametrize("arg", ["start", "end"])
@pytest.mark.parametrize("bad", [INJECTION, "x\r\nSet-Cookie: a=b", "2026-10-01;filename=evil.exe", "latest"])
def test_range_args_must_be_dates_on_data_routes(client, arg, bad):
    for url in (f"/download/bulk?category=all&formats=csv&{arg}={{v}}",
                f"/download/trend/latest_entity_counts?format=csv&{arg}={{v}}"):
        resp = client.get(url.format(v=bad))
        assert resp.status_code == 400, url
        assert bad not in resp.get_data(as_text=True)


def test_range_dates_need_not_be_loaded_versions(client):
    # A range may start between releases, so only the format is checked.
    with client.application.test_request_context("/download/bulk?start=2020-01-01&end=2022-01-01"):
        assert client.application.preprocess_request() is None


def test_bulk_rejects_unknown_category(client):
    resp = client.get("/download/bulk?category=evil%22%3B.exe&plots=latest_entity_counts&formats=csv")
    assert resp.status_code == 400
    assert "evil" not in resp.get_data(as_text=True)
