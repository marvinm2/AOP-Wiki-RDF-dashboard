"""The SPARQL runner retries transient transport failures, not query errors (#282)."""

from __future__ import annotations

import socket
import sys
import urllib.error
from pathlib import Path

import pytest

_DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(_DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_ROOT))

from plots import shared  # noqa: E402
from plots.shared import SparqlUnavailable  # noqa: E402


def _http_error(code):
    return urllib.error.HTTPError("http://example.org/sparql", code, "x", {}, None)


def _flaky(first_error, calls):
    class FakeWrapper:
        def __init__(self, endpoint): pass
        def setTimeout(self, t): pass
        def setReturnFormat(self, f): pass
        def setMethod(self, m): pass
        def setQuery(self, q): pass
        def query(self): return self

        def convert(self):
            calls.append(1)
            if len(calls) == 1:
                raise first_error
            return {"results": {"bindings": [{"x": {"value": "1"}}]}}
    return FakeWrapper


@pytest.fixture(autouse=True)
def _no_sleep_no_store(monkeypatch):
    monkeypatch.setattr(shared.time, "sleep", lambda s: None)
    monkeypatch.setattr(shared.query_store, "active_store", lambda: None)


@pytest.mark.parametrize("error", [
    _http_error(502), _http_error(503), _http_error(504),
    urllib.error.URLError("connection refused"),
    socket.timeout("timed out"),
    ConnectionResetError("reset"),
])
def test_transient_failures_are_retried(monkeypatch, error):
    calls = []
    monkeypatch.setattr(shared, "SPARQLWrapper", _flaky(error, calls))
    assert shared.run_sparql_query_with_retry("SELECT * WHERE { ?s ?p ?o }", max_retries=3) == [{"x": {"value": "1"}}]
    assert len(calls) == 2


@pytest.mark.parametrize("code", [400, 403, 405])
def test_genuine_http_errors_are_not_retried(monkeypatch, code):
    calls = []
    monkeypatch.setattr(shared, "SPARQLWrapper", _flaky(_http_error(code), calls))
    with pytest.raises(SparqlUnavailable):
        shared.run_sparql_query_with_retry("SELECT * WHERE { ?s ?p ?o }", max_retries=3)
    assert len(calls) == 1


def test_classifier():
    assert shared.is_transient_transport_error(_http_error(503))
    assert not shared.is_transient_transport_error(_http_error(400))
    assert shared.is_transient_transport_error(urllib.error.URLError("dns"))
    assert not shared.is_transient_transport_error(ValueError("x"))
