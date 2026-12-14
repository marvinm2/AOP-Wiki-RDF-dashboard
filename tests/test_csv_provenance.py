"""CSV export headers name the public endpoint and, for snapshots, the graph (#280)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(_DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_ROOT))

from plots import shared  # noqa: E402

PUBLIC = "https://aopwiki-multirdf.vhp4safety.nl/sparql"


@pytest.fixture
def cache(monkeypatch):
    c = {}
    monkeypatch.setattr(shared, "_plot_data_cache", c)
    monkeypatch.setattr(shared.Config, "SPARQL_PUBLIC_ENDPOINT", PUBLIC)
    monkeypatch.setattr(shared, "SPARQL_ENDPOINT", "http://virtuoso:8890/sparql")
    return c


def _header(csv):
    return [line for line in csv.splitlines() if line.startswith("#")]


def test_snapshot_export_names_public_endpoint_and_graph(cache):
    cache["latest_entity_counts_2026-07-01"] = pd.DataFrame({"Entity": ["AOP"], "Count": [3]})
    header = _header(shared.get_csv_with_metadata("latest_entity_counts", version="2026-07-01"))
    assert f"# Data Source: {PUBLIC}" in header
    assert "# Graph: http://aopwiki.org/graph/2026-07-01" in header
    assert not any("virtuoso:8890" in line for line in header)


def test_trend_export_has_no_single_graph(cache):
    cache["main_graph"] = pd.DataFrame({"version": ["2026-07-01"], "count": [1]})
    header = _header(shared.get_csv_with_metadata("main_graph"))
    assert f"# Data Source: {PUBLIC}" in header
    assert not any(line.startswith("# Graph:") for line in header)


def test_export_graph_uri():
    assert shared.export_graph_uri("latest_x_2026-10-01") == "http://aopwiki.org/graph/2026-10-01"
    assert shared.export_graph_uri("latest_x_latest") is None
    assert shared.export_graph_uri("trend_x") is None
