"""Completeness scores an entity type only on properties it can have (#304).

``applies_to`` in property_labels.csv is pipe-separated. Matching it by
substring let "KE" pick up the KER-only rows, which put five properties no Key
Event can have in the Key Event denominator. Offline: SPARQL is stubbed.
"""

import re

import pandas as pd
import pytest

from plots import latest_plots, trends_plots
from plots.shared import (
    PROPERTY_LABELS_CSV, _plot_data_cache, filter_properties_for_entity, safe_read_csv,
)

GRAPH = "http://aopwiki.org/graph/2026-10-01"
LABELS = safe_read_csv(PROPERTY_LABELS_CSV)
KER_ONLY = set(LABELS[LABELS["applies_to"] == "KER"]["uri"])
KE_ONLY = set(LABELS[LABELS["applies_to"] == "KE"]["uri"])


def test_the_csv_has_rows_that_tell_ke_from_ker():
    assert KER_ONLY and KE_ONLY


@pytest.mark.parametrize("entity", ["AOP", "KE", "KER", "Stressor"])
def test_applies_to_is_matched_whole(entity):
    got = set(filter_properties_for_entity(LABELS, entity)["uri"])
    want = {r.uri for r in LABELS.itertuples() if entity in r.applies_to.split("|")}
    assert got == want


@pytest.mark.parametrize("entity,uris", [
    ("AOP", ["http://purl.org/dc/terms/isPartOf"]),
    ("KE", ["http://aopkb.org/aop_ontology#has_evidence", "http://purl.org/dc/elements/1.1/creator",
            "http://purl.org/dc/terms/created", "http://purl.org/dc/terms/modified"]),
    ("KER", ["http://aopkb.org/aop_ontology#has_evidence", "http://purl.org/dc/elements/1.1/creator",
             "http://purl.org/dc/elements/1.1/title", "http://purl.org/dc/elements/1.1/source",
             "http://aopkb.org/aop_ontology#OrganContext", "http://aopkb.org/aop_ontology#CellTypeContext"]),
])
def test_properties_that_never_occur_are_not_scored(entity, uris):
    """Checked on all 35 releases (2018-04-01 to 2026-10-01): none of these occurs
    on that entity type, so listing one only lowers the score. Add it back when
    the converter starts writing it."""
    assert not set(uris) & set(filter_properties_for_entity(LABELS, entity)["uri"])


def test_case_spaces_and_empty_cells():
    df = pd.DataFrame({"uri": list("abcd"), "applies_to": ["ke | AOP", "KER", None, "NONE"]})
    assert list(filter_properties_for_entity(df, "KE")["uri"]) == ["a"]
    assert filter_properties_for_entity(df, "Stressor").empty


def test_entity_completeness_trend_divides_by_the_key_event_properties(monkeypatch):
    """One Key Event with one of its optional properties scores 1/n of the KE list."""
    ke_props = set(filter_properties_for_entity(LABELS, "KE")["uri"])
    filled = sorted(KE_ONLY)[0]
    asked = []

    def run(query, *args, **kwargs):
        if "?ke a aopo:KeyEvent " not in query:
            return []
        asked.append(query)
        row = {"graph": {"value": GRAPH}}
        if "?total" in query:
            return [{**row, "total": {"value": "2"}}]
        if "?prop_count" in query:
            return [{**row, "ke": {"value": "ke1"}, "prop_count": {"value": "1"}}]
        return [{**row, "p": {"value": filled}, "count": {"value": "1"}}]

    monkeypatch.setattr(trends_plots, "run_sparql_query", run)
    trends_plots.plot_entity_completeness_trends()

    assert len(asked) == 3
    for query in asked:
        assert not KER_ONLY & set(re.findall(r"<([^>]+)>", query))
    values = pd.DataFrame(_plot_data_cache["entity_completeness_trends"]).to_dict("records")
    score = [v for r in values for k, v in r.items() if "ompleteness" in k]
    assert score == [pytest.approx(100 / len(ke_props) / 2)]


def test_composite_boxplot_gets_the_key_event_properties(monkeypatch):
    seen = []

    def presence(version, aop_props, ke_props, ker_props, all_props):
        seen.append((ke_props, ker_props))
        return None

    monkeypatch.setattr(trends_plots, "get_all_versions",
                        lambda: [{"version": "2026-10-01", "graph_uri": GRAPH}])
    monkeypatch.setattr(trends_plots, "_query_boxplot_version", presence)
    monkeypatch.setattr(trends_plots, "_query_boxplot_entity_props", lambda *a: None)
    trends_plots.plot_aop_completeness_boxplot()

    (ke_props, ker_props), = seen
    assert not KER_ONLY & ke_props
    assert KER_ONLY <= ker_props


def test_ke_completeness_by_status_does_not_ask_for_ker_properties(monkeypatch):
    asked = []

    def run(query, *args, **kwargs):
        asked.append(query)
        return [{"graph": {"value": GRAPH}}] if "ORDER BY" in query or "GROUP BY ?graph" in query else []

    monkeypatch.setattr(latest_plots, "run_sparql_query", run)
    latest_plots.plot_latest_completeness_by_status("2026-10-01", entity="ke")

    uris = set(re.findall(r"<([^>]+)>", " ".join(asked)))
    assert KE_ONLY <= uris
    assert not KER_ONLY & uris
