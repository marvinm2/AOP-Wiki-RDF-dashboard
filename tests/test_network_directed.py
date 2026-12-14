"""The /network KER graph is directed, one edge per KER (#284)."""

import networkx as nx

from plots import network

KE = "https://identifiers.org/aop.events/"
KER = "https://identifiers.org/aop.relationships/"


def _fake_sparql(query):
    if "KeyEventRelationship" in query:
        rows = [("10", "1", "2"), ("11", "2", "1"),  # reciprocal pair
                ("12", "2", "3"), ("13", "4", "3")]
        return [{"ker": {"value": KER + k}, "upstream": {"value": KE + u},
                 "downstream": {"value": KE + d}} for k, u, d in rows]
    return [{"ke": {"value": KE + i}, "title": {"value": f"KE {i}"}} for i in "1234"]


def _build(monkeypatch):
    monkeypatch.setattr(network, "run_sparql_query_with_retry", _fake_sparql)
    return network.build_aop_network("2026-10-01")


def test_one_directed_edge_per_ker(monkeypatch):
    G = _build(monkeypatch)
    assert G.is_directed()
    assert G.number_of_edges() == 4 == network.count_kers(G)
    assert G.has_edge("1", "2") and G.has_edge("2", "1")
    assert G.edges["2", "3"]["uri"] == KER + "12"
    assert G.has_edge("4", "3") and not G.has_edge("3", "4")


def test_cytoscape_edges_point_upstream_to_downstream(monkeypatch):
    G = _build(monkeypatch)
    metrics_df, _ = network.compute_network_metrics(G)
    elements = network.graph_to_cytoscape_json(G, metrics_df)
    edges = {e["data"]["uri"]: (e["data"]["source"], e["data"]["target"])
             for e in elements if "source" in e["data"]}
    assert edges == {KER + "10": ("1", "2"), KER + "11": ("2", "1"),
                     KER + "12": ("2", "3"), KER + "13": ("4", "3")}
    ids = [e["data"]["id"] for e in elements if "source" in e["data"]]
    assert len(set(ids)) == len(ids) == 4


def test_same_direction_duplicate_kers_both_exported():
    G = nx.DiGraph()
    G.add_node("1", label="a"); G.add_node("2", label="b")
    G.add_edge("1", "2", type="ker", uri=KER + "1", kers=[KER + "1", KER + "2"])
    metrics_df, _ = network.compute_network_metrics(G)
    edges = [e for e in network.graph_to_cytoscape_json(G, metrics_df) if "source" in e["data"]]
    assert len(edges) == 2 == network.count_kers(G)


def test_metrics_keep_undirected_meaning(monkeypatch):
    G = _build(monkeypatch)
    directed_df, directed_comms = network.compute_network_metrics(G)
    undirected_df, undirected_comms = network.compute_network_metrics(G.to_undirected())
    assert directed_df.equals(undirected_df)
    assert directed_comms == undirected_comms
    # degree centrality counts the reciprocal pair as one neighbour
    deg = dict(zip(directed_df["id"], directed_df["degree"]))
    assert deg["1"] == round(1 / 3, 4)


def test_stats_count_kers(monkeypatch):
    monkeypatch.setattr(network, "_network_cache", {})
    monkeypatch.setattr(network, "_plot_data_cache", {})
    monkeypatch.setattr(network, "get_latest_version", lambda: "2026-10-01")
    monkeypatch.setattr(network, "run_sparql_query_with_retry", _fake_sparql)
    monkeypatch.setattr(network, "detect_ke_roles", lambda graph: {})
    data = network.get_or_compute_network()
    assert data["stats"]["edges"] == data["stats"]["ker_count"] == 4
    assert sum(1 for e in data["elements"] if "source" in e["data"]) == 4
