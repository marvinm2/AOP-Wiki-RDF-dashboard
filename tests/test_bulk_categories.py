"""Every plot id named in a bulk-download category must have a producer (#172).

``create_bulk_download`` looks each id up in the plot data/figure caches by name
and silently skips ids it can't find, so a stale id just yields a ZIP with files
missing. This test checks each
id against the cache keys that the plot modules write. The categories come from
the plot registry (#178).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLOT_SOURCES = sorted((ROOT / "plots").glob("*.py"))


def _bulk_categories() -> dict[str, list[str]]:
    from plots import registry
    return registry.bulk_categories()


def _cache_writers() -> tuple[set[str], set[str]]:
    """Return (exact keys, key prefixes) written to the plot caches."""
    src = "\n".join(p.read_text() for p in PLOT_SOURCES)
    cache = r"_plot_(?:data|figure)_cache\["
    exact = set(re.findall(cache + r"\s*['\"]([A-Za-z0-9_]+)['\"]\s*\]\s*=", src))
    prefixes = set(re.findall(cache + r"\s*f['\"]([A-Za-z0-9_]+?)_\{", src))
    # Snapshot plots build their per-version key in a variable first (#166):
    #   cache_key = f"latest_ontology_coverage_holes_{version_key}"
    prefixes |= set(re.findall(r"_key\s*=\s*f['\"](latest_[A-Za-z0-9_]+?)_\{", src))
    # domain_plots caches through _cache_plot("<stub>", version_key, df, fig)
    exact |= set(re.findall(r"_cache_plot\(\s*['\"]([A-Za-z0-9_]+)['\"]", src))
    # the organ-coverage family caches under f"{cache_stub}_{version}"
    prefixes |= set(re.findall(r"cache_stub\s*=\s*['\"]([A-Za-z0-9_]+)['\"]", src))
    # Entity-parameterised producers (#178) put {entity} in the key; expand it
    # with the entities the registry binds them to.
    from plots import registry
    entities = {s.kwargs["entity"] for s in registry.SPECS if "entity" in s.kwargs}
    for e in entities:
        exact |= {k.replace("{entity}", e) for k in re.findall(
            cache + r"\s*f['\"]([A-Za-z0-9_]*\{entity\}[A-Za-z0-9_]*)['\"]\s*\]", src)}
        prefixes |= {k.replace("{entity}", e) for k in re.findall(
            r"_key\s*=\s*f['\"](latest_\{entity\}[A-Za-z0-9_]*?)_\{", src)}
    return exact, prefixes


def test_every_bulk_id_has_a_producer():
    exact, prefixes = _cache_writers()
    missing = sorted({
        plot_id
        for ids in _bulk_categories().values()
        for plot_id in ids
        if plot_id not in exact and plot_id not in prefixes
    })
    assert not missing, f"bulk-download ids with no cache writer: {missing}"


def test_scanner_sees_known_writers():
    # Guard against the regexes silently matching nothing.
    exact, prefixes = _cache_writers()
    assert "aop_property_presence_absolute" in exact
    assert "latest_ke_by_bio_level" in prefixes


def test_page_download_all_covers_every_plot_on_the_page():
    # #285: the "Download all" buttons follow page membership, not hand-kept tags.
    from plots import registry
    cats = registry.bulk_categories()
    assert cats["latest-all"] == [s.id for s in registry.SPECS if s.page == "snapshot"]
    assert cats["trends-all"] == [s.id for s in registry.SPECS if s.page == "trends"]
    assert set(cats["latest-all"]) | set(cats["trends-all"]) <= set(cats["all"])
