"""/ and /about derive the snapshot count and date range from the registry (#279)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from flask import Flask

_DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(_DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_ROOT))

from plots import shared  # noqa: E402

RANGE = {"count": 34, "first": "2018-04-01", "last": "2026-10-01"}


class _Registry:
    def __init__(self, versions): self._v = versions
    def versions(self): return self._v


def test_get_version_range(monkeypatch):
    monkeypatch.setattr(shared, "get_version_registry", lambda: _Registry(["2026-10-01", "2018-04-01", "2022-01-01"]))
    assert shared.get_version_range() == {"count": 3, "first": "2018-04-01", "last": "2026-10-01"}
    monkeypatch.setattr(shared, "get_version_registry", lambda: _Registry([]))
    assert shared.get_version_range() is None


def _render(template, **ctx):
    app = Flask(__name__, template_folder=str(_DASHBOARD_ROOT / "templates"),
                static_folder=str(_DASHBOARD_ROOT / "static"))
    app.add_url_rule("/<path:p>", "catch_all", lambda p: "")
    with app.test_request_context("/"):
        app.jinja_env.globals["url_for"] = lambda *a, **k: "/"
        return app.jinja_env.get_template(template).render(active_page="x", **ctx)


def _json_ld(html):
    return json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S).group(1))


def test_landing_json_ld_uses_the_registry_range():
    html = _render("landing.html", version="2026-10-01", entity_counts=None, data_range=RANGE)
    ld = _json_ld(html)
    assert ld["temporalCoverage"] == "2018-04-01/2026-10-01"
    assert "2018-04-01 to 2026-10-01" in ld["description"]
    assert "2026-04-01" not in html


def test_landing_json_ld_stays_valid_without_a_range():
    ld = _json_ld(_render("landing.html", version="Unknown", entity_counts=None, data_range=None))
    assert "temporalCoverage" not in ld


def test_about_uses_the_registry_range():
    html = _render("about.html", ontology_caches={}, data_range=RANGE)
    assert "34 quarterly snapshots" in html and "(2018-04-01 to 2026-10-01)" in html
    html = _render("about.html", ontology_caches={}, data_range=None)
    assert "all quarterly snapshots" in html and "2026-04-01" not in html
