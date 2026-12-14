"""/robots.txt keeps crawlers off /download/ and /api/, and /favicon.ico exists (#283).

Read statically from app.py, since importing the app runs the startup precompute.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app.py"


def _module_constant(name):
    for node in ast.parse(APP.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in app.py")


def test_robots_disallows_downloads_and_api():
    lines = _module_constant("ROBOTS_TXT").splitlines()
    assert lines[0] == "User-agent: *"
    assert "Disallow: /download/" in lines and "Disallow: /api/" in lines
    assert "Disallow: /" not in lines  # the pages themselves stay indexable


def test_favicon_asset_exists_and_routes_are_registered():
    assert (ROOT / "static" / _module_constant("FAVICON_FILE")).is_file()
    source = APP.read_text()
    assert '@app.route("/robots.txt")' in source and '@app.route("/favicon.ico")' in source


@pytest.mark.slow  # importing app runs the startup precompute
def test_routes_serve():
    import app as dashboard
    client = dashboard.app.test_client()
    robots = client.get("/robots.txt")
    assert robots.status_code == 200 and robots.mimetype == "text/plain"
    icon = client.get("/favicon.ico")
    assert icon.status_code == 200 and icon.mimetype == "image/png"
