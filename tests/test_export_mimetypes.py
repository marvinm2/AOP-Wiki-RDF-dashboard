"""Image downloads carry registered MIME types: SVG is image/svg+xml (#281).

Read statically from app.py, since importing the app runs the startup precompute.
"""

from __future__ import annotations

import ast
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "app.py"


def _module_constant(name):
    for node in ast.parse(APP.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in app.py")


def test_image_mimetypes_are_registered_types():
    assert _module_constant("IMAGE_EXPORT_MIMETYPES") == {"png": "image/png", "svg": "image/svg+xml"}


def test_download_route_uses_the_map_not_an_fstring():
    source = APP.read_text()
    assert "f'image/{" not in source and 'f"image/{' not in source
    assert "IMAGE_EXPORT_MIMETYPES[export_format]" in source
