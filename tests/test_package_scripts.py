"""npm scripts stay portable across Node versions (#285)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_test_js_passes_files_not_a_directory():
    # Node 22+ treats `node --test tests/js/` as a file path and fails.
    script = json.loads((ROOT / "package.json").read_text())["scripts"]["test:js"]
    assert script == "node --test tests/js/*.test.js"
    assert list((ROOT / "tests" / "js").glob("*.test.js"))
