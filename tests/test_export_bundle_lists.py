"""The Zenodo plot bundles take their plot list from the registry (#294)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import export_all_versions as bundle  # noqa: E402
from plots import registry  # noqa: E402


def test_every_registry_plot_is_exported_or_skipped_with_a_reason():
    exported = set(bundle.snapshot_plots()) | set(bundle.trend_plots())
    skipped = set(bundle.skipped_plots())
    assert not exported & skipped
    assert exported | skipped == {s.id for s in registry.SPECS}
    assert all(bundle.skipped_plots().values())


def test_every_methodology_note_has_an_exported_plot():
    notes = set(json.loads((ROOT / "static/data/methodology_notes.json").read_text()))
    exported = set(bundle.snapshot_plots()) | set(bundle.trend_plots())
    covered = {s.note or s.id for s in registry.SPECS if s.id in exported}
    skipped_notes = {registry.BY_ID[i].note or i for i in bundle.skipped_plots()}
    assert notes - covered - skipped_notes - registry.CONTROL_NOTES == set()
