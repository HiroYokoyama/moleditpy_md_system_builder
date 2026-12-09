"""The CIF Viewer lookup prefers CIF Viewer's public API (2.1.0+)."""

import pytest

pytest.importorskip("PySide6")

from md_system_builder.cif_viewer_link import find_cif_viewer_widget  # noqa: E402


class _CifViewerApi:
    api_version = 1

    def __init__(self, structure):
        self._structure = structure

    def structure(self):
        return self._structure


def test_cif_viewer_public_api_is_preferred():
    from types import SimpleNamespace

    structure = object()
    stale = SimpleNamespace(structure=object())
    window = SimpleNamespace(
        moleditpy_cif_viewer=_CifViewerApi(structure),
        plugin_manager=SimpleNamespace(plugin_windows={"CIF Viewer": {"cif_viewer_panel": stale}}),
    )
    assert find_cif_viewer_widget(window).structure is structure
    assert find_cif_viewer_widget(SimpleNamespace(moleditpy_cif_viewer=_CifViewerApi(None))) is None

