"""A packed solvent reaches its density, or the user is told how far it got."""

import time

import numpy as np
import pytest

pytest.importorskip("rdkit")

from md_system_builder import molio, packing, solvate  # noqa: E402
from md_system_builder.cellmeta import PeriodicCell  # noqa: E402
from md_system_builder.system import System  # noqa: E402


def _closest(cell, first, second):
    return min(
        np.linalg.norm(cell.minimum_image(second - point), axis=1).min()
        for point in first
    )


def test_methanol_reaches_its_liquid_density_at_the_tab_defaults():
    cell = PeriodicCell.from_lengths([20, 20, 20])
    methanol = molio.from_smiles("CO", name="MOH")
    system, report = solvate.pack_solvent(
        cell, methanol, 0.79, tolerance=2.4, seed=12345, name="MOH"
    )
    density = system.total_mass() / cell.volume / packing.AVOGADRO_A3
    assert density > 0.95 * 0.79
    assert report.density == pytest.approx(density)
    assert report.placed == system.n_molecules
    assert report.warning() == ""
    # Closer than to a solute, but never overlapping.
    molecules = system.molecules()
    for k, atoms in enumerate(molecules[:-1]):
        rest = np.concatenate(molecules[k + 1 :])
        assert _closest(cell, system.xyz[atoms], system.xyz[rest]) >= 1.6


def test_the_solute_keeps_its_own_distance():
    cell = PeriodicCell.from_lengths([18, 18, 18])
    solute = System(["C"], np.array([cell.centre]))
    system, report = solvate.pack_solvent(
        cell, molio.from_smiles("CO"), 0.6, solute, tolerance=3.5, seed=1
    )
    assert _closest(cell, solute.xyz, system.xyz) >= 3.5
    assert report.tolerance < 3.5


def test_a_shorter_solute_distance_still_applies_to_the_solvent():
    cell = PeriodicCell.from_lengths([12, 12, 12])
    _system, report = solvate.pack_solvent(
        cell, molio.from_smiles("CO"), 0.5, tolerance=1.2, seed=1
    )
    assert report.tolerance == pytest.approx(1.2)


def test_a_shortfall_gives_requested_and_reached_values():
    cell = PeriodicCell.from_lengths([14, 14, 14])
    system, report = solvate.pack_solvent(
        cell, molio.from_smiles("CO"), 3.0, seed=1, max_attempts=50, name="MOH"
    )
    assert 0 < report.placed == system.n_molecules < report.requested
    for text in (report.describe(), report.warning()):
        assert f"{report.placed} of {report.requested} MOH" in text
        assert f"{report.density:.3f}" in text and "3.000 g/cm3" in text
    assert "NPT" in report.warning()


def test_nothing_placed_is_reported():
    cell = PeriodicCell.from_lengths([8, 8, 8])
    solute = System(["C"], np.array([cell.centre]))
    system, report = solvate.pack_solvent(
        cell, molio.from_smiles("CO"), 0.79, solute, tolerance=8, max_attempts=5, seed=1
    )
    assert system.n_atoms == 0 and report.density == 0
    assert "No SOL molecule was placed" in report.warning()


@pytest.mark.parametrize("density, warned", [(0.3, False), (4.0, True)])
def test_the_panel_shows_the_density_reached(qapp, monkeypatch, density, warned):
    from md_system_builder import panel as panel_module
    from md_system_builder.host_link import CellKeeper

    class Context:
        current_molecule = None
        plotter = None

        def get_main_window(self):
            return None

        def show_status_message(self, *_args):
            pass

        def push_undo_checkpoint(self):
            pass

        def __getattr__(self, _name):
            return lambda *a, **k: None

    boxes = []
    monkeypatch.setattr(
        panel_module.QMessageBox, "warning", lambda _p, _t, text: boxes.append(text)
    )
    ctx = Context()
    panel = panel_module.BuilderPanel(
        ctx, CellKeeper(ctx), panel_module.default_settings()
    )
    panel.solv_box_mode.setCurrentText(panel_module.SOLV_BOX_LENGTHS)
    for spin in panel.solv_lengths:
        spin.setValue(12)
    panel.solvent_mode.setCurrentText(panel_module.SOLVENT_SMILES)
    panel.solvent_density.setValue(density)
    panel.run_solvate()
    deadline = time.monotonic() + 60
    while panel.job is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert panel.job is None
    assert f"of {density:.3f} g/cm3" in panel.status.text()
    assert " of " in panel.status.text() and "MOH" in panel.status.text()
    assert bool(boxes) is warned
    if warned:
        assert "Only " in boxes[0]
    panel.shutdown()
