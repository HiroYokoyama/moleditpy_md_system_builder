"""Metadata, entry point and a smoke test of the dock panel with real PySide6."""

import ast
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INIT = os.path.join(ROOT, "md_system_builder", "__init__.py")


def metadata():
    with open(INIT, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("PLUGIN_"):
                values[name] = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef):
            values.setdefault("_functions", []).append(node.name)
    return values


def test_metadata():
    meta = metadata()
    assert meta["PLUGIN_NAME"] == "MD System Builder"
    assert meta["PLUGIN_VERSION"] == "0.3.8"
    assert meta["PLUGIN_AUTHOR"] == "HiroYokoyama"
    assert meta["PLUGIN_CATEGORY"] == "Utility"
    assert meta["PLUGIN_LICENSE"] == "LGPL-3.0-or-later"
    assert meta["PLUGIN_SUPPORTED_MOLEDITPY_VERSION"] == ">=5.0.0, <6.0.0"
    assert meta["PLUGIN_DEPENDENCIES"] == []


def test_no_run_function_and_an_initialize():
    functions = metadata()["_functions"]
    assert "initialize" in functions
    assert "run" not in functions


def test_package_name_matches_the_registry_id():
    name = metadata()["PLUGIN_NAME"].lower().replace(" ", "_")
    assert name == "md_system_builder"


class FakeContext:
    def __init__(self):
        self.menus = []
        self.handlers = {}
        self.windows = {}
        self.current_molecule = None
        self.plotter = None

    def add_menu_action(self, path, callback):
        self.menus.append(path)

    def register_save_handler(self, cb):
        self.handlers["save"] = cb

    def register_load_handler(self, cb):
        self.handlers["load"] = cb

    def register_document_reset_handler(self, cb):
        self.handlers["reset"] = cb

    def get_main_window(self):
        return None

    def show_status_message(self, *a):
        pass


def test_initialize_registers_menu_and_handlers():
    pytest.importorskip("PySide6")
    import md_system_builder as plugin

    ctx = FakeContext()
    plugin.initialize(ctx)
    assert ctx.menus == ["MD/MD System Builder..."]
    assert set(ctx.handlers) == {"save", "load", "reset"}
    assert ctx.handlers["save"]() == {}
    ctx.handlers["load"]({"cell": "{}", "n_atoms": 3})
    ctx.handlers["reset"]()


def test_panel_builds_and_round_trips_settings(qapp):
    pytest.importorskip("rdkit")
    from md_system_builder.host_link import CellKeeper
    from md_system_builder.panel import BuilderPanel, default_settings

    ctx = FakeContext()
    panel = BuilderPanel(ctx, CellKeeper(ctx), default_settings())
    assert [panel.tabs.tabText(i) for i in range(panel.tabs.count())] == [
        "Protein",
        "Box",
        "Pack",
        "Solvate",
        "Cell tools",
    ]
    settings = panel.read_settings()
    settings["tolerance"] = 1.7
    settings["salt"] = "KCl"
    panel.apply_settings(settings)
    assert panel.read_settings()["tolerance"] == pytest.approx(1.7)
    assert panel.read_settings()["salt"] == "KCl"
    assert "No cell" in panel.cell_label.text()

    from md_system_builder import molio

    panel._add_component(molio.from_smiles("O", name="SOL"), "SOL", 5)
    assert panel.comp_table.rowCount() == 1
    panel.region_kind.setCurrentIndex(1)
    assert panel.components[0].region.kind == "inside_sphere"
    panel.solvent_mode.setCurrentIndex(0)
    assert not panel.solvent_smiles.isEnabled()
    panel.shutdown()


def _panel(ctx, **kwargs):
    from md_system_builder.host_link import CellKeeper
    from md_system_builder.panel import BuilderPanel, default_settings

    return BuilderPanel(ctx, CellKeeper(ctx), default_settings(), **kwargs)


def test_a_cell_set_on_a_generator_preview_is_not_undone_by_the_next_generator(qapp):
    """The preview keeps the molecule it was expanded from; an edited one must not."""
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    from md_system_builder import cell_preview
    from md_system_builder.cellmeta import read_cell

    source = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(source, randomSeed=1)
    preview = Chem.Mol(source)
    preview.SetProp(cell_preview.PREVIEW_MOLECULE_PROP, "1")
    assert cell_preview.store_source_molecule(preview, source)
    ctx = FakeContext()
    ctx.current_molecule = preview
    ctx.push_undo_checkpoint = lambda: None
    panel = _panel(ctx)
    panel.box_centre.setChecked(False)
    panel.set_box()
    result = ctx.current_molecule
    assert read_cell(result).volume == pytest.approx(27000)
    assert not result.HasProp(cell_preview.PREVIEW_MOLECULE_PROP)
    assert cell_preview.stored_source_molecule(result) is None
    panel.shutdown()


def test_cell_of_an_unexpanded_crystal_is_reported(qapp):
    from types import SimpleNamespace

    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    from md_system_builder.panel import BOX_CIF

    atom = SimpleNamespace(label="Na1", element="Na", fract=(0.0, 0.0, 0.0), occupancy=1.0)
    structure = SimpleNamespace(
        name="nacl", lattice=[[5.6, 0, 0], [0, 5.6, 0], [0, 0, 5.6]], atoms=(atom,),
        cell_lengths=(5.6, 5.6, 5.6), cell_angles=(90.0, 90.0, 90.0),
        space_group="F m -3 m", is_asymmetric_unit_only=True,
    )
    ctx = FakeContext()
    ctx.current_molecule = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(ctx.current_molecule, randomSeed=1)
    ctx.push_undo_checkpoint = lambda: None
    panel = _panel(ctx, get_cif_viewer=lambda: SimpleNamespace(structure=structure))
    panel.box_mode.setCurrentText(BOX_CIF)
    panel.set_box()
    assert "only the asymmetric unit" in panel.status.text()
    structure.is_asymmetric_unit_only = False
    panel.set_box()
    assert "Cell set" in panel.status.text()
    assert "asymmetric" not in panel.status.text()
    panel.shutdown()


def test_a_new_box_keeps_the_warning_of_an_incomplete_crystal(qapp):
    import json

    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    from md_system_builder.cellmeta import PROP

    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    lattice = [[9, 0, 0], [0, 9, 0], [0, 0, 9]]
    mol.SetProp(PROP, json.dumps({"lattice": lattice, "incomplete": True}))
    ctx = FakeContext()
    ctx.current_molecule = mol
    ctx.push_undo_checkpoint = lambda: None
    panel = _panel(ctx)
    panel.refresh()
    assert "asymmetric unit" in panel.cell_label.text()
    panel.tool_wrap_atoms()
    panel.set_box()
    record = json.loads(ctx.current_molecule.GetProp(PROP))
    assert record["lattice"][0][0] == 30 and record["incomplete"] is True
    panel.shutdown()


def _water_box_mol(cell, shift=(-0.3, 5.0, 5.0), wrapped=True):
    from md_system_builder import celltools, solvate
    from md_system_builder.system import to_rdkit

    system = solvate.water_template()
    system.xyz = system.xyz + shift
    system.cell = cell
    return to_rdkit(celltools.wrap_atoms(system) if wrapped else system)


def _bonds(mol):
    import numpy as np

    xyz = mol.GetConformer().GetPositions()
    return [
        float(np.linalg.norm(xyz[b.GetBeginAtomIdx()] - xyz[b.GetEndAtomIdx()]))
        for b in mol.GetBonds()
    ]


@pytest.fixture
def boxed(qapp, monkeypatch):
    """(context, panel, questions asked); questions are answered with No."""
    pytest.importorskip("rdkit")
    from PySide6.QtWidgets import QMessageBox

    from md_system_builder import panel as panel_module

    asked = []

    def question(_parent, _title, text, *_args):
        asked.append(text)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(panel_module.QMessageBox, "question", question)
    ctx = FakeContext()
    ctx.push_undo_checkpoint = lambda: None
    ctx.clear_canvas = lambda push_to_undo=False: None
    ctx.enter_3d_viewer_mode = ctx.reset_3d_camera = lambda: None
    panel = _panel(ctx)
    yield ctx, panel, asked
    panel.shutdown()


def test_a_new_cell_joins_the_molecules_cut_by_the_old_one(boxed):
    from md_system_builder.cellmeta import PeriodicCell

    ctx, panel, asked = boxed
    ctx.current_molecule = _water_box_mol(PeriodicCell.from_lengths([10, 10, 10]))
    assert max(_bonds(ctx.current_molecule)) > 5
    panel.set_box()
    assert max(_bonds(ctx.current_molecule)) < 1.1
    assert asked == []


def test_a_cell_too_small_for_the_molecule_is_asked_about(boxed):
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    from md_system_builder.cellmeta import read_cell

    ctx, panel, asked = boxed
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCCCCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    ctx.current_molecule = mol
    for spin in panel.len_spins:
        spin.setValue(6.0)
    panel.set_box()
    assert len(asked) == 1 and "periodic images" in asked[0]
    assert read_cell(ctx.current_molecule) is None  # No: unchanged


def test_reading_a_rotated_cell_switches_to_its_vectors(boxed):
    import numpy as np

    from md_system_builder.cellmeta import PeriodicCell, read_cell
    from md_system_builder.panel import BOX_LENGTHS, BOX_VECTORS

    ctx, panel, _asked = boxed
    panel.box_centre.setChecked(False)
    cell = PeriodicCell([[0, 12, 0], [-14, 0, 0], [0, 0, 16]], origin=[1, 2, 3])
    ctx.current_molecule = _water_box_mol(cell, wrapped=False)
    panel.read_current_cell()
    assert panel.box_mode.currentText() == BOX_VECTORS
    panel.set_box()
    again = read_cell(ctx.current_molecule)
    assert np.allclose(again.lattice, cell.lattice)
    assert np.allclose(again.origin, cell.origin)
    panel.box_mode.setCurrentText(BOX_LENGTHS)
    ctx.current_molecule = _water_box_mol(PeriodicCell.from_lengths([12, 14, 16]))
    panel.read_current_cell()
    assert panel.box_mode.currentText() == BOX_LENGTHS


def test_orthorhombic_conversion_keeps_atoms_with_their_coordinates(boxed):
    import numpy as np

    from md_system_builder.cellmeta import PeriodicCell
    from md_system_builder.system import System, to_rdkit

    ctx, panel, _asked = boxed
    # Two molecules with alternating atoms in a cell turned about z.
    turn = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1.0]])
    system = System(
        ["C", "N", "O", "F"],
        np.array([[2, 2, 2], [7, 7, 7], [3.2, 2, 2], [8.3, 7, 7]]) @ turn,
        [(0, 2, 1.0), (1, 3, 1.0)],
        cell=PeriodicCell(np.diag([10.0, 11.0, 12.0]) @ turn),
    )
    ctx.current_molecule = to_rdkit(system)
    panel.tool_orthorhombic()
    mol = ctx.current_molecule
    lengths = {
        frozenset((b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol())): d
        for b, d in zip(mol.GetBonds(), _bonds(mol))
    }
    assert lengths[frozenset("CO")] == pytest.approx(1.2)
    assert lengths[frozenset("NF")] == pytest.approx(1.3)


def test_a_component_without_hydrogens_is_reported(boxed, monkeypatch):
    from md_system_builder import molio

    _ctx, panel, _asked = boxed
    errors = []
    monkeypatch.setattr(panel, "error", errors.append)
    methanol = molio.from_smiles("CO", name="MOH")
    panel._add_component(methanol, "MOH")
    assert errors == []
    panel._add_component(methanol.subset([0, 1]), "MOH")
    assert "no hydrogen" in errors[0]


def _wait(qapp, panel):
    import time

    end = time.time() + 20
    while panel.job is not None and time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert panel.job is None


def test_a_job_result_does_not_replace_another_molecule(boxed, qapp):
    from md_system_builder.cellmeta import PeriodicCell

    ctx, panel, asked = boxed
    cell = PeriodicCell.from_lengths([10, 10, 10])
    ctx.current_molecule = _water_box_mol(cell)
    panel.tool_supercell()
    other = _water_box_mol(cell, shift=(5.0, 5.0, 5.0))
    ctx.current_molecule = other
    _wait(qapp, panel)
    assert len(asked) == 1 and ctx.current_molecule is other
    panel.tool_supercell()  # nothing changed meanwhile: no question
    _wait(qapp, panel)
    assert len(asked) == 1 and ctx.current_molecule.GetNumAtoms() == 24


def test_closing_the_document_drops_the_running_job(boxed, qapp):
    from md_system_builder.cellmeta import PeriodicCell

    ctx, panel, asked = boxed
    ctx.current_molecule = _water_box_mol(PeriodicCell.from_lengths([10, 10, 10]))
    panel.tool_supercell()
    ctx.current_molecule = None
    panel.drop_job()
    _wait(qapp, panel)
    assert ctx.current_molecule is None and asked == []
