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
    assert meta["PLUGIN_VERSION"] == "0.3.7"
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
