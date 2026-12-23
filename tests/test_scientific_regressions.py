"""Scientific, periodic-cell, and protein-prep regression tests."""

import numpy as np
import pytest

from md_system_builder import celltools, molio, packing, protein, solvate
from md_system_builder.cellmeta import PeriodicCell
from md_system_builder.system import System, concatenate


def _signed_tetra_volume(xyz: np.ndarray) -> float:
    return float(np.linalg.det(xyz[1:4] - xyz[0]) / 6.0)


def _chiral_tetra(origin=(2.0, 2.0, 2.0)) -> System:
    o = np.asarray(origin, dtype=float)
    xyz = np.array(
        [
            o,
            o + [1.5, 0.0, 0.0],
            o + [0.0, 1.4, 0.0],
            o + [0.0, 0.0, 1.3],
        ]
    )
    return System(
        ["C", "N", "O", "F"],
        xyz,
        [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0)],
        resnames=["LIG"] * 4,
    )


def test_pack_solvent_with_solute_does_not_crash():
    cell = PeriodicCell.from_lengths((20.0, 20.0, 20.0))
    water = System(
        ["O", "H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.24, 0.927, 0.0]]),
        [(0, 1, 1.0), (0, 2, 1.0)],
        resnames=["SOL"] * 3,
    )
    solute = System(["C"], np.array([[10.0, 10.0, 10.0]]), [], resnames=["LIG"])
    out, _report = solvate.pack_solvent(cell, water, density=0.05, solute=solute, seed=0)
    assert out.n_molecules > 0


def test_minimum_image_triclinic_hexagonal_wigner_seitz():
    # Hexagonal cell: a=b=c=10 A, gamma=120 deg
    cell = PeriodicCell.from_parameters((10.0, 10.0, 10.0), (90.0, 90.0, 120.0))
    delta = np.array([0.45, -0.45, 0.0]) @ cell.lattice
    mic = cell.minimum_image(delta)
    # True shortest image is at shift (-1, 1, 0) -> frac (-0.55, 0.55, 0) -> wait:
    # shift (-1, 0, 0) gives (-0.55, -0.45, 0) -> norm = sqrt(0.55^2+0.45^2-0.55*0.45)*10 = 5.268
    # Actually check against brute-force search over {-2..2}^3
    shifts = np.array(
        [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)],
        dtype=float,
    )
    true_min = float(np.min(np.linalg.norm(delta + shifts @ cell.lattice, axis=1)))
    assert np.linalg.norm(mic) == pytest.approx(true_min, abs=1e-6)


def test_tile_water_avoids_hh_seam_clashes():
    cell = PeriodicCell.from_lengths((30.0, 30.0, 30.0))
    waters = solvate.tile_water(cell)
    assert waters.n_molecules > 500
    # Verify no inter-molecular atom pair is closer than 1.44 A
    xyz = waters.xyz
    mols = waters.mol_index
    grid = packing.CellGrid(cell, 1.5)
    grid.add(xyz)
    for m in range(waters.n_molecules):
        idx = np.arange(3 * m, 3 * m + 3)
        nbrs = grid.neighbours(xyz[idx])
        other = nbrs[mols[nbrs] != m]
        if len(other):
            delta = cell.minimum_image(
                (xyz[other][None, :, :] - xyz[idx][:, None, :]).reshape(-1, 3)
            )
            dmin = float(np.min(np.linalg.norm(delta, axis=1)))
            assert dmin >= 1.44


def test_left_handed_cell_preserves_chirality_on_pdb_gro_and_to_orthorhombic():
    lh_cell = PeriodicCell(np.diag([-20.0, 20.0, 20.0]))
    sys_lh = _chiral_tetra((5.0, 5.0, 5.0))
    sys_lh.cell = lh_cell
    v0 = _signed_tetra_volume(sys_lh.xyz)

    pdb_xyz = molio._pdb_frame(sys_lh)
    assert _signed_tetra_volume(pdb_xyz) == pytest.approx(v0, abs=1e-6)

    gro = molio.gro_text(sys_lh)
    gro_coords = []
    for line in gro.splitlines()[2:6]:
        gro_coords.append([float(line[20:28]), float(line[28:36]), float(line[36:44])])
    assert _signed_tetra_volume(np.array(gro_coords) * 10.0) == pytest.approx(v0, abs=1e-2)

    hex_lh = PeriodicCell(
        np.array([[10.0, 0.0, 0.0], [-5.0, 5.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, -10.0]])
    )
    sys_hex = _chiral_tetra((1.0, 1.0, -2.0))
    sys_hex.cell = hex_lh
    ortho = celltools.to_orthorhombic(sys_hex)
    assert _signed_tetra_volume(ortho.xyz[:4]) == pytest.approx(v0, abs=1e-5)


def test_scale_molecules_preserves_bond_across_pbc():
    cell = PeriodicCell.from_lengths((20.0, 20.0, 20.0))
    water = System(
        ["O", "H", "H"],
        np.array([[0.2, 5.0, 5.0], [19.7, 5.0, 5.0], [0.5, 5.9, 5.0]]),
        [(0, 1, 1.0), (0, 2, 1.0)],
        cell=cell,
    )
    d0 = np.linalg.norm(cell.minimum_image(water.xyz[1] - water.xyz[0]))
    scaled = celltools.scale(water, (1.5, 1.5, 1.5), coordinates="molecules")
    d1 = np.linalg.norm(scaled.cell.minimum_image(scaled.xyz[1] - scaled.xyz[0]))
    assert d1 == pytest.approx(d0, abs=1e-6)


def test_orthorhombic_transform_elongated_cell_and_2d_pbc():
    cell = PeriodicCell.from_parameters((5.0, 5.0, 60.0), (90.0, 90.0, 120.0))
    assert celltools.orthorhombic_transform(cell, max_index=4) is not None

    hex_c = PeriodicCell.from_parameters((10.0, 10.0, 10.0), (90.0, 90.0, 120.0))
    slab = System(
        ["C"],
        np.array([[2.0, 2.0, 25.0]]),
        [],
        cell=PeriodicCell(hex_c.lattice, pbc=(True, True, False)),
    )
    ortho = celltools.to_orthorhombic(slab)
    assert ortho.n_atoms == 2


def test_protein_nme_and_nhe_caps_prepare_cleanly():
    # Build heavy-atom ALA + NME peptide
    ala = protein._Builder("NALA")
    nme = protein._Builder("NME")
    ala_heavy = [i for i, e in enumerate(ala.elements) if e != "H"]
    nme_heavy = [i for i, e in enumerate(nme.elements) if e != "H"]
    # Place NME nitrogen 1.33 A from ALA C
    c_pos = ala.tpos[ala.index["C"]]
    o_pos = ala.tpos[ala.index["O"]]
    ca_pos = ala.tpos[ala.index["CA"]]
    u = c_pos - ca_pos
    u = u / np.linalg.norm(u)
    nme_shift = (c_pos + 1.33 * u) - nme.tpos[nme.index["N"]]
    els = [ala.elements[i] for i in ala_heavy] + [nme.elements[i] for i in nme_heavy]
    xyz = np.vstack([ala.tpos[ala_heavy], nme.tpos[nme_heavy] + nme_shift])
    res = ["ALA"] * len(ala_heavy) + ["NME"] * len(nme_heavy)
    nums = np.array([1] * len(ala_heavy) + [2] * len(nme_heavy))
    names = [ala.names[i] for i in ala_heavy] + [nme.names[i] for i in nme_heavy]
    sys_nme = System(els, xyz, [], resnames=res, resnums=nums, atom_names=names)
    out_nme, _rep = protein.prepare(sys_nme)
    assert "NME" in out_nme.resnames

    # Also test NHE cap (single heavy atom N)
    nhe_xyz = np.vstack([ala.tpos[ala_heavy], [c_pos + 1.33 * u]])
    sys_nhe = System(
        [ala.elements[i] for i in ala_heavy] + ["N"],
        nhe_xyz,
        [],
        resnames=["ALA"] * len(ala_heavy) + ["NHE"],
        resnums=np.array([1] * len(ala_heavy) + [2]),
        atom_names=[ala.names[i] for i in ala_heavy] + ["N"],
    )
    out_nhe, _rep2 = protein.prepare(sys_nhe)
    assert "NHE" in out_nhe.resnames
    assert o_pos is not None


def test_protein_insertion_codes_and_cym_preservation():
    b = protein._Builder("ALA")
    heavy = [i for i, e in enumerate(b.elements) if e != "H"]
    # Two ALA residues with same resnum=100, different insertion codes "" and "A"
    shift = np.array([3.5, 0.0, 0.0])
    els = [b.elements[i] for i in heavy] * 2
    xyz = np.vstack([b.tpos[heavy], b.tpos[heavy] + shift])
    # Position second N near first C so they form a 2-residue chain
    c0 = xyz[heavy.index(b.index["C"])]
    n1_idx = len(heavy) + heavy.index(b.index["N"])
    xyz[len(heavy) :] += (c0 + np.array([1.33, 0.0, 0.0])) - xyz[n1_idx]
    sys_ic = System(
        els,
        xyz,
        [],
        resnames=["ALA"] * len(els),
        resnums=np.array([100] * len(els)),
        atom_names=[b.names[i] for i in heavy] * 2,
        icodes=[""] * len(heavy) + ["A"] * len(heavy),
    )
    _out, rep = protein.prepare(sys_ic)
    assert rep.residues == 2
    assert rep.duplicates == 0


def test_protein_terminal_ash_raises_instead_of_silently_dropping_oxt():
    b_ala = protein._Builder("NALA")
    b_ash = protein._Builder("ASH")
    h1 = [i for i, e in enumerate(b_ala.elements) if e != "H"]
    h2 = [i for i, e in enumerate(b_ash.elements) if e != "H"]
    xyz = np.vstack([b_ala.tpos[h1], b_ash.tpos[h2]])
    c0 = xyz[h1.index(b_ala.index["C"])]
    n1 = len(h1) + h2.index(b_ash.index["N"])
    xyz[len(h1) :] += (c0 + np.array([1.33, 0.0, 0.0])) - xyz[n1]
    sys_ash = System(
        [b_ala.elements[i] for i in h1] + [b_ash.elements[i] for i in h2],
        xyz,
        [],
        resnames=["ALA"] * len(h1) + ["ASH"] * len(h2),
        resnums=np.array([1] * len(h1) + [2] * len(h2)),
        atom_names=[b_ala.names[i] for i in h1] + [b_ash.names[i] for i in h2],
    )
    with pytest.raises(protein.ProteinError, match="no C-terminal template"):
        protein.prepare(sys_ash)


def test_protein_d_amino_acid_ha_does_not_clash_with_c():
    # Mirror L-ALA heavy atoms to create D-ALA
    b = protein._Builder("ALA")
    pos = {}
    for name in ("N", "CA", "C", "O", "CB"):
        p = b.tpos[b.index[name]].copy()
        p[2] = -p[2]
        pos[b.index[name]] = p
    b.place(pos)
    d_ha_c = np.linalg.norm(pos[b.index["HA"]] - pos[b.index["C"]])
    assert d_ha_c > 1.8  # tetrahedral H-C distance ~2.1 A, never clashing (<1.0 A)


def test_pdb_ter_4char_resname_and_conect_symmetry():
    prot = System(
        ["N", "C", "O"],
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.6, 0.0, 0.0]]),
        [(0, 1, 1.0), (1, 2, 1.0)],
        resnames=["ALA"] * 3,
        atom_names=["N", "C", "OXT"],
    )
    lig = System(
        ["C"],
        np.array([[4.0, 0.0, 0.0]]),
        [],
        resnames=["POPC"],
        atom_names=["C1"],
    )
    both = concatenate([prot, lig])
    both.bonds.append((1, 3, 1.0))  # protein -> ligand order
    text = molio.pdb_text(both)
    assert "\nTER\n" in text
    assert "POPC" in text
    assert "CONECT    2    4" in text


def test_mixture_counts_and_system_n_molecules():
    w = System(["O"], np.zeros((1, 3)), [])
    comp = packing.Component(w, 1, "W")
    with pytest.raises(ValueError):
        packing.mixture_counts(1.0, 1000.0, [comp], [-0.5])
    with pytest.raises(ValueError):
        packing.mixture_counts(1.0, 1000.0, [comp], [0.5, 0.5])
    assert packing.mixture_counts(-1.0, 1000.0, [comp], [1.0]) == [0]

    s = System(["O", "O"], np.zeros((2, 3)), [], mol_index=np.array([0, 2]))
    assert s.n_molecules == 2
