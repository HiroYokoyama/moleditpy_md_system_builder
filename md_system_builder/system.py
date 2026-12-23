"""A plain numpy description of a molecular system, and its RDKit round trip.

Every tab works on :class:`System`: elements, Cartesian positions, bonds, formal
charges and per-atom residue data (molecule index, residue name and number, atom
name, chain).  Converting to an RDKit molecule happens once, at the end of an
operation, so packing tens of thousands of atoms never touches RDKit per atom
more than once.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .cellmeta import SITE_PROPERTIES, PeriodicCell, merge_notes, read_cell, write_cell
from .elements import atomic_mass

# Residue names this plugin gives to molecules without one.
DEFAULT_RESNAME = "MOL"


@dataclass
class System:
    elements: list[str] = field(default_factory=list)
    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    bonds: list[tuple[int, int, float]] = field(default_factory=list)  # (i, j, order)
    charges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    mol_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    resnames: list[str] = field(default_factory=list)
    resnums: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    atom_names: list[str] = field(default_factory=list)
    chains: list[str] = field(default_factory=list)
    cell: PeriodicCell | None = None
    icodes: list[str] = field(default_factory=list)
    #: What a crystal lacks (PeriodicCell.notes); kept when the cell is replaced.
    notes: dict = field(default_factory=dict)
    #: Per atom, the SITE_PROPERTIES it carries.
    site_notes: list[dict] = field(default_factory=list)

    def __post_init__(self):
        n = len(self.elements)
        self.xyz = np.asarray(self.xyz, dtype=float).reshape(n, 3)
        self.charges = _fill(self.charges, n, 0, int)
        self.mol_index = _fill(self.mol_index, n, 0, int)
        self.resnums = _fill(self.resnums, n, 1, int)
        if len(self.resnames) != n:
            self.resnames = [DEFAULT_RESNAME] * n
        if len(self.atom_names) != n:
            self.atom_names = default_atom_names(self.elements)
        if len(self.chains) != n:
            self.chains = ["A"] * n
        if len(self.icodes) != n:
            self.icodes = [""] * n
        if len(self.site_notes) != n:
            self.site_notes = [{} for _ in range(n)]

    # -- basics -----------------------------------------------------------

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    @property
    def n_molecules(self) -> int:
        return len(np.unique(self.mol_index)) if self.n_atoms else 0

    def total_mass(self) -> float:
        return float(sum(atomic_mass(e) for e in self.elements))

    def net_charge(self) -> int:
        return int(self.charges.sum())

    def molecules(self) -> list[np.ndarray]:
        """Atom indices of each molecule, in molecule order."""
        if not self.n_atoms:
            return []
        order = np.argsort(self.mol_index, kind="stable")
        ids = self.mol_index[order]
        cuts = np.flatnonzero(np.diff(ids)) + 1
        return list(np.split(order, cuts))

    def copy(self) -> System:
        return System(
            list(self.elements),
            self.xyz.copy(),
            list(self.bonds),
            self.charges.copy(),
            self.mol_index.copy(),
            list(self.resnames),
            self.resnums.copy(),
            list(self.atom_names),
            list(self.chains),
            None if self.cell is None else self.cell.copy(),
            list(self.icodes),
            dict(self.notes),
            list(self.site_notes),
        )

    def subset(self, keep) -> System:
        """The atoms in ``keep`` (sorted, unique), with bonds and molecule indices renumbered."""
        keep = np.asarray(sorted({int(i) for i in keep}), dtype=int)
        remap = -np.ones(self.n_atoms, dtype=int)
        remap[keep] = np.arange(len(keep))
        bonds = [
            (int(remap[i]), int(remap[j]), o)
            for i, j, o in self.bonds
            if remap[i] >= 0 and remap[j] >= 0
        ]
        _, mol_index = np.unique(self.mol_index[keep], return_inverse=True)
        return System(
            [self.elements[i] for i in keep],
            self.xyz[keep],
            bonds,
            self.charges[keep],
            mol_index.astype(int),
            [self.resnames[i] for i in keep],
            self.resnums[keep],
            [self.atom_names[i] for i in keep],
            [self.chains[i] for i in keep],
            None if self.cell is None else self.cell.copy(),
            [self.icodes[i] for i in keep],
            dict(self.notes),
            [self.site_notes[i] for i in keep],
        )

    def residue_counts(self) -> list[tuple[str, int]]:
        """(residue name, molecule count) for consecutive runs of identical molecules."""
        runs: list[tuple[str, int]] = []
        for atoms in self.molecules():
            name = self.resnames[int(atoms[0])]
            if name in _AMINO_ACIDS and len({int(self.resnums[k]) for k in atoms}) > 1:
                name = "protein"
            if runs and runs[-1][0] == name:
                runs[-1] = (name, runs[-1][1] + 1)
            else:
                runs.append((name, 1))
        return runs


def _fill(values, n, default, dtype):
    arr = np.asarray(values, dtype=dtype).reshape(-1)
    if len(arr) != n:
        arr = np.full(n, default, dtype=dtype)
    return arr


# Name endings after the numbers run out, such as 0A0; no L or R, as in Cl and Br.
_NAME_CHARACTERS = "0123456789ABCDEFGHIJKMNOPQSTUVWXYZ"


def default_atom_names(elements) -> list[str]:
    """Element and number (C1, C2, ...), at most four characters and not repeated."""
    counts = {}
    names = []
    for el in elements:
        counts[el] = counts.get(el, 0) + 1
        names.append((el + _name_ending(counts[el], 4 - len(el)))[:4])
    return names


def _name_ending(count: int, width: int) -> str:
    if count < 10**width:
        return str(count)
    endings = _LONG_ENDINGS.get(width)
    if endings is None:
        endings = [
            "".join(ending)
            for ending in itertools.product("0123456789", *[_NAME_CHARACTERS] * (width - 1))
            if not "".join(ending).isdigit()
        ]
        _LONG_ENDINGS[width] = endings
    if not endings:
        return str(count)[:width]
    return endings[(count - 10**width) % len(endings)]


_LONG_ENDINGS = {}


def concatenate(parts: list[System], cell: PeriodicCell | None = None) -> System:
    """Join systems in order; molecule indices and residue numbers continue.

    The first part keeps its residue numbers (unless some are below 1).
    """
    elements, xyz, bonds, charges, mol_index = [], [], [], [], []
    resnames, resnums, names, chains, icodes, site_notes = [], [], [], [], [], []
    atom_offset = 0
    mol_offset = 0
    res_offset = 0
    for part in parts:
        if part.n_atoms == 0:
            continue
        elements.extend(part.elements)
        xyz.append(part.xyz)
        bonds.extend((i + atom_offset, j + atom_offset, o) for i, j, o in part.bonds)
        charges.append(part.charges)
        _, norm_mol = np.unique(part.mol_index, return_inverse=True)
        mol_index.append(norm_mol.astype(int) + mol_offset)
        resnames.extend(part.resnames)
        # Keep each part's own numbering pattern but never overlap the previous part.
        lowest = int(part.resnums.min())
        shift = 0 if not resnums and lowest >= 1 else 1 - lowest + res_offset
        resnums.append(part.resnums + shift)
        names.extend(part.atom_names)
        chains.extend(part.chains)
        icodes.extend(part.icodes)
        site_notes.extend(part.site_notes)
        atom_offset += part.n_atoms
        mol_offset += part.n_molecules
        res_offset = int(resnums[-1].max())
    if not elements:
        return System(cell=cell)
    return System(
        elements,
        np.vstack(xyz),
        bonds,
        np.concatenate(charges),
        np.concatenate(mol_index),
        resnames,
        np.concatenate(resnums),
        names,
        chains,
        cell,
        icodes,
        merge_notes(*(part.notes for part in parts if part.n_atoms)),
        site_notes,
    )


def perceive_molecules(n_atoms: int, bonds) -> np.ndarray:
    """Connected components of the bond graph; molecule index per atom, in atom order."""
    parent = list(range(n_atoms))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in bonds:
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n_atoms)], dtype=int)
    _, first = np.unique(roots, return_index=True)
    order = {int(roots[k]): rank for rank, k in enumerate(sorted(first))}
    return np.array([order[int(r)] for r in roots], dtype=int)


# ---------------------------------------------------------------------------
# RDKit round trip
# ---------------------------------------------------------------------------


def _residue_infos(mol) -> list:
    """Residue info per atom, taken from a bonded neighbour where an atom has none."""
    infos = [atom.GetPDBResidueInfo() for atom in mol.GetAtoms()]
    queue = [k for k, info in enumerate(infos) if info is not None]
    if len(queue) == len(infos):
        return infos
    for k in queue:  # grows while it is read
        for neighbour in mol.GetAtomWithIdx(k).GetNeighbors():
            other = neighbour.GetIdx()
            if infos[other] is None:
                infos[other] = infos[k]
                queue.append(other)
    return infos


def _name_unnamed_atoms(elements, names, residues) -> None:
    """Give empty atom names a default that is free in their residue."""
    used = {}
    for name, residue in zip(names, residues):
        used.setdefault(residue, set()).add(name)
    counts = {}
    for k, name in enumerate(names):
        while not name:
            key = (residues[k], elements[k])
            counts[key] = counts.get(key, 0) + 1
            name = elements[k] + _name_ending(counts[key], 4 - len(elements[k]))
            name = name[:4]
            if name in used[residues[k]] and counts[key] < 10000:
                name = ""
        used[residues[k]].add(name)
        names[k] = name


def from_rdkit(mol, resname: str | None = None, conf_id: int = -1) -> System:
    """System from an RDKit molecule (needs a conformer).

    Residue data comes from the atoms' PDB residue info when present; an atom without it
    joins the residue it is bonded to. Without any, each connected fragment is one
    molecule named ``resname`` (or ``MOL``).
    """
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("The molecule has no atoms.")
    if mol.GetNumConformers() == 0:
        raise ValueError("The molecule has no 3D coordinates. Generate 3D first.")
    conf = mol.GetConformer(conf_id)
    n = mol.GetNumAtoms()
    xyz = np.array(conf.GetPositions(), dtype=float).reshape(n, 3)
    elements = []
    charges = np.zeros(n, dtype=int)
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if atom.HasProp("custom_symbol"):
            custom = atom.GetProp("custom_symbol").strip()
            if custom:
                symbol = custom
        elements.append(symbol)
        charges[atom.GetIdx()] = atom.GetFormalCharge()
    bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), float(b.GetBondTypeAsDouble()))
        for b in mol.GetBonds()
    ]
    mol_index = perceive_molecules(n, bonds)

    resnames, resnums, names, chains, icodes = [], [], [], [], []
    infos = _residue_infos(mol)
    have_info = any(info is not None for info in infos)
    last_number = max((i.GetResidueNumber() for i in infos if i is not None), default=0)
    for k, info in enumerate(infos if have_info else ()):
        if info is None:  # a molecule of which no atom has residue data
            resnames.append(resname or DEFAULT_RESNAME)
            resnums.append(last_number + 1 + int(mol_index[k]))
            names.append("")
            chains.append("A")
            icodes.append("")
            continue
        resnames.append(
            (info.GetResidueName() or DEFAULT_RESNAME).strip() or DEFAULT_RESNAME
        )
        resnums.append(int(info.GetResidueNumber()))
        own = mol.GetAtomWithIdx(k).GetPDBResidueInfo() is not None
        names.append((info.GetName() or "").strip() if own else "")
        chains.append((info.GetChainId() or "A").strip() or "A")
        icodes.append((info.GetInsertionCode() or "").strip())
    if not have_info:
        name = (resname or DEFAULT_RESNAME)[:4]
        resnames = [name] * n
        resnums = list(mol_index + 1)
        names = default_atom_names(elements)
        chains = ["A"] * n
        icodes = [""] * n
    else:
        _name_unnamed_atoms(elements, names, list(zip(chains, resnums, icodes)))
        if resname:
            resnames = [resname[:4]] * n

    cell = read_cell(mol)
    system = System(
        elements,
        xyz,
        bonds,
        charges,
        mol_index,
        resnames,
        np.asarray(resnums, dtype=int),
        names,
        chains,
        cell,
        icodes,
        {} if cell is None else dict(cell.notes),
        [
            {name: atom.GetProp(name) for name in SITE_PROPERTIES if atom.HasProp(name)}
            for atom in mol.GetAtoms()
        ],
    )
    return system


_BOND_TYPES = None


def _bond_type(order: float):
    from rdkit import Chem

    global _BOND_TYPES
    if _BOND_TYPES is None:
        _BOND_TYPES = {
            1.0: Chem.BondType.SINGLE,
            1.5: Chem.BondType.AROMATIC,
            2.0: Chem.BondType.DOUBLE,
            3.0: Chem.BondType.TRIPLE,
        }
    return _BOND_TYPES.get(float(order), Chem.BondType.SINGLE)


def to_rdkit(system: System):
    """RDKit molecule with conformer, PDB residue info and the ``moleditpy_cell`` property."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    rw = Chem.RWMol()
    for k, el in enumerate(system.elements):
        symbol = el
        if _is_rdkit_element(symbol):
            atom = Chem.Atom(symbol)
        else:
            atom = Chem.Atom(0)
            atom.SetProp("custom_symbol", symbol)
        atom.SetFormalCharge(int(system.charges[k]))
        atom.SetNoImplicit(True)
        for name, value in system.site_notes[k].items():
            atom.SetProp(name, value)
        info = Chem.AtomPDBResidueInfo()
        info.SetName(_pdb_atom_name(system.atom_names[k], el))
        info.SetResidueName(system.resnames[k][:4])
        info.SetResidueNumber(int(system.resnums[k]))
        info.SetChainId(system.chains[k][:1] or "A")
        if system.icodes[k]:
            info.SetInsertionCode(system.icodes[k][:1])
        info.SetSerialNumber(k + 1)
        info.SetIsHeteroAtom(system.resnames[k] not in _AMINO_ACIDS)
        atom.SetMonomerInfo(info)
        rw.AddAtom(atom)
    for i, j, order in system.bonds:
        if rw.GetBondBetweenAtoms(int(i), int(j)) is None:
            rw.AddBond(int(i), int(j), _bond_type(order))
    mol = rw.GetMol()
    for i, j, order in system.bonds:
        if float(order) == 1.5:
            bond = mol.GetBondBetweenAtoms(int(i), int(j))
            bond.SetIsAromatic(True)
            mol.GetAtomWithIdx(int(i)).SetIsAromatic(True)
            mol.GetAtomWithIdx(int(j)).SetIsAromatic(True)
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001 - keep an unsanitized but complete molecule
        mol.UpdatePropertyCache(strict=False)
    conf = Chem.Conformer(system.n_atoms)
    conf.Set3D(True)
    for k, (x, y, z) in enumerate(system.xyz):
        conf.SetAtomPosition(k, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    cell = system.cell
    if cell is not None:
        cell = cell.copy()
        cell.notes = dict(system.notes)
    write_cell(mol, cell)
    return mol


_AMINO_ACIDS = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "HID",
    "HIE",
    "HIP",
    "CYX",
    "ACE",
    "NME",
    "ASH",
    "GLH",
    "LYN",
    "CYM",
    "HYP",
    "NHE",
}


def _is_rdkit_element(symbol: str) -> bool:
    from .elements import is_known

    return is_known(symbol)


def _pdb_atom_name(name: str, element: str) -> str:
    """PDB columns 13-16: one-letter elements start in column 14."""
    name = (name or element)[:4]
    if len(name) < 4 and len(element) == 1:
        return f" {name:<3}"
    return f"{name:<4}"
