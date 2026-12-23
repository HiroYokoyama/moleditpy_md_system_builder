# Changelog

## 0.3.8 — 2026-12-23

### Wrong results

- Supercell, Set cell, Solvate and Pack with a fixed solute broke molecules that
  "Wrap atoms" had cut at the faces of the old cell: their halves ended up in
  different places of the larger cell and Unwrap could not join them again.
  They are made whole first now. Rebuild supercells and boxes made from
  atom-wrapped structures.
- Prepare Protein put charged chain ends on top of a peptide bond when the
  neighbour was a modified residue (MSE, SEP, a glycan). It stops now and names
  both residues. NH2 is read as the amide cap NHE, and a new option (off by
  default) reads selenomethionine (MSE) as methionine. Prepare proteins with
  modified residues again.
- Prepare Protein took ions from a PDB file as neutral, so Solvate added the
  wrong number of counter-ions. One-atom ions without a charge get their usual
  one (Ca2+, Zn2+, Cl-), and the report lists them and every other kept group
  whose charge was taken as 0. Prepare and solvate again when the protein came
  with metal ions or charged ligands.
- Set cell, Solvate and Pack accepted a box smaller than the molecule, which then
  overlapped its own periodic images. Pack stops for a component that cannot
  fit; for the current molecule a question appears. Check systems built with
  explicit lengths.
- Convert to an orthorhombic cell could give atoms the coordinates of others when
  the atoms of a molecule did not follow each other.
- Crystal waters kept by Prepare Protein stayed oxygen atoms without a word. They
  get their hydrogens now, and the report counts them.
- One atom without residue data (a hydrogen added by another tool) dropped the
  residue names of the whole structure. It joins the residue it is bonded to.
- A component without hydrogens (a MOL or PDB file of heavy atoms) is reported:
  its mass, and so the count from a density, is too low.
- A cell read with "Read current cell" lost the direction of its vectors and its
  corner on Set cell. The vectors are used when lengths and angles do not suffice.

### Fixed

- The result of a job no longer replaces a molecule that was changed or opened
  while it ran: a question appears. Closing the document cancels the job.
- GRO files of strongly skewed cells are written with the reduced box vectors that
  GROMACS requires. The cell is an equivalent one, the coordinates are the same.
- The solute, or the first molecule of a supercell, keeps its residue numbers
  instead of restarting at 1. Numbers below 1 are still shifted.
- Atom names no longer repeat in molecules with 1000 or more atoms of an element.

## 0.3.7 — 2026-12-23

- Solvate with a molecule other than water reaches the density asked for, or
  says that it does not. The distance kept from the solute (2.4 Angstrom) was
  also kept between solvent molecules, hydrogens included, so random packing
  stopped early: a methanol box at the tab's own values held about 60 % of the
  molecules, and only the number placed was shown. Rebuild such boxes, or check
  their density; boxes that went through NPT until the density was steady are
  not affected. Water boxes were never affected.
- The result line now gives the count and the density requested and reached,
  and a warning appears below 95 % of the density.

## 0.3.6 — 2026-12-23

- A crystal or supercell that an input generator shows in the 3D view now
  arrives here with its cell, when that generator uses the periodic modules
  1.6.1. The cell no longer has to be set by hand before packing, wrapping or
  solvating.
- A cell set, scaled or cleared here on a structure that an input generator
  had drawn is kept. The generator used to go back to the molecule it had
  remembered. Regenerate inputs written after such a change.
- A crystal of which only the asymmetric unit could be read is reported as
  such, and that note, vacancies, partial occupancies and deuterium labels go
  along to the input generator through the cell tools, packing and solvation.
- "From the CIF Viewer panel" says so when the viewer holds only the
  asymmetric unit of the crystal, since atoms may then be missing.
- An atom with the symbol D counts with its own mass (2.014) instead of 1.

## 0.3.5 — 2026-12-14

Metadata release: added CITATION.cff so Zenodo records list the
correct author. No code or behaviour changes.

## 0.3.4 — 2026-12-14

Metadata release: README now carries the Zenodo concept DOI badge
(10.5281/zenodo.25158927) so the shipped ZIP README includes it. No code
or behaviour changes.

## 0.3.3 — 2026-12-14

Metadata release: Zenodo DOI archiving enabled. No code or behaviour changes.
