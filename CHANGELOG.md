# Changelog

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
