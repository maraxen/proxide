"""Full structures carry each atom's residue row from the parser (round 3 of debt 4511).

``FormattedFull.atom_residue_rows`` is built from the atom's (chain, residue number, insertion code)
key, not from residue ranges, so the file's atom order does not matter. A residue whose atoms are
not one contiguous range (a hydrogen listed at the end of the file) must still parse as Full, and
its atom must name its own residue row. A water has no residue row and must carry -1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from proxide import CoordFormat
from proxide.core.containers import Protein
from proxide.io.parsing.backend import load_rust
from proxide.ops.transforms import truncate_protein

_ONE_LETTER = {
  "ALA": "A", "GLY": "G", "SER": "S", "HOH": None,
}
# aatype index order of the residue table.
_AATYPE_ORDER = "ARNDCQEGHILKMFPSTWYV"


def _write_atoms(path: Path, atoms) -> Path:
  """A synthetic PDB, atoms in the given order.

  ``atoms``: (chain, resseq, icode, resname, atom_name, x, y, z) per atom.
  """
  lines = []
  for serial, (chain, resseq, icode, resname, name, x, y, z) in enumerate(atoms, start=1):
    element = name.strip()[0]
    # Waters are HETATM records, as in a real PDB: only ATOM residues have residue rows.
    record = "HETATM" if resname == "HOH" else "ATOM  "
    lines.append(
      f"{record}{serial:5d} {name:<4s} {resname:>3s} {chain}{resseq:4d}{icode}   "
      f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}"
    )
  lines.append("END")
  path.write_text("\n".join(lines) + "\n")
  return path


def _three_residues_with_hydrogen_last(path: Path) -> Path:
  """A water, then ALA 1, GLY 2, SER 3, then one hydrogen of SER 3 at the end of the file.

  The hydrogen belongs to the last residue, so its residue key does not reappear after another
  residue; the reader rejects a reappearing key (debt #1931), and this file must load. The test
  checks that the hydrogen takes SER 3's row, which the mapping must do by key, not by position.
  """
  atoms = [("A", 100, " ", "HOH", "O", 20.0, 0.0, 0.0)]
  for k, (resseq, resname) in enumerate([(1, "ALA"), (2, "GLY"), (3, "SER")]):
    base = 3.8 * k
    for name, dx in [("N", 0.0), ("CA", 1.5), ("C", 2.5), ("O", 3.0)]:
      atoms.append(("A", resseq, " ", resname, name, base + dx, 0.0, 0.0))
  atoms.append(("A", 3, " ", "SER", "H", 7.5, 1.0, 0.0))
  return _write_atoms(path, atoms)


def _three_residues(path: Path) -> Path:
  atoms = []
  for k, (resseq, resname) in enumerate([(1, "ALA"), (2, "GLY"), (3, "SER")]):
    base = 3.8 * k
    for name, dx in [("N", 0.0), ("CA", 1.5), ("C", 2.5), ("O", 3.0)]:
      atoms.append(("A", resseq, " ", resname, name, base + dx, 0.0, 0.0))
  return _write_atoms(path, atoms)


def _parse(path: Path, add_hydrogens: bool = False) -> Protein:
  return next(
    iter(
      load_rust(
        path,
        coord_format=CoordFormat.Full,
        add_hydrogens=add_hydrogens,
        populate_physics=False,
        return_type="Protein",
      )
    )
  )


def _assert_rows_name_their_residues(p: Protein) -> None:
  """Every atom with a residue row is in the residue of that row; every other atom has row -1."""
  rows = np.asarray(p.atom_residue_rows)
  assert rows.shape == (p.coordinates.shape[0],)
  aatype = np.asarray(p.aatype)
  residue_index = np.asarray(p.residue_index)
  atom_res_index = np.asarray(p.atom_res_index)
  for a, r in enumerate(rows.tolist()):
    name = str(p.res_names[a])
    if _ONE_LETTER.get(name) is None:
      assert r == -1, f"atom {a} of {name} (no residue row) has row {r}"
      continue
    assert r >= 0, f"atom {a} of {name} {atom_res_index[a]} has no residue row"
    assert r < len(aatype), f"atom {a}: row {r} is outside the {len(aatype)} residue rows"
    assert aatype[r] == _AATYPE_ORDER.index(_ONE_LETTER[name]), f"atom {a}: type of row {r}"
    assert residue_index[r] == atom_res_index[a], f"atom {a}: number of row {r}"


def _atom_indices(p: Protein, name: str, resname: str) -> list[int]:
  return [
    i
    for i in range(p.coordinates.shape[0])
    if str(p.atom_names[i]).strip() == name and str(p.res_names[i]).strip() == resname
  ]


def test_hydrogen_listed_last_loads_as_full_and_takes_its_residue_row(tmp_path):
  p = _parse(_three_residues_with_hydrogen_last(tmp_path / "h_last.pdb"))

  assert p.aatype.shape[0] == 3
  rows = np.asarray(p.atom_residue_rows)
  (h_atom,) = _atom_indices(p, "H", "SER")
  (ser_n,) = _atom_indices(p, "N", "SER")
  assert rows[h_atom] == rows[ser_n] >= 0
  (water,) = _atom_indices(p, "O", "HOH")
  assert rows[water] == -1
  _assert_rows_name_their_residues(p)


def test_crop_after_hydrogen_last_keeps_rows_consistent(tmp_path):
  p = _parse(_three_residues_with_hydrogen_last(tmp_path / "h_last_crop.pdb"))

  cropped = truncate_protein(p, 2, strategy="center_crop")

  _assert_rows_name_their_residues(cropped)


def test_add_hydrogens_then_crop_keeps_rows_consistent(tmp_path):
  path = _three_residues(tmp_path / "three.pdb")
  p = _parse(path, add_hydrogens=True)

  assert np.asarray(p.atom_residue_rows).shape == (p.coordinates.shape[0],)
  _assert_rows_name_their_residues(p)

  cropped = truncate_protein(p, 2, strategy="center_crop")

  _assert_rows_name_their_residues(cropped)
