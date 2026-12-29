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


def _two_chains_hydrogen_after_chain_b(path: Path) -> Path:
  """A water, chain A (ALA 1, GLY 2), chain B (SER 1, ALA 2), then a hydrogen of chain A's GLY 2.

  The hydrogen is written after chain B, so it is not in GLY 2's range of atoms (its atoms are
  indices 5 to 8). The reader accepts it: a residue key is only refused when it reappears in the
  same chain after a different residue (debt #1931), and chain A's GLY 2 is the last residue of
  chain A. A mapping that takes each residue's atoms from its range leaves this hydrogen out.
  """
  atoms = [("A", 100, " ", "HOH", "O", 20.0, 0.0, 0.0)]
  for chain, resseq, resname in [("A", 1, "ALA"), ("A", 2, "GLY"), ("B", 1, "SER"), ("B", 2, "ALA")]:
    for name, dx in [("N", 0.0), ("CA", 1.5), ("C", 2.5), ("O", 3.0)]:
      atoms.append((chain, resseq, " ", resname, name, dx, 0.0, 0.0))
  atoms.append(("A", 2, " ", "GLY", "H", 7.5, 1.0, 0.0))
  return _write_atoms(path, atoms)


def _three_residues_with_hydrogens(path: Path) -> Path:
  """Three residues that already carry their hydrogens (N-H and CA-H on each)."""
  atoms = []
  for k, (resseq, resname) in enumerate([(1, "ALA"), (2, "GLY"), (3, "SER")]):
    base = 3.8 * k
    for name, dx in [("N", 0.0), ("CA", 1.5), ("C", 2.5), ("O", 3.0)]:
      atoms.append(("A", resseq, " ", resname, name, base + dx, 0.0, 0.0))
    atoms.append(("A", resseq, " ", resname, "H", base + 0.0, 1.0, 0.0))
    atoms.append(("A", resseq, " ", resname, "HA", base + 1.5, 1.0, 0.0))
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


def test_hydrogen_after_chain_b_loads_as_full_and_takes_its_residue_row(tmp_path):
  p = _parse(_two_chains_hydrogen_after_chain_b(tmp_path / "h_last.pdb"))

  assert p.aatype.shape[0] == 4
  rows = np.asarray(p.atom_residue_rows)
  (h_atom,) = _atom_indices(p, "H", "GLY")
  (gly_n,) = _atom_indices(p, "N", "GLY")
  assert h_atom > gly_n + 4, "the hydrogen must lie outside the GLY residue's atom range"
  assert rows[h_atom] == rows[gly_n] >= 0
  (water,) = _atom_indices(p, "O", "HOH")
  assert rows[water] == -1
  _assert_rows_name_their_residues(p)


def test_crop_after_hydrogen_last_keeps_rows_consistent(tmp_path):
  p = _parse(_two_chains_hydrogen_after_chain_b(tmp_path / "h_last_crop.pdb"))

  cropped = truncate_protein(p, 2, strategy="center_crop")

  _assert_rows_name_their_residues(cropped)


def test_hydrogen_file_then_crop_keeps_rows_consistent(tmp_path):
  # Hydrogen placement is switched off (proxide 0.3.1 and earlier placed them wrongly), so the
  # file carries its own hydrogens and is parsed without placement.
  path = _three_residues_with_hydrogens(tmp_path / "three_h.pdb")
  p = _parse(path)

  assert np.asarray(p.atom_residue_rows).shape == (p.coordinates.shape[0],)
  _assert_rows_name_their_residues(p)

  cropped = truncate_protein(p, 2, strategy="center_crop")

  _assert_rows_name_their_residues(cropped)
