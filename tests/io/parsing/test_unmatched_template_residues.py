"""Residues that do not match their template as a bond graph (OpenMM's residue match).

A residue whose heavy atoms fit its template matches, and its atoms take the template index
that OpenMM gives them. A residue that does not fit, such as one missing a heavy atom, keeps
the name-based index and is listed in `Protein.unmatched_template_residues`. A residue whose
template hydrogens are only absent is not listed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from proxide.ops.transforms import concatenate_proteins_for_inter_mode
from tests._optional import requires_optional
from tests.gap_list_fixtures import UBQ_PDB, _load

REPO_ROOT = Path(__file__).resolve().parents[3]
FF14SB = REPO_ROOT / "src" / "proxide" / "assets" / "protein.ff14SB.xml"


def _residue_index(pdb: Path, chain: str, res_seq: int) -> int:
  """Index of a residue among the residues of the file, in file order."""
  order: list[tuple[str, int, str]] = []
  for line in pdb.read_text().splitlines():
    if line.startswith(("ATOM", "HETATM")):
      key = (line[21], int(line[22:26]), line[26])
      if not order or order[-1] != key:
        order.append(key)
  return order.index((chain, res_seq, " "))


def _without_atom(src: Path, dst: Path, residue_seq: int, atom: str) -> Path:
  kept = []
  for line in src.read_text().splitlines(keepends=True):
    if (
      line.startswith("ATOM")
      and int(line[22:26]) == residue_seq
      and line[12:16].strip() == atom
    ):
      continue
    kept.append(line)
  dst.write_text("".join(kept))
  return dst


def test_complete_heavy_atoms_leave_no_unmatched_residue(tmp_path):
  """Ubiquitin's residues all fit their templates, and the hydrogens are absent, which is fine."""
  protein = _load(UBQ_PDB, FF14SB)

  assert protein.unmatched_template_residues == ()


def test_residue_missing_a_heavy_atom_is_listed_and_still_parameterized(tmp_path):
  """Arg 42 without CZ does not fit its template. It is listed, and the other residues are not."""
  pdb = _without_atom(UBQ_PDB, tmp_path / "ubq_no_cz.pdb", residue_seq=42, atom="CZ")
  protein = _load(pdb, FF14SB)

  arg_index = _residue_index(pdb, "A", 42)
  assert [(i, n) for i, n, _ in protein.unmatched_template_residues] == [(arg_index, "ARG")]
  assert (arg_index, "CZ") in list(protein.missing_template_atoms)
  # The residue keeps the name-based index, so its other atoms still have charges.
  assert protein.charges is not None and np.all(np.isfinite(np.asarray(protein.charges)))


def test_join_offsets_unmatched_residue_indices_by_residue_count():
  """Concatenating two proteins keeps each unmatched residue, shifted by the residues before it."""
  protein = _load(UBQ_PDB, FF14SB)
  first = protein.replace(unmatched_template_residues=((3, "ARG", "no graph match: test"),))
  second = protein.replace(unmatched_template_residues=((5, "ASP", "no graph match: test"),))

  joined = concatenate_proteins_for_inter_mode([first, second])

  assert joined.unmatched_template_residues == (
    (3, "ARG", "no graph match: test"),
    (len(protein.aatype) + 5, "ASP", "no graph match: test"),
  )


def test_crop_of_a_per_atom_layout_makes_the_unmatched_list_unknown():
  """Crop works in atom units on the Full layout, so residue-indexed pairs cannot be shifted."""
  from proxide.ops.transforms import truncate_protein

  protein = _load(UBQ_PDB, FF14SB).replace(unmatched_template_residues=((3, "ARG", "no graph match: test"),))
  cropped = truncate_protein(protein, len(protein.aatype) // 2, strategy="center_crop")

  assert cropped.unmatched_template_residues is None
