"""Residues the graph match reports, with the reason, instead of matching them silently.

Each case edits the protonated 1UBQ fixture (tests/data/1UBQ_protonated.pdb) and parses it. The
residue numbers are the PDB's, and the parsed residue indices are 0-based in file order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat, OutputSpec, parse_structure
from proxide.io.parsing.backend import _remap_residue_pairs

REPO_ROOT = Path(__file__).resolve().parents[3]
FF14SB = REPO_ROOT / "src" / "proxide" / "assets" / "protein.ff14SB.xml"
UBQ_PROTONATED = REPO_ROOT / "tests" / "data" / "1UBQ_protonated.pdb"


def _atoms(lines: list[str]) -> list[str]:
  return [line for line in lines if line.startswith("ATOM")]


def _resnum(line: str) -> int:
  return int(line[22:26])


def _atom_name(line: str) -> str:
  return line[12:16].strip()


def _xyz(line: str) -> np.ndarray:
  return np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])


def _with_position(line: str, pos: np.ndarray) -> str:
  return f"{line[:30]}{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}{line[54:]}"


def _write(lines: list[str], path: Path) -> Path:
  path.write_text("".join(lines) + "END\n")
  return path


def _parse(path: Path, force_field: Path = FF14SB):
  spec = OutputSpec(
    coord_format=CoordFormat.Full,
    parameterize_md=True,
    force_field=str(force_field),
    add_hydrogens=False,
  )
  return parse_structure(str(path), spec)


def _lines() -> list[str]:
  return UBQ_PROTONATED.read_text().splitlines(keepends=True)


def test_heavy_only_hydrogen_bonded_to_two_atoms_is_listed(tmp_path: Path):
  """LEU43 with HG deleted (so the heavy-atom-only path runs) and HB2 moved between CB and CA.

  HB2 then has three bonds. Before the check existed, the heavy-atom-only path discarded every
  hydrogen bond and the residue was not listed.
  """
  lines = _lines()
  cb = next(_xyz(x) for x in _atoms(lines) if _resnum(x) == 43 and _atom_name(x) == "CB")
  ca = next(_xyz(x) for x in _atoms(lines) if _resnum(x) == 43 and _atom_name(x) == "CA")
  target = (cb + ca) / 2 + np.array([0.0, 0.0, 0.7])
  edited = []
  for line in lines:
    if line.startswith("ATOM") and _resnum(line) == 43 and _atom_name(line) == "HG":
      continue
    if line.startswith("ATOM") and _resnum(line) == 43 and _atom_name(line) == "HB2":
      line = _with_position(line, target)
    edited.append(line)
  protein = _parse(_write(edited, tmp_path / "leu43_hb2.pdb"))
  listed = {idx: (name, reason) for idx, name, reason in protein.unmatched_template_residues}
  assert 42 in listed, protein.unmatched_template_residues
  name, reason = listed[42]
  assert name == "LEU"
  assert reason.startswith("hydrogen bonds:"), reason


def test_chain_gap_neighbours_are_listed_as_external_bonds_ignored_and_keep_the_graph_index(
  tmp_path: Path,
):
  """Residue 30 deleted: residues 29 and 31 lost their external bond across the gap.

  They match with external bonds ignored, so the graph index is kept and the reason says why.
  After the deletion, residue 31 is at index 29 and residue 29 at index 28.
  """
  lines = _lines()
  edited = [line for line in lines if not (line.startswith("ATOM") and _resnum(line) == 30)]
  protein = _parse(_write(edited, tmp_path / "gap30.pdb"))
  listed = protein.unmatched_template_residues
  assert [idx for idx, _, _ in listed] == [28, 29], listed
  for _, _, reason in listed:
    assert reason == "external bonds ignored: chain gap or open end", reason


def test_ligand_bond_adding_an_external_bond_is_listed_as_more_external(tmp_path: Path):
  """A metal 2 A from the first LYS NZ. The bond is inferred, and the template has none."""
  lines = _lines()
  nz = next(_xyz(x) for x in _atoms(lines) if _atom_name(x) == "NZ")
  zn_pos = nz + np.array([2.0, 0.0, 0.0])
  zn = (
    f"HETATM{9999:5d}  ZN  ZN A 200    "
    f"{zn_pos[0]:8.3f}{zn_pos[1]:8.3f}{zn_pos[2]:8.3f}  1.00  0.00          ZN\n"
  )
  protein = _parse(_write(lines + [zn], tmp_path / "zn_near_lys.pdb"))
  lys = [(name, reason) for _, name, reason in protein.unmatched_template_residues if name == "LYS"]
  assert lys, protein.unmatched_template_residues
  assert any("more external bonds" in reason for _, reason in lys), lys


def test_faulty_template_is_an_error_that_names_the_template_and_atom(tmp_path: Path):
  """A bond in the ALA template names an atom it does not have. That is a force-field fault."""
  text = FF14SB.read_text()
  bad = text.replace(
    '<Bond atomName1="N" atomName2="H"/>',
    '<Bond atomName1="N" atomName2="HX9"/>',
    1,
  )
  assert bad != text, "the ALA template bond line was not found"
  bad_ff = tmp_path / "bad_ff14SB.xml"
  bad_ff.write_text(bad)
  with pytest.raises(Exception, match=r"ALA.*HX9|HX9.*ALA"):
    _parse(UBQ_PROTONATED, force_field=bad_ff)


def test_chain_filter_remap_keeps_the_reason_of_each_entry():
  pairs = ((0, "ARG", "no graph match: a"), (2, "LEU", "external bonds ignored: x"))
  mask = np.array([False, True, True])
  remapped = _remap_residue_pairs(pairs, mask)
  assert remapped == ((1, "LEU", "external bonds ignored: x"),)
