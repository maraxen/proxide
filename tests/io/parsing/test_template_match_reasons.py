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


def _is_hydrogen(line: str) -> bool:
  return _atom_name(line).startswith("H")


def _heavy_only(lines: list[str]) -> list[str]:
  return [line for line in lines if not (line.startswith("ATOM") and _is_hydrogen(line))]


def _listed(protein) -> dict[int, tuple[str, str]]:
  return {idx: (name, reason) for idx, name, reason in protein.unmatched_template_residues}


def test_heavy_only_zinc_near_lys_nz_gives_the_external_bond_reason(tmp_path: Path):
  """No hydrogens at all, and a metal 2 A from the first LYS NZ.

  The reason must say the external bonds are the fault. The absence of hydrogens is not one.
  """
  lines = _heavy_only(_lines())
  nz_line = next(x for x in _atoms(lines) if _atom_name(x) == "NZ")
  nz = _xyz(nz_line)
  zn_pos = nz + np.array([2.0, 0.0, 0.0])
  zn = (
    f"HETATM{9999:5d}  ZN  ZN A 200    "
    f"{zn_pos[0]:8.3f}{zn_pos[1]:8.3f}{zn_pos[2]:8.3f}  1.00  0.00          ZN\n"
  )
  protein = _parse(_write(lines + [zn], tmp_path / "heavy_zn.pdb"))
  name, reason = _listed(protein)[_resnum(nz_line) - 1]
  assert name == "LYS"
  assert "more external bonds" in reason, reason
  assert "heavy atoms" not in reason, reason


def test_heavy_only_missing_heavy_atom_gives_heavy_atom_counts(tmp_path: Path):
  """No hydrogens, and LEU43 CG deleted: 7 heavy residue atoms against 8 in the template."""
  lines = _heavy_only(_lines())
  edited = [
    line for line in lines if not (line.startswith("ATOM") and _resnum(line) == 43 and _atom_name(line) == "CG")
  ]
  protein = _parse(_write(edited, tmp_path / "heavy_no_cg.pdb"))
  name, reason = _listed(protein)[42]
  assert name == "LEU"
  assert reason == "no graph match: heavy atoms: 7 residue atoms, 8 template atoms", reason


def test_heavy_only_extra_bond_gives_a_bond_count_reason(tmp_path: Path):
  """No hydrogens, and LEU43 CD1 moved onto CB. CB gains a bond, so a bond count differs."""
  lines = _heavy_only(_lines())
  cb = next(_xyz(x) for x in _atoms(lines) if _resnum(x) == 43 and _atom_name(x) == "CB")
  edited = [
    _with_position(line, cb + np.array([1.5, 0.0, 0.0]))
    if (line.startswith("ATOM") and _resnum(line) == 43 and _atom_name(line) == "CD1")
    else line
    for line in lines
  ]
  protein = _parse(_write(edited, tmp_path / "heavy_extra_bond.pdb"))
  name, reason = _listed(protein)[42]
  assert name == "LEU"
  assert "number of bonds" in reason, reason


def test_hydrogen_bonded_to_a_differently_named_heavy_atom_is_listed(tmp_path: Path):
  """LEU43 with HG deleted and HB2 moved to the HG position, so HB2 is bonded to CG only.

  CG has a free hydrogen slot, so a count check passes. The name check does not: HB2 belongs to
  CB in the template. The reason must name the hydrogen and both heavy atoms.
  """
  lines = _lines()
  hg = next(_xyz(x) for x in _atoms(lines) if _resnum(x) == 43 and _atom_name(x) == "HG")
  edited = []
  for line in lines:
    if line.startswith("ATOM") and _resnum(line) == 43 and _atom_name(line) == "HG":
      continue
    if line.startswith("ATOM") and _resnum(line) == 43 and _atom_name(line) == "HB2":
      line = _with_position(line, hg)
    edited.append(line)
  protein = _parse(_write(edited, tmp_path / "leu43_hb2_on_cg.pdb"))
  name, reason = _listed(protein)[42]
  assert name == "LEU"
  assert reason.startswith("hydrogen bonds:"), reason
  for token in ("HB2", "CG", "CB"):
    assert token in reason, reason


def test_chain_gap_and_a_second_fault_are_both_reported(tmp_path: Path):
  """Residue 30 deleted (a chain gap at LYS29 and GLN31) and LYS29 NZ deleted as well."""
  lines = _lines()
  edited = [
    line
    for line in lines
    if not (line.startswith("ATOM") and _resnum(line) == 30)
    and not (line.startswith("ATOM") and _resnum(line) == 29 and _atom_name(line) == "NZ")
  ]
  protein = _parse(_write(edited, tmp_path / "gap30_nz29.pdb"))
  name, reason = _listed(protein)[28]
  assert name == "LYS"
  assert reason.startswith("no graph match:"), reason
  assert "chain gap or open end" in reason, reason


WATER_TIP4PEW = REPO_ROOT / "src" / "proxide" / "assets" / "openmm_bundled" / "tip4pew.xml"


def test_virtual_site_template_atom_is_listed_and_the_parse_succeeds(tmp_path: Path):
  """A water written as ATOM records, with the tip4pew template whose M atom has no element.

  Main parses this file, with name-based indices. The residue is reported, and the reason
  names the template atom without an element.
  """
  water = [
    "ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n",
    "ATOM      2  H1  HOH A   1       0.957   0.000   0.000  1.00  0.00           H\n",
    "ATOM      3  H2  HOH A   1      -0.240   0.927   0.000  1.00  0.00           H\n",
  ]
  protein = _parse(_write(water, tmp_path / "water_atom.pdb"), force_field=WATER_TIP4PEW)
  name, reason = _listed(protein)[0]
  assert name == "HOH"
  assert "HOH:M" in reason and "without an element" in reason, reason


def test_virtual_site_template_with_a_bond_to_an_absent_atom_is_still_an_error(tmp_path: Path):
  text = WATER_TIP4PEW.read_text()
  bad = text.replace('<Bond atomName1="O" atomName2="H2"/>', '<Bond atomName1="O" atomName2="HX"/>', 1)
  assert bad != text, "the HOH bond line was not found"
  bad_ff = tmp_path / "bad_tip4pew.xml"
  bad_ff.write_text(bad)
  water = [
    "ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\n",
    "ATOM      2  H1  HOH A   1       0.957   0.000   0.000  1.00  0.00           H\n",
    "ATOM      3  H2  HOH A   1      -0.240   0.927   0.000  1.00  0.00           H\n",
  ]
  with pytest.raises(Exception, match=r"HOH.*HX|HX.*HOH"):
    _parse(_write(water, tmp_path / "water_bad.pdb"), force_field=bad_ff)
