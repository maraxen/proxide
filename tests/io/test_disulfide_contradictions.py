"""Disulfide pairing and the HG contradiction, from file to Python (debts 4449, 4540).

A disulfide is an SG-SG pair within 2.5 A. A pair where either SG carries a thiol hydrogen
keeps the input names: plain loads warn once per file and return, and parameterize_md
raises with the same text.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat, OutputSpec, _proxider, parse_structure
from proxide.io.writing import write_pdb
from proxide.physics.force_fields.loader import resolve_force_field_path

CYS_INDEX = 4  # restype order ARNDCQEGHILKMFPSTWYV

# Terminal carboxyl oxygen names by convention: PDB, CHARMM, GROMACS.
TERMINAL_NAMES = ["OXT", "OT1", "OT2", "OC1", "OC2"]


def _atom(
  serial: int,
  name: str,
  chain: str,
  x: float,
  y: float,
  z: float,
  element: str,
  resname: str = "CYS",
) -> str:
  return (
    f"ATOM  {serial:5d} {name:<4s} {resname} {chain}{1:4d}    "
    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
  )


def _cys_pair_lines(
  *, hg_on_first: bool = False, terminal: str = "OXT", resname: str = "CYS", serial0: int = 1
) -> list[str]:
  """Two single-residue chains, A and B, SG-SG 2.05 A. Chain B mirrors chain A.

  Chain A: SG at (1.8, 0, 0). Chain B: SG at (3.85, 0, 0). Each residue has a C-terminal
  carboxyl named `terminal`. `hg_on_first` adds an HG 1.34 A from chain A's SG.
  """
  template = [
    ("N", -1.2, -1.0, 0.0, "N"),
    ("CA", -0.6, -2.2, 0.0, "C"),
    ("C", 0.8, -2.4, 0.0, "C"),
    ("O", 1.2, -3.5, 0.0, "O"),
    ("CB", 0.0, 0.0, 0.0, "C"),
    ("SG", 1.8, 0.0, 0.0, "S"),
    (terminal, 1.6, -2.6, 1.0, "O"),
  ]
  lines = []
  serial = serial0
  for chain, mirror in (("A", False), ("B", True)):
    for name, x, y, z, el in template:
      xx = 5.65 - x if mirror else x
      lines.append(_atom(serial, name, chain, xx, y, z, el, resname))
      serial += 1
    if hg_on_first and chain == "A":
      lines.append(_atom(serial, "HG", chain, 1.8, 1.34, 0.0, "H", resname))
      serial += 1
  return lines


def _cys_pair_pdb(path: Path, **kwargs) -> Path:
  path.write_text("\n".join(_cys_pair_lines(**kwargs) + ["END"]) + "\n")
  return path


def _two_model_pdb(path: Path) -> Path:
  """Model 1 has a clean disulfide. Model 2 has the same pair plus an HG on chain A."""
  lines = ["MODEL        1"]
  lines += _cys_pair_lines(hg_on_first=False)
  lines += ["ENDMDL", "MODEL        2"]
  lines += _cys_pair_lines(hg_on_first=True, serial0=100)
  lines += ["ENDMDL", "END"]
  path.write_text("\n".join(lines) + "\n")
  return path


def _contradiction_warnings(record) -> list[str]:
  return [
    str(w.message)
    for w in record
    if issubclass(w.category, UserWarning) and "disulfide contradiction" in str(w.message)
  ]


@pytest.mark.parametrize("terminal", TERMINAL_NAMES)
def test_c_terminal_disulfide_survives_full_to_atom14_round_trip(tmp_path, terminal):
  # Each residue carries a C-terminal carboxyl named `terminal`. Full names the pair CYX;
  # the reparse must still recognise CYX, not turn it into UNK. Hydrogen placement is
  # switched off (sprint 244, track 2), so the input is parsed without it.
  src = _cys_pair_pdb(tmp_path / "in.pdb", terminal=terminal)
  protein = parse_structure(str(src), OutputSpec(coord_format=CoordFormat.Full, add_hydrogens=False))
  out = write_pdb(protein, tmp_path / "out.pdb")
  reparsed = parse_structure(str(out), OutputSpec(coord_format=CoordFormat.Atom14))
  assert list(np.asarray(reparsed.aatype)) == [CYS_INDEX, CYS_INDEX]
  assert int(np.asarray(reparsed.atom_mask).sum()) == 12  # six atoms per CYS


def test_hg_on_bonded_cys_warns_once_and_keeps_names(tmp_path):
  pdb = _cys_pair_pdb(tmp_path / "hg.pdb", hg_on_first=True)
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    protein = parse_structure(str(pdb), OutputSpec(coord_format=CoordFormat.Full))
  messages = _contradiction_warnings(record)
  assert len(messages) == 1, messages
  text = messages[0]
  assert "CYS chain A 1" in text and "CYS chain B 1" in text
  assert "2.05 A" in text and "CYS chain A 1 carries" in text
  assert str(pdb) in text, "the message must name the file"
  assert text.count("input names are kept") == 1, text
  sg_names = np.asarray(protein.res_names)[np.asarray(protein.atom_names) == "SG"]
  assert list(sg_names) == ["CYS", "CYS"]


def test_cyx_only_contradiction_is_reported(tmp_path):
  # No CYS/HIS/ASP/GLU/LYS in the file: both residues are already CYX, one has an HG.
  pdb = _cys_pair_pdb(tmp_path / "cyx.pdb", hg_on_first=True, resname="CYX")
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    parse_structure(str(pdb), OutputSpec(coord_format=CoordFormat.Full))
  assert len(_contradiction_warnings(record)) == 1


def test_hg_on_bonded_cys_raises_under_parameterize_md(tmp_path):
  pdb = _cys_pair_pdb(tmp_path / "hg.pdb", hg_on_first=True)
  spec = OutputSpec(
    parameterize_md=True,
    force_field=str(resolve_force_field_path("protein.ff14SB.xml")),
    coord_format=CoordFormat.Full,
  )
  with pytest.raises(ValueError, match="disulfide contradiction") as exc:
    parse_structure(str(pdb), spec)
  assert "CYS chain A 1" in str(exc.value) and "CYS chain B 1" in str(exc.value)


def test_hg_on_bonded_cys_warns_once_in_mpnn_projection(tmp_path):
  pdb = _cys_pair_pdb(tmp_path / "hg.pdb", hg_on_first=True)
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    result = _proxider.project_to_mpnn_batch(str(pdb), 30, None, 0, False, "auth", "parent_residue")
  assert result is not None
  messages = _contradiction_warnings(record)
  assert len(messages) == 1, messages
  assert "CYS chain A 1" in messages[0]


def test_each_file_warns_under_python_default_filter(tmp_path):
  # Python's default filter shows a repeated warning text once. The text must therefore
  # differ per file. Run in a fresh interpreter so no test-session filter is involved.
  one = _cys_pair_pdb(tmp_path / "one.pdb", hg_on_first=True)
  two = _cys_pair_pdb(tmp_path / "two.pdb", hg_on_first=True)
  script = (
    "import sys\n"
    "from proxide import CoordFormat, OutputSpec, parse_structure\n"
    "for p in sys.argv[1:]:\n"
    "  parse_structure(p, OutputSpec(coord_format=CoordFormat.Full))\n"
  )
  proc = subprocess.run(
    [sys.executable, "-c", script, str(one), str(two)],
    capture_output=True,
    text=True,
    check=True,
  )
  assert str(one) in proc.stderr, proc.stderr
  assert str(two) in proc.stderr, proc.stderr


def test_multi_model_entry_names_its_model(tmp_path):
  pdb = _two_model_pdb(tmp_path / "models.pdb")
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    parse_structure(str(pdb), OutputSpec(coord_format=CoordFormat.Atom37))
  messages = _contradiction_warnings(record)
  assert len(messages) == 1, messages
  assert "model 2" in messages[0], messages[0]
  assert "model 1" not in messages[0], messages[0]
