"""Disulfide pairing and the HG contradiction, from file to Python (debts 4449, 4540).

A disulfide is an SG-SG pair within 2.5 A. A pair where either SG carries a thiol hydrogen
keeps the input names: plain loads warn once and return, parameterize_md raises the same text.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat, OutputSpec, _proxider, parse_structure
from proxide.io.writing import write_pdb
from proxide.physics.force_fields.loader import resolve_force_field_path

CYS_INDEX = 4  # restype order ARNDCQEGHILKMFPSTWYV


def _atom(serial: int, name: str, chain: str, x: float, y: float, z: float, element: str) -> str:
  return (
    f"ATOM  {serial:5d} {name:<4s} CYS {chain}{1:4d}    "
    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
  )


def _cys_pair_pdb(path: Path, *, hg_on_first: bool = False, mirrored: bool = True) -> Path:
  """Two single-CYS chains, A and B, with SG-SG 2.05 A. Chain B mirrors chain A.

  Chain A: SG at (1.8, 0, 0). Chain B: SG at (3.85, 0, 0). Each carries OXT (C-terminus).
  """
  template = [
    ("N", -1.2, -1.0, 0.0, "N"),
    ("CA", -0.6, -2.2, 0.0, "C"),
    ("C", 0.8, -2.4, 0.0, "C"),
    ("O", 1.2, -3.5, 0.0, "O"),
    ("CB", 0.0, 0.0, 0.0, "C"),
    ("SG", 1.8, 0.0, 0.0, "S"),
    ("OXT", 1.6, -2.6, 1.0, "O"),
  ]
  lines = []
  serial = 1
  for chain, mirror in (("A", False), ("B", True)):
    for name, x, y, z, el in template:
      xx = 5.65 - x if (mirror and mirrored) else x
      lines.append(_atom(serial, name, chain, xx, y, z, el))
      serial += 1
    if hg_on_first and chain == "A":
      lines.append(_atom(serial, "HG", chain, 1.8, 1.34, 0.0, "H"))
      serial += 1
  lines.append("END")
  path.write_text("\n".join(lines) + "\n")
  return path


def _chain_pdb_with_sg_pair(path: Path, *, hg_on_first: bool) -> Path:
  return _cys_pair_pdb(path, hg_on_first=hg_on_first)


def _contradiction_warnings(record) -> list[str]:
  return [
    str(w.message)
    for w in record
    if issubclass(w.category, UserWarning) and "disulfide contradiction" in str(w.message)
  ]


def test_two_chain_c_terminal_disulfide_survives_full_to_atom14_round_trip(tmp_path):
  # Each chain's CYS carries OXT. Full names the pair CYX; the reparse must still
  # recognise CYX (OXT is not a side-chain atom), not turn it into UNK.
  src = _cys_pair_pdb(tmp_path / "in.pdb")
  protein = parse_structure(str(src), OutputSpec(coord_format=CoordFormat.Full))
  out = write_pdb(protein, tmp_path / "out.pdb")
  reparsed = parse_structure(str(out), OutputSpec(coord_format=CoordFormat.Atom14))
  assert list(np.asarray(reparsed.aatype)) == [CYS_INDEX, CYS_INDEX]
  assert int(np.asarray(reparsed.atom_mask).sum()) == 12  # six atoms per CYS


def test_hg_on_bonded_cys_warns_once_and_keeps_names(tmp_path):
  pdb = _chain_pdb_with_sg_pair(tmp_path / "hg.pdb", hg_on_first=True)
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    protein = parse_structure(str(pdb), OutputSpec(coord_format=CoordFormat.Full))
  messages = _contradiction_warnings(record)
  assert len(messages) == 1, messages
  text = messages[0]
  assert "CYS chain A 1" in text and "CYS chain B 1" in text
  assert "2.05 A" in text and "CYS chain A 1 carries" in text
  # The load returns, and both SG keep the input names.
  sg_names = np.asarray(protein.res_names)[np.asarray(protein.atom_names) == "SG"]
  assert list(sg_names) == ["CYS", "CYS"]


def test_hg_on_bonded_cys_raises_under_parameterize_md(tmp_path):
  pdb = _chain_pdb_with_sg_pair(tmp_path / "hg.pdb", hg_on_first=True)
  spec = OutputSpec(
    parameterize_md=True,
    force_field=str(resolve_force_field_path("protein.ff14SB.xml")),
    coord_format=CoordFormat.Full,
  )
  with pytest.raises(ValueError, match="disulfide contradiction") as exc:
    parse_structure(str(pdb), spec)
  assert "CYS chain A 1" in str(exc.value) and "CYS chain B 1" in str(exc.value)


def test_hg_on_bonded_cys_warns_once_in_mpnn_projection(tmp_path):
  pdb = _chain_pdb_with_sg_pair(tmp_path / "hg.pdb", hg_on_first=True)
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    result = _proxider.project_to_mpnn_batch(str(pdb), 30, None, 0, False, "auth", "parent_residue")
  assert result is not None
  messages = _contradiction_warnings(record)
  assert len(messages) == 1, messages
  assert "CYS chain A 1" in messages[0]


def test_clean_disulfide_has_no_contradiction_warning(tmp_path):
  pdb = _cys_pair_pdb(tmp_path / "clean.pdb")
  with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    protein = parse_structure(str(pdb), OutputSpec(coord_format=CoordFormat.Full))
  assert _contradiction_warnings(record) == []
  sg_names = np.asarray(protein.res_names)[np.asarray(protein.atom_names) == "SG"]
  assert list(sg_names) == ["CYX", "CYX"]
