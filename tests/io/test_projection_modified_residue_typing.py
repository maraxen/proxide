"""``project_to_mpnn_batch`` honours ``modified_residue_typing`` (debt 3381)."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat, OutputSpec, parse_structure
from proxide.chem.residues import resnames

_proxider = importlib.import_module("proxide._proxider")

_PROBE = Path(__file__).resolve().parents[1] / "data" / "mse_altloc.pdb"  # ALA, MSE, GLY
_MSE_INDEX = 1
_MET = resnames.index("MET")
_UNK = resnames.index("UNK")


def _project(**kwargs) -> dict:
  return _proxider.project_to_mpnn_batch(str(_PROBE), num_neighbors=3, **kwargs)


def test_mse_differs_between_the_two_settings() -> None:
  parent = np.asarray(_project(modified_residue_typing="parent_residue")["aatype"])
  unknown = np.asarray(_project(modified_residue_typing="unknown")["aatype"])
  assert parent[_MSE_INDEX] == _MET
  assert unknown[_MSE_INDEX] == _UNK
  assert np.flatnonzero(parent != unknown).tolist() == [_MSE_INDEX]


def test_omitting_the_setting_keeps_parent_residue() -> None:
  default = _project()
  explicit = _project(modified_residue_typing="parent_residue")
  assert default.keys() == explicit.keys()
  for key in default:
    np.testing.assert_array_equal(np.asarray(default[key]), np.asarray(explicit[key]), err_msg=key)


@pytest.mark.parametrize("typing", ["parent_residue", "unknown"])
def test_projection_and_parse_structure_type_residues_alike(typing: str) -> None:
  spec = OutputSpec(coord_format=CoordFormat.Atom37, modified_residue_typing=typing)
  parsed = parse_structure(str(_PROBE), spec, use_jax=False)
  projected = _project(modified_residue_typing=typing)
  np.testing.assert_array_equal(np.asarray(projected["aatype"]), np.asarray(parsed.aatype))


def test_unrecognised_setting_is_an_error() -> None:
  with pytest.raises(ValueError, match="modified_residue_typing"):
    _project(modified_residue_typing="met")
