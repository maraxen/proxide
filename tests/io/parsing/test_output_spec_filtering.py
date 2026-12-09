"""Tests for OutputSpec.remove_solvent, include_hetatm, and remove_hetatm (#3591)."""

from __future__ import annotations

from pathlib import Path

import pytest

import proxide._proxider as proxider
from proxide import CoordFormat, OutputSpec, parse_structure
from proxide.io.parsing.backend import load_rust

DATA = Path(__file__).resolve().parents[2] / "data"
FIVE_AWL = DATA / "5awl.pdb"
ICODE_LIGAND = DATA / "icode_ligand.pdb"


def test_output_spec_defaults() -> None:
  spec = OutputSpec()
  assert spec.remove_solvent is False
  assert spec.include_hetatm is True
  assert spec.remove_hetatm is False


def test_5awl_full_default_preserves_12_hoh() -> None:
  """Must-not-fire (#3591): default Full parse keeps all 12 HOH solvent atoms."""
  protein = parse_structure(FIVE_AWL, OutputSpec(coord_format=CoordFormat.Full), use_jax=False)
  assert protein.res_names is not None
  assert sum(r == "HOH" for r in protein.res_names) == 12
  assert len(protein.res_names) == 105


def test_5awl_full_remove_solvent_drops_all_12_hoh() -> None:
  """Must-fire (#3591): remove_solvent=True strips all 12 HOH from 5awl Full."""
  protein = parse_structure(
    FIVE_AWL,
    OutputSpec(coord_format=CoordFormat.Full, remove_solvent=True),
    use_jax=False,
  )
  assert protein.res_names is not None
  assert "HOH" not in protein.res_names
  assert len(protein.res_names) == 93


@pytest.mark.parametrize(
  "spec_kwargs",
  [
    {"include_hetatm": False},
    {"remove_hetatm": True},
  ],
)
def test_icode_ligand_exclude_hetatm_drops_non_protein_but_keeps_mse(spec_kwargs: dict) -> None:
  """Must-fire (#3591): non-protein HETATMs (LIG, ZN) drop while rescued MSE stays."""
  protein = parse_structure(
    ICODE_LIGAND,
    OutputSpec(coord_format=CoordFormat.Full, **spec_kwargs),
    use_jax=False,
  )
  assert protein.res_names is not None
  res_set = set(protein.res_names)
  assert "LIG" not in res_set
  assert "ZN" not in res_set
  assert "MSE" in res_set
  assert "HOH" in res_set  # remove_solvent defaults to False
  assert len(protein.res_names) == 48


def test_icode_ligand_default_preserves_hetatm_and_solvent() -> None:
  """Must-not-fire (#3591): default OutputSpec keeps MSE, ZN, LIG, and HOH."""
  protein = parse_structure(ICODE_LIGAND, OutputSpec(coord_format=CoordFormat.Full), use_jax=False)
  assert protein.res_names is not None
  res_set = set(protein.res_names)
  assert {"MSE", "ZN", "LIG", "HOH"} <= res_set
  assert len(protein.res_names) == 53


def test_cache_distinguishes_remove_solvent_and_include_hetatm(tmp_path: Path) -> None:
  path = tmp_path / "5awl_copy.pdb"
  path.write_text(FIVE_AWL.read_text())

  d_keep = proxider.parse_structure(
    str(path),
    OutputSpec(coord_format=CoordFormat.Full, remove_solvent=False, enable_caching=True),
    "auth",
  )
  d_drop = proxider.parse_structure(
    str(path),
    OutputSpec(coord_format=CoordFormat.Full, remove_solvent=True, enable_caching=True),
    "auth",
  )
  assert len(d_keep["res_names"]) == 105
  assert len(d_drop["res_names"]) == 93


def test_load_rust_forwards_solvent_and_hetatm_options(tmp_path: Path) -> None:
  # Verify load_rust accepts and forwards remove_solvent and include_hetatm without error
  p = next(iter(load_rust(str(ICODE_LIGAND), add_hydrogens=False, include_hetatm=False)))
  assert "MSE" in list(p.residue_names)
