"""Offline unit tests for GAFF2 parity helper modules (no DEF or ParmEd required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from tests._optional import require_optional

Chem = require_optional("rdkit.Chem", extra="molecules")

from proxide.chem import _gaff2_parmdat_validation as parmdat_val  # noqa: E402
from proxide.chem import _gaff2_rust_validation as rust_val  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DAT_PATH = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "dat" / "gaff-2.2.20.dat"
_PARITY_DIR = _REPO_ROOT / "scripts" / "validation" / "gaff2_parity"


def _load_script_module(name: str, filename: str):
  path = _PARITY_DIR / filename
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


def test_extract_dat_table_arrays_all_six_tables():
  expected_shapes = {
    "mass": (99,),
    "vdw": (97, 2),
    "bond": (1335, 2),
    "angle": (9712, 2),
    "torsion": (1814, 3),
    "improper": (35, 2),
  }
  for table, expected_shape in expected_shapes.items():
    arr = parmdat_val.extract_dat_table_arrays(_DAT_PATH, table)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float64
    assert arr.shape == expected_shape
    assert np.all(np.isfinite(arr))

  with pytest.raises(ValueError, match="Unknown GAFF2 parm.dat table"):
    parmdat_val.extract_dat_table_arrays(_DAT_PATH, "unknown")


def test_canonicalize_improper_table_collisions_and_empty_shapes():
  # Identical values across outer-atom permutations collapse cleanly.
  collapsed = parmdat_val.canonicalize_improper_table(
    [
      (("c", "c2", "c2", "c3"), (1.1, 180.0)),
      (("c2", "c", "c2", "c3"), (1.1, 180.0)),
    ]
  )
  assert collapsed == {("c", "c2", "c2", "c3"): (1.1, 180.0)}

  # Differing values on the same canonical key raise ValueError instead of overwriting.
  with pytest.raises(ValueError, match="Canonical improper key"):
    parmdat_val.canonicalize_improper_table(
      [
        (("c", "c2", "c2", "c3"), (1.1, 180.0)),
        (("c2", "c", "c2", "c3"), (2.2, 180.0)),
      ]
    )

  # Empty tables preserve their dimensionality.
  assert parmdat_val._empty_table_array("mass").shape == (0,)
  assert parmdat_val._empty_table_array("torsion").shape == (0, 3)
  for table in ("vdw", "bond", "angle", "improper"):
    assert parmdat_val._empty_table_array(table).shape == (0, 2)


def test_mol_to_rust_inputs_kekulized_and_aromatic_rejection():
  benzene = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
  elements, bonds, formal_charges, rings = rust_val.mol_to_rust_inputs(benzene, kekulize=True)
  assert len(elements) == 12
  assert len(formal_charges) == 12
  assert len(rings) == 1
  assert all(order in (1, 2, 3) for _, _, order, _ in bonds)
  assert sum(1 for _, _, order, is_arom in bonds if is_arom and order == 2) == 3

  # Passing an un-kekulized aromatic molecule with kekulize=False must reject aromatic bonds.
  with pytest.raises(ValueError, match="Non-Kekule bond"):
    rust_val.mol_to_rust_inputs(benzene, kekulize=False)


def test_assign_gaff_atom_types_from_graph_feature_gate_and_typeerror_propagation(monkeypatch):
  # Current MIT build (without gaff2-engine) raises RuntimeError mentioning gaff2-engine.
  with pytest.raises(RuntimeError, match="gaff2-engine"):
    rust_val.assign_gaff_atom_types_from_graph(["C"], [])

  # When gaff2-engine IS available, genuine TypeErrors from the binding are NOT masked.
  def _fake_gpl_fn(elements, bonds, formal_charges=None, rings=None):
    raise TypeError("bad argument type from caller")

  monkeypatch.setattr(rust_val, "_rust_assign_gaff_atom_types", _fake_gpl_fn)
  monkeypatch.setattr(rust_val, "_has_gaff2_engine_binding", lambda: True)
  with pytest.raises(TypeError, match="bad argument type from caller"):
    rust_val.assign_gaff_atom_types_from_graph(["C"], [])


def test_mutants_dat_tampers_and_atom_typing_non_noop(tmp_path: Path):
  mutants = _load_script_module("gaff2_parity_mutants_test", "mutants.py")

  assert mutants.dat_tamper_by_name("bond").table == "bond"
  with pytest.raises(KeyError):
    mutants.dat_tamper_by_name("nonexistent")

  dat_text = _DAT_PATH.read_text(encoding="utf-8")
  for tamper in mutants.DAT_TAMPERS:
    baseline = parmdat_val.extract_dat_table_arrays(_DAT_PATH, tamper.table)
    tampered_path = tmp_path / f"tampered_{tamper.name}.dat"
    tampered_path.write_text(mutants.apply_dat_tamper(dat_text, tamper), encoding="utf-8")
    mutated = parmdat_val.extract_dat_table_arrays(tampered_path, tamper.table)
    assert baseline.shape != mutated.shape or not np.array_equal(baseline, mutated), tamper.name

  # RUST_MUTANTS[2] has to_type="du", fallback_type="du" -- must still mutate ["du"].
  mutated_du = mutants.apply_atom_typing_mutant(["du"], mutants.RUST_MUTANTS[2])
  assert mutated_du != ["du"]


def test_build_gaff2_sealed_dump_mol2_element_and_validation(tmp_path: Path):
  dump_mod = _load_script_module("gaff2_sealed_dump_test", "build_gaff2_sealed_dump.py")

  # GAFF2 'na' (indole/pyrrole NH nitrogen) must decode as 'N', while genuine 'Na' decodes as 'Na'.
  assert dump_mod._infer_element("na", "NA1") == "N"
  assert dump_mod._infer_element("na", "N1") == "N"
  assert dump_mod._infer_element("Na", "NA") == "Na"
  assert dump_mod._infer_element("Na+", "NA") == "Na"
  assert dump_mod._infer_element("Na.cat", "NA") == "Na"

  valid_mol2 = tmp_path / "indole_fragment.mol2"
  valid_mol2.write_text(
    "\n".join(
      [
        "@<TRIPOS>MOLECULE",
        "IND_FRAG",
        "2 1 0 0 0",
        "SMALL",
        "@<TRIPOS>ATOM",
        "      1 NA1         0.0000    0.0000    0.0000 na        1 IND     0.0000",
        "      2 HN1         1.0000    0.0000    0.0000 hn        1 IND     0.0000",
        "@<TRIPOS>BOND",
        "     1    1    2 1",
      ]
    )
    + "\n",
    encoding="utf-8",
  )
  rec = dump_mod.parse_mol2_independent(valid_mol2)
  assert rec.elements == ("N", "H")
  assert rec.gaff_types == ("na", "hn")

  multi_mol2 = tmp_path / "multi.mol2"
  multi_mol2.write_text(
    "@<TRIPOS>MOLECULE\nA\n@<TRIPOS>ATOM\n1 C1 0 0 0 c3 1 A 0\n@<TRIPOS>MOLECULE\nB\n",
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match="multi-MOLECULE"):
    dump_mod.parse_mol2_independent(multi_mol2)

  oob_mol2 = tmp_path / "oob.mol2"
  oob_mol2.write_text(
    "@<TRIPOS>MOLECULE\nA\n@<TRIPOS>ATOM\n1 C1 0 0 0 c3 1 A 0\n@<TRIPOS>BOND\n1 1 2 1\n",
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match="out of bounds"):
    dump_mod.parse_mol2_independent(oob_mol2)
