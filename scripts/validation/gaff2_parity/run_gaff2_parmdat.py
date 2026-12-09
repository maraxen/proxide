"""Track C1 execution harness: ``proxide-gaff2-parmdat-v2`` on ``bathos 0.20.0``.

Compares ``proxide.chem._gaff2_parmdat_validation.extract_dat_table_arrays``
against ``parmed.amber.AmberParameterSet`` across all six ``gaff-2.2.20.dat``
tables (``mass``, ``vdw``, ``bond``, ``angle``, ``torsion``, ``improper``),
runs all seven planted-tamper negative controls from ``mutants.py``, and
writes ``cell_evidence.v1`` manifests to ``--parity-store`` (or
``BTH_PARITY_STORE``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import parmed
from bathos.parity.compared_call import compared_call
from bathos.parity.evidence import write_cell_evidence
from bathos.parity.ref_witness import verify_checkout_commit
from bathos.parity.schema import compute_cell_id
from bathos.parity.store import ParityStore

from proxide.chem._gaff2_parmdat_validation import (
  PARMDAT_TABLES,
  _canon_improper,
  extract_dat_table_arrays,
)

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
  sys.path.insert(0, str(_THIS_DIR))

from mutants import DAT_TAMPERS, apply_dat_tamper, tamper_bond_k, write_tampered_dat  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DAT = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "dat" / "gaff-2.2.20.dat"
_DEFAULT_PARMED_CHECKOUT = _REPO_ROOT / ".cache" / "parmed"
_RECORD_ID = "proxide-gaff2-parmdat-v2"
_USE_ID = "gaff2-parmdat-tables"
_COMPONENT_ID = "load_gaff2_parameters"
_KNOB_SETTING = {"gaff_version": "gaff-2.2.20"}
_TOL = 1e-6


def extract_parmed_table_arrays(ps: Any, table: str) -> np.ndarray:
  """Extract canonical sorted-key ``float64`` array from ``AmberParameterSet``."""
  if table == "mass":
    masses = {t: a.mass for t, a in ps.atom_types.items()}
    return np.asarray([masses[k] for k in sorted(masses)], dtype=np.float64)
  if table == "vdw":
    vdw = {t: (a.rmin, a.epsilon) for t, a in ps.atom_types.items() if a.rmin is not None}
    return np.asarray([vdw[k] for k in sorted(vdw)], dtype=np.float64)
  if table == "bond":
    bonds = {min(k, k[::-1]): (v.k, v.req) for k, v in ps.bond_types.items()}
    return np.asarray([bonds[k] for k in sorted(bonds)], dtype=np.float64)
  if table == "angle":
    angles = {min(k, k[::-1]): (v.k, v.theteq) for k, v in ps.angle_types.items()}
    return np.asarray([angles[k] for k in sorted(angles)], dtype=np.float64)
  if table == "torsion":
    torsions = {
      min(k, k[::-1]): sorted((int(t.per), t.phi_k, t.phase) for t in v)
      for k, v in ps.dihedral_types.items()
    }
    return np.asarray([term for k in sorted(torsions) for term in torsions[k]], dtype=np.float64)
  if table == "improper":
    impropers = {
      _canon_improper(k): (v.phi_k, v.phase)
      for k, v in ps.improper_periodic_types.items()
    }
    return np.asarray([impropers[k] for k in sorted(impropers)], dtype=np.float64)
  raise ValueError(f"Unknown table: {table!r}")


def _arrays_differ(ours: np.ndarray, ref: np.ndarray, tol: float = _TOL) -> tuple[bool, float]:
  if ours.shape != ref.shape:
    return True, float("inf")
  diff = float(np.max(np.abs(ours - ref))) if ours.size else 0.0
  return diff > tol, diff


def _run_negative_controls(
  dat_path: Path,
  ref_arrays_by_table: dict[str, np.ndarray],
) -> dict[str, int]:
  counts: dict[str, int] = {}
  with tempfile.TemporaryDirectory() as tmpdir:
    tmp_path = Path(tmpdir)
    for tamper in DAT_TAMPERS:
      tampered_path = write_tampered_dat(dat_path, tmp_path, tamper)
      ours_tampered = extract_dat_table_arrays(tampered_path, tamper.table)
      differ, _diff = _arrays_differ(ours_tampered, ref_arrays_by_table[tamper.table])
      counts[tamper.name] = 1 if differ else 0

    # Also exercise named negative_control.impl mutant from gaff2_parm_dat.parity.bth.toml.
    bond_text = tamper_bond_k(dat_path.read_text(encoding="utf-8"))
    assert bond_text == apply_dat_tamper(
      dat_path.read_text(encoding="utf-8"), DAT_TAMPERS[2]
    )
    bond_path = tmp_path / "tampered_named_bond.dat"
    bond_path.write_text(bond_text, encoding="utf-8")
    bond_differ, _ = _arrays_differ(
      extract_dat_table_arrays(bond_path, "bond"), ref_arrays_by_table["bond"]
    )
    if not bond_differ:
      counts["bond"] = 0
  return counts


def _resolve_store_path(cli_store: Path | None) -> Path:
  if cli_store is not None:
    return cli_store.resolve()
  env_store = os.environ.get("BTH_PARITY_STORE", "").strip()
  if not env_store or env_store.lower() == "none":
    raise SystemExit("Pass --parity-store <dir> or set BTH_PARITY_STORE")
  return Path(env_store).resolve()


def _resolve_run_id(cli_run_id: str | None) -> str:
  if cli_run_id:
    return cli_run_id
  for env_var in ("BTH_CHILD_RUN_ID", "BTH_RUN_ID"):
    val = os.environ.get(env_var, "").strip()
    if val:
      return val
  raise SystemExit(
    "Missing run_id: invoke under 'bth run' (sets BTH_CHILD_RUN_ID) or pass --run-id"
  )


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--dat", type=Path, default=_DEFAULT_DAT)
  parser.add_argument("--parmed-checkout", type=Path, default=_DEFAULT_PARMED_CHECKOUT)
  parser.add_argument("--parity-store", type=Path, default=None)
  parser.add_argument("--ref-env-blob-sha256", type=str, default=None)
  parser.add_argument("--run-id", type=str, default=None)
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args(argv)

  store_path = _resolve_store_path(args.parity_store)
  store = ParityStore(store_path)
  run_id = _resolve_run_id(args.run_id)
  ref_env_sha = (
    args.ref_env_blob_sha256 or os.environ.get("BTH_REF_ENV_BLOB_SHA256", "")
  ).strip()
  if not ref_env_sha:
    raise SystemExit("Pass --ref-env-blob-sha256 or set BTH_REF_ENV_BLOB_SHA256")

  checkout_witness = verify_checkout_commit(args.parmed_checkout)
  if checkout_witness.get("status") != "ok" or checkout_witness.get("dirty") is not False:
    raise SystemExit(f"ParmEd checkout must be clean and valid, got: {checkout_witness}")

  dat_bytes = args.dat.read_bytes()
  gaff_dat_sha256 = hashlib.sha256(dat_bytes).hexdigest()
  store.put_bytes(dat_bytes)

  ps = parmed.amber.AmberParameterSet(str(args.dat))
  table_summaries: dict[str, dict[str, Any]] = {}
  ref_arrays_by_table: dict[str, np.ndarray] = {}
  manifests: dict[str, str] = {}
  max_diff_all = 0.0

  for table in PARMDAT_TABLES:
    with compared_call(side="ours", frameworks=("numpy",)) as ours_cc:
      ours_arr = ours_cc.call(extract_dat_table_arrays, args.dat, table)
    with compared_call(side="reference", frameworks=("numpy",)) as ref_cc:
      ref_arr = ref_cc.call(extract_parmed_table_arrays, ps, table)

    ref_arrays_by_table[table] = ref_arr
    differ, max_diff = _arrays_differ(ours_arr, ref_arr)
    if np.isfinite(max_diff):
      max_diff_all = max(max_diff_all, max_diff)

    cell_id = compute_cell_id(
      _COMPONENT_ID,
      _USE_ID,
      _KNOB_SETTING,
      {"table": table},
      "production_shape",
      "live",
    )
    manifest_sha, _manifest = write_cell_evidence(
      store=store,
      record_id=_RECORD_ID,
      cell_id=cell_id,
      run_id=run_id,
      ours_arrays={"params": ours_arr},
      reference_arrays={"params": ref_arr},
      input_sha256={"ours": [gaff_dat_sha256], "reference": [gaff_dat_sha256]},
      compared_calls=ours_cc.records + ref_cc.records,
      witnesses={"reference_checkout": checkout_witness},
      ref_env_blob_sha256=ref_env_sha,
      evidence_level="self_reported",
      input_shapes={"n_rows": int(ours_arr.shape[0])},
    )
    manifests[table] = manifest_sha
    table_summaries[table] = {
      "cell_id": cell_id,
      "manifest_sha256": manifest_sha,
      "ours_shape": list(ours_arr.shape),
      "ref_shape": list(ref_arr.shape),
      "max_abs_diff": max_diff,
      "pass": not differ,
    }

  neg_counts = _run_negative_controls(args.dat, ref_arrays_by_table)
  all_tables_pass = all(v["pass"] for v in table_summaries.values())
  neg_min = min(neg_counts.values())

  results = {
    "record_id": _RECORD_ID,
    "run_id": run_id,
    "gaff_dat_sha256": gaff_dat_sha256,
    "parmed_commit": checkout_witness["commit"],
    "parmed_dirty": checkout_witness["dirty"],
    "parmed_version": parmed.__version__,
    "max_abs_diff": max_diff_all,
    "negative_controls": neg_counts,
    "negative_controls_min": neg_min,
    "tables": table_summaries,
    "all_pass": bool(all_tables_pass and neg_min >= 1),
  }

  payload = json.dumps(results, indent=2)
  print(payload)
  for out_target in filter(None, [os.environ.get("BTH_RESULTS_PATH"), args.out]):
    Path(out_target).write_text(payload, encoding="utf-8")
  return 0 if results["all_pass"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
