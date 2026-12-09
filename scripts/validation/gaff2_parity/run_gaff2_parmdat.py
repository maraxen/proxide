"""Track C1 execution harness: ``proxide-gaff2-parmdat-v3`` on ``bathos 0.20.0``.

Compares ``proxide.chem._gaff2_parmdat_validation.extract_dat_table_arrays``
bitwise against the sealed ``ParmEd`` ``AmberParameterSet`` dump across all six
``gaff-2.2.20.dat`` tables (``mass``, ``vdw``, ``bond``, ``angle``,
``torsion``, ``improper``), runs all seven planted-tamper negative controls from
``mutants.py``, and writes ``cell_evidence.v1`` manifests to ``--parity-store``
(or ``BTH_PARITY_STORE``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from bathos.parity.compared_call import compared_call
from bathos.parity.evidence import write_cell_evidence
from bathos.parity.metrics import compare_bitwise
from bathos.parity.schema import compute_cell_id
from bathos.parity.sealed_dump import load_sealed_dump_arrays
from bathos.parity.store import ParityStore

from proxide.chem._gaff2_parmdat_validation import (
  PARMDAT_TABLES,
  extract_dat_table_arrays,
)

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
  sys.path.insert(0, str(_THIS_DIR))

from mutants import DAT_TAMPERS, apply_dat_tamper, tamper_bond_k, write_tampered_dat  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DAT = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "dat" / "gaff-2.2.20.dat"
_DECL_PATH = _THIS_DIR / "gaff2_parm_dat.parity.bth.toml"
_RECORD_ID = "proxide-gaff2-parmdat-v3"
_USE_ID = "gaff2-parmdat-tables"
_COMPONENT_ID = "load_gaff2_parameters"
_KNOB_SETTING = {"gaff_version": "gaff-2.2.20"}


def _default_dump_sha256(decl_path: Path = _DECL_PATH) -> str:
  data = tomllib.loads(decl_path.read_text(encoding="utf-8"))
  refs = data.get("reference", [])
  if not isinstance(refs, list) or not refs:
    raise SystemExit(f"Declaration {decl_path} has no [[reference]] entries")
  ident = refs[0].get("identity", {})
  dump_sha = str(ident.get("dump_sha256", "")).strip().lower()
  if not dump_sha:
    raise SystemExit(f"Declaration {decl_path} reference[0].identity missing dump_sha256")
  return dump_sha


def _bitwise_differ(ours: np.ndarray, ref: np.ndarray) -> tuple[bool, int, str]:
  res = compare_bitwise(ours, ref)
  return (not res.equal), int(res.n_differing_bytes), str(res.reason)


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
      differ, _n_diff, _reason = _bitwise_differ(ours_tampered, ref_arrays_by_table[tamper.table])
      counts[tamper.name] = 1 if differ else 0

    # Also exercise named negative_control.impl mutant from gaff2_parm_dat.parity.bth.toml.
    bond_text = tamper_bond_k(dat_path.read_text(encoding="utf-8"))
    assert bond_text == apply_dat_tamper(dat_path.read_text(encoding="utf-8"), DAT_TAMPERS[2])
    bond_path = tmp_path / "tampered_named_bond.dat"
    bond_path.write_text(bond_text, encoding="utf-8")
    bond_differ, _n_diff, _reason = _bitwise_differ(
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
  parser.add_argument("--parity-store", type=Path, default=None)
  parser.add_argument("--dump-sha256", type=str, default=None)
  parser.add_argument("--run-id", type=str, default=None)
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args(argv)

  store_path = _resolve_store_path(args.parity_store)
  store = ParityStore(store_path)
  run_id = _resolve_run_id(args.run_id)
  dump_sha256 = (
    (args.dump_sha256 or os.environ.get("BTH_DUMP_SHA256") or _default_dump_sha256())
    .strip()
    .lower()
  )

  dat_bytes = args.dat.read_bytes()
  gaff_dat_sha256 = hashlib.sha256(dat_bytes).hexdigest()
  store.put_bytes(dat_bytes)

  ref_arrays_by_table = load_sealed_dump_arrays(store, dump_sha256)
  missing_tables = [table for table in PARMDAT_TABLES if table not in ref_arrays_by_table]
  if missing_tables:
    raise SystemExit(f"Sealed dump {dump_sha256} missing tables: {missing_tables}")

  table_summaries: dict[str, dict[str, Any]] = {}
  manifests: dict[str, str] = {}
  n_differing_bytes_max = 0

  for table in PARMDAT_TABLES:
    with compared_call(side="ours", frameworks=("numpy",)) as ours_cc:
      ours_arr = ours_cc.call(extract_dat_table_arrays, args.dat, table)

    ref_arr = ref_arrays_by_table[table]
    differ, n_diff, reason = _bitwise_differ(ours_arr, ref_arr)
    n_differing_bytes_max = max(n_differing_bytes_max, n_diff)

    cell_id = compute_cell_id(
      _COMPONENT_ID,
      _USE_ID,
      _KNOB_SETTING,
      {"table": table},
      "production_shape",
      "fixture",
    )
    manifest_sha, _manifest = write_cell_evidence(
      store=store,
      record_id=_RECORD_ID,
      cell_id=cell_id,
      run_id=run_id,
      ours_arrays={"params": ours_arr},
      reference_arrays=None,
      reference_dump_sha256=dump_sha256,
      reference_dump_keys={"params": table},
      input_sha256={"ours": [gaff_dat_sha256], "reference": [gaff_dat_sha256]},
      compared_calls=ours_cc.records,
      evidence_level="self_reported",
      input_shapes={"n_rows": int(ours_arr.shape[0])},
    )
    manifests[table] = manifest_sha
    table_summaries[table] = {
      "cell_id": cell_id,
      "manifest_sha256": manifest_sha,
      "ours_shape": list(ours_arr.shape),
      "ref_shape": list(ref_arr.shape),
      "n_differing_bytes": n_diff,
      "reason": reason,
      "pass": not differ,
    }

  neg_counts = _run_negative_controls(args.dat, ref_arrays_by_table)
  all_tables_pass = all(v["pass"] for v in table_summaries.values())
  neg_min = min(neg_counts.values())

  results = {
    "record_id": _RECORD_ID,
    "run_id": run_id,
    "dump_sha256": dump_sha256,
    "gaff_dat_sha256": gaff_dat_sha256,
    "n_differing_bytes_max": n_differing_bytes_max,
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
