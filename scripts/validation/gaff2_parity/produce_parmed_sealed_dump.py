"""Phase 1 sealed-dump producer: ParmEd ``AmberParameterSet`` on ``gaff-2.2.20.dat``.

Extracts canonical sorted-key ``float64`` NumPy arrays for all six GAFF2
parameter tables (``mass``, ``vdw``, ``bond``, ``angle``, ``torsion``,
``improper``) from a clean pinned ``ParmEd/ParmEd`` checkout and writes a
content-addressed ``sealed_dump.v1`` archive via ``write_sealed_dump``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import parmed
from bathos.parity.ref_witness import verify_checkout_commit
from bathos.parity.sealed_dump_writer import write_sealed_dump
from bathos.parity.store import ParityStore

from proxide.chem._gaff2_parmdat_validation import PARMDAT_TABLES, canonicalize_improper_table

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DAT = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "dat" / "gaff-2.2.20.dat"
_DEFAULT_PARMED_CHECKOUT = _REPO_ROOT / ".cache" / "parmed"
_UPSTREAM_REPO = "https://github.com/ParmEd/ParmEd"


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
    impropers = canonicalize_improper_table(
      (k, (v.phi_k, v.phase)) for k, v in ps.improper_periodic_types.items()
    )
    return np.asarray([impropers[k] for k in sorted(impropers)], dtype=np.float64)
  raise ValueError(f"Unknown table: {table!r}")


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
  ref_env_sha = (args.ref_env_blob_sha256 or os.environ.get("BTH_REF_ENV_BLOB_SHA256", "")).strip()
  if not ref_env_sha:
    raise SystemExit("Pass --ref-env-blob-sha256 or set BTH_REF_ENV_BLOB_SHA256")

  checkout_witness = verify_checkout_commit(args.parmed_checkout)
  if checkout_witness.get("status") != "ok" or checkout_witness.get("dirty") is not False:
    raise SystemExit(f"ParmEd checkout must be clean and valid, got: {checkout_witness}")
  upstream_commit = str(checkout_witness["commit"])

  dat_bytes = args.dat.read_bytes()
  gaff_dat_sha256 = hashlib.sha256(dat_bytes).hexdigest()
  store.put_bytes(dat_bytes)

  ps = parmed.amber.AmberParameterSet(str(args.dat))
  arrays = {table: extract_parmed_table_arrays(ps, table) for table in PARMDAT_TABLES}

  res = write_sealed_dump(
    store=store,
    upstream_repo=_UPSTREAM_REPO,
    upstream_commit=upstream_commit,
    producer_script=Path(__file__),
    arrays=arrays,
    producer_run_id=run_id,
    env_blob_sha256=ref_env_sha,
    frameworks=("numpy",),
    input_quantization="single_arm",
    metadata={
      "gaff_dat_sha256": gaff_dat_sha256,
      "parmed_version": parmed.__version__,
    },
  )

  summary = {
    "producer_run_id": run_id,
    "dump_sha256": res.dump_sha256,
    "upstream_commit": upstream_commit,
    "parmed_dirty": checkout_witness["dirty"],
    "parmed_version": parmed.__version__,
    "gaff_dat_sha256": gaff_dat_sha256,
    "env_blob_sha256": ref_env_sha,
    "table_shapes": {table: list(arr.shape) for table, arr in arrays.items()},
    "all_tables_written": set(arrays) == set(PARMDAT_TABLES),
  }
  payload = json.dumps(summary, indent=2)
  print(payload)
  for out_target in filter(None, [os.environ.get("BTH_RESULTS_PATH"), args.out]):
    Path(out_target).write_text(payload, encoding="utf-8")
  return 0 if summary["all_tables_written"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
