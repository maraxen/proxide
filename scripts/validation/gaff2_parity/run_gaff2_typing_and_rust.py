"""Track C2 scaffold: Wave 1 (``gaff2_typing``) and Wave 2 (``gaff2_rust``).

Clearly gated on:
1. ``bathos #7113``: ``StringArray`` support in ``sealed_dump.v1`` and per-input
   member lookup in ``_evaluate_per_input_manifest``.
2. ``bathos #6987`` (``WP05c``): live entry-callable / code-key binding.
3. Owner-staged ``src/proxide/assets/gaff/dat/ATOMTYPE_GFF2.DEF`` and unified
   parity venv rebuilt with ``crates/proxide_py_gpl`` (``--features ligand-frame``).

Do NOT execute Wave 1 or Wave 2 until all gates pass. Agents must never fetch or
stub ``ATOMTYPE_GFF2.DEF``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEF_PATH = _REPO_ROOT / "src" / "proxide" / "assets" / "gaff" / "dat" / "ATOMTYPE_GFF2.DEF"


@dataclass(frozen=True)
class GateStatus:
  """Single Track C2 prerequisite check."""

  name: str
  ready: bool
  detail: str


def check_track_c2_prerequisites() -> list[GateStatus]:
  """Check every Track C2 gate without mutating state or fetching GPL assets."""
  statuses: list[GateStatus] = []

  def_ok = _DEF_PATH.is_file() and _DEF_PATH.stat().st_size > 0
  statuses.append(
    GateStatus(
      name="owner_staged_atomtype_gff2_def",
      ready=def_ok,
      detail=str(_DEF_PATH) if def_ok else f"Missing owner-staged DEF at {_DEF_PATH}",
    )
  )

  try:
    proxider = importlib.import_module("proxide._proxider")
    # MIT crates/proxide_py exposes a coordinate-only 2-arg assign_gaff_atom_types,
    # while crates/proxide_py_gpl --features ligand-frame enables gaff2-engine (4-arg
    # graph signature) and canonicalize_ligand_topology.
    has_gpl_fn = hasattr(proxider, "assign_gaff_atom_types") and hasattr(
      proxider, "canonicalize_ligand_topology"
    )
    statuses.append(
      GateStatus(
        name="crates_proxide_py_gpl_ligand_frame",
        ready=has_gpl_fn,
        detail=(
          "crates/proxide_py_gpl (--features ligand-frame) loaded"
          if has_gpl_fn
          else (
            "MIT crates/proxide_py loaded; rebuild crates/proxide_py_gpl "
            "with --features ligand-frame"
          )
        ),
      )
    )
  except Exception as exc:  # noqa: BLE001
    statuses.append(
      GateStatus(
        name="crates_proxide_py_gpl_ligand_frame",
        ready=False,
        detail=f"Failed to import proxide._proxider: {type(exc).__name__}: {exc}",
      )
    )

  try:
    from bathos.parity.npy_stdlib import StringArray
    from bathos.parity.sealed_dump_writer import _coerce_case_arrays

    _coerce_case_arrays({"atom_types": StringArray((1,), ("c3",))}, context_label="gate_check")
    statuses.append(
      GateStatus(
        name="bathos_7113_sealed_dump_string_array",
        ready=True,
        detail="sealed_dump_writer accepts StringArray",
      )
    )
  except Exception as exc:  # noqa: BLE001
    statuses.append(
      GateStatus(
        name="bathos_7113_sealed_dump_string_array",
        ready=False,
        detail=f"Blocked on bathos #7113 ({type(exc).__name__}: {exc})",
      )
    )

  try:
    from bathos.parity import grader as bth_grader

    wp05c_ready = hasattr(bth_grader, "verify_entry_binding") or hasattr(
      bth_grader, "check_wp05c_entry_binding"
    )
    statuses.append(
      GateStatus(
        name="bathos_6987_wp05c",
        ready=wp05c_ready,
        detail=(
          "WP05c entry binding hooks present"
          if wp05c_ready
          else "Blocked on bathos #6987 (WP05c entry-binding hooks absent in bathos 0.20.0)"
        ),
      )
    )
  except Exception as exc:  # noqa: BLE001
    statuses.append(
      GateStatus(
        name="bathos_6987_wp05c",
        ready=False,
        detail=f"Blocked on bathos #6987 ({type(exc).__name__}: {exc})",
      )
    )

  return statuses


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--parity-store", type=Path, default=None)
  parser.add_argument("--wave", choices=("all", "1", "2"), default="all")
  parser.add_argument(
    "--check-gates",
    action="store_true",
    help="Print Track C2 prerequisite gate status JSON and exit.",
  )
  args = parser.parse_args(argv)

  gates = check_track_c2_prerequisites()
  payload = {
    "ready": all(g.ready for g in gates),
    "gates": [{"name": g.name, "ready": g.ready, "detail": g.detail} for g in gates],
  }
  if args.check_gates:
    print(json.dumps(payload, indent=2))
    return 0

  if not payload["ready"]:
    print(json.dumps(payload, indent=2), file=sys.stderr)
    print(
      "REFUSED: Track C2 is gated on bathos #7113, bathos #6987 (WP05c), "
      "and owner-staged ATOMTYPE_GFF2.DEF + crates/proxide_py_gpl.",
      file=sys.stderr,
    )
    return 2

  raise NotImplementedError(
    "Track C2 Wave 1/Wave 2 execution should be wired once bathos #7113 and #6987 land."
  )


if __name__ == "__main__":
  raise SystemExit(main())
