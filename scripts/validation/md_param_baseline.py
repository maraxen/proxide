"""Write or check the bit-for-bit MD parameter baseline for named structures.

The baseline pins what `parse_structure(..., OutputSpec(parameterize_md=True))` returns for the
root force fields (`protein.ff14SB.xml`, `protein.ff19SB.xml`) on a fixed set of structures:
bonds, angles, proper dihedrals, impropers, charges, sigmas, epsilons and the 1-4 rows. The
1-4 rows exist only in the Full coordinate format, so the baseline parses in that format.

The values were recorded at the commit named in the file's `recorded_at_commit` entry (the 0.3.2
tag). Later changes must reproduce them exactly, or change them in a commit of their own.

Usage:
  python scripts/validation/md_param_baseline.py --write OUT.npz   # record a baseline
  python scripts/validation/md_param_baseline.py --check BASE.npz  # exit 1 on any difference
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("md_param_baseline")

REPO = Path(__file__).resolve().parents[2]
STRUCTURES = (
  "tests/data/1UBQ_protonated.pdb",
  "tests/data/triosephosphate_1ypi_A_protonated.pdb",
  "tests/data/2ala.pdb",
)
FORCE_FIELDS = ("protein.ff14SB.xml", "protein.ff19SB.xml")
FIELDS = (
  "bonds",
  "bond_params",
  "angles",
  "angle_params",
  "proper_dihedrals",
  "dihedral_params",
  "impropers",
  "improper_params",
  "charges",
  "sigmas",
  "epsilons",
  "pairs_14",
  "exception_14_params",
  "unparameterized_atoms",
)
SCALARS = ("coulomb14scale", "lj14scale")


def _head_commit() -> str:
  out = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
  )
  return out.stdout.strip()


def collect() -> dict[str, np.ndarray]:
  """Parse every named structure with every root force field and return the flat arrays."""
  from proxide import CoordFormat, OutputSpec
  from proxide.io.parsing.backend import parse_structure
  from proxide.physics.force_fields import resolve_force_field_path

  arrays: dict[str, np.ndarray] = {}
  for ff_name in FORCE_FIELDS:
    ff_path = str(resolve_force_field_path(ff_name))
    for rel in STRUCTURES:
      stem = Path(rel).stem
      # Full keeps the 1-4 rows (pairs_14); the other formats drop them.
      spec = OutputSpec(
        coord_format=CoordFormat.Full,
        parameterize_md=True,
        force_field=ff_path,
        add_hydrogens=False,
      )
      protein = parse_structure(REPO / rel, spec=spec, use_jax=False)
      for field in FIELDS:
        value = getattr(protein, field, None)
        key = f"{ff_name}|{stem}|{field}"
        if value is None:
          logger.debug("%s is None", key)
          continue
        arrays[key] = np.ascontiguousarray(np.asarray(value))
      for field in SCALARS:
        value = getattr(protein, field, None)
        if value is not None:
          arrays[f"{ff_name}|{stem}|{field}"] = np.asarray(value, dtype=np.float64)
      logger.info(
        "%s %s: %d arrays", ff_name, stem, sum(k.startswith(f"{ff_name}|{stem}|") for k in arrays)
      )
  return arrays


def write(path: Path) -> None:
  arrays = collect()
  arrays["__recorded_at_commit__"] = np.array(_head_commit())
  np.savez(str(path), **arrays)  # ty: ignore[invalid-argument-type]  # keys are array names, never allow_pickle
  logger.info("wrote %d arrays to %s", len(arrays) - 1, path)


def check(path: Path) -> list[str]:
  """Return one line per key that differs bit for bit, or is missing or extra."""
  with np.load(path, allow_pickle=False) as base:
    expected = {k: base[k] for k in base.files}
  actual = collect()
  problems: list[str] = []
  for key in sorted(set(expected) - {"__recorded_at_commit__"} | set(actual)):
    if key not in actual:
      problems.append(f"missing: {key}")
    elif key not in expected:
      problems.append(f"extra: {key}")
    else:
      a, b = actual[key], expected[key]
      if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        problems.append(f"differs: {key} ({b.dtype}{b.shape} -> {a.dtype}{a.shape})")
  return problems


def main(argv: list[str] | None = None) -> int:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--write", type=Path, metavar="OUT.npz")
  group.add_argument("--check", type=Path, metavar="BASE.npz")
  args = parser.parse_args(argv)
  if args.write is not None:
    write(args.write)
    return 0
  problems = check(args.check)
  for line in problems:
    logger.error(line)
  logger.info("%d differences", len(problems))
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main())
