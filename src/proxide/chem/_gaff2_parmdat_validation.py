"""Package-scope validation wrapper for GAFF2 parm.dat table parity.

Exposes :func:`extract_dat_table_arrays` returning deterministic ``float64``
``numpy.ndarray`` values for all six tables in ``gaff-2.2.20.dat`` (``mass``,
``vdw``, ``bond``, ``angle``, ``torsion``, ``improper``) using the same
canonical key ordering as ``scripts/validation/gaff2_dat_parmed_parity.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from proxide.chem.gaff2 import load_gaff2_parameters

PARMDAT_TABLES: tuple[str, ...] = (
  "mass",
  "vdw",
  "bond",
  "angle",
  "torsion",
  "improper",
)


def canonicalize_improper_key(key: tuple[str, ...]) -> tuple[str, ...]:
  """Canonicalize an improper quartet with the 3rd (central) atom fixed."""
  if len(key) != 4:
    raise ValueError(f"Expected 4-atom improper key, got {key!r}")
  outer = sorted((key[0], key[1], key[3]))
  return (outer[0], outer[1], key[2], outer[2])


_canon_improper = canonicalize_improper_key


def canonicalize_improper_table(
  entries: Mapping[tuple[str, ...], tuple[float, float]]
  | Iterable[tuple[tuple[str, ...], tuple[float, float]]],
) -> dict[tuple[str, ...], tuple[float, float]]:
  """Canonicalize improper entries and reject differing parameter collisions.

  Collapsing outer-atom permutations that share identical ``(phi_k, phase)``
  values is permitted, whereas distinct values on the same canonical key raise
  ``ValueError`` instead of silently overwriting.
  """
  raw_items = entries.items() if isinstance(entries, Mapping) else entries
  out: dict[tuple[str, ...], tuple[float, float]] = {}
  for raw_key, raw_val in raw_items:
    if not isinstance(raw_key, tuple) or not all(isinstance(part, str) for part in raw_key):
      raise TypeError(f"Improper key must be tuple[str, ...], got {raw_key!r}")
    if (
      not isinstance(raw_val, (tuple, list))
      or len(raw_val) != 2
      or not isinstance(raw_val[0], (int, float))
      or not isinstance(raw_val[1], (int, float))
    ):
      raise TypeError(
        f"Improper value for {raw_key!r} must be a 2-tuple of numbers, got {raw_val!r}"
      )
    typed_key = tuple(str(part) for part in raw_key)
    ckey = canonicalize_improper_key(typed_key)
    pair = (float(raw_val[0]), float(raw_val[1]))
    if ckey in out and out[ckey] != pair:
      raise ValueError(
        f"Canonical improper key {ckey!r} collision from {typed_key!r}: {out[ckey]} != {pair}"
      )
    out[ckey] = pair
  return out


def _empty_table_array(table: str) -> np.ndarray:
  if table == "mass":
    return np.empty((0,), dtype=np.float64)
  if table == "torsion":
    return np.empty((0, 3), dtype=np.float64)
  return np.empty((0, 2), dtype=np.float64)


def extract_dat_table_arrays(
  dat_path: str | Path | None,
  table: str,
) -> np.ndarray:
  """Return a deterministic ``float64`` NumPy array for one GAFF2 ``.dat`` table.

  Args:
      dat_path: Path to a GAFF2 ``parm.dat`` file, or ``None`` for the bundled
          ``gaff-2.2.20.dat``.
      table: One of ``"mass"``, ``"vdw"``, ``"bond"``, ``"angle"``,
          ``"torsion"``, ``"improper"``.

  Returns:
      Deterministic ``np.float64`` array ordered by canonical sorted keys. For
      ``"mass"``, shape is ``(N,)``. For ``"vdw"``, ``"bond"``, ``"angle"``, and
      ``"improper"``, shape is ``(N, 2)``. For ``"torsion"``, shape is
      ``(N_terms, 3)`` with columns ``(periodicity, barrier, phase)`` sorted
      per canonical quartet.
  """
  if table not in PARMDAT_TABLES:
    raise ValueError(f"Unknown GAFF2 parm.dat table {table!r}; expected one of {PARMDAT_TABLES}")

  params = load_gaff2_parameters(dat_path)

  if table == "mass":
    masses = params["masses"]
    keys = sorted(masses)
    if not keys:
      return _empty_table_array(table)
    return np.asarray([masses[k] for k in keys], dtype=np.float64)

  if table == "vdw":
    vdw = params["vdw"]
    keys = sorted(vdw)
    if not keys:
      return _empty_table_array(table)
    return np.asarray([vdw[k] for k in keys], dtype=np.float64)

  if table == "bond":
    bonds = {min(k, k[::-1]): v for k, v in params["bonds"].items()}
    keys = sorted(bonds)
    if not keys:
      return _empty_table_array(table)
    return np.asarray([bonds[k] for k in keys], dtype=np.float64)

  if table == "angle":
    angles = {min(k, k[::-1]): v for k, v in params["angles"].items()}
    keys = sorted(angles)
    if not keys:
      return _empty_table_array(table)
    return np.asarray([angles[k] for k in keys], dtype=np.float64)

  if table == "torsion":
    torsions = {min(k, k[::-1]): sorted(v) for k, v in params["torsions"].items()}
    rows = [term for k in sorted(torsions) for term in torsions[k]]
    if not rows:
      return _empty_table_array(table)
    return np.asarray(rows, dtype=np.float64)

  impropers = canonicalize_improper_table(params["impropers"])
  keys = sorted(impropers)
  if not keys:
    return _empty_table_array(table)
  return np.asarray([impropers[k] for k in keys], dtype=np.float64)
