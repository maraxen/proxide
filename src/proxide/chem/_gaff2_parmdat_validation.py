"""Package-scope validation wrapper for GAFF2 parm.dat table parity.

Exposes :func:`extract_dat_table_arrays` returning deterministic ``float64``
``numpy.ndarray`` values for all six tables in ``gaff-2.2.20.dat`` (``mass``,
``vdw``, ``bond``, ``angle``, ``torsion``, ``improper``) using the same
canonical key ordering as ``scripts/validation/gaff2_dat_parmed_parity.py``.
"""

from __future__ import annotations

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


def _canon_improper(key: tuple[str, ...]) -> tuple[str, ...]:
  """Canonicalize an improper quartet with the 3rd (central) atom fixed."""
  outer = sorted((key[0], key[1], key[3]))
  return (outer[0], outer[1], key[2], outer[2])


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
    return np.asarray([masses[k] for k in keys], dtype=np.float64)

  if table == "vdw":
    vdw = params["vdw"]
    keys = sorted(vdw)
    return np.asarray([vdw[k] for k in keys], dtype=np.float64)

  if table == "bond":
    bonds = {min(k, k[::-1]): v for k, v in params["bonds"].items()}
    keys = sorted(bonds)
    return np.asarray([bonds[k] for k in keys], dtype=np.float64)

  if table == "angle":
    angles = {min(k, k[::-1]): v for k, v in params["angles"].items()}
    keys = sorted(angles)
    return np.asarray([angles[k] for k in keys], dtype=np.float64)

  if table == "torsion":
    torsions = {min(k, k[::-1]): sorted(v) for k, v in params["torsions"].items()}
    rows = [term for k in sorted(torsions) for term in torsions[k]]
    return np.asarray(rows, dtype=np.float64)

  impropers = {_canon_improper(k): v for k, v in params["impropers"].items()}
  keys = sorted(impropers)
  return np.asarray([impropers[k] for k in keys], dtype=np.float64)
