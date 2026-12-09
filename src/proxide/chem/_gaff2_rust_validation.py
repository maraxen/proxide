"""Package-scope validation wrapper for Rust GAFF2 atom-typing parity.

Wraps ``proxide._proxider.assign_gaff_atom_types`` (available when built from
``crates/proxide_py_gpl`` with ``--features gaff2-engine``) so parity runs
record a package-scope code key under ``G06``.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  from rdkit import Chem as _ChemType
else:
  _ChemType = Any

try:
  from rdkit import Chem as _rdkit_chem

  Chem: Any = _rdkit_chem
except ImportError:  # pragma: no cover - optional dependency
  Chem = None

try:
  import proxide._proxider as _proxider_mod
  from proxide._proxider import assign_gaff_atom_types as _rust_assign_fn

  _proxider: Any = _proxider_mod
  _rust_assign_gaff_atom_types: Any = _rust_assign_fn
except ImportError:  # pragma: no cover - unbuilt extension environments
  _proxider = None
  _rust_assign_gaff_atom_types = None


_ALLOWED_KEKULE_BOND_ORDERS = {1.0: 1, 2.0: 2, 3.0: 3}


def _has_gaff2_engine_binding() -> bool:
  """Return True iff the compiled ``assign_gaff_atom_types`` accepts graph inputs."""
  if _rust_assign_gaff_atom_types is None or _proxider is None:
    return False
  try:
    sig = inspect.signature(_rust_assign_gaff_atom_types)
    return "bonds" in sig.parameters
  except (TypeError, ValueError):
    return hasattr(_proxider, "canonicalize_ligand_topology")


def mol_to_rust_inputs(
  mol: _ChemType,
  *,
  kekulize: bool = True,
) -> tuple[list[str], list[tuple[int, int, int, bool]], list[int], list[list[int]]]:
  """Convert an RDKit ``Mol`` into plain ``(elements, bonds, formal_charges, rings)``.

  Mirrors ``proxide.chem.gaff2.assign_gaff2_atom_types``'s internal
  ``Chem.Kekulize(..., clearAromaticFlags=False)`` contract when ``kekulize=True``
  without mutating *mol*. Un-kekulized aromatic or non-integer bonds are rejected
  with ``ValueError``.
  """
  if Chem is None:
    raise ImportError("RDKit is required for mol_to_rust_inputs")

  work = Chem.Mol(mol)
  if kekulize:
    Chem.Kekulize(work, clearAromaticFlags=False)

  elements = [atom.GetSymbol() for atom in work.GetAtoms()]
  formal_charges = [atom.GetFormalCharge() for atom in work.GetAtoms()]
  bonds: list[tuple[int, int, int, bool]] = []
  for bond in work.GetBonds():
    btype = bond.GetBondType()
    border = bond.GetBondTypeAsDouble()
    if btype == Chem.BondType.AROMATIC or border not in _ALLOWED_KEKULE_BOND_ORDERS:
      raise ValueError(
        f"Non-Kekule bond {bond.GetBeginAtomIdx()}-{bond.GetEndAtomIdx()} "
        f"(type={btype}, order={border}); call with kekulize=True or Kekulize first"
      )
    bonds.append(
      (
        bond.GetBeginAtomIdx(),
        bond.GetEndAtomIdx(),
        _ALLOWED_KEKULE_BOND_ORDERS[border],
        bond.GetIsAromatic(),
      )
    )
  rings = [list(ring) for ring in work.GetRingInfo().AtomRings()]
  return elements, bonds, formal_charges, rings


def assign_gaff_atom_types_from_graph(
  elements: list[str],
  bonds: list[tuple[int, int, int, bool]],
  formal_charges: list[int] | None = None,
  rings: list[list[int]] | None = None,
) -> list[str]:
  """Invoke ``proxide._proxider.assign_gaff_atom_types`` on plain graph inputs."""
  if _rust_assign_gaff_atom_types is None or not _has_gaff2_engine_binding():
    raise RuntimeError(
      "proxide._proxider.assign_gaff_atom_types with gaff2-engine is unavailable; "
      "rebuild from crates/proxide_py_gpl with --features gaff2-engine"
    )
  result = _rust_assign_gaff_atom_types(
    elements,
    bonds,
    formal_charges=formal_charges,
    rings=rings,
  )
  return list(result)


def assign_gaff2_atom_types_rust(
  mol: _ChemType,
  *,
  kekulize: bool = True,
) -> list[str]:
  """Assign GAFF2 atom types to an RDKit ``Mol`` via the compiled Rust GPL engine."""
  elements, bonds, formal_charges, rings = mol_to_rust_inputs(mol, kekulize=kekulize)
  return assign_gaff_atom_types_from_graph(
    elements,
    bonds,
    formal_charges=formal_charges,
    rings=rings,
  )
