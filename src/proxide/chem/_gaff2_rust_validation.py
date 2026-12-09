"""Package-scope validation wrapper for Rust GAFF2 atom-typing parity.

Wraps ``proxide._proxider.assign_gaff_atom_types`` (available when built from
``crates/proxide_py_gpl`` with ``--features ligand-frame`` / ``gaff2-engine``)
so parity runs record a package-scope code key under ``G06``.
"""

from __future__ import annotations

from typing import Any

try:
  from rdkit import Chem
except ImportError:  # pragma: no cover - optional dependency
  Chem = None  # type: ignore[assignment]

try:
  from proxide._proxider import assign_gaff_atom_types as _rust_assign_gaff_atom_types
except ImportError:  # pragma: no cover - MIT/unbuilt environments
  _rust_assign_gaff_atom_types = None  # type: ignore[assignment]


def mol_to_rust_inputs(
  mol: Any,
  *,
  kekulize: bool = True,
) -> tuple[list[str], list[tuple[int, int, int, bool]], list[int], list[list[int]]]:
  """Convert an RDKit ``Mol`` into plain ``(elements, bonds, formal_charges, rings)``.

  Mirrors ``proxide.chem.gaff2.assign_gaff2_atom_types``'s internal
  ``Chem.Kekulize(..., clearAromaticFlags=False)`` contract when ``kekulize=True``
  without mutating *mol*.
  """
  if Chem is None:
    raise ImportError("RDKit is required for mol_to_rust_inputs")

  work = Chem.Mol(mol)
  if kekulize:
    Chem.Kekulize(work, clearAromaticFlags=False)

  elements = [atom.GetSymbol() for atom in work.GetAtoms()]
  formal_charges = [atom.GetFormalCharge() for atom in work.GetAtoms()]
  bonds = [
    (
      bond.GetBeginAtomIdx(),
      bond.GetEndAtomIdx(),
      int(round(bond.GetBondTypeAsDouble())),
      bond.GetIsAromatic(),
    )
    for bond in work.GetBonds()
  ]
  rings = [list(ring) for ring in work.GetRingInfo().AtomRings()]
  return elements, bonds, formal_charges, rings


def assign_gaff_atom_types_from_graph(
  elements: list[str],
  bonds: list[tuple[int, int, int, bool]],
  formal_charges: list[int] | None = None,
  rings: list[list[int]] | None = None,
) -> list[str]:
  """Invoke ``proxide._proxider.assign_gaff_atom_types`` on plain graph inputs."""
  if _rust_assign_gaff_atom_types is None:
    raise ImportError(
      "proxide._proxider.assign_gaff_atom_types is unavailable; build crates/proxide_py_gpl"
    )
  try:
    result = _rust_assign_gaff_atom_types(
      elements,
      bonds,
      formal_charges=formal_charges,
      rings=rings,
    )
  except TypeError as exc:
    raise RuntimeError(
      "proxide._proxider.assign_gaff_atom_types rejected graph arguments; "
      "rebuild from crates/proxide_py_gpl with --features ligand-frame"
    ) from exc
  return list(result)


def assign_gaff2_atom_types_rust(
  mol: Any,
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
