"""Parsing one structure twice must give identical arrays (debt 4512).

Topology generation used to collect angles and dihedrals through ``HashSet`` and
iterate ``HashMap`` adjacency, so the row order of ``angles``, ``dihedrals``,
``impropers`` and ``pairs_14`` -- and the ``missing_*`` index tuples that point
into them -- changed from one parse to the next, even inside one process. Std hash
maps get a fresh seed per instance, so repeated parses here expose the problem.

The first two tests read the parameterized output of the Rust extension directly, because
``Protein.from_rust_dict``'s atom37 return (``containers.py``) does not carry ``pairs_14``
or ``exception_14_params``. The last test goes through ``Protein`` with a force field whose
XML edit makes ``missing_angle_params`` non-empty, and compares the pytree structure, since
the ``missing_*`` tuples are static metadata that a retrace depends on.
"""

from pathlib import Path

import jax
import numpy as np
import pytest

from proxide import _proxider
from proxide.io.parsing.backend import OutputSpec, is_rust_parser_available
from tests.gap_list_fixtures import UBQ_PDB, _edited_forcefield, _load

REPO_ROOT = Path(__file__).resolve().parent.parent
STRUCTURE_PATH = REPO_ROOT / "tests" / "data" / "5awl.pdb"
FF14SB_XML_PATH = REPO_ROOT / "src" / "proxide" / "assets" / "protein.ff14SB.xml"

N_REPEATS = 4

TOPOLOGY_FIELDS = ("bonds", "angles", "dihedrals", "impropers", "pairs_14")
PARAMETER_FIELDS = (
  "bond_params",
  "angle_params",
  "dihedral_params",
  "improper_params",
  "exception_14_params",
)
MISSING_FIELDS = (
  "missing_template_atoms",
  "missing_charge_atoms",
  "missing_nonbonded_atoms",
  "missing_bond_params",
  "missing_angle_params",
)

pytestmark = pytest.mark.skipif(
  not is_rust_parser_available(),
  reason="Rust parser extension is not built",
)


def _parse_ff14sb() -> dict:
  if not FF14SB_XML_PATH.exists():
    pytest.skip(f"Force field file not found: {FF14SB_XML_PATH}")
  spec = OutputSpec(parameterize_md=True, force_field=str(FF14SB_XML_PATH))
  return _proxider.parse_structure(str(STRUCTURE_PATH), spec)


def _normalise(value):
  if value is None:
    return None
  if isinstance(value, (list, tuple)):
    return tuple(value)
  if hasattr(value, "shape"):
    return np.asarray(value)
  return value


def _snapshot(parsed: dict) -> dict:
  return {key: _normalise(value) for key, value in parsed.items()}


def _assert_same(name: str, want, got, repeat: int) -> None:
  if want is None or got is None:
    assert want is None and got is None, f"{name}: presence differs on repeat {repeat}"
  elif isinstance(want, tuple):
    assert got == want, f"{name} differs on repeat {repeat}"
  elif isinstance(want, np.ndarray):
    assert got.shape == want.shape, f"{name} shape differs on repeat {repeat}"
    assert np.array_equal(got, want), f"{name} differs on repeat {repeat}"
  else:
    assert got == want, f"{name} differs on repeat {repeat}"


def test_repeated_parses_give_identical_topology_and_params():
  snaps = [_snapshot(_parse_ff14sb()) for _ in range(N_REPEATS)]
  ref = snaps[0]

  # The structure must actually carry the terms this test is about.
  for name in ("angles", "dihedrals", "impropers", "pairs_14", "exception_14_params"):
    assert ref.get(name) is not None and len(ref[name]) > 0, name
  for name in MISSING_FIELDS:
    assert name in ref, name

  for name in TOPOLOGY_FIELDS + PARAMETER_FIELDS + MISSING_FIELDS:
    for repeat, snap in enumerate(snaps[1:], start=1):
      _assert_same(name, ref[name], snap[name], repeat)


def test_every_output_field_is_identical_across_repeats():
  snaps = [_snapshot(_parse_ff14sb()) for _ in range(N_REPEATS)]
  ref = snaps[0]
  for repeat, snap in enumerate(snaps[1:], start=1):
    assert snap.keys() == ref.keys(), f"field set differs on repeat {repeat}"
    for name in ref:
      _assert_same(name, ref[name], snap[name], repeat)


def test_missing_index_tuples_and_pytree_structure_identical_across_protein_parses(tmp_path):
  """Protein-level: the missing_* tuples are static pytree metadata, so they must match."""
  forcefield = _edited_forcefield(tmp_path)
  proteins = [_load(UBQ_PDB, forcefield) for _ in range(N_REPEATS)]
  ref = proteins[0]

  # The XML edit removes the ring CA-CA-CA angle entry, so the list is non-empty and
  # its order is what this test is about.
  assert ref.missing_angle_params is not None and len(ref.missing_angle_params) > 1
  assert ref.missing_bond_params is not None

  ref_structure = jax.tree_util.tree_structure(ref)
  ref_leaves = jax.tree_util.tree_leaves(ref)
  for repeat, protein in enumerate(proteins[1:], start=1):
    for name in MISSING_FIELDS:
      assert getattr(protein, name) == getattr(ref, name), f"{name} repeat {repeat}"
    assert jax.tree_util.tree_structure(protein) == ref_structure, f"repeat {repeat}"
    for leaf_ref, leaf in zip(ref_leaves, jax.tree_util.tree_leaves(protein), strict=True):
      assert np.array_equal(np.asarray(leaf), np.asarray(leaf_ref)), f"repeat {repeat}"
