"""Validation tests for ``tests._optional`` and static raw-skip audit across ``tests/``."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _pytest.outcomes import Failed, Skipped

from tests._optional import (
  OPTIONAL_DEP_SPECS,
  STRICT_OPTIONAL_DEPS_ENV,
  require_optional,
  requires_optional,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPO_ROOT / "tests"

# Explicit per-file count of remaining raw `pytest.importorskip` / `pytest.skip` /
# `pytest.mark.skipif` / `pytest.mark.skip` call sites under `tests/`.
# Every entry is a non-optional-dep guard (OD2 missing ATOMTYPE_GFF2.DEF, GPL
# `ligand_frame` / Rust `mdcath` / `xtc` / `parse_amber_trajectory` feature gates,
# `PROXIDE_NETWORK_TESTS`, missing external fixtures/binaries, Linux-only `VmHWM`,
# or `tests/_optional.py` itself). Any new unapproved raw skip fails CI.
RAW_SKIP_ALLOWLIST: dict[str, int] = {
  "_optional.py": 2,
  "assets/test_gaff_parity.py": 10,
  "assets/test_load_all_forcefields.py": 7,
  "chem/test_reference_frame.py": 1,
  "conftest.py": 1,
  "io/parsing/test_foldcomp_equivalence.py": 2,
  "io/parsing/test_hdf5_integration.py": 10,
  "io/parsing/test_molecule.py": 1,
  "io/parsing/test_pqr.py": 1,
  "io/parsing/test_real_fixtures.py": 2,
  "io/test_parm7_trajectory.py": 1,
  "md/test_jax_md_bridge.py": 1,
  "md/test_jax_md_bridge_extended.py": 1,
  "test_gaff2.py": 1,
  "test_gaff2_golden.py": 1,
  "test_gaff2_nh_ffxml.py": 1,
  "test_gaff2_parity_invariants.py": 1,
  "test_hp4_wasm_parity.py": 2,
  "test_installed_version.py": 2,
  "test_md_parameterization.py": 5,
  "validation/test_energy_relaxation.py": 2,
  "validation/test_force_projection_parity.py": 3,
  "validation/test_hydrogen_parity.py": 4,
  "validation/test_physics_parity.py": 7,
  "validation/test_structure_parity.py": 7,
  "validation/test_topology_generation.py": 6,
  "validation/test_trajectory_parity.py": 6,
  "validation/test_xtc_distogram_parity.py": 1,
  "validation/test_xtc_reader_parity.py": 1,
}

_FORBIDDEN_SKIP_FLAG_NAMES = frozenset(
  {
    "RUST_AVAILABLE",
    "HAS_OXIDIZE_RS",
    "HAS_MDTRAJ",
    "HAS_H5PY",
    "HAS_RDKIT",
    "HAS_OPENMMFORCEFIELDS",
    "OPENMM_AVAILABLE",
    "MDTRAJ_AVAILABLE",
    "H5PY_AVAILABLE",
    "RDKIT_AVAILABLE",
  }
)


def _count_raw_skip_calls(path: Path) -> list[tuple[int, str]]:
  """Return ``(lineno, call_name)`` for every raw pytest skip/importorskip call in ``path``."""
  tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
  hits: list[tuple[int, str]] = []
  for node in ast.walk(tree):
    if not isinstance(node, ast.Call):
      continue
    fn = node.func
    if (
      isinstance(fn, ast.Attribute)
      and isinstance(fn.value, ast.Name)
      and fn.value.id == "pytest"
      and fn.attr in {"importorskip", "skip"}
    ):
      hits.append((node.lineno, f"pytest.{fn.attr}"))
    elif (
      isinstance(fn, ast.Attribute)
      and isinstance(fn.value, ast.Attribute)
      and isinstance(fn.value.value, ast.Name)
      and fn.value.value.id == "pytest"
      and fn.value.attr == "mark"
      and fn.attr in {"skipif", "skip"}
    ):
      hits.append((node.lineno, f"pytest.mark.{fn.attr}"))
  return sorted(hits)


def test_optional_helper_does_not_import_proxide_or_jax() -> None:
  """Importing ``tests._optional`` must not pull in ``proxide`` or ``jax``."""
  env = dict(os.environ)
  root_str = str(REPO_ROOT)
  env["PYTHONPATH"] = f"{root_str}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else root_str
  code = (
    "import sys, tests._optional; "
    "bad = [m for m in ('proxide', 'jax') if m in sys.modules]; "
    "assert not bad, f'unexpectedly imported: {bad}'"
  )
  proc = subprocess.run(
    [sys.executable, "-c", code],
    env=env,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, proc.stderr or proc.stdout


def test_optional_dep_spec_registry_matches_ci_policy() -> None:
  """Verify CI-expected vs non-CI optional packages in ``OPTIONAL_DEP_SPECS``."""
  expected_ci = {"rdkit", "mdtraj", "h5py", "tables", "biotite", "openmm", "hydride", "alphex"}
  expected_non_ci = {
    "expaloma",
    "foldcomp",
    "openmmforcefields",
    "pytest_benchmark",
    "cisternal",
    "fastmcp",
  }
  assert expected_ci <= set(OPTIONAL_DEP_SPECS)
  assert expected_non_ci <= set(OPTIONAL_DEP_SPECS)
  for pkg in expected_ci:
    assert OPTIONAL_DEP_SPECS[pkg].ci_expected is True, pkg
  for pkg in expected_non_ci:
    assert OPTIONAL_DEP_SPECS[pkg].ci_expected is False, pkg


def test_require_optional_strict_fails_when_ci_expected_missing(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Under ``PROXIDE_STRICT_OPTIONAL_DEPS=1``, missing ``ci_expected=True`` fails loudly."""
  monkeypatch.setenv(STRICT_OPTIONAL_DEPS_ENV, "1")
  with pytest.raises(Failed, match=STRICT_OPTIONAL_DEPS_ENV):
    require_optional("_proxide_nonexistent_ci_pkg", extra="dev", ci_expected=True)

  # Also test module-keyed lookup for a known CI package when import fails.
  monkeypatch.setitem(sys.modules, "rdkit", None)
  with pytest.raises(Failed, match="rdkit"):
    require_optional("rdkit")


@pytest.mark.parametrize(
  "module_name",
  ["expaloma", "foldcomp", "openmmforcefields", "pytest_benchmark", "cisternal", "fastmcp"],
)
def test_require_optional_strict_skips_when_ci_expected_false(
  monkeypatch: pytest.MonkeyPatch,
  module_name: str,
) -> None:
  """Under ``PROXIDE_STRICT_OPTIONAL_DEPS=1``, missing ``ci_expected=False`` skips cleanly."""
  monkeypatch.setenv(STRICT_OPTIONAL_DEPS_ENV, "1")
  monkeypatch.setitem(sys.modules, module_name, None)
  with pytest.raises(Skipped):
    require_optional(module_name)

  with pytest.raises(Skipped):
    require_optional("_proxide_nonexistent_optional_pkg", ci_expected=False)


def test_require_optional_unset_skips_cleanly_even_for_ci_expected(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """With ``PROXIDE_STRICT_OPTIONAL_DEPS`` unset, missing packages always skip cleanly."""
  monkeypatch.delenv(STRICT_OPTIONAL_DEPS_ENV, raising=False)
  with pytest.raises(Skipped):
    require_optional("_proxide_nonexistent_ci_pkg", extra="dev", ci_expected=True)

  monkeypatch.setitem(sys.modules, "rdkit", None)
  with pytest.raises(Skipped):
    require_optional("rdkit")


def test_requires_optional_decorator_on_function_and_class(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """``@requires_optional`` gates functions and class ``test_*`` methods."""

  @requires_optional("_proxide_nonexistent_ci_pkg", ci_expected=True)
  def _fn() -> str:
    return "ran"

  @requires_optional("_proxide_nonexistent_ci_pkg", ci_expected=True)
  class _Suite:
    def test_one(self) -> str:
      return "ran"

  monkeypatch.delenv(STRICT_OPTIONAL_DEPS_ENV, raising=False)
  with pytest.raises(Skipped):
    _fn()
  with pytest.raises(Skipped):
    _Suite().test_one()

  monkeypatch.setenv(STRICT_OPTIONAL_DEPS_ENV, "1")
  with pytest.raises(Failed):
    _fn()
  with pytest.raises(Failed):
    _Suite().test_one()

  @requires_optional("json")
  def _present() -> str:
    return "ok"

  assert _present() == "ok"


def test_raw_skip_call_sites_bounded_by_allowlist() -> None:
  """Fail CI if any new unapproved raw ``pytest.importorskip``/``skip``/``skipif`` appears."""
  actual: dict[str, list[tuple[int, str]]] = {}
  for path in sorted(TESTS_ROOT.rglob("*.py")):
    rel = path.relative_to(TESTS_ROOT).as_posix()
    hits = _count_raw_skip_calls(path)
    if hits:
      actual[rel] = hits

  unapproved = sorted(set(actual) - set(RAW_SKIP_ALLOWLIST))
  assert not unapproved, (
    f"Unapproved raw pytest skip/importorskip call sites in: {unapproved}. "
    "Use tests._optional.require_optional / requires_optional instead."
  )

  exceeded: list[str] = []
  stale: list[str] = []
  for rel, expected_count in sorted(RAW_SKIP_ALLOWLIST.items()):
    hits = actual.get(rel, [])
    if len(hits) > expected_count:
      exceeded.append(f"{rel}: found {len(hits)} > allowlist {expected_count} ({hits})")
    elif len(hits) < expected_count:
      stale.append(f"{rel}: found {len(hits)} < allowlist {expected_count} ({hits})")

  assert not exceeded, f"Raw skip allowlist exceeded:\n" + "\n".join(exceeded)
  assert not stale, f"Stale raw skip allowlist entries (tighten counts):\n" + "\n".join(stale)


def test_no_legacy_availability_flags_in_tests() -> None:
  """Ensure ad-hoc ``*_AVAILABLE`` / ``HAS_*`` skip flags stay removed."""
  offenders: list[str] = []
  for path in sorted(TESTS_ROOT.rglob("*.py")):
    rel = path.relative_to(TESTS_ROOT).as_posix()
    if rel == "validation/test_optional_dep_skips.py":
      continue
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
      if isinstance(node, ast.Name) and node.id in _FORBIDDEN_SKIP_FLAG_NAMES:
        offenders.append(f"{rel}:{node.lineno}: {node.id}")
  assert not offenders, f"Legacy availability flags found:\n" + "\n".join(offenders)
