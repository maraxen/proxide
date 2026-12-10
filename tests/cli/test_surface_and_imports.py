"""Import hygiene, T7 surface-sync guards, and optional MCP gating tests."""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import proxide
from proxide import tools

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PY = REPO_ROOT / "src/proxide/tools.py"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"

REQUIRED_T7_TOOLS = frozenset({"fetch", "info", "convert", "validate", "bench"})
APPROVED_STABLE_TOOLS = frozenset({"fetch", "info", "convert", "validate"})
CLI_EXPERIMENTAL_COMMANDS = frozenset({"parameterize", "charges", "version"})


@pytest.mark.parametrize(
  "module_name",
  ["proxide", "proxide.tools", "proxide.cli.main"],
)
def test_import_does_not_load_cisternal_fastmcp_or_jax(module_name: str) -> None:
  env = dict(os.environ)
  code = (
    f"import importlib, sys; importlib.import_module({module_name!r}); "
    "bad = [m for m in ('cisternal', 'fastmcp', 'jax') if m in sys.modules]; "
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


def test_t7_surface_sync_required_tools_exist() -> None:
  assert REQUIRED_T7_TOOLS <= set(tools.TOOL_NAMES)
  for name in REQUIRED_T7_TOOLS:
    fn = getattr(tools, name, None)
    assert callable(fn), f"proxide.tools.{name} must be callable"


def test_t7_surface_sync_no_unapproved_non_stable_tools() -> None:
  # Every tool other than `bench` must be part of the approved stable tool set.
  non_bench = set(tools.TOOL_NAMES) - {"bench"}
  assert non_bench == APPROVED_STABLE_TOOLS

  # Non-_STABLE CLI commands must never leak into proxide.tools.
  assert CLI_EXPERIMENTAL_COMMANDS.isdisjoint(tools.TOOL_NAMES)
  for forbidden in CLI_EXPERIMENTAL_COMMANDS:
    assert not hasattr(tools, forbidden)

  # AST check: proxide/tools.py must not reference experimental proxide exports
  # (such as iterload, parameterize_molecule, etc.) or top-level jax/cisternal/fastmcp.
  tree = ast.parse(TOOLS_PY.read_text(encoding="utf-8"), filename=str(TOOLS_PY))
  top_level_imports: set[str] = set()
  for node in tree.body:
    if isinstance(node, ast.Import):
      top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
      top_level_imports.add(node.module.split(".")[0])
  assert top_level_imports.isdisjoint({"cisternal", "fastmcp", "jax"})

  imported_names: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("proxide"):
      imported_names.update(alias.name for alias in node.names)
  leaked_experimental = imported_names & set(proxide.__experimental__)
  assert leaked_experimental == set(), f"Experimental symbols in tools.py: {leaked_experimental}"


def test_cli_keeps_experimental_commands_outside_stable() -> None:
  from proxide.cli.main import app

  cli_command_names = {cmd.name or cmd.callback.__name__ for cmd in app.registered_commands}
  assert CLI_EXPERIMENTAL_COMMANDS <= cli_command_names
  assert CLI_EXPERIMENTAL_COMMANDS.isdisjoint(proxide._STABLE)


def test_pyproject_declares_mcp_extra_and_entrypoint() -> None:
  data = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
  scripts = data["project"]["scripts"]
  assert scripts["proxide-mcp"] == "proxide.mcp:mcp_server"

  mcp_extra = data["project"]["optional-dependencies"]["mcp"]
  assert any("cisternal>=0.1.5" in dep and "python_version >= '3.13'" in dep for dep in mcp_extra)
  assert any("fastmcp>=4" in dep and "python_version >= '3.13'" in dep for dep in mcp_extra)


def test_mcp_fails_loudly_without_python_313_or_cisternal(monkeypatch: pytest.MonkeyPatch) -> None:
  sys.modules.pop("proxide.mcp", None)
  proxide.__dict__.pop("mcp", None)
  try:
    with monkeypatch.context() as mp:
      mp.setattr(sys, "version_info", (3, 11, 9, "final", 0))
      with pytest.raises((ImportError, RuntimeError)) as exc_info:
        importlib.import_module("proxide.mcp")
    msg = str(exc_info.value)
    assert "Python 3.13+" in msg
    assert "mcp" in msg

    # Even on 3.13+, absent cisternal fails loudly with the same guidance.
    sys.modules.pop("proxide.mcp", None)
    proxide.__dict__.pop("mcp", None)
    with monkeypatch.context() as mp:
      mp.setattr(sys, "version_info", (3, 13, 0, "final", 0))
      mp.setitem(sys.modules, "cisternal", None)
      with pytest.raises((ImportError, RuntimeError)) as exc_info_missing:
        importlib.import_module("proxide.mcp")
    msg_missing = str(exc_info_missing.value)
    assert "Python 3.13+" in msg_missing
    assert "mcp" in msg_missing
  finally:
    sys.modules.pop("proxide.mcp", None)
    proxide.__dict__.pop("mcp", None)


def test_python_m_cli_main_version_has_no_runtime_warning() -> None:
  proc = subprocess.run(
    [sys.executable, "-m", "proxide.cli.main", "version"],
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, proc.stderr or proc.stdout
  assert "RuntimeWarning" not in proc.stderr
  assert "Proxide" in proc.stdout
