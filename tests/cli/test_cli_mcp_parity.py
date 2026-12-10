"""Parametrized JSON parity tests across proxide.tools, CLI --json, and MCP."""

from __future__ import annotations

import asyncio
import http.server
import importlib
import importlib.util
import json
import os
import sys
import threading
import types
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from typer.testing import CliRunner

import proxide
from proxide import tools
from proxide.cli.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PDB = REPO_ROOT / "tests/data/1crn.pdb"

runner = CliRunner()

_HAS_MCP_STACK = (
  sys.version_info >= (3, 13)
  and importlib.util.find_spec("cisternal") is not None
  and importlib.util.find_spec("fastmcp") is not None
)


class _RcsbHandler(http.server.BaseHTTPRequestHandler):
  def do_GET(self) -> None:  # noqa: N802
    status, body = self.server.routes.get(self.path, (404, b""))  # type: ignore[attr-defined]
    self.send_response(status)
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def log_message(self, format: str, *args: object) -> None:  # noqa: A002
    return


@pytest.fixture
def local_rcsb_server(monkeypatch: pytest.MonkeyPatch):
  server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RcsbHandler)
  server.routes = {"/1CRN.pdb": (200, SAMPLE_PDB.read_bytes())}  # type: ignore[attr-defined]
  thread = threading.Thread(target=server.serve_forever, daemon=True)
  thread.start()
  url = f"http://127.0.0.1:{server.server_address[1]}/"
  monkeypatch.setenv("PROXIDE_RCSB_BASE_URL", url)
  try:
    yield url
  finally:
    server.shutdown()
    server.server_close()


def _parse_clean_json_stdout(stdout: str) -> dict[str, Any]:
  assert "\x1b" not in stdout, f"ANSI escape leaked into --json stdout: {stdout!r}"
  lines = [line for line in stdout.splitlines() if line.strip()]
  assert len(lines) == 1, f"Expected single JSON line on stdout, got: {stdout!r}"
  return json.loads(lines[0])


def _make_fake_mcp_modules() -> tuple[
  types.ModuleType, types.ModuleType, dict[str, Any], list[dict[str, Any]]
]:
  registries: dict[str, dict[str, Any]] = {}
  wire_calls: list[dict[str, Any]] = []
  wired_tools: dict[str, Any] = {}

  fake_cisternal = types.ModuleType("cisternal")

  def tool(fn=None, *, registry: str = "default", name: str | None = None):
    def decorator(f):
      tool_name = name or f.__name__
      registries.setdefault(registry, {})[tool_name] = f
      return f

    return decorator(fn) if fn is not None else decorator

  def wire(server, app=None, *, registry: str = "default", expected=None, **_kwargs):
    reg = registries.get(registry, {})
    if expected is not None:
      missing = [n for n in expected if n not in reg]
      assert not missing, f"Missing expected tools: {missing}"
    for tool_name, fn in reg.items():
      server.add_tool(tool_name, fn)
    wire_calls.append({"server": server, "registry": registry, "expected": list(expected or [])})
    return types.SimpleNamespace(registry_name=registry, mcp_tools=list(reg.keys()))

  fake_cisternal.tool = tool  # type: ignore[attr-defined]
  fake_cisternal.wire = wire  # type: ignore[attr-defined]

  class FakeFastMCP:
    def __init__(self, name: str) -> None:
      self.name = name
      self.tools = wired_tools

    def add_tool(self, name: str, fn: Any) -> None:
      self.tools[name] = fn

    def run(self) -> None:
      return None

  fake_fastmcp = types.ModuleType("fastmcp")
  fake_fastmcp.FastMCP = FakeFastMCP  # type: ignore[attr-defined]
  return fake_cisternal, fake_fastmcp, wired_tools, wire_calls


@pytest.mark.parametrize("tool_name", ["info", "validate", "fetch", "convert"])
def test_json_parity_mocked_mcp(
  tool_name: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Assert identical JSON across proxide.tools, CLI --json, and mocked cisternal MCP wiring."""
  fake_cisternal, fake_fastmcp, wired_tools, wire_calls = _make_fake_mcp_modules()
  sys.modules.pop("proxide.mcp", None)
  proxide.__dict__.pop("mcp", None)
  try:
    with monkeypatch.context() as mp:
      mp.setattr(sys, "version_info", (3, 13, 0, "final", 0))
      mp.setitem(sys.modules, "cisternal", fake_cisternal)
      mp.setitem(sys.modules, "fastmcp", fake_fastmcp)
      mcp_mod = importlib.import_module("proxide.mcp")
      assert mcp_mod.app.name == "proxide"
  finally:
    sys.modules.pop("proxide.mcp", None)
    proxide.__dict__.pop("mcp", None)
  assert wire_calls[0]["registry"] == tools.REGISTRY_NAME
  assert wire_calls[0]["expected"] == list(tools.TOOL_NAMES)
  assert set(wired_tools) == set(tools.TOOL_NAMES)

  if tool_name == "info":
    fn_json = tools.info(str(SAMPLE_PDB))
    cli_res = runner.invoke(app, ["info", str(SAMPLE_PDB), "--json"])
    mcp_json = wired_tools["info"](str(SAMPLE_PDB))
  elif tool_name == "validate":
    fn_json = tools.validate(str(SAMPLE_PDB))
    cli_res = runner.invoke(app, ["validate", str(SAMPLE_PDB), "--json"])
    mcp_json = wired_tools["validate"](str(SAMPLE_PDB))
  elif tool_name == "fetch":
    out_dir = tmp_path / "fetched"
    fake_pdb = str(out_dir / "1CRN.pdb")
    with (
      mock.patch("proxide.tools.fetch_rcsb", return_value=fake_pdb),
      mock.patch("proxide.cli.main.fetch_rcsb", return_value=fake_pdb),
    ):
      fn_json = tools.fetch("rcsb", "1crn", str(out_dir), format_type="pdb")
      cli_res = runner.invoke(
        app, ["fetch", "rcsb", "1crn", "-o", str(out_dir), "-f", "pdb", "--json"]
      )
      mcp_json = wired_tools["fetch"]("rcsb", "1crn", str(out_dir), format_type="pdb")
  else:
    out_fn = tmp_path / "out_fn.cif"
    out_cli = tmp_path / "out_cli.cif"
    out_mcp = tmp_path / "out_mcp.cif"
    fn_json = tools.convert(str(SAMPLE_PDB), str(out_fn))
    cli_res = runner.invoke(app, ["convert", str(SAMPLE_PDB), str(out_cli), "--json"])
    mcp_json = wired_tools["convert"](str(SAMPLE_PDB), str(out_mcp))
    assert out_fn.is_file() and out_cli.is_file() and out_mcp.is_file()
    # Normalize per-invocation output paths for equality check after verifying files exist.
    fn_json = {**fn_json, "output_path": "<out>"}
    mcp_json = {**mcp_json, "output_path": "<out>"}

  assert cli_res.exit_code == 0, cli_res.output
  cli_json = _parse_clean_json_stdout(cli_res.stdout)
  if tool_name == "convert":
    cli_json = {**cli_json, "output_path": "<out>"}

  assert cli_json == fn_json
  assert mcp_json == fn_json


def test_bench_json_cli_and_tool_parity(tmp_path: Path) -> None:
  fn_json = tools.bench(str(SAMPLE_PDB), iterations=2)
  cli_res = runner.invoke(app, ["bench", str(SAMPLE_PDB), "-n", "2", "--json"])
  assert cli_res.exit_code == 0, cli_res.output
  cli_json = _parse_clean_json_stdout(cli_res.stdout)

  assert set(cli_json) == set(fn_json)
  assert cli_json["path"] == fn_json["path"] == str(SAMPLE_PDB)
  assert cli_json["iterations"] == fn_json["iterations"] == 2
  assert cli_json["avg_ms"] >= 0.0
  assert fn_json["avg_ms"] >= 0.0
  assert tmp_path.is_dir()


@pytest.mark.skipif(not _HAS_MCP_STACK, reason="Requires Python 3.13+ with cisternal and fastmcp")
def test_real_mcp_in_memory_tool_list_sync() -> None:
  from proxide import mcp

  listed = asyncio.run(mcp.app.list_tools())
  assert {t.name for t in listed} == set(tools.TOOL_NAMES)


@pytest.mark.skipif(not _HAS_MCP_STACK, reason="Requires Python 3.13+ with cisternal and fastmcp")
@pytest.mark.parametrize("tool_name", ["info", "validate", "fetch", "convert"])
def test_real_mcp_stdio_json_parity(
  tool_name: str,
  tmp_path: Path,
  local_rcsb_server: str,
) -> None:
  """Call each stable tool via proxide.tools, CLI --json, and real MCP stdio subprocess."""
  from fastmcp import Client
  from fastmcp.client.transports import StdioTransport

  env = dict(os.environ)
  src_path = str(REPO_ROOT / "src")
  env["PYTHONPATH"] = (
    f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
  )
  env["PROXIDE_RCSB_BASE_URL"] = local_rcsb_server

  transport = StdioTransport(
    command=sys.executable,
    args=["-m", "proxide.mcp"],
    env=env,
    cwd=str(REPO_ROOT),
  )

  async def _call_stdio(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with Client(transport) as client:
      res = await client.call_tool(name, arguments)
      return dict(res.data) if res.data is not None else json.loads(res.content[0].text)

  if tool_name == "info":
    fn_json = tools.info(str(SAMPLE_PDB))
    cli_res = runner.invoke(app, ["info", str(SAMPLE_PDB), "--json"])
    mcp_json = asyncio.run(_call_stdio("info", {"path": str(SAMPLE_PDB)}))
  elif tool_name == "validate":
    fn_json = tools.validate(str(SAMPLE_PDB))
    cli_res = runner.invoke(app, ["validate", str(SAMPLE_PDB), "--json"])
    mcp_json = asyncio.run(_call_stdio("validate", {"path": str(SAMPLE_PDB)}))
  elif tool_name == "fetch":
    out_fn = tmp_path / "fn_fetch"
    out_cli = tmp_path / "cli_fetch"
    out_mcp = tmp_path / "mcp_fetch"
    fn_json = tools.fetch("rcsb", "1crn", str(out_fn), format_type="pdb")
    cli_res = runner.invoke(
      app, ["fetch", "rcsb", "1crn", "-o", str(out_cli), "-f", "pdb", "--json"]
    )
    mcp_json = asyncio.run(
      _call_stdio(
        "fetch",
        {
          "source": "rcsb",
          "target_id": "1crn",
          "output_dir": str(out_mcp),
          "format_type": "pdb",
        },
      )
    )
    assert Path(fn_json["path"]).is_file()
    assert Path(mcp_json["path"]).is_file()
    fn_json = {**fn_json, "output_dir": "<dir>", "path": "<path>"}
    mcp_json = {**mcp_json, "output_dir": "<dir>", "path": "<path>"}
  else:
    out_fn = tmp_path / "fn.cif"
    out_cli = tmp_path / "cli.cif"
    out_mcp = tmp_path / "mcp.cif"
    fn_json = tools.convert(str(SAMPLE_PDB), str(out_fn))
    cli_res = runner.invoke(app, ["convert", str(SAMPLE_PDB), str(out_cli), "--json"])
    mcp_json = asyncio.run(
      _call_stdio(
        "convert",
        {"input_path": str(SAMPLE_PDB), "output_path": str(out_mcp)},
      )
    )
    assert out_fn.is_file() and out_cli.is_file() and out_mcp.is_file()
    fn_json = {**fn_json, "output_path": "<out>"}
    mcp_json = {**mcp_json, "output_path": "<out>"}

  assert cli_res.exit_code == 0, cli_res.output
  cli_json = _parse_clean_json_stdout(cli_res.stdout)
  if tool_name == "fetch":
    assert Path(cli_json["path"]).is_file()
    cli_json = {**cli_json, "output_dir": "<dir>", "path": "<path>"}
  elif tool_name == "convert":
    cli_json = {**cli_json, "output_path": "<out>"}

  assert cli_json == fn_json
  assert mcp_json == fn_json
