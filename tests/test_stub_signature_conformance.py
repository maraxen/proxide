"""``oxidize.pyi`` must declare the parameters and defaults the built extension has (debt 4034).

The runtime side is ``inspect.signature`` of the compiled ``proxide._proxider`` function, so a
change to either the stub or the ``#[pyo3(signature = ...)]`` alone fails here.
"""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import pytest

_proxider = importlib.import_module("proxide._proxider")

STUB = Path(__file__).resolve().parents[1] / "crates" / "proxide_rs" / "oxidize.pyi"


def _stub_parameters(name: str) -> list[tuple[str, object]]:
  """``(parameter, default)`` pairs of ``name`` in the stub; a required one gets ``empty``."""
  found = [
    node
    for node in ast.parse(STUB.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == name
  ]
  assert len(found) == 1, f"{name}: expected one stub definition, found {len(found)}"
  args = found[0].args
  positional = args.posonlyargs + args.args
  defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
  pairs = [*zip(positional, defaults), *zip(args.kwonlyargs, args.kw_defaults)]
  return [
    (arg.arg, inspect.Parameter.empty if node is None else ast.literal_eval(node))
    for arg, node in pairs
  ]


@pytest.mark.parametrize("name", ["parse_pdb", "parse_mmcif", "project_to_mpnn_batch"])
def test_stub_matches_extension_signature(name: str) -> None:
  runtime = inspect.signature(getattr(_proxider, name)).parameters.values()
  assert _stub_parameters(name) == [(p.name, p.default) for p in runtime]
