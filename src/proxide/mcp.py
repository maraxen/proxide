"""FastMCP server wiring :mod:`proxide.tools` via :mod:`cisternal`.

Requires Python 3.13+ and the optional ``mcp`` extra (``proxide[mcp]``).
Nothing in ``proxide/__init__.py`` imports this module, so base ``import proxide``
never loads ``cisternal``, ``fastmcp``, or ``jax``.
"""

from __future__ import annotations

import sys

from proxide import tools as _tools

_UNAVAILABLE_MSG = (
  "proxide MCP server requires Python 3.13+ and the 'mcp' extra "
  "(install with `pip install 'proxide[mcp]'` or `uv add 'proxide[mcp]'`)."
)


class McpUnavailableError(ImportError, RuntimeError):
  """Raised when the optional MCP surface is imported without Python 3.13+ or ``mcp`` extra."""


if sys.version_info < (3, 13):
  raise McpUnavailableError(_UNAVAILABLE_MSG)

try:
  import cisternal
  from fastmcp import FastMCP
except ImportError as exc:
  raise McpUnavailableError(_UNAVAILABLE_MSG) from exc

app: FastMCP = FastMCP("proxide")

for _tool_name in _tools.TOOL_NAMES:
  _tool_fn = getattr(_tools, _tool_name)
  cisternal.tool(registry=_tools.REGISTRY_NAME, name=_tool_name)(_tool_fn)

_WIRED = cisternal.wire(
  app,
  registry=_tools.REGISTRY_NAME,
  expected=list(_tools.TOOL_NAMES),
)


def mcp_server() -> None:
  """Entry point for the ``proxide-mcp`` stdio MCP server."""
  app.run()


if __name__ == "__main__":
  mcp_server()
