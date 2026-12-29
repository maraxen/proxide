"""The single refusal for ``add_hydrogens=True``.

The message text is defined once, in Rust (``ADD_HYDROGENS_REFUSED`` in
``crates/proxide_py/src/py_parsers.rs``), and read from the extension here.
"""

from __future__ import annotations

from typing import Any

from proxide import _proxider

_REFUSAL_MARKER = "_refuses_add_hydrogens"


def refuse_add_hydrogens(add_hydrogens: object) -> None:
  """Raise ``ValueError`` with the shared message when placement was requested."""
  if add_hydrogens:
    raise ValueError(_proxider.ADD_HYDROGENS_REFUSED)


def refuses_add_hydrogens(loader: Any) -> Any:  # noqa: ANN401
  """Mark a parser loader that raises on ``add_hydrogens=True``.

  Apply it under ``@register_parser``: the registry stores the marked function itself.
  """
  setattr(loader, _REFUSAL_MARKER, True)
  return loader


def loader_refuses_add_hydrogens(loader: object | None) -> bool:
  """Whether a registered loader refuses ``add_hydrogens=True``; False for no loader."""
  return bool(getattr(loader, _REFUSAL_MARKER, False))
