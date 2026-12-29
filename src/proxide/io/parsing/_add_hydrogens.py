"""The single refusal for ``add_hydrogens=True`` (sprint 244, track 2).

The message text is defined once, in Rust (``ADD_HYDROGENS_REFUSED`` in
``crates/proxide_py/src/py_parsers.rs``), and read from the extension here.
"""

from __future__ import annotations

from proxide import _proxider


def refuse_add_hydrogens(add_hydrogens: object) -> None:
  """Raise ``ValueError`` with the shared message when placement was requested."""
  if add_hydrogens:
    raise ValueError(_proxider.ADD_HYDROGENS_REFUSED)
