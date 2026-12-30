"""Parse with the Rust hydrogen placement, which is switched off while it is wrong.

Tests whose body needs placed hydrogens call ``parse_with_placement`` instead of the parser.
While the placement is refused, the test is reported as xfailed; the refusal text must match
``_proxider.ADD_HYDROGENS_REFUSED`` exactly. Any other error fails the test. When the placement
returns, the same body runs with no change.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from proxide import _proxider

PLACEMENT_OFF_REASON = "Rust hydrogen placement is switched off; this body runs when it returns"


def parse_with_placement(parse: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
  """Call ``parse``; xfail only on the one refusal message, re-raise anything else."""
  try:
    return parse(*args, **kwargs)
  except ValueError as exc:
    if str(exc) == _proxider.ADD_HYDROGENS_REFUSED:
      pytest.xfail(PLACEMENT_OFF_REASON)
    raise
