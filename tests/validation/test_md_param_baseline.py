"""AC-2: the MD parameters of named structures equal the recorded 0.3.2 baseline, bit for bit.

The baseline is `tests/data/md_param_baseline_v0.3.2.npz`, written by
`scripts/validation/md_param_baseline.py` at the commit named in its `__recorded_at_commit__`
entry. Changing a parameter value here is a physics change and needs its own commit.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "tests" / "data" / "md_param_baseline_v0.3.2.npz"
SCRIPT = REPO / "scripts" / "validation" / "md_param_baseline.py"


def _load_script():
  spec = importlib.util.spec_from_file_location("md_param_baseline", SCRIPT)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_baseline_file_is_recorded_at_v0_3_2():
  with np.load(BASELINE, allow_pickle=False) as base:
    commit = str(base["__recorded_at_commit__"])
  # The v0.3.2 tag (e2b187f) is the merge commit of the 0.3.2 release.
  assert commit == "e2b187fb8436b23e4d3c9a295511366fc0551c48"


def test_md_parameters_match_baseline_bit_for_bit():
  module = _load_script()
  problems = module.check(BASELINE)
  assert problems == [], "\n".join(problems)


def test_baseline_covers_every_named_structure_and_field():
  """Every (force field, structure) pair contributes bonds, angles, charges and 1-4 rows."""
  module = _load_script()
  with np.load(BASELINE, allow_pickle=False) as base:
    keys = set(base.files)
  for ff in module.FORCE_FIELDS:
    for rel in module.STRUCTURES:
      stem = Path(rel).stem
      for field in ("bonds", "angles", "charges", "sigmas", "epsilons", "pairs_14", "exception_14_params"):
        assert f"{ff}|{stem}|{field}" in keys, f"baseline lacks {ff}|{stem}|{field}"
