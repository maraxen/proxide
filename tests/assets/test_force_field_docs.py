"""FR-14 docs: the CHANGELOG, the assets README and scripts/sync_forcefields.py.

Checks that the documents do not recommend or call complete a file that raises when loaded,
that the CHANGELOG names the four ConFindError variants, and that it no longer says other
unsupported sections are ignored without an error. Nothing here runs sync_forcefields.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from proxide.physics.force_fields.loader import load_force_field

REPO = Path(__file__).resolve().parents[2]
ASSETS_README = REPO / "src" / "proxide" / "assets" / "README.md"
SYNC_SCRIPT = REPO / "scripts" / "sync_forcefields.py"
CHANGELOG = REPO / "CHANGELOG.md"
CONFIND_ERROR = REPO / "crates" / "proxide-confind" / "src" / "error.rs"

CONFIND_VARIANTS = (
  "EmptyRotamerBin",
  "InvalidRotamerWeight",
  "InconsistentResidueCache",
  "InvalidFreedomInput",
)
STALE_SENTENCE = "Other unsupported sections are still ignored without an error"

# A bullet that names a file and tags it recommended or complete, e.g.
#   - `opc_standard.xml` - OPC (recommended)
#   - `charmm36.xml` - CHARMM36 (complete)
TAGGED_BULLET = re.compile(r"^\s*-\s*`([^`]+\.xml)`[^\n]*\((recommended|complete)\b", re.M)


def _tagged_files(path: Path) -> set[tuple[str, str]]:
  return set(TAGGED_BULLET.findall(path.read_text()))


def test_tagged_files_are_found_in_both_documents():
  """Guard against a vacuous pass: the patterns must find the tagged bullets."""
  assert _tagged_files(ASSETS_README), "no recommended or complete bullet in the assets README"
  assert _tagged_files(SYNC_SCRIPT), "no recommended or complete bullet in sync_forcefields.py"


@pytest.mark.parametrize("document", [ASSETS_README, SYNC_SCRIPT], ids=["assets_readme", "sync"])
def test_recommended_or_complete_files_load(document):
  """Every file a document recommends or calls complete loads without raising."""
  failures = {}
  for name, tag in sorted(_tagged_files(document)):
    try:
      load_force_field(name)
    except Exception as err:  # noqa: BLE001 -- report every failing file, not the first
      failures[f"{name} ({tag})"] = f"{type(err).__name__}: {err}"
  assert not failures, failures


def test_changelog_names_the_four_confind_variants():
  enum_source = CONFIND_ERROR.read_text()
  changelog = CHANGELOG.read_text()
  for variant in CONFIND_VARIANTS:
    assert re.search(rf"^\s+{variant}\b", enum_source, re.M), f"{variant} is not in the enum"
    assert f"`{variant}`" in changelog, f"CHANGELOG.md does not name {variant}"


def test_changelog_lacks_the_stale_ignored_sections_sentence():
  assert STALE_SENTENCE not in CHANGELOG.read_text()
