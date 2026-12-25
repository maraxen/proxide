"""FR-14 docs: the CHANGELOG, the assets README and scripts/sync_forcefields.py.

Checks that the documents do not recommend or call complete a file that raises when loaded,
that the CHANGELOG names the four ConFindError variants, and that it no longer says other
unsupported sections are ignored without an error. Nothing here runs sync_forcefields.py.
"""

from __future__ import annotations

import doctest
import re
import shutil
from pathlib import Path

import pytest

from proxide.io.parsing.backend import parse_structure
from proxide.physics.force_fields.loader import load_force_field

REPO = Path(__file__).resolve().parents[2]
ASSETS_README = REPO / "src" / "proxide" / "assets" / "README.md"
SYNC_SCRIPT = REPO / "scripts" / "sync_forcefields.py"
CHANGELOG = REPO / "CHANGELOG.md"
CONFIND_ERROR = REPO / "crates" / "proxide-confind" / "src" / "error.rs"
README_TEXT = (REPO / "README.md").read_text()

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


# FR-19: the force_field examples in the README and in OutputSpec / parse_structure work as
# printed. Each example runs in a temporary directory, with the input structure it names copied
# there. The only edit is the input path, which the example leaves as a placeholder.
CRAMBIN = REPO / "crates" / "proxide-io" / "tests" / "data" / "1CRN.pdb"


def _readme_force_field_example() -> str:
  section = README_TEXT.split("### Force Field Parameterization", 1)[1].split("\n### ", 1)[0]
  match = re.search(r"```python\n(.*?)```", section, re.S)
  assert match, "no python block under 'Force Field Parameterization'"
  return match.group(1)


def test_readme_force_field_example_runs(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  shutil.copy(CRAMBIN, tmp_path / "structure.pdb")
  code = _readme_force_field_example().replace("path/to/structure.pdb", "structure.pdb")
  assert "structure.pdb" in code
  exec(compile(code, "README.md", "exec"), {})  # noqa: S102 -- the documented example, as printed


def test_outputspec_force_field_example_runs(tmp_path, monkeypatch):
  """The ``MD Parameterization`` example in the ``parse_structure`` docstring, as a doctest."""
  monkeypatch.chdir(tmp_path)
  shutil.copy(CRAMBIN, tmp_path / "1crn.pdb")
  doc = parse_structure.__doc__ or ""
  assert "MD Parameterization" in doc, "the docstring example moved; update the test"
  section = doc.split("**MD Parameterization:**", 1)[1].split("**Keep all altloc", 1)[0]
  parser = doctest.DocTestParser()
  examples = parser.get_examples(section)
  assert len(examples) >= 3, "expected the import, the OutputSpec and the parse with its shape"
  test = doctest.DocTest(examples, {"parse_structure": parse_structure}, "MD example", None, 0, section)
  runner = doctest.DocTestRunner(verbose=False)
  runner.run(test, out=lambda text: pytest.fail(text), clear_globs=True)
  assert runner.failures == 0
