"""The shipped force field XML is audited against a checked-in table of dispositions.

``scripts/audit_forcefield_xml.py`` lists every element path and attribute in the shipped
files. ``tests/assets/forcefield_xml_audit.tsv`` gives each one a reviewed disposition. These
tests fail when a file adds an element or attribute that has no reviewed disposition, when
the table is stale, or when a disposition changes without the table being regenerated.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audit_forcefield_xml.py"
TABLE = REPO / "tests" / "assets" / "forcefield_xml_audit.tsv"
ASSETS = REPO / "src" / "proxide" / "assets"


def _load_script():
    spec = importlib.util.spec_from_file_location("audit_forcefield_xml", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_check(root: Path, table: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--table", str(table), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )


def test_shipped_files_match_the_reviewed_table() -> None:
    result = _run_check(ASSETS, TABLE)
    assert result.returncode == 0, result.stderr


def test_every_row_has_a_reviewed_disposition() -> None:
    audit = _load_script()
    proposed = audit.propose(audit.scan(ASSETS))
    assert "UNREVIEWED" not in proposed.values()
    dispositions = {value.split(":", 1)[0] for value in proposed.values()}
    assert dispositions <= {"READ", "HARMLESS", "KNOWN GAP", "REFUSED", "REFUSED_UNLESS_OPTION"}


def test_table_has_a_row_for_every_shipped_path_and_attribute() -> None:
    audit = _load_script()
    table = audit.load_table(TABLE)
    rows = set(audit.scan(ASSETS))
    assert set(table) == rows


@pytest.mark.parametrize(
    "extra",
    [
        '<CustomBondForce version="1"/>',
        '<ForceField><Patches/></ForceField>',
    ],
)
def test_a_new_unread_element_fails_the_check(tmp_path: Path, extra: str) -> None:
    """A file with an element that has no reviewed row fails the audit."""
    root = tmp_path / "assets"
    root.mkdir()
    shutil.copy(ASSETS / "protein.ff14SB.xml", root / "protein.ff14SB.xml")
    text = (root / "protein.ff14SB.xml").read_text()
    (root / "protein.ff14SB.xml").write_text(text.replace("</ForceField>", extra + "\n</ForceField>"))
    result = _run_check(root, TABLE)
    assert result.returncode == 1, result.stderr
    assert "NOT IN TABLE" in result.stderr or "UNREVIEWED" in result.stderr


def test_a_new_attribute_fails_the_check(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    root.mkdir()
    text = (ASSETS / "protein.ff14SB.xml").read_text()
    text = text.replace("<HarmonicBondForce>", '<HarmonicBondForce surprise="1">', 1)
    (root / "protein.ff14SB.xml").write_text(text)
    result = _run_check(root, TABLE)
    assert result.returncode == 1, result.stderr
    assert "surprise" in result.stderr


def test_an_empty_root_is_refused(tmp_path: Path) -> None:
    result = _run_check(tmp_path, TABLE)
    assert result.returncode == 1
