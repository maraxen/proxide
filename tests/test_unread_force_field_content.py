"""A structure parameterized from a force field reports the content it skipped.

A force field with content proxide does not read is refused by default. With
``allow_unread_elements=True`` it loads, and the parsed structure lists the skipped elements in
``unread_force_field_elements``: ``None`` when no force field was read, and an empty tuple when
nothing was skipped.
"""

from pathlib import Path

import pytest

from proxide import _proxider
from proxide.io.parsing.backend import OutputSpec

ASSETS = Path(__file__).parent.parent / "src" / "proxide" / "assets"
FF14SB = ASSETS / "protein.ff14SB.xml"

ALANINE_GLYCINE = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       1.978  -0.760   1.230  1.00 20.00           C
ATOM      6  N   GLY A   2       3.320   1.520   0.000  1.00 20.00           N
ATOM      7  CA  GLY A   2       3.970   2.820   0.000  1.00 20.00           C
ATOM      8  C   GLY A   2       5.480   2.720   0.000  1.00 20.00           C
ATOM      9  O   GLY A   2       6.020   1.600   0.000  1.00 20.00           O
END
"""


@pytest.fixture
def ff14sb_with_script(tmp_path: Path) -> Path:
    """ff14SB with one <Script> element added: the parameters are read, the script is not"""
    path = tmp_path / "ff14SB_with_script.xml"
    text = FF14SB.read_text()
    assert text.count("</ForceField>") == 1
    path.write_text(text.replace("</ForceField>", "<Script>import openmm</Script>\n</ForceField>"))
    return path


@pytest.fixture
def pdb(tmp_path: Path) -> Path:
    path = tmp_path / "dipeptide.pdb"
    path.write_text(ALANINE_GLYCINE)
    return path


def test_refused_force_field_raises_by_default(pdb: Path, ff14sb_with_script: Path) -> None:
    spec = OutputSpec(parameterize_md=True, force_field=str(ff14sb_with_script))
    with pytest.raises(ValueError, match="allow_unread_elements"):
        _proxider.parse_structure(str(pdb), spec)


def test_option_lists_the_skipped_elements_in_the_structure(
    pdb: Path, ff14sb_with_script: Path
) -> None:
    spec = OutputSpec(
        parameterize_md=True,
        force_field=str(ff14sb_with_script),
        allow_unread_elements=True,
    )
    result = _proxider.parse_structure(str(pdb), spec)
    assert result["unread_force_field_elements"] == ("ForceField/Script",)


def test_nothing_skipped_gives_an_empty_tuple(pdb: Path) -> None:
    spec = OutputSpec(parameterize_md=True, force_field=str(FF14SB))
    result = _proxider.parse_structure(str(pdb), spec)
    assert result["unread_force_field_elements"] == ()


def test_no_force_field_gives_none(pdb: Path) -> None:
    result = _proxider.parse_structure(str(pdb), OutputSpec())
    assert result["unread_force_field_elements"] is None
