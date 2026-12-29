"""A structure parameterized from a force field reports the content it skipped.

A force field with content proxide does not read is refused by default. With
``allow_unread_elements=True`` it loads, and the parsed structure lists the skipped elements in
``unread_force_field_elements``: ``None`` when no force field was read, and an empty tuple when
nothing was skipped.
"""

import warnings
from pathlib import Path

import pytest

from proxide import _proxider, parse_structure
from proxide.core.containers import Protein
from proxide.io.parsing.backend import OutputSpec
from proxide.ops.transforms import (
  _stack_padded_proteins,
  concatenate_proteins_for_inter_mode,
  pad_and_collate_proteins,
)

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


def test_protein_from_the_public_parser_carries_the_skipped_elements(
    pdb: Path, ff14sb_with_script: Path
) -> None:
    protein = parse_structure(
        str(pdb),
        OutputSpec(
            parameterize_md=True,
            force_field=str(ff14sb_with_script),
            allow_unread_elements=True,
        ),
    )
    assert protein.unread_force_field_elements == ("ForceField/Script",)


def test_protein_without_a_force_field_has_none(pdb: Path) -> None:
    protein = parse_structure(str(pdb), OutputSpec())
    assert protein.unread_force_field_elements is None


def test_cache_hit_has_the_key_too(pdb: Path) -> None:
    spec = OutputSpec(enable_caching=True)
    hits_before = _proxider._format_cache_stats()[0]  # noqa: SLF001
    first = _proxider.parse_structure(str(pdb), spec)
    second = _proxider.parse_structure(str(pdb), spec)
    assert _proxider._format_cache_stats()[0] > hits_before  # noqa: SLF001
    assert "unread_force_field_elements" in first
    assert "unread_force_field_elements" in second
    assert second["unread_force_field_elements"] is None


def test_output_spec_takes_the_new_option_last() -> None:
    signature = OutputSpec.__text_signature__ or ""
    assert signature.rstrip(")").endswith("allow_unread_elements=False"), signature


def test_joined_proteins_keep_the_list_when_they_agree(pdb: Path, ff14sb_with_script: Path) -> None:
    options = dict(parameterize_md=True, allow_unread_elements=True)
    one = parse_structure(str(pdb), OutputSpec(force_field=str(ff14sb_with_script), **options))
    two = parse_structure(str(pdb), OutputSpec(force_field=str(ff14sb_with_script), **options))
    joined = concatenate_proteins_for_inter_mode([one, two])
    assert joined.unread_force_field_elements == ("ForceField/Script",)


def test_joined_proteins_disagreeing_give_none_with_a_warning(
    pdb: Path, ff14sb_with_script: Path
) -> None:
    one = parse_structure(
        str(pdb),
        OutputSpec(
            parameterize_md=True,
            force_field=str(ff14sb_with_script),
            allow_unread_elements=True,
        ),
    )
    # Both parameterized, so the join itself is valid; only the skipped lists differ
    two = parse_structure(
        str(pdb), OutputSpec(parameterize_md=True, force_field=str(FF14SB))
    )
    with pytest.warns(UserWarning, match="unread_force_field_elements cannot be concatenated"):
        joined = concatenate_proteins_for_inter_mode([one, two])
    assert joined.unread_force_field_elements is None


def _parsed(pdb: Path, force_field: Path | None, *, allow: bool = True) -> Protein:
    if force_field is None:
        return parse_structure(str(pdb), OutputSpec())
    return parse_structure(
        str(pdb),
        OutputSpec(parameterize_md=True, force_field=str(force_field), allow_unread_elements=allow),
    )


@pytest.mark.parametrize(
    "stack",
    [
        pytest.param(lambda ps: _stack_padded_proteins(ps), id="stack"),
        pytest.param(lambda ps: pad_and_collate_proteins(ps), id="pad_and_collate"),
    ],
)
class TestBatchingSkippedElements:
    def test_script_beside_nothing_gives_none_with_a_warning(
        self, stack, pdb: Path, ff14sb_with_script: Path
    ) -> None:
        one = _parsed(pdb, ff14sb_with_script)
        two = _parsed(pdb, FF14SB)
        assert one.unread_force_field_elements == ("ForceField/Script",)
        assert two.unread_force_field_elements == ()
        with pytest.warns(UserWarning, match="different skipped force-field elements"):
            batch = stack([one, two])
        assert batch.unread_force_field_elements is None

    def test_none_beside_nothing_gives_none_with_a_warning(
        self, stack, pdb: Path, ff14sb_with_script: Path
    ) -> None:
        # None means no force field was read; a row with no force field also has no atom_types,
        # which stacking cannot batch beside a parameterized row. Only the skipped-list field
        # differs here, so this isolates the None-beside-() case.
        one = _parsed(pdb, FF14SB).replace(unread_force_field_elements=None)
        two = _parsed(pdb, FF14SB)
        assert one.unread_force_field_elements is None
        assert two.unread_force_field_elements == ()
        with pytest.warns(UserWarning, match="different skipped force-field elements"):
            batch = stack([one, two])
        assert batch.unread_force_field_elements is None

    def test_equal_lists_are_kept_without_a_warning(
        self, stack, pdb: Path, ff14sb_with_script: Path
    ) -> None:
        one = _parsed(pdb, ff14sb_with_script)
        two = _parsed(pdb, ff14sb_with_script)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            batch = stack([one, two])
        assert batch.unread_force_field_elements == ("ForceField/Script",)


def test_output_spec_reads_back_allow_unread_elements() -> None:
    assert OutputSpec().allow_unread_elements is False
    spec = OutputSpec(allow_unread_elements=True)
    assert spec.allow_unread_elements is True
    spec.allow_unread_elements = False
    assert spec.allow_unread_elements is False
