"""GBSA entries match by atom type; atoms without one are listed and refused (FR-11, FR-12, AC-5).

A `<GBSAOBCForce>` entry is matched to an atom by its type only. When some atom has no entry,
`radii` and `scales` are None and the atoms are listed in `missing_gbsa_atoms`. Strict
parameterization and the OpenMM export refuse that list, but only for a file that has GBSA
entries: a file without any gives None and an empty list, and nothing refuses. A GBSA charge that
disagrees with the force field's charge for its type is refused at load (FR-11).
"""

from __future__ import annotations

import dataclasses
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tests._optional import requires_optional

CRN_PDB = Path("crates/proxide-io/tests/data/1CRN.pdb")
FF14SB = "protein.ff14SB.xml"
GBSA_RADIUS = 0.15  # nm, the radius every test entry gives
GBSA_SCALE = 0.8


def _ff14sb_text() -> str:
    from proxide.physics.force_fields.loader import resolve_force_field_path

    return Path(resolve_force_field_path(FF14SB)).read_text()


def _type_names(text: str) -> list[str]:
    root = ET.fromstring(text)
    return [t.get("name") for t in root.iter("Type") if t.get("name")]


def _ff_with_gbsa(out: Path, types: list[str], charge: str | None = None) -> Path:
    """ff14SB plus a GBSAOBCForce with one entry per type in `types` (no charge unless given)."""
    text = _ff14sb_text()
    charge_attr = "" if charge is None else f' charge="{charge}"'
    entries = "".join(
        f'<Atom type="{name}"{charge_attr} radius="{GBSA_RADIUS}" scale="{GBSA_SCALE}"/>'
        for name in types
    )
    block = f"<GBSAOBCForce>{entries}</GBSAOBCForce>\n"
    out.write_text(text.replace("</ForceField>", block + "</ForceField>"))
    return out


def _parse(path: str, **kwargs):
    from proxide import CoordFormat, OutputSpec, parse_structure

    spec = dict(
        coord_format=CoordFormat.Full,
        parameterize_md=True,
        force_field=path,
        add_hydrogens=False,
    )
    spec.update(kwargs)
    return parse_structure(str(CRN_PDB), OutputSpec(**spec), use_jax=False)


def _one_atom_type(types_per_atom: list[str]) -> str:
    """A type that exactly one atom of the structure has, so that one atom is left out."""
    counts = Counter(t for t in types_per_atom if t)
    singles = sorted(t for t, n in counts.items() if n == 1)
    assert singles, "1CRN should have an atom type held by exactly one atom"
    return singles[0]


def test_every_atom_with_an_entry_gives_the_file_values(tmp_path: Path) -> None:
    """All types have an entry: radii and scales are the file's values, and nothing is listed."""
    ff_path = str(_ff_with_gbsa(tmp_path / "all.xml", _type_names(_ff14sb_text())))
    protein = _parse(ff_path)
    assert protein.radii is not None
    assert protein.gbsa_scales is not None
    assert tuple(protein.missing_gbsa_atoms) == ()
    assert np.allclose(np.asarray(protein.gbsa_scales), GBSA_SCALE)
    # The radii leave the parser in the same length unit as the LJ sigmas, so the file's 0.15 nm
    # is 0.15 times the unit of an atom whose sigma is known: the ratio of the two is unit-free.
    radii = np.asarray(protein.radii)
    assert np.allclose(radii, radii[0])
    sigma_nm = _ff14sb_sigma_nm("protein-N")
    n_atoms = {i for i, t in enumerate(protein.atom_types) if t == "protein-N"}
    assert n_atoms, "1CRN has protein-N atoms"
    sigmas = np.asarray(protein.sigmas)
    factor = sigmas[min(n_atoms)] / sigma_nm
    assert np.isclose(radii[min(n_atoms)] / GBSA_RADIUS, factor, rtol=1e-5)


def _ff14sb_sigma_nm(atom_type: str) -> float:
    root = ET.fromstring(_ff14sb_text())
    for entry in root.iter("Atom"):
        if entry.get("class") == atom_type and entry.get("sigma") is not None:
            return float(entry.get("sigma"))
    raise AssertionError(f"no NonbondedForce sigma for {atom_type}")


def test_one_atom_without_an_entry_gives_none_and_lists_that_atom(tmp_path: Path) -> None:
    """The file has an entry for every type but one, held by one atom: that atom is listed."""
    all_types = _ff14sb_text()
    first = _parse(str(_ff_with_gbsa(tmp_path / "probe.xml", _type_names(all_types))))
    left_out = _one_atom_type(list(first.atom_types))
    types = [t for t in _type_names(all_types) if t != left_out]
    protein = _parse(str(_ff_with_gbsa(tmp_path / "all_but_one.xml", types)))
    assert protein.radii is None
    assert protein.gbsa_scales is None
    expected = [i for i, t in enumerate(protein.atom_types) if t == left_out]
    assert len(expected) == 1
    assert [int(i) for i in protein.missing_gbsa_atoms] == expected


def test_strict_parameterization_refuses_and_names_the_list(tmp_path: Path) -> None:
    types = [t for t in _type_names(_ff14sb_text()) if t != "protein-N"]
    ff_path = str(_ff_with_gbsa(tmp_path / "strict.xml", types))
    with pytest.raises(ValueError, match="missing_gbsa_atoms") as info:
        _parse(ff_path, strict_parameterization=True)
    for part in ("strict", "type protein-N", "atom N in "):
        assert part in str(info.value)


@requires_optional("openmm", extra="openmm")
def test_openmm_export_refuses_and_names_the_list(tmp_path: Path) -> None:
    from tests.validation.test_missing_nonbonded_refusal import _protonated_copy
    from proxide.physics.force_fields.loader import resolve_force_field_path

    types = [t for t in _type_names(_ff14sb_text()) if t != "protein-N"]
    ff_path = str(_ff_with_gbsa(tmp_path / "export.xml", types))
    protonated = _protonated_copy(
        str(resolve_force_field_path(FF14SB)), tmp_path / "1crn_export.pdb"
    )
    from proxide import CoordFormat, OutputSpec, parse_structure

    protein = parse_structure(
        str(protonated),
        OutputSpec(
            coord_format=CoordFormat.Full,
            parameterize_md=True,
            force_field=ff_path,
            add_hydrogens=False,
        ),
        use_jax=False,
    )
    assert len(protein.missing_gbsa_atoms) > 0
    first = int(protein.missing_gbsa_atoms[0])
    with pytest.raises(ValueError, match="missing_gbsa_atoms") as info:
        protein.to_openmm_system()
    assert f"atom N (index {first}, type protein-N)" in str(info.value)

    unknown = dataclasses.replace(protein, missing_gbsa_atoms=None)
    with pytest.raises(ValueError, match="unknown"):
        unknown.to_openmm_system()


def test_file_without_gbsa_entries_gives_none_an_empty_list_and_no_refusal() -> None:
    """ff14SB has no GBSA entries: radii None, an empty list, and strict mode does not refuse."""
    from proxide.physics.force_fields.loader import resolve_force_field_path

    protein = _parse(
        str(resolve_force_field_path(FF14SB)), strict_parameterization=True
    )
    assert protein.radii is None
    assert protein.gbsa_scales is None
    assert tuple(protein.missing_gbsa_atoms) == ()


def test_gbsa_charge_that_differs_from_nonbonded_is_refused_at_load(tmp_path: Path) -> None:
    """FR-11 from Python: protein-N has NonbondedForce charges, so a GBSA charge of 9.9 conflicts."""
    from proxide.physics.force_fields.loader import load_force_field

    text = _ff14sb_text()
    bad = tmp_path / "conflict.xml"
    bad.write_text(
        text.replace(
            "</ForceField>",
            f'<GBSAOBCForce><Atom type="protein-N" charge="9.9" radius="{GBSA_RADIUS}" '
            f'scale="{GBSA_SCALE}"/></GBSAOBCForce>\n</ForceField>',
        )
    )
    with pytest.raises(ValueError, match="protein-N") as info:
        load_force_field(str(bad))
    assert str(bad) in str(info.value)
    assert "GBSAOBCForce" in str(info.value)


@pytest.mark.parametrize("name", ["amber03_obc", "amber10_obc", "amber96_obc", "amber99_obc"])
def test_shipped_implicit_files_still_load(name: str) -> None:
    """The four implicit files have GBSA entries and nothing to compare them with (FR-11)."""
    from proxide.physics.force_fields.loader import load_force_field, resolve_force_field_path

    path = resolve_force_field_path(f"implicit/{name}.xml")
    load_force_field(str(path))
