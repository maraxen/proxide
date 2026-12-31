"""Tests for force field loading and component access."""

import dataclasses
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import jax.numpy as jnp
import pytest

from proxide.io.parsing import backend
from proxide.physics.force_fields import (
    FullForceField,
    list_available_force_fields,
    load_force_field,
)
from proxide.physics.force_fields import loader as loader_module
from proxide.physics.force_fields.components import (
    AnglePotentialParams,
    AtomTypeParams,
    BondPotentialParams,
    CMAPParams,
    DihedralPotentialParams,
    NonbondedGlobalParams,
    UreyBradleyParams,
    VirtualSiteParams,
)


def create_minimal_force_field() -> FullForceField:
    """Create a minimal FullForceField for testing."""
    atom_params = AtomTypeParams(
        charges=jnp.array([0.0, -0.5, 0.5], dtype=jnp.float32),
        sigmas=jnp.array([3.5, 3.0, 3.2], dtype=jnp.float32),
        epsilons=jnp.array([0.1, 0.15, 0.12], dtype=jnp.float32),
        radii=jnp.zeros(3, dtype=jnp.float32),
        scales=jnp.zeros(3, dtype=jnp.float32),
        atom_key_to_id={("ALA", "N"): 0, ("ALA", "CA"): 1, ("ALA", "C"): 2},
        id_to_atom_key=[("ALA", "N"), ("ALA", "CA"), ("ALA", "C")],
        atom_class_map={"ALA_N": "N", "ALA_CA": "CT1", "ALA_C": "C"},
        atom_type_map={},
    )

    return FullForceField(
        atom_params=atom_params,
        bond_params=BondPotentialParams(params=[]),
        angle_params=AnglePotentialParams(params=[]),
        dihedral_params=DihedralPotentialParams(propers=[], impropers=[]),
        cmap_params=CMAPParams(energy_grids=jnp.zeros((0, 24, 24)), torsions=[]),
        urey_bradley_params=UreyBradleyParams(params=[]),
        virtual_site_params=VirtualSiteParams(definitions={}),
        global_params=NonbondedGlobalParams(),
        source_files=["test.xml"],
        residue_templates={},
    )


class TestForceFieldComponents:
    """Tests for force field component structure."""

    def test_force_field_creation(self) -> None:
        """Test creating a FullForceField object with the new modular structure."""
        ff = create_minimal_force_field()

        assert len(ff.charges_by_id) == 3
        assert len(ff.atom_params.id_to_atom_key) == 3

    def test_force_field_get_charge(self) -> None:
        """Test getting charge for specific atom."""
        ff = create_minimal_force_field()

        charge = ff.get_charge("ALA", "CA")
        assert charge == -0.5

    def test_force_field_get_charge_unknown_atom(self) -> None:
        """An atom the force field does not hold raises instead of returning zero.

        Changed in sp236 (FR-22): this used to return 0.0, which is a value.
        """
        ff = create_minimal_force_field()

        with pytest.raises(ValueError, match="GLY:CA is not in this force field"):
            ff.get_charge("GLY", "CA")

    def test_force_field_get_lj_params(self) -> None:
        """Test getting LJ parameters for specific atom."""
        ff = create_minimal_force_field()

        sigma, epsilon = ff.get_lj_params("ALA", "N")
        assert sigma == pytest.approx(3.5, rel=1e-5)
        assert epsilon == pytest.approx(0.1, rel=1e-5)

    def test_backward_compatibility_properties(self) -> None:
        """Test that backward-compatibility properties work."""
        ff = create_minimal_force_field()

        # These should delegate to atom_params
        assert len(ff.charges_by_id) == 3
        assert len(ff.sigmas_by_id) == 3
        assert len(ff.epsilons_by_id) == 3
        assert len(ff.radii_by_id) == 3
        assert len(ff.scales_by_id) == 3
        assert ff.atom_key_to_id == ff.atom_params.atom_key_to_id


class TestForceFieldLoading:
    """Tests for loading force fields from assets."""

    def test_list_available_force_fields(self) -> None:
        """Test that we can list available force fields."""
        available = list_available_force_fields()

        assert isinstance(available, list)
        assert len(available) >= 2  # ff14SB and ff19SB
        assert "protein.ff14SB" in available
        assert "protein.ff19SB" in available

    def test_load_ff14sb(self) -> None:
        """Test loading ff14SB force field."""
        ff = load_force_field("protein.ff14SB")

        # Should have loaded atom types
        assert len(ff.atom_params.id_to_atom_key) > 0

        # Should have bonds, angles, dihedrals
        assert len(ff.bonds) > 0
        assert len(ff.angles) > 0
        assert len(ff.propers) > 0

    def test_load_ff19sb(self) -> None:
        """Test loading ff19SB force field."""
        ff = load_force_field("protein.ff19SB")

        assert len(ff.atom_params.id_to_atom_key) > 0
        assert len(ff.bonds) > 0

    def test_load_with_extension(self) -> None:
        """Test loading with explicit .xml extension."""
        ff = load_force_field("protein.ff14SB.xml")
        assert len(ff.atom_params.id_to_atom_key) > 0

    def test_load_nonexistent_raises(self) -> None:
        """Test that loading nonexistent force field raises."""
        with pytest.raises(ValueError, match="not found"):
            load_force_field("nonexistent_forcefield")

    def test_proper_torsion_structure(self) -> None:
        """Test that proper torsions have the expected structure."""
        ff = load_force_field("protein.ff14SB")

        assert len(ff.propers) > 0
        proper = ff.propers[0]

        # Should have class atoms and terms
        assert "terms" in proper
        assert len(proper["terms"]) > 0

        term = proper["terms"][0]
        assert "periodicity" in term
        assert "phase" in term
        assert "k" in term


# --- Name resolution (sp236 FR-9 to FR-12) -------------------------------------
#
# These tests go through load_force_field with the Rust loader replaced by a
# stub that records the path it was given, so they run on the old and the new
# resolver alike and fail for the reason they name.

ASSET_DIR = Path(loader_module.__file__).parent.parent.parent / "assets"
LISTED_NAMES = list_available_force_fields()


class _ResolvedPath(Exception):
    """Raised by the stub loader to hand back the path load_force_field chose."""

    def __init__(self, path: Path) -> None:
        super().__init__(str(path))
        self.path = path


def _stub_rust_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    def record(path: Path, *, allow_unread_elements: bool = False) -> None:
        raise _ResolvedPath(Path(path))

    monkeypatch.setattr(backend, "load_forcefield_rust", record)


def _resolved_path(monkeypatch: pytest.MonkeyPatch, name: str) -> Path:
    _stub_rust_loader(monkeypatch)
    with pytest.raises(_ResolvedPath) as info:
        load_force_field(name)
    return info.value.path


def _ambiguous_bare_names() -> dict[str, list[str]]:
    """Bare names with several files under assets and no file in the assets root."""
    by_stem: dict[str, list[str]] = {}
    for xml_file in ASSET_DIR.rglob("*.xml"):
        by_stem.setdefault(xml_file.stem, []).append(str(xml_file.relative_to(ASSET_DIR)))
    return {
        stem: sorted(files)
        for stem, files in by_stem.items()
        if len(files) > 1 and not (ASSET_DIR / f"{stem}.xml").is_file()
    }


@pytest.mark.parametrize("name", LISTED_NAMES)
def test_listed_name_resolves_to_its_file(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every listed name loads the file it names, whatever the working directory."""
    monkeypatch.chdir(tmp_path)
    resolved = _resolved_path(monkeypatch, name)
    assert resolved.resolve() == (ASSET_DIR / f"{name}.xml").resolve()


def test_directory_mismatch_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A name with a directory is looked up only under assets, never elsewhere."""
    monkeypatch.chdir(tmp_path)
    _stub_rust_loader(monkeypatch)
    # openmm_bundled/amber14 names a directory (there is no amber14.xml file);
    # amber/tip3p names openmm_bundled/tip3p.xml elsewhere; amber/no_such_file
    # matches nothing.
    for name in ("openmm_bundled/amber14", "amber/tip3p", "amber/no_such_file"):
        with pytest.raises(ValueError, match="not found"):
            load_force_field(name)


def test_bare_name_ambiguous_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A bare name with several matches and no root file raises and lists them."""
    monkeypatch.chdir(tmp_path)
    _stub_rust_loader(monkeypatch)
    ambiguous = _ambiguous_bare_names()
    assert "tip3p" in ambiguous
    assert "charmm36" in ambiguous
    for stem, candidates in ambiguous.items():
        with pytest.raises(ValueError, match="ambiguous") as info:
            load_force_field(stem)
        for candidate in candidates:
            assert candidate in str(info.value)


def test_bare_name_with_root_file_uses_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A bare name with a file in the assets root uses that file."""
    monkeypatch.chdir(tmp_path)
    assert _resolved_path(monkeypatch, "protein.ff14SB") == ASSET_DIR / "protein.ff14SB.xml"
    assert _resolved_path(monkeypatch, "protein.ff14SB.xml") == ASSET_DIR / "protein.ff14SB.xml"


def test_never_a_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A directory never resolves, neither in the working directory nor in assets."""
    (tmp_path / "protein.ff14SB").mkdir()
    monkeypatch.chdir(tmp_path)
    resolved = _resolved_path(monkeypatch, "protein.ff14SB")
    assert resolved.is_file()
    assert resolved == ASSET_DIR / "protein.ff14SB.xml"

    _stub_rust_loader(monkeypatch)
    with pytest.raises(ValueError, match="not found"):
        load_force_field("amber")  # a directory under assets, with no amber.xml


def test_path_objects_are_accepted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A pathlib.Path resolves like the equivalent str, bare, with a folder, or absolute."""
    monkeypatch.chdir(tmp_path)
    assert _resolved_path(monkeypatch, Path("charmm36_cgenff.xml")) == (
        ASSET_DIR / "charmm" / "charmm36_cgenff.xml"
    )
    assert _resolved_path(monkeypatch, Path("amber/phosaa10")) == ASSET_DIR / "amber" / "phosaa10.xml"
    subfolder = tmp_path / "sub"
    subfolder.mkdir()
    (subfolder / "custom.xml").write_text("<ForceField/>")
    assert _resolved_path(monkeypatch, subfolder / "custom.xml") == subfolder / "custom.xml"


def test_ambiguity_hint_names_a_real_match(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The example in an ambiguity error is one of the files that matched."""
    monkeypatch.chdir(tmp_path)
    _stub_rust_loader(monkeypatch)
    for stem, candidates in _ambiguous_bare_names().items():
        with pytest.raises(ValueError, match="ambiguous") as info:
            load_force_field(stem)
        example = str(info.value).split("for example '", 1)[1].split("'", 1)[0]
        assert f"{example}.xml" in candidates, (stem, example)


def test_resolver_is_exported_from_package() -> None:
    """resolve_force_field_path is public: exported from proxide.physics.force_fields."""
    import proxide.physics.force_fields as force_fields_package

    assert "resolve_force_field_path" in force_fields_package.__all__
    assert force_fields_package.resolve_force_field_path is loader_module.resolve_force_field_path


def test_existing_file_at_relative_path_is_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A file in the working directory is used as is (documented behaviour)."""
    (tmp_path / "custom.xml").write_text("<ForceField/>")
    monkeypatch.chdir(tmp_path)
    assert _resolved_path(monkeypatch, "custom.xml") == Path("custom.xml")


# --- No invented Lennard-Jones values (sp236 FR-22) -----------------------------
#
# The expected values below are read from the XML files by these tests, not
# from the loader. Units are those of the file (nm and kJ/mol), which the loader
# keeps as they are.


def _xml_nonbonded_and_types(xml_path: Path) -> tuple[dict[str, tuple[float, float]], dict[str, str]]:
    """Return ({type-or-class: (sigma, epsilon)}, {type: class}) from a force field XML."""
    root = ET.parse(xml_path).getroot()
    type_to_class = {t.get("name"): t.get("class") or t.get("name") for t in root.iter("Type")}
    nonbonded: dict[str, tuple[float, float]] = {}
    for atom in root.iter("NonbondedForce"):
        for entry in atom.iter("Atom"):
            key = entry.get("type") or entry.get("class")
            nonbonded[key] = (float(entry.get("sigma")), float(entry.get("epsilon")))
    return nonbonded, type_to_class


def _xml_template_atoms(xml_path: Path) -> list[tuple[str, str, str]]:
    """Return (residue, atom, type) for every template atom in the XML, once each."""
    root = ET.parse(xml_path).getroot()
    seen: dict[tuple[str, str], str] = {}
    for residue in root.iter("Residue"):
        for atom in residue.iter("Atom"):
            seen.setdefault((residue.get("name"), atom.get("name")), atom.get("type"))
    return [(res, name, typ) for (res, name), typ in seen.items()]


def _expected_lj_from_xml(xml_path: Path) -> dict[tuple[str, str], tuple[float, float] | None]:
    """Expected (sigma, epsilon) per template atom: by type, else by class, else None."""
    nonbonded, type_to_class = _xml_nonbonded_and_types(xml_path)
    expected: dict[tuple[str, str], tuple[float, float] | None] = {}
    for res, name, typ in _xml_template_atoms(xml_path):
        if typ in nonbonded:
            expected[(res, name)] = nonbonded[typ]
        elif type_to_class.get(typ, typ) in nonbonded:
            expected[(res, name)] = nonbonded[type_to_class.get(typ, typ)]
        else:
            expected[(res, name)] = None
    return expected


def _assert_lj_matches_xml(xml_path: Path, force_field_name: str) -> None:
    ff = load_force_field(force_field_name)
    expected = _expected_lj_from_xml(xml_path)
    assert expected, "the XML has no template atoms to compare"
    assert all(value is not None for value in expected.values()), "file has atoms with no entry"
    for (res, name), (sigma, epsilon) in expected.items():
        got_sigma, got_epsilon = ff.get_lj_params(res, name)
        assert got_sigma == pytest.approx(sigma, rel=1e-5), (res, name)
        assert got_epsilon == pytest.approx(epsilon, rel=1e-5), (res, name)


def test_no_invented_lennard_jones_ff19sb_matches_xml() -> None:
    """Every ff19SB template atom gets the sigma and epsilon the XML gives for its type or class.

    Before FR-22, the backbone N, CA and C of the CMAP-type templates got the
    default 3.5 and 0.1 instead.
    """
    _assert_lj_matches_xml(ASSET_DIR / "protein.ff19SB.xml", "protein.ff19SB")


def test_no_invented_lennard_jones_ff14sb_control_matches_xml() -> None:
    """ff14SB is the control: it was correct before FR-22 and must stay so."""
    _assert_lj_matches_xml(ASSET_DIR / "protein.ff14SB.xml", "protein.ff14SB")


@pytest.mark.parametrize(
    "name",
    [
        "amber/phosaa10",
        "amber/GLYCAM_06j-1",
        "openmm_bundled/amber14/GLYCAM_06j-1",
        "charmm/charmm36_cgenff",
    ],
)
def test_no_invented_lennard_jones_add_ons_raise(name: str) -> None:
    """Add-on files with atoms that have no entry by type or class raise and name the atoms.

    They hold content proxide does not read, so they load only with allow_unread_elements.
    """
    with pytest.raises(ValueError, match="no Lennard-Jones entry by type or by class") as info:
        load_force_field(name, allow_unread_elements=True)
    assert "(type " in str(info.value)
    assert "class " in str(info.value)


def test_no_invented_lennard_jones_getters_raise() -> None:
    """get_charge, get_lj_params and get_gbsa_params raise for an atom the force field does not hold."""
    ff = create_minimal_force_field()
    with pytest.raises(ValueError, match="GLY:CA is not in this force field"):
        ff.get_charge("GLY", "CA")
    with pytest.raises(ValueError, match="GLY:CA is not in this force field"):
        ff.get_lj_params("GLY", "CA")
    with pytest.raises(ValueError, match="GLY:CA is not in this force field"):
        ff.get_gbsa_params("GLY", "CA")


def test_get_gbsa_params_raises_when_there_are_no_gbsa_values() -> None:
    """A force field whose radii and scales are None gives no GBSA value: the getter raises."""
    ff = create_minimal_force_field()
    no_gbsa = dataclasses.replace(
        ff, atom_params=dataclasses.replace(ff.atom_params, radii=None, scales=None)
    )
    no_gbsa = dataclasses.replace(no_gbsa, source_files=["some_file.xml"])
    with pytest.raises(ValueError, match="no GBSA values in some_file.xml"):
        no_gbsa.get_gbsa_params("ALA", "N")


# --- Sections the loader must refuse (sp236 review B1) --------------------------


@pytest.mark.parametrize(
    ("name", "tag"),
    [
        ("charmm/charmm36_protein", "LennardJonesForce"),
        ("charmm/charmm36", "Include"),
    ],
)
def test_unread_section_is_refused_by_the_parser(name: str, tag: str) -> None:
    """A file with a section proxide does not read raises, naming the file and the element.

    The refusal comes from the Rust parser, so it holds for every caller of the loader.
    """
    with pytest.raises(ValueError, match=tag) as info:
        load_force_field(name)
    assert f"{name}.xml" in str(info.value)


@pytest.mark.parametrize("name", ["amber/lipid21_merged"])
def test_unread_content_is_refused_by_default_and_listed_with_the_option(name: str) -> None:
    """Unread content refuses by default; with the option it loads and is listed."""
    with pytest.raises(ValueError, match="allow_unread_elements"):
        load_force_field(name)
    ff = load_force_field(name, allow_unread_elements=True)
    assert ff.unread_force_field_elements
    assert all(element.startswith("ForceField/") for element in ff.unread_force_field_elements)


@pytest.mark.parametrize("name", ["amber/GLYCAM_06j-1", "amber/phosaa10"])
def test_unmatched_atom_message_is_bounded_and_states_omission(name: str) -> None:
    """The error gives counts, the first ten atoms, and how many atoms it leaves out."""
    with pytest.raises(ValueError, match="no Lennard-Jones entry by type or by class") as info:
        load_force_field(name, allow_unread_elements=True)
    message = str(info.value)
    assert len(message) < 2000
    total = int(re.search(r"for (\d+) atoms", message).group(1))
    omitted = int(re.search(r"(\d+) more atoms not listed", message).group(1))
    assert message.count("(type ") == 10
    assert omitted == total - 10

