"""Tests for force field loading and component access."""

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
        """Test that unknown atom returns zero charge."""
        ff = create_minimal_force_field()

        charge = ff.get_charge("GLY", "CA")  # Not in force field
        assert charge == 0.0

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
    def record(path: Path) -> None:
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
