"""A missing Lennard-Jones entry is refused by strict mode and by the export (debt 4599).

`missing_nonbonded_atoms` lists atoms matched to a template atom with no NonbondedForce entry for
their type or class. Their sigma and epsilon are 0.0. As for a missing charge, strict parameterization
refuses the structure and the export refuses it, and the export also refuses an unknown (None) list.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from tests._optional import requires_optional

CRN_PDB = Path("crates/proxide-io/tests/data/1CRN.pdb")
FF14SB = "protein.ff14SB.xml"


def _protonated_copy(ff_path: str, out: Path) -> Path:
    """1CRN with hydrogens placed by OpenMM, as the parity tests place them (seeded, Reference)."""
    from openmm import app

    from tests.validation.test_openmm_export_parity import _add_hydrogens

    forcefield = app.ForceField(ff_path)
    pdb = app.PDBFile(str(CRN_PDB))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    _add_hydrogens(modeller, forcefield)
    with open(out, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    return out


def _ff14sb_without_protein_n(out: Path) -> Path:
    """ff14SB with the NonbondedForce entry for type protein-N removed. Charges stay in the templates."""
    from proxide.physics.force_fields.loader import resolve_force_field_path

    text = Path(resolve_force_field_path(FF14SB)).read_text()
    nb_start = text.index("<NonbondedForce")
    nb_end = text.index("</NonbondedForce>", nb_start)
    block = text[nb_start:nb_end]
    opening = '<Atom class="protein-N" '
    assert block.count(opening) == 1, "expected exactly one protein-N entry in NonbondedForce"
    start = block.index(opening)
    end = block.index("/>", start) + 2
    block = block[:start] + block[end:].lstrip(" \t\r\n")
    out.write_text(text[:nb_start] + block + text[nb_end:])
    return out


@requires_optional("openmm", extra="openmm")
def test_missing_lennard_jones_is_refused_by_strict_mode_and_export(tmp_path):
    """No LJ entry for protein-N: strict mode refuses; the export refuses, and refuses None too.

    The structure has no missing charge, so the refusal here is the LJ one.
    """
    from openmm import app

    from proxide import CoordFormat, OutputSpec, parse_structure

    from proxide.physics.force_fields.loader import resolve_force_field_path

    ff_path = str(_ff14sb_without_protein_n(tmp_path / "ff14sb_no_protein_n.xml"))
    # Hydrogens are placed with the unedited ff14SB: OpenMM cannot build a system without the LJ entry.
    protonated = _protonated_copy(
        str(resolve_force_field_path(FF14SB)), tmp_path / "1crn_no_protein_n.pdb"
    )
    assert app.PDBFile(str(protonated)) is not None

    spec = dict(
        coord_format=CoordFormat.Full,
        parameterize_md=True,
        force_field=ff_path,
        add_hydrogens=False,
    )
    with pytest.raises(ValueError, match="missing_nonbonded_atoms"):
        parse_structure(
            str(protonated), OutputSpec(strict_parameterization=True, **spec), use_jax=False
        )

    protein = parse_structure(str(protonated), OutputSpec(**spec), use_jax=False)
    assert len(protein.missing_charge_atoms) == 0, "the case must not be a charge case"
    # Every atom of class protein-N loses its entry: the backbone N of each residue except the
    # N-terminal one (its class is different), and the three Asn ND2 amide nitrogens (same class).
    # 48 in all, as the probe found.
    names = [str(name).strip() for name in protein.atom_names]
    listed = [int(i) for i in np.asarray(protein.missing_nonbonded_atoms).ravel()]
    backbone = [i for i, name in enumerate(names) if name == "N" and i != 0]
    assert len(backbone) == 45, "1CRN has 46 N atoms; the N-terminal one is not listed"
    assert set(backbone) <= set(listed)
    assert all(names[i].startswith("N") for i in listed)
    assert len(listed) == 48

    with pytest.raises(ValueError, match="missing_nonbonded_atoms"):
        protein.to_openmm_system()

    unknown = dataclasses.replace(protein, missing_nonbonded_atoms=None)
    with pytest.raises(ValueError, match="unknown"):
        unknown.to_openmm_system()
