"""Equivalent hydrogen and heavy-atom names crossed on a residue, with HA removed.

Removing HA forces the heavy-atom-only path, where the hydrogen name check runs. The crossed names
give chemically valid residues (the two LEU methyls, the two ARG NH groups, PHE and TYR ring atoms,
and so on). A correct residue must not be listed, so its graph index is kept.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proxide import CoordFormat, OutputSpec, parse_structure

REPO_ROOT = Path(__file__).resolve().parents[3]
FF14SB = REPO_ROOT / "src" / "proxide" / "assets" / "protein.ff14SB.xml"
FIXTURES = {
    "1ubq": REPO_ROOT / "tests" / "data" / "1UBQ_protonated.pdb",
    "tim": REPO_ROOT / "tests" / "data" / "triosephosphate_1ypi_A_protonated.pdb",
}
# Groups of equivalent names, as the reviewer's sweep crossed them. Each group is swapped as a unit.
SWAPS = {
    "LEU": [[("HD11", "HD21"), ("HD12", "HD22"), ("HD13", "HD23")], [("CD1", "CD2")], [("HB2", "HB3")]],
    "VAL": [[("HG11", "HG21"), ("HG12", "HG22"), ("HG13", "HG23")], [("CG1", "CG2")]],
    "PHE": [[("HD1", "HD2")], [("HE1", "HE2")], [("CD1", "CD2")]],
    "TYR": [[("HD1", "HD2")], [("CD1", "CD2")]],
    "ARG": [[("HH11", "HH21"), ("HH12", "HH22")], [("NH1", "NH2")], [("HH11", "HH12")]],
    "ASP": [[("OD1", "OD2")]],
    "GLU": [[("OE1", "OE2")]],
    "ASN": [[("HD21", "HD22")]],
    "LYS": [[("HZ1", "HZ2")]],
}
CASES = [(s, r, g) for s in FIXTURES for r, groups in SWAPS.items() for g in range(len(groups))]


def _name(line: str) -> str:
    return line[12:16].strip()


def _with_name(line: str, new: str) -> str:
    field = f"{new:<4}" if len(new) == 4 else f" {new:<3}"
    return f"{line[:12]}{field}{line[16:]}"


def _parse(path: Path):
    spec = OutputSpec(
        coord_format=CoordFormat.Full,
        parameterize_md=True,
        force_field=str(FF14SB),
        add_hydrogens=False,
    )
    return parse_structure(str(path), spec)


def _write(lines: list[str], path: Path) -> Path:
    path.write_text("".join(lines) + "END\n")
    return path


@pytest.mark.parametrize(("structure", "resn", "group"), CASES, ids=lambda v: str(v))
def test_crossed_equivalent_names_on_heavy_only_residues_are_not_listed(
    tmp_path: Path, structure: str, resn: str, group: int
):
    """Every residue of this type is swapped as the group says, and its HA is removed.

    The residues are chemically valid, so the list is empty. Before the symmetry check, the
    hydrogen whose name now belongs to another heavy atom was reported, and the residue lost its
    graph index.
    """
    swap = dict(SWAPS[resn][group])
    swap.update({b: a for a, b in SWAPS[resn][group]})
    lines = FIXTURES[structure].read_text().splitlines(keepends=True)
    edited: list[str] = []
    seen = 0
    for line in lines:
        if line.startswith("ATOM") and line[17:20] == resn:
            name = _name(line)
            if name == "HA":
                seen += 1
                continue
            if name in swap:
                line = _with_name(line, swap[name])
        edited.append(line)
    assert seen, f"no {resn} in {structure}: the case tests nothing"
    protein = _parse(_write(edited, tmp_path / f"{structure}_{resn}_{group}.pdb"))
    assert protein.unmatched_template_residues == (), protein.unmatched_template_residues


def test_arg_hh11_on_ne_is_still_listed(tmp_path: Path):
    """An ARG whose HE (on NE) is renamed HH11, with its own HH11 (on NH1) removed.

    HH11 belongs to NH1 in the template, and NE and NH1 are not interchangeable, so the residue
    is listed, with the hydrogen named and both heavy atoms.
    """
    lines = FIXTURES["1ubq"].read_text().splitlines(keepends=True)
    first_arg = next(int(l[22:26]) for l in lines if l.startswith("ATOM") and l[17:20] == "ARG")
    edited: list[str] = []
    for line in lines:
        if line.startswith("ATOM") and line[17:20] == "ARG" and int(line[22:26]) == first_arg:
            name = _name(line)
            if name == "HH11":
                continue
            if name == "HE":
                line = _with_name(line, "HH11")
        if line.startswith("ATOM") and line[17:20] == "ARG" and int(line[22:26]) == first_arg:
            if _name(line) == "HA":
                continue
        edited.append(line)
    protein = _parse(_write(edited, tmp_path / "arg_he_named_hh11.pdb"))
    listed = {idx: (name, reason) for idx, name, reason in protein.unmatched_template_residues}
    assert first_arg - 1 in listed, protein.unmatched_template_residues
    name, reason = listed[first_arg - 1]
    assert name == "ARG"
    assert reason.startswith("hydrogen bonds:"), reason
    for token in ("HH11", "NE", "NH1"):
        assert token in reason, reason
