"""Shared fixtures for the parameter gap lists (FR-13).

The gap lists that Rust `MDParameters` holds reach Python as `Protein` fields.

The expected values are derived here from the PDB text and from the force-field XML that the
test itself edits, never from proxide's output. The one exception is the index space of the
bond and angle lists: their indices refer to `Protein.bonds` and `Protein.angles`, so the test
reads those arrays to know which entry is which and then decides, from the XML classes, which
entries lack a parameter.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from proxide import CoordFormat
from proxide.io.parsing.backend import load_rust
from proxide.physics.force_fields.loader import resolve_force_field_path

REPO_ROOT = Path(__file__).resolve().parents[1]
UBQ_PDB = REPO_ROOT / "crates/proxide-tmalign/tests/data/ubiquitin_1ubq_A.pdb"

# The three omissions below are made in the XML copy, so every list is non-empty.
GAP_CHARGE_RESIDUE, GAP_CHARGE_ATOM = "ALA", "CA"  # ALA CA loses its charge attribute
GAP_CLASS = "protein-CA"  # the aromatic carbon class loses its NonbondedForce entry
GAP_BOND = ("protein-CA", "protein-CA")  # the ring CA-CA bond entry is removed
GAP_ANGLE = ("protein-CA", "protein-CA", "protein-CA")  # the ring CA-CA-CA angle entry is removed


def _two_chain_pdb(tmp_path: Path) -> Path:
  """Chain A, then the same residues again as chain B, so chain B is not the first chain."""
  atom_lines = [line for line in UBQ_PDB.read_text().splitlines() if line.startswith("ATOM  ")]
  chain_b = [line[:21] + "B" + line[22:] for line in atom_lines]
  out = tmp_path / "ubq_two_chains.pdb"
  out.write_text("\n".join([*atom_lines, "TER", *chain_b, "TER", "END", ""]))
  return out


def _pdb_atoms(path: Path) -> list[tuple[str, str, str, int]]:
  """(chain, residue name, atom name, residue number) of every ATOM record, in file order."""
  return [
    (line[21], line[17:20].strip(), line[12:16].strip(), int(line[22:26]))
    for line in path.read_text().splitlines()
    if line.startswith("ATOM  ")
  ]


def _edited_forcefield(tmp_path: Path) -> Path:
  """A copy of ff14SB with one charge, one nonbonded class, one bond and one angle removed."""
  source = Path(resolve_force_field_path("protein.ff14SB.xml"))
  text = source.read_text()

  start = text.index(f'<Residue name="{GAP_CHARGE_RESIDUE}">')
  end = text.index("</Residue>", start)
  block = text[start:end]
  charged = f'<Atom name="{GAP_CHARGE_ATOM}" type="protein-CX" charge="0.0337"/>'
  assert block.count(charged) == 1, "the ALA CA template line changed; update the test"
  text = text[:start] + block.replace(charged, f'<Atom name="{GAP_CHARGE_ATOM}" type="protein-CX"/>') + text[end:]

  def drop_element(body: str, opening: str) -> str:
    """Remove the single self-closing element whose opening tag starts with ``opening``."""
    assert body.count(opening) == 1, f"expected exactly one {opening!r} in ff14SB"
    start = body.index(opening)
    end = body.index("/>", start) + 2
    return body[:start] + body[end:].lstrip(" \t\r\n")

  nb_start = text.index("<NonbondedForce")
  nb_end = text.index("</NonbondedForce>", nb_start)
  nonbonded = drop_element(text[nb_start:nb_end], f'<Atom class="{GAP_CLASS}" sigma=')
  text = text[:nb_start] + nonbonded + text[nb_end:]

  text = drop_element(text, f'<Bond class1="{GAP_BOND[0]}" class2="{GAP_BOND[1]}"')
  text = drop_element(
    text, f'<Angle class1="{GAP_ANGLE[0]}" class2="{GAP_ANGLE[1]}" class3="{GAP_ANGLE[2]}"'
  )

  out = tmp_path / "ff14SB_gaps.xml"
  out.write_text(text)
  ET.parse(out)  # the edited copy must still be well-formed XML
  return out


def _template_classes(forcefield: Path) -> dict[tuple[str, str], str]:
  """(residue template name, template atom name) -> atom class, read from the XML."""
  root = ET.parse(forcefield).getroot()
  type_class = {t.get("name"): t.get("class") for t in root.iter("Type")}
  out: dict[tuple[str, str], str] = {}
  for residue in root.iter("Residue"):
    for atom in residue.findall("Atom"):
      out[(residue.get("name"), atom.get("name"))] = type_class[atom.get("type")]
  return out


def _template_names(atoms, forcefield: Path) -> list[str]:
  """Residue template per atom, as the parser picks it: the N- or C-terminal variant for the
  first or last residue of a chain when the XML has one (NALA, CMET, ...), else the plain name.
  """
  names_in_xml = {r.get("name") for r in ET.parse(forcefield).getroot().iter("Residue")}
  residues: list[tuple[str, str, int]] = []  # (chain, name, number), one per residue
  for chain, res, _atom, number in atoms:
    if not residues or residues[-1] != (chain, res, number):
      residues.append((chain, res, number))
  template_of_residue: dict[int, str] = {}
  for r, (chain, res, number) in enumerate(residues):
    first = r == 0 or residues[r - 1][0] != chain
    last = r == len(residues) - 1 or residues[r + 1][0] != chain
    name = res
    if first and f"N{res}" in names_in_xml:
      name = f"N{res}"
    elif last and f"C{res}" in names_in_xml:
      name = f"C{res}"
    template_of_residue[r] = name
  out: list[str] = []
  r = -1
  previous = None
  for chain, res, _atom, number in atoms:
    if (chain, res, number) != previous:
      r += 1
      previous = (chain, res, number)
    out.append(template_of_residue[r])
  return out


def _expected_lists(atoms, forcefield: Path, classes):
  """Expected atom gap lists for the atoms of one chain (indices local to that chain)."""
  templates = _template_names(atoms, forcefield)
  atom_class = [classes.get((t, name)) for t, (_c, _r, name, _n) in zip(templates, atoms, strict=True)]
  charge = [
    i
    for i, (t, (_c, _r, name, _n)) in enumerate(zip(templates, atoms, strict=True))
    if (t, name) == (GAP_CHARGE_RESIDUE, GAP_CHARGE_ATOM)
  ]
  nonbonded = [i for i, cls in enumerate(atom_class) if cls == GAP_CLASS]
  return charge, nonbonded, atom_class


def _expected_bonds_and_angles(forcefield: Path, atom_class, bonds, angles):
  """Bonds and angles that the XML gives no parameter for, by class.

  A bond matches an entry whose two classes are the same pair in either order. An angle matches
  an entry with the same middle class and the same outer pair in either order, which is how the
  parser looks them up. Only elements with `class1` count: the residue templates also contain
  `<Bond atomName1=...>` elements, which are topology, not parameters.
  """
  root = ET.parse(forcefield).getroot()
  bond_pairs = {
    frozenset((b.get("class1"), b.get("class2")))
    for b in root.iter("Bond")
    if b.get("class1") is not None
  }
  angle_keys = {
    (a.get("class2"), frozenset((a.get("class1"), a.get("class3"))))
    for a in root.iter("Angle")
    if a.get("class1") is not None
  }
  bond = [
    k
    for k, (i, j) in enumerate(bonds)
    if frozenset((atom_class[i], atom_class[j])) not in bond_pairs
  ]
  angle = [
    k
    for k, (i, j, m) in enumerate(angles)
    if (atom_class[j], frozenset((atom_class[i], atom_class[m]))) not in angle_keys
  ]
  return bond, angle


def _fully_known(entries, atom_class) -> set[int]:
  """Indices of the bonds or angles whose atoms all have a class the test could read."""
  return {k for k, atoms in enumerate(entries) if all(atom_class[a] is not None for a in atoms)}


def _load(path: Path, forcefield: Path | None, **kwargs):
  return next(
    iter(
      load_rust(
        path,
        coord_format=CoordFormat.Full,
        add_hydrogens=False,
        populate_physics=forcefield is not None,
        force_field_name=str(forcefield) if forcefield is not None else None,
        return_type="Protein",
        **kwargs,
      )
    )
  )


