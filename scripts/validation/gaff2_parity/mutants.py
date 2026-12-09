"""Planted tampers and mutant scaffolds for GAFF2 parity validation.

Track C1 uses ``DAT_TAMPERS`` (covering all 6 ``gaff-2.2.20.dat`` tables plus
angle row deletion) as must-fail negative controls for ``gaff2_parm_dat``.
Track C2 uses ``TYPING_MUTANTS`` and ``RUST_MUTANTS`` as negative-control
scaffolds for ``gaff2_typing`` and ``gaff2_rust``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatTamper:
  """Single deterministic mutation of ``gaff-2.2.20.dat``."""

  name: str
  table: str
  line_prefix: str
  old_text: str | None
  new_text: str | None


DAT_TAMPERS: tuple[DatTamper, ...] = (
  DatTamper(
    name="mass",
    table="mass",
    line_prefix="c3 12.01",
    old_text="12.01",
    new_text="12.11",
  ),
  DatTamper(
    name="vdw",
    table="vdw",
    line_prefix="  c3          1.9069",
    old_text="0.1078",
    new_text="0.2078",
  ),
  DatTamper(
    name="bond",
    table="bond",
    line_prefix="c3-c3  228.89",
    old_text="228.89",
    new_text="238.89",
  ),
  DatTamper(
    name="angle",
    table="angle",
    line_prefix="c3-c -c3   59.15",
    old_text="59.15",
    new_text="60.15",
  ),
  DatTamper(
    name="angle_row_deleted",
    table="angle",
    line_prefix="c3-c -o    76.45",
    old_text=None,
    new_text=None,
  ),
  DatTamper(
    name="torsion",
    table="torsion",
    line_prefix="X -c -c -X    4    1.200",
    old_text="1.200",
    new_text="1.300",
  ),
  DatTamper(
    name="improper",
    table="improper",
    line_prefix="X -X -c -o          10.5",
    old_text="10.5",
    new_text="11.5",
  ),
)


def dat_tamper_by_name(name: str) -> DatTamper:
  """Return the ``DatTamper`` with the given name, or raise ``KeyError``."""
  for tamper in DAT_TAMPERS:
    if tamper.name == name:
      return tamper
  raise KeyError(f"Unknown DAT tamper: {name!r}")


def apply_dat_tamper(dat_text: str, tamper: DatTamper) -> str:
  """Apply *tamper* to *dat_text*, requiring a unique target row."""
  lines = dat_text.split("\n")
  matches = [i for i, line in enumerate(lines) if line.startswith(tamper.line_prefix)]
  if len(matches) != 1:
    raise ValueError(
      f"Tamper {tamper.name!r} target {tamper.line_prefix!r} "
      f"matched {len(matches)} rows, expected 1"
    )
  idx = matches[0]
  if tamper.old_text is None:
    del lines[idx]
  else:
    if tamper.new_text is None:
      raise ValueError(f"Tamper {tamper.name!r} has old_text without new_text")
    if tamper.old_text not in lines[idx]:
      raise ValueError(
        f"Tamper {tamper.name!r} value {tamper.old_text!r} not in row {lines[idx]!r}"
      )
    lines[idx] = lines[idx].replace(tamper.old_text, tamper.new_text, 1)
  return "\n".join(lines)


def write_tampered_dat(src_dat: Path, dest_dir: Path, tamper: DatTamper) -> Path:
  """Write a tampered copy of *src_dat* into *dest_dir* and return its path."""
  dest_dir.mkdir(parents=True, exist_ok=True)
  out_path = dest_dir / f"tampered_{tamper.name}.dat"
  tampered = apply_dat_tamper(src_dat.read_text(encoding="utf-8"), tamper)
  out_path.write_text(tampered, encoding="utf-8")
  return out_path


@dataclass(frozen=True)
class AtomTypingMutant:
  """Planted output mutation for Track C2 typing/rust negative controls."""

  name: str
  description: str
  from_type: str
  to_type: str
  fallback_index: int = 0
  fallback_type: str = "du"


TYPING_MUTANTS: tuple[AtomTypingMutant, ...] = (
  AtomTypingMutant(
    name="aromatic_ca_to_sp3_c3",
    description="Demote aromatic ring carbon 'ca' to aliphatic 'c3'.",
    from_type="ca",
    to_type="c3",
  ),
  AtomTypingMutant(
    name="conjugated_cc_to_cd",
    description="Flip conjugated ring type 'cc' to 'cd' to probe ring alternation.",
    from_type="cc",
    to_type="cd",
  ),
  AtomTypingMutant(
    name="amine_hn_to_hc",
    description="Corrupt nitrogen-bound hydrogen 'hn' to aliphatic 'hc'.",
    from_type="hn",
    to_type="hc",
  ),
)

RUST_MUTANTS: tuple[AtomTypingMutant, ...] = (
  AtomTypingMutant(
    name="rust_ca_to_cp",
    description="Flip biphenyl/aromatic 'ca' to bridgehead 'cp' in Rust output.",
    from_type="ca",
    to_type="cp",
  ),
  AtomTypingMutant(
    name="rust_c3_to_cx",
    description="Flip sp3 carbon 'c3' to cyclopropyl 'cx' in Rust output.",
    from_type="c3",
    to_type="cx",
  ),
  AtomTypingMutant(
    name="rust_first_atom_dummy",
    description="Force atom 0 to dummy type 'du' if neither 'ca' nor 'c3' appears.",
    from_type="__none__",
    to_type="du",
  ),
)


def apply_atom_typing_mutant(atom_types: Sequence[str], mutant: AtomTypingMutant) -> list[str]:
  """Apply a planted mutation to a sequence of GAFF2 atom types."""
  if not atom_types:
    raise ValueError("Cannot mutate an empty atom_types sequence")
  out = list(atom_types)
  changed = False
  for i, gaff_type in enumerate(out):
    if gaff_type == mutant.from_type:
      out[i] = mutant.to_type
      changed = True
  if not changed:
    idx = mutant.fallback_index
    if idx < 0 or idx >= len(out):
      raise ValueError(f"Fallback index {idx} out of range for length {len(out)}")
    for candidate in (mutant.to_type, mutant.fallback_type, "c3", "du"):
      if out[idx] != candidate:
        out[idx] = candidate
        break
  if out == list(atom_types):
    raise ValueError(f"Atom-typing mutant {mutant.name!r} produced no change")
  return out


def tamper_bond_k(dat_text: str) -> str:
  """Named negative-control mutant referenced by ``gaff2_parm_dat.parity.bth.toml``."""
  return apply_dat_tamper(dat_text, dat_tamper_by_name("bond"))


def drop_ar1(atom_types: Sequence[str]) -> list[str]:
  """Named negative-control mutant referenced by ``gaff2_typing.parity.bth.toml``."""
  return apply_atom_typing_mutant(atom_types, TYPING_MUTANTS[0])


def rust_no_kekulize(atom_types: Sequence[str]) -> list[str]:
  """Named negative-control mutant referenced by ``gaff2_rust.parity.bth.toml``."""
  return apply_atom_typing_mutant(atom_types, RUST_MUTANTS[0])
