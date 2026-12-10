"""Residue- and HETATM-aware element inference tests for neutron PDB/mmCIF/PQR (debt #2918)."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
  from proxide.io.parsing.backend import (
    is_rust_parser_available,
    parse_mmcif_rust,
    parse_pdb_raw_rust,
  )
  from proxide.io.parsing.pqr import parse_pqr_rust

  RUST_AVAILABLE = is_rust_parser_available()
except ImportError:
  RUST_AVAILABLE = False

pytestmark = pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not available")


def _pdb_line(
  record: str,
  serial: int,
  atom_name: str,
  res_name: str,
  chain_id: str,
  res_seq: int,
  x: float,
  element_col: str,
) -> str:
  return (
    f"{record:<6}{serial:>5} {atom_name:<4} {res_name:>3} {chain_id:1}{res_seq:>4}    "
    f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}"
    f"{'':10}{element_col:>2}"
  )


def test_pdb_neutron_dod_ions_and_atom_ca_control(tmp_path: Path) -> None:
  pdb = tmp_path / "neutron_ions.pdb"
  pdb.write_text(
    "\n".join(
      [
        _pdb_line("ATOM", 1, "N", "ALA", "A", 1, 0.0, "N"),
        _pdb_line("ATOM", 2, "CA", "ALA", "A", 1, 1.4, ""),
        _pdb_line("ATOM", 3, "DA", "ALA", "A", 1, 1.5, ""),
        _pdb_line("ATOM", 4, "D", "ALA", "A", 1, -0.5, "D"),
        _pdb_line("ATOM", 5, "CD1", "LEU", "A", 2, 2.5, ""),
        _pdb_line("HETATM", 6, "CA", "MSE", "A", 3, 4.0, ""),
        _pdb_line("HETATM", 7, "CA", "CA", "B", 1, 10.0, ""),
        _pdb_line("HETATM", 8, "NA", "NA", "B", 2, 12.0, ""),
        _pdb_line("HETATM", 9, "MG", "MG", "B", 3, 14.0, ""),
        _pdb_line("HETATM", 10, "ZN", "ZN", "B", 4, 16.0, ""),
        _pdb_line("HETATM", 11, "O", "DOD", "W", 1, 20.0, "O"),
        _pdb_line("HETATM", 12, "D1", "DOD", "W", 1, 20.9, ""),
        _pdb_line("HETATM", 13, "D2", "DOD", "W", 1, 19.7, "D"),
        "END",
      ]
    )
    + "\n"
  )
  raw = parse_pdb_raw_rust(pdb)
  assert list(raw.elements) == [
    "N",
    "C",
    "D",
    "D",
    "C",
    "C",
    "Ca",
    "Na",
    "Mg",
    "Zn",
    "O",
    "D",
    "D",
  ]


def test_mmcif_blank_type_symbol_ions_neutron_dod_and_atom_ca_control(tmp_path: Path) -> None:
  cif = tmp_path / "neutron_ions.cif"
  cif.write_text(
    "\n".join(
      [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
        "_atom_site.type_symbol",
        "ATOM 1 CA . ALA A 1 ? 1.0 0.0 0.0 1.0 0.0 1 ?",
        "ATOM 2 DA . ALA A 1 ? 1.5 0.0 0.0 1.0 0.0 1 ?",
        "ATOM 3 CD1 . LEU A 2 ? 2.0 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 4 CA . CA B 1 ? 5.0 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 5 NA . NA B 2 ? 6.0 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 6 MG . MG B 3 ? 7.0 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 7 ZN . ZN B 4 ? 8.0 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 8 CA . MSE A 3 ? 9.0 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 9 O . DOD W 1 ? 10.0 0.0 0.0 1.0 0.0 1 O",
        "HETATM 10 D1 . DOD W 1 ? 10.9 0.0 0.0 1.0 0.0 1 ?",
        "HETATM 11 D2 . DOD W 1 ? 9.7 0.9 0.0 1.0 0.0 1 D",
      ]
    )
    + "\n"
  )
  raw = parse_mmcif_rust(cif)
  assert list(raw.elements) == ["C", "D", "C", "Ca", "Na", "Mg", "Zn", "C", "O", "D", "D"]


def test_pqr_ions_neutron_dod_and_atom_ca_control(tmp_path: Path) -> None:
  pqr = tmp_path / "neutron_ions.pqr"
  pqr.write_text(
    "\n".join(
      [
        "ATOM      1  CA  ALA A   1      20.154  29.699   5.276   0.0000  1.7000",
        "ATOM      2  DA  ALA A   1      20.500  30.000   5.500   0.0900  1.1000",
        "HETATM    3  CA  CA  B   1      10.000   0.000   0.000   2.0000  1.7000",
        "ATOM      4  CA  CA  B   2      12.000   0.000   0.000   2.0000  1.7000",
        "HETATM    5  NA  NA  B   3      14.000   0.000   0.000   1.0000  1.8680",
        "HETATM    6  MG  MG  B   4      16.000   0.000   0.000   2.0000  1.4000",
        "HETATM    7  ZN  ZN  B   5      18.000   0.000   0.000   2.0000  1.3900",
        "HETATM    8  O   DOD W   1      20.000   0.000   0.000  -0.8340  1.5000",
        "HETATM    9  D1  DOD W   1      20.957   0.000   0.000   0.4170  0.0000",
        "HETATM   10  D2  DOD W   1      19.760   0.927   0.000   0.4170  0.0000",
      ]
    )
    + "\n"
  )
  data = parse_pqr_rust(pqr)
  elements = data["elements"]
  assert isinstance(elements, list)
  assert elements == ["C", "D", "Ca", "Ca", "Na", "Mg", "Zn", "O", "D", "D"]


def test_remove_solvent_drops_dod_d2o_and_hdo(tmp_path: Path) -> None:
  from proxide import CoordFormat, OutputSpec
  from proxide.io.parsing.backend import parse_structure

  pdb = tmp_path / "heavy_waters.pdb"
  pdb.write_text(
    "\n".join(
      [
        "ATOM      1  N   ALA A   1       0.000   1.000  -1.000  1.00 10.00           N",
        "ATOM      2  CA  ALA A   1       0.000   1.000   0.000  1.00 10.00           C",
        "ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00 10.00           C",
        "ATOM      4  O   ALA A   1      -1.000   0.000   0.000  1.00 10.00           O",
        "HETATM    5  O   DOD W   1       5.000   0.000   0.000  1.00 10.00           O",
        "HETATM    6  D1  DOD W   1       5.957   0.000   0.000  1.00 10.00",
        "HETATM    7  D2  DOD W   1       4.760   0.927   0.000  1.00 10.00",
        "HETATM    8  O   D2O W   2       8.000   0.000   0.000  1.00 10.00           O",
        "HETATM    9  D1  D2O W   2       8.957   0.000   0.000  1.00 10.00",
        "HETATM   10  D2  D2O W   2       7.760   0.927   0.000  1.00 10.00",
        "HETATM   11  O   HDO W   3      11.000   0.000   0.000  1.00 10.00           O",
        "HETATM   12  D1  HDO W   3      11.957   0.000   0.000  1.00 10.00",
        "HETATM   13  H2  HDO W   3      10.760   0.927   0.000  1.00 10.00",
        "END",
      ]
    )
    + "\n"
  )

  prot = parse_structure(
    pdb,
    OutputSpec(coord_format=CoordFormat.Full, remove_solvent=True),
    use_jax=False,
  )
  assert prot.res_names == ["ALA", "ALA", "ALA", "ALA"]
  assert list(prot.coordinates.shape) == [4, 3]
