"""Unified dispatch for parsing protein structures."""

from __future__ import annotations

import importlib
import pathlib
from typing import IO, TYPE_CHECKING, Any

# Register parsers by importing modules lazily or when needed
# NOTE: biotite.py removed - Rust parser is now the primary parser for pdb/cif
from proxide.io.parsing.registry import FormatNotSupportedError, ParserFunc, get_parser

if TYPE_CHECKING:
  from collections.abc import Sequence


# The modules that register the parsers, tried in this order when a format is not yet registered.
# The format names themselves come from the registrations, not from this file.
PARSER_MODULES = (
  "proxide.io.parsing.backend",
  "proxide.io.parsing.pqr",
  "proxide.io.parsing.mdtraj",
)
# The module that registers the MDTraj loader (every mdtraj/dcd/xtc/h5/hdf5 format).
MDTRAJ_MODULE = "proxide.io.parsing.mdtraj"


def lookup_parser(file_format: str) -> ParserFunc | None:
  """The parser registered for ``file_format``, importing the parser modules as needed.

  An explicit format resolves whatever was imported before it, so the answer does not
  depend on the order of imports.
  """
  parser = get_parser(file_format)
  if parser is None:
    for module in PARSER_MODULES:
      importlib.import_module(module)
      parser = get_parser(file_format)
      if parser is not None:
        break
  return parser


def _infer_format(path: pathlib.Path | None) -> str | None:
  """Infer file format from path suffix."""
  if path is None:
    return None
  suffix = path.suffix.lower()
  if suffix == ".pdb":
    return "pdb"
  if suffix in (".cif", ".mmcif"):
    return "cif"
  if suffix == ".pqr":
    return "pqr"
  if suffix in (".fcz", ".foldcomp"):
    return "foldcomp"
  if suffix in (".dcd", ".xtc", ".mdc", ".h5", ".hdf5"):
    # Could be mdtraj or mdcath (handled inside mdtraj parser or check here if needed)
    # Assuming mdtraj for dispatch purposes, let parser handle specific HDF5 types if needed
    return "mdtraj"
  return None


def load_structure(
  file_path: str | pathlib.Path | IO[str],
  file_format: str | None = None,
  chain_id: str | Sequence[str] | None = None,
  return_type: str = "Protein",
  **kwargs: Any,  # noqa: ANN401
) -> Any:
  """Load a protein structure from a file.

  Args:
      file_path: Path to the file or file-like object.
      file_format: Format of the file (e.g., "pdb", "cif", "pqr", "foldcomp").
          If None, inferred from extension.
      chain_id: Chain ID(s) to load.
      **kwargs: Additional arguments passed to specific parsers.

  Returns:
      ProcessedStructure or ProteinStream (for FoldComp/Trajectories).

  """
  path = None
  if isinstance(file_path, str):
    path = pathlib.Path(file_path)
  elif isinstance(file_path, pathlib.Path):
    path = file_path

  if file_format is None:
    file_format = _infer_format(path)

  # Default to pdb for file-like objects (e.g. StringIO) if format not specified
  if file_format is None and path is None:
    file_format = "pdb"

  if file_format is None:
    msg = f"Failed to infer file format for: {file_path}"
    raise FormatNotSupportedError(msg)

  parser = lookup_parser(file_format)
  if not parser:
    msg = (
      f"Failed to parse structure from source: {file_path}. Unsupported file format: {file_format}"
    )
    raise FormatNotSupportedError(msg)

  return parser(file_path, chain_id=chain_id, return_type=return_type, **kwargs)


parse_input = load_structure
