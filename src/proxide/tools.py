"""Shared JSON-serialisable tool bodies for the stable Proxide CLI and MCP surface.

Functions in this module:
- return plain JSON-serialisable dictionaries (summaries and file paths only; never huge arrays),
- keep heavy backends such as ``jax`` and ``proxide.io.parsing.backend`` lazily imported inside
  function bodies so ``import proxide.tools`` and CLI cold start remain fast and ``jax``-free,
- raise coded :class:`proxide.errors.ProxideIOError` (``PROX-IO-*``) exceptions on failure, and
- never print directly to stdout/stderr or import ``cisternal`` / ``fastmcp``.
"""

from __future__ import annotations

import concurrent.futures
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeVar

from proxide.errors import (
  FileNotFoundIOError,
  InvalidIOArgumentError,
  IOTimeoutError,
  ProxideIOError,
  UnsupportedFormatError,
  classify_io_error,
)
from proxide.io.fetching import (
  AFDB_DEFAULT_VERSION,
  fetch_afdb,
  fetch_foldcomp_database,
  fetch_rcsb,
)

REGISTRY_NAME = "proxide"
TOOL_NAMES: tuple[str, ...] = ("info", "validate", "fetch", "convert", "bench")

_TRAJECTORY_EXTENSIONS = frozenset({".xtc", ".dcd", ".trr"})
_T = TypeVar("_T")


def _run_with_timeout(
  fn: Callable[[], _T],
  timeout_seconds: float | None,
  *,
  operation: str,
  path: str | None = None,
) -> _T:
  if timeout_seconds is None:
    return fn()
  if timeout_seconds <= 0:
    raise InvalidIOArgumentError(
      f"timeout_seconds must be positive, got {timeout_seconds!r}",
      details={"operation": operation, "timeout_seconds": timeout_seconds},
    )
  executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
  future = executor.submit(fn)
  try:
    return future.result(timeout=timeout_seconds)
  except concurrent.futures.TimeoutError as exc:
    raise IOTimeoutError(
      f"{operation} timed out after {timeout_seconds}s",
      details={"operation": operation, "path": path, "timeout_seconds": timeout_seconds},
    ) from exc
  finally:
    # Do not wait for an abandoned worker thread when a timeout has already fired.
    executor.shutdown(wait=False, cancel_futures=True)


def _validate_existing_file(path: str, *, operation: str) -> Path:
  p = Path(path)
  if not p.exists():
    raise FileNotFoundIOError(
      f"Input file not found: {path}",
      details={"operation": operation, "path": path},
    )
  if not p.is_file():
    raise InvalidIOArgumentError(
      f"Input path is not a file: {path}",
      details={"operation": operation, "path": path},
    )
  return p


def info(path: str, timeout_seconds: float | None = None) -> dict[str, Any]:
  """Summarize a structure file (residue, model, chain, and atom counts)."""
  p = _validate_existing_file(path, operation="info")

  def _run() -> dict[str, Any]:
    import numpy as np

    from proxide.io.parsing.backend import parse_structure

    protein = parse_structure(str(p), use_jax=False)
    n_residues = int(len(protein.aatype))
    n_models = int(protein.n_models)
    chain_index = getattr(protein, "chain_index", None)
    n_chains = int(len(np.unique(chain_index))) if chain_index is not None else 0
    raw_chain_ids = getattr(protein, "chain_ids", None)
    chain_ids = [str(c) for c in raw_chain_ids] if raw_chain_ids is not None else []
    atom_mask = getattr(protein, "atom_mask", None)
    if atom_mask is not None:
      mask_arr = np.asarray(atom_mask)
      n_atoms: int | None = (
        int(mask_arr[0].sum()) if (n_models > 1 and mask_arr.ndim == 3) else int(mask_arr.sum())
      )
    else:
      n_atoms = None
    return {
      "path": str(p),
      "file_name": p.name,
      "n_residues": n_residues,
      "n_models": n_models,
      "n_chains": n_chains,
      "chain_ids": chain_ids,
      "n_atoms": n_atoms,
      "format": str(getattr(protein, "format", "Unknown")),
      "source": getattr(protein, "source", None),
    }

  try:
    return _run_with_timeout(_run, timeout_seconds, operation="info", path=str(p))
  except ProxideIOError:
    raise
  except Exception as exc:
    raise classify_io_error(exc, operation="parse", path=str(p)) from exc


def validate(path: str, timeout_seconds: float | None = None) -> dict[str, Any]:
  """Check whether a structure file parses cleanly via Proxide's stable reader."""
  p = _validate_existing_file(path, operation="validate")

  def _run() -> dict[str, Any]:
    from proxide.io.parsing.backend import parse_structure

    protein = parse_structure(str(p), use_jax=False)
    return {
      "path": str(p),
      "valid": True,
      "format": str(getattr(protein, "format", "Unknown")),
      "n_residues": int(len(protein.aatype)),
      "n_models": int(protein.n_models),
    }

  try:
    return _run_with_timeout(_run, timeout_seconds, operation="validate", path=str(p))
  except ProxideIOError:
    raise
  except Exception as exc:
    raise classify_io_error(exc, operation="parse", path=str(p)) from exc


def fetch(
  source: Literal["rcsb", "afdb", "foldcomp"],
  target_id: str,
  output_dir: str,
  format_type: str = "mmcif",
  version: int = AFDB_DEFAULT_VERSION,
  download_chunks: int = 1,
  timeout_seconds: float | None = None,
) -> dict[str, Any]:
  """Fetch a structure or database from RCSB, AFDB, or FoldComp into ``output_dir``."""
  if source not in ("rcsb", "afdb", "foldcomp"):
    raise InvalidIOArgumentError(
      f"Unsupported fetch source {source!r}; expected 'rcsb', 'afdb', or 'foldcomp'.",
      details={"operation": "fetch", "source": source},
    )
  if not target_id or not isinstance(target_id, str):
    raise InvalidIOArgumentError(
      "target_id must be a non-empty string.",
      details={"operation": "fetch", "source": source},
    )
  if not output_dir or not isinstance(output_dir, str):
    raise InvalidIOArgumentError(
      "output_dir must be a non-empty directory path.",
      details={"operation": "fetch", "source": source},
    )

  out_dir = Path(output_dir)
  if out_dir.exists() and not out_dir.is_dir():
    raise InvalidIOArgumentError(
      f"output_dir exists and is not a directory: {output_dir}",
      details={"operation": "fetch", "output_dir": output_dir},
    )
  try:
    out_dir.mkdir(parents=True, exist_ok=True)
  except OSError as exc:
    raise classify_io_error(exc, operation="write", path=output_dir) from exc

  if source == "rcsb" and format_type not in ("mmcif", "pdb"):
    raise InvalidIOArgumentError(
      f"Invalid RCSB format {format_type!r}; expected 'mmcif' or 'pdb'.",
      details={"operation": "fetch", "format_type": format_type},
    )
  if source == "afdb" and version < 1:
    raise InvalidIOArgumentError(
      f"AFDB version must be >= 1, got {version!r}.",
      details={"operation": "fetch", "version": version},
    )
  if source == "foldcomp" and download_chunks < 1:
    raise InvalidIOArgumentError(
      f"download_chunks must be >= 1, got {download_chunks!r}.",
      details={"operation": "fetch", "download_chunks": download_chunks},
    )

  def _run() -> str:
    if source == "rcsb":
      return fetch_rcsb(target_id, str(out_dir), format_type=format_type)
    if source == "afdb":
      return fetch_afdb(target_id, str(out_dir), version=version)
    if download_chunks == 1:
      return fetch_foldcomp_database(target_id, str(out_dir))
    return fetch_foldcomp_database(target_id, str(out_dir), download_chunks=download_chunks)

  try:
    downloaded = _run_with_timeout(_run, timeout_seconds, operation="fetch", path=target_id)
  except ProxideIOError:
    raise
  except Exception as exc:
    raise classify_io_error(exc, operation="fetch", path=target_id) from exc

  result: dict[str, Any] = {
    "source": source,
    "id": target_id,
    "output_dir": str(out_dir),
    "path": str(downloaded),
    "exists": Path(downloaded).exists(),
  }
  if source == "rcsb":
    result["format"] = format_type
  elif source == "afdb":
    result["version"] = int(version)
  else:
    result["download_chunks"] = int(download_chunks)
  return result


def _validate_output_path(output_path: str, *, operation: str) -> Path:
  if not isinstance(output_path, str) or not output_path.strip():
    raise InvalidIOArgumentError(
      "output_path must be a non-empty file path.",
      details={"operation": operation, "output_path": output_path},
    )
  if output_path.endswith(("/", "\\")):
    raise InvalidIOArgumentError(
      f"output_path must be a file path, not a directory path: {output_path}",
      details={"operation": operation, "output_path": output_path},
    )
  out_path = Path(output_path)
  if not out_path.name or out_path.name in (".", ".."):
    raise InvalidIOArgumentError(
      f"output_path must name a target file: {output_path}",
      details={"operation": operation, "output_path": output_path},
    )
  if out_path.exists() and out_path.is_dir():
    raise InvalidIOArgumentError(
      f"output_path exists and is a directory: {output_path}",
      details={"operation": operation, "output_path": output_path},
    )
  return out_path


def convert(
  input_path: str,
  output_path: str,
  add_hydrogens: bool = False,
  infer_bonds: bool = True,
  force_field: str | None = None,
  timeout_seconds: float | None = None,
) -> dict[str, Any]:
  """Convert a structure or stream a trajectory between supported formats."""
  if add_hydrogens:
    # A bad option, not a file that failed to parse: the existing invalid-argument code.
    from proxide import _proxider

    raise InvalidIOArgumentError(
      _proxider.ADD_HYDROGENS_REFUSED,
      details={"operation": "convert", "option": "add_hydrogens"},
    )
  in_path = _validate_existing_file(input_path, operation="convert")
  out_path = _validate_output_path(output_path, operation="convert")

  is_traj_in = in_path.suffix.lower() in _TRAJECTORY_EXTENSIONS
  is_traj_out = out_path.suffix.lower() in _TRAJECTORY_EXTENSIONS

  if is_traj_in != is_traj_out:
    raise UnsupportedFormatError(
      f"Cannot convert between trajectory ({in_path.suffix or '(none)'}) "
      f"and structure ({out_path.suffix or '(none)'}) formats.",
      details={
        "operation": "convert",
        "input_path": str(in_path),
        "output_path": str(out_path),
      },
    )

  if is_traj_in and is_traj_out:
    if out_path.suffix.lower() != ".dcd":
      raise UnsupportedFormatError(
        f"Writing to {out_path.suffix} is not yet supported in streaming mode.",
        details={"operation": "convert", "output_path": str(out_path)},
      )

    def _run_traj() -> dict[str, Any]:
      from proxide.io.parsing.backend import TrajectoryStream, write_dcd

      out_path.parent.mkdir(parents=True, exist_ok=True)
      stream = TrajectoryStream(str(in_path), chunk_size=100)
      writer = None
      total_frames = 0
      n_atoms_val = 0

      for chunk in stream:
        coords = chunk["coordinates"]
        n_frames_chunk, n_atoms_chunk, _ = coords.shape
        if writer is None:
          n_atoms_val = int(n_atoms_chunk)
          writer = write_dcd(str(out_path), n_atoms_val)
        for i in range(n_frames_chunk):
          writer.write_frame(coords[i].flatten().tolist(), None)
        total_frames += int(n_frames_chunk)

      if writer is not None:
        writer.finalize()

      return {
        "mode": "trajectory_stream",
        "input_path": str(in_path),
        "output_path": str(out_path),
        "output_format": "dcd",
        "n_frames": total_frames,
        "n_atoms": n_atoms_val,
        "warning": None,
      }

    try:
      return _run_with_timeout(_run_traj, timeout_seconds, operation="convert", path=str(in_path))
    except ProxideIOError:
      raise
    except Exception as exc:
      raise classify_io_error(exc, operation="convert", path=str(in_path)) from exc

  def _run_structure() -> dict[str, Any]:
    from proxide._proxider import OutputSpec  # ty: ignore[unresolved-import]
    from proxide.io.parsing.backend import parse_structure
    from proxide.io.writing import write_mmcif, write_npz, write_pdb

    spec = OutputSpec(
      add_hydrogens=add_hydrogens,
      infer_bonds=infer_bonds,
      parameterize_md=bool(force_field),
      force_field=force_field,
    )
    try:
      protein = parse_structure(str(in_path), spec, use_jax=False)
    except Exception as exc:
      raise classify_io_error(exc, operation="parse", path=str(in_path)) from exc

    suffix = out_path.suffix.lower()
    warning: str | None = None
    actual_out = out_path
    try:
      out_path.parent.mkdir(parents=True, exist_ok=True)
      if suffix == ".pdb":
        write_pdb(protein, str(out_path))
        actual_format = "pdb"
      elif suffix == ".npz":
        write_npz(protein, str(out_path))
        actual_format = "npz"
      elif suffix in (".cif", ".mmcif"):
        write_mmcif(protein, str(out_path))
        actual_format = "mmcif"
      else:
        actual_out = out_path.with_suffix(".npz")
        warning = (
          f"Format {out_path.suffix or '(none)'} not yet supported natively. Saving as NPZ."
        )
        write_npz(protein, str(actual_out))
        actual_format = "npz"
    except ProxideIOError:
      raise
    except Exception as exc:
      raise classify_io_error(exc, operation="write", path=str(actual_out)) from exc

    return {
      "mode": "structure",
      "input_path": str(in_path),
      "output_path": str(actual_out),
      "output_format": actual_format,
      "n_residues": int(len(protein.aatype)),
      "n_models": int(protein.n_models),
      "warning": warning,
    }

  try:
    return _run_with_timeout(
      _run_structure, timeout_seconds, operation="convert", path=str(in_path)
    )
  except ProxideIOError:
    raise
  except Exception as exc:
    raise classify_io_error(exc, operation="convert", path=str(in_path)) from exc


def bench(
  path: str,
  iterations: int = 10,
  timeout_seconds: float | None = None,
) -> dict[str, Any]:
  """Benchmark parsing performance on a structure file over ``iterations`` runs."""
  if iterations < 1:
    raise InvalidIOArgumentError(
      f"iterations must be >= 1, got {iterations!r}",
      details={"operation": "bench", "iterations": iterations},
    )
  p = _validate_existing_file(path, operation="bench")

  def _run() -> dict[str, Any]:
    from proxide.io.parsing.backend import parse_structure

    times: list[float] = []
    for _ in range(iterations):
      start = time.perf_counter()
      parse_structure(str(p), use_jax=False)
      times.append(time.perf_counter() - start)

    avg_s = statistics.fmean(times)
    std_s = statistics.pstdev(times)
    min_s = min(times)
    max_s = max(times)
    return {
      "path": str(p),
      "iterations": int(iterations),
      "avg_ms": float(avg_s * 1000.0),
      "std_ms": float(std_s * 1000.0),
      "min_ms": float(min_s * 1000.0),
      "max_ms": float(max_s * 1000.0),
      "throughput_files_per_sec": float(1.0 / avg_s) if avg_s > 0 else None,
    }

  try:
    return _run_with_timeout(_run, timeout_seconds, operation="bench", path=str(p))
  except ProxideIOError:
    raise
  except Exception as exc:
    raise classify_io_error(exc, operation="parse", path=str(p)) from exc


__all__ = [
  "REGISTRY_NAME",
  "TOOL_NAMES",
  "bench",
  "convert",
  "fetch",
  "info",
  "validate",
]
