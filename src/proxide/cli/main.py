"""Proxide command-line interface (thin typer formatter over :mod:`proxide.tools`)."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from proxide import __version__
from proxide import tools as _tools
from proxide.errors import ProxideIOError, classify_io_error
from proxide.io.fetching import (
  AFDB_DEFAULT_VERSION,
  fetch_afdb,
  fetch_foldcomp_database,
  fetch_rcsb,
)

_ORIG_FETCH_RCSB = fetch_rcsb
_ORIG_FETCH_AFDB = fetch_afdb
_ORIG_FETCH_FOLDCOMP = fetch_foldcomp_database

app = typer.Typer(
  name="proxide",
  help="Proxide: High-performance protein I/O and processing for JAX.",
  add_completion=False,
)
fetch_app = typer.Typer(help="Fetch structure data from online databases")
app.add_typer(fetch_app, name="fetch")

console = Console()


def _emit_json(payload: dict[str, Any]) -> None:
  sys.stdout.write(json.dumps(payload) + "\n")
  sys.stdout.flush()


def _exit_with_error(exc: Exception, *, operation: str, json_output: bool, label: str) -> None:
  io_err = exc if isinstance(exc, ProxideIOError) else classify_io_error(exc, operation=operation)
  if json_output:
    sys.stderr.write(json.dumps({"error": io_err.to_dict()}) + "\n")
    sys.stderr.flush()
  else:
    console.print(f"{label}: {io_err}", style="red", markup=False)
  raise typer.Exit(1) from exc


@contextmanager
def _sync_patched_fetchers():
  """Forward ``mock.patch('proxide.cli.main.fetch_*')`` into ``proxide.tools``."""
  saved_rcsb = _tools.fetch_rcsb
  saved_afdb = _tools.fetch_afdb
  saved_foldcomp = _tools.fetch_foldcomp_database
  if fetch_rcsb is not _ORIG_FETCH_RCSB:
    _tools.fetch_rcsb = fetch_rcsb
  if fetch_afdb is not _ORIG_FETCH_AFDB:
    _tools.fetch_afdb = fetch_afdb
  if fetch_foldcomp_database is not _ORIG_FETCH_FOLDCOMP:
    _tools.fetch_foldcomp_database = fetch_foldcomp_database
  try:
    yield
  finally:
    _tools.fetch_rcsb = saved_rcsb
    _tools.fetch_afdb = saved_afdb
    _tools.fetch_foldcomp_database = saved_foldcomp


def _run_tool(
  fn: Callable[[], dict[str, Any]],
  *,
  status_msg: str,
  json_output: bool,
) -> dict[str, Any]:
  if json_output:
    return fn()
  with console.status(status_msg):
    return fn()


@app.callback()
def callback():
  """Proxide: High-performance protein I/O for JAX."""
  pass


@fetch_app.command("rcsb")
def fetch_rcsb_cmd(
  id: str = typer.Argument(..., help="PDB ID (e.g., 1crn)"),
  output: str = typer.Option(".", "--output", "-o", help="Output directory"),
  format: str = typer.Option("mmcif", "--format", "-f", help="Format (pdb or mmcif)"),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Fetch structure from the RCSB Protein Data Bank."""
  try:
    with _sync_patched_fetchers():
      result = _run_tool(
        lambda: _tools.fetch(
          "rcsb", id, output, format_type=format, timeout_seconds=timeout
        ),
        status_msg=f"[bold green]Fetching {id} from RCSB...",
        json_output=json_output,
      )
    if json_output:
      _emit_json(result)
    else:
      console.print(f"[bold green]✓[/bold green] Downloaded to: [cyan]{result['path']}[/cyan]")
  except Exception as e:
    _exit_with_error(e, operation="fetch", json_output=json_output, label=f"Error fetching {id}")


@fetch_app.command("afdb")
def fetch_afdb_cmd(
  id: str = typer.Argument(..., help="UniProt ID (e.g., P12345)"),
  output: str = typer.Option(".", "--output", "-o", help="Output directory"),
  version: int = typer.Option(
    AFDB_DEFAULT_VERSION,
    "--version",
    "-v",
    help=f"AlphaFold DB model version (default {AFDB_DEFAULT_VERSION}; v4 is no longer served)",
  ),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Fetch structure from the AlphaFold Structure Database (AFDB)."""
  try:
    with _sync_patched_fetchers():
      result = _run_tool(
        lambda: _tools.fetch("afdb", id, output, version=version, timeout_seconds=timeout),
        status_msg=f"[bold green]Fetching {id} from AFDB...",
        json_output=json_output,
      )
    if json_output:
      _emit_json(result)
    else:
      console.print(f"[bold green]✓[/bold green] Downloaded to: [cyan]{result['path']}[/cyan]")
  except Exception as e:
    _exit_with_error(e, operation="fetch", json_output=json_output, label=f"Error fetching {id}")


@fetch_app.command("foldcomp")
def fetch_foldcomp_cmd(
  db: str = typer.Argument(..., help="FoldComp database name"),
  output: str = typer.Option(".", "--output", "-o", help="Output directory"),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Fetch a FoldComp database."""
  try:
    with _sync_patched_fetchers():
      result = _run_tool(
        lambda: _tools.fetch("foldcomp", db, output, timeout_seconds=timeout),
        status_msg=f"[bold green]Fetching FoldComp DB {db}...",
        json_output=json_output,
      )
    if json_output:
      _emit_json(result)
    else:
      console.print(f"[bold green]✓[/bold green] Downloaded to: [cyan]{result['path']}[/cyan]")
  except Exception as e:
    _exit_with_error(e, operation="fetch", json_output=json_output, label=f"Error fetching {db}")


@app.command()
def info(
  path: str = typer.Argument(..., help="Path to structure file (PDB, mmCIF, etc.)"),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Display summary information about a structure file."""
  try:
    result = _run_tool(
      lambda: _tools.info(path, timeout_seconds=timeout),
      status_msg="[bold blue]Analyzing structure...",
      json_output=json_output,
    )
    if json_output:
      _emit_json(result)
      return

    table = Table(title=f"Structure Summary: {result['file_name']}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Number of Residues", str(result["n_residues"]))
    table.add_row("Number of Models", str(result["n_models"]))
    table.add_row("Number of Chains", str(result["n_chains"]))
    table.add_row("Format", str(result["format"]))

    if result.get("source"):
      table.add_row("Source", str(result["source"]))

    console.print(table)
  except Exception as e:
    _exit_with_error(e, operation="parse", json_output=json_output, label=f"Error reading {path}")


@app.command()
def convert(
  input: str = typer.Argument(..., help="Input file path"),
  output: str = typer.Argument(..., help="Output file path"),
  add_hydrogens: bool = typer.Option(
    False,
    "--add-hydrogens",
    "-a",
    help="Refused: the Rust hydrogen placement is wrong in proxide 0.3.1 and earlier. "
    "Use OpenMM's Modeller.addHydrogens, then leave this off.",
  ),
  infer_bonds: bool = typer.Option(True, "--infer-bonds", "-i", help="Infer bond connectivity"),
  force_field: str | None = typer.Option(
    None, "--force-field", "-f", help="Force field for parameterization"
  ),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Convert structure between formats and apply modifications."""
  try:
    result = _run_tool(
      lambda: _tools.convert(
        input,
        output,
        add_hydrogens=add_hydrogens,
        infer_bonds=infer_bonds,
        force_field=force_field,
        timeout_seconds=timeout,
      ),
      status_msg=f"[bold green]Converting [cyan]{input}[/cyan] -> [cyan]{output}[/cyan]...",
      json_output=json_output,
    )
    if json_output:
      _emit_json(result)
      return

    if result["mode"] == "trajectory_stream":
      console.print(
        f"[bold green]✓[/bold green] Streamed {result['n_frames']} frames from "
        f"[cyan]{input}[/cyan] to [cyan]{result['output_path']}[/cyan]"
      )
      return

    if result.get("warning"):
      console.print(f"[yellow]Warning: {result['warning']}[/yellow]")
    console.print(
      f"[bold green]✓[/bold green] Converted [cyan]{input}[/cyan] to "
      f"[cyan]{result['output_path']}[/cyan]"
    )
  except Exception as e:
    _exit_with_error(
      e, operation="convert", json_output=json_output, label="Error during conversion"
    )


@app.command()
def validate(
  path: str = typer.Argument(..., help="File to validate"),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Check if a file can be parsed correctly by Proxide."""
  try:
    result = _run_tool(
      lambda: _tools.validate(path, timeout_seconds=timeout),
      status_msg=f"[bold blue]Validating {path}...",
      json_output=json_output,
    )
    if json_output:
      _emit_json(result)
    else:
      console.print(f"[bold green]✓[/bold green] {path} is valid.")
  except Exception as e:
    _exit_with_error(
      e,
      operation="parse",
      json_output=json_output,
      label=f"Validation failed for {path}",
    )


@app.command()
def bench(
  path: str = typer.Argument(..., help="Benchmark target file"),
  iterations: int = typer.Option(10, "--iterations", "-n", help="Number of iterations"),
  timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds"),
  json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
):
  """Benchmark parsing performance on the specified file."""
  try:
    if not json_output:
      console.print(
        f"[bold]Benchmarking [cyan]{path}[/cyan] over {iterations} iterations...[/bold]"
      )
    result = _tools.bench(path, iterations=iterations, timeout_seconds=timeout)
    if json_output:
      _emit_json(result)
      return

    table = Table(title="Benchmark Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Average Time", f"{result['avg_ms']:.2f} ± {result['std_ms']:.2f} ms")
    table.add_row("Best Time", f"{result['min_ms']:.2f} ms")
    throughput = result["throughput_files_per_sec"]
    table.add_row("Throughput", f"{throughput:.2f} files/s" if throughput is not None else "N/A")

    console.print(table)
  except Exception as e:
    _exit_with_error(e, operation="parse", json_output=json_output, label="Benchmark failed")


@app.command()
def parameterize(
  input: str = typer.Argument(..., help="Input molecule file (MOL2, SDF)"),
  output: str = typer.Option(
    None, "--output", "-o", help="Output .npz path (defaults to stem.npz)"
  ),
):
  """Assign GAFF parameters to a small molecule and save to NPZ."""
  import numpy as np

  from proxide.io.parsing.molecule import Molecule

  try:
    if output is None:
      output = str(Path(input).with_suffix(".npz"))

    with console.status(f"[bold green]Parameterizing {input}..."):
      if input.lower().endswith(".mol2"):
        mol = Molecule.from_mol2(input)
      elif input.lower().endswith(".sdf"):
        mol = Molecule.from_sdf(input)
      else:
        console.print("[red]Error: Supported molecule formats are .mol2 and .sdf[/red]")
        raise typer.Exit(1)

      mol.parameterize()

      # Prepare data for NPZ
      data = {
        "positions": mol.positions,
        "atom_types": mol.atom_types,
        "elements": mol.elements,
        "bonds": np.array(mol.bonds),
      }
      # Unknown charges are omitted, never written as zeros (debt #1929).
      if mol.charges is not None:
        data["charges"] = mol.charges

      np.savez_compressed(output, **data)  # ty: ignore[invalid-argument-type]

    console.print(f"[bold green]✓[/bold green] Parameterized and saved to [cyan]{output}[/cyan]")
    if mol.charges is None:
      console.print(
        f"[yellow]Warning: {input} carries no partial charges; 'charges' was NOT written "
        "to the NPZ. Assign charges (e.g. espaloma) before running MD.[/yellow]"
      )

  except Exception as e:
    console.print(f"[red]Parameterization failed: {e}[/red]")
    raise typer.Exit(1) from e


@app.command()
def charges(
  input: str = typer.Argument(..., help="Input molecule file (MOL2, SDF)"),
  backend: str = typer.Option(
    "rust", "--backend", "-b", help="Backend for computation: 'rust' or 'jax'"
  ),
):
  """Assign partial charges via Expaloma AM1-BCC surrogate."""
  from proxide.chem.partial_charges import assign_espaloma_charges_from_proxide_molecule
  from proxide.io.parsing.molecule import Molecule

  try:
    with console.status(f"[bold green]Assigning charges using backend: {backend}..."):
      if input.lower().endswith(".mol2"):
        mol = Molecule.from_mol2(input)
      elif input.lower().endswith(".sdf"):
        mol = Molecule.from_sdf(input)
      else:
        console.print("[red]Error: Supported molecule formats are .mol2 and .sdf[/red]")
        raise typer.Exit(1)

      start = time.perf_counter()
      q = assign_espaloma_charges_from_proxide_molecule(mol, backend=backend)
      elapsed = time.perf_counter() - start

    console.print(
      f"[bold green]✓[/bold green] Assigned {len(q)} partial charges "
      f"in [cyan]{elapsed*1000:.2f} ms[/cyan]"
    )

  except Exception as e:
    console.print(f"[red]Charge assignment failed: {e}[/red]")
    raise typer.Exit(1) from e


@app.command()
def version():
  """Print the version of Proxide."""
  console.print(f"Proxide [bold cyan]{__version__}[/bold cyan]")


if __name__ == "__main__":
  app()
