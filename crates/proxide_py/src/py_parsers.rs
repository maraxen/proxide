// TODO: Review allow attributes at a later point
#![allow(clippy::useless_conversion, clippy::too_many_arguments)]

use crate::bindings::atomic_system::PyAtomicSystem;
use crate::bindings::conversion::ToPyDict;
use crate::bindings::spec::PyOutputSpec;
use crate::processing::ProcessedStructure;
use crate::processing::ResidueClassificationConfig;
use crate::spec::CoordFormat;
use crate::{forcefield, formats, formatters, geometry, physics, processing, spec};
use numpy::PyArray1;
use numpy::PyArrayMethods;
use proxide_rs::structure::RawAtomData;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::str::FromStr;

// Column indices for parameterizer output arrays
const COL_BOND_LENGTH: usize = 0;
const COL_BOND_K: usize = 1;
#[allow(dead_code)]
const COL_ANGLE_THETA: usize = 0;
const COL_ANGLE_K: usize = 1;
const COL_TORSION_K: usize = 2;
const COL_EXCEPTION_SIGMA: usize = 1;
const COL_EXCEPTION_EPSILON: usize = 2;

/// The refusal text for `add_hydrogens=True`. Python reads it from
/// `_proxider.ADD_HYDROGENS_REFUSED`; there is no second copy of the wording.
pub const ADD_HYDROGENS_REFUSED: &str = "add_hydrogens=True is refused: hydrogen placement is \
wrong and switched off (it adds too few hydrogens, or duplicates them). OpenMM's \
Modeller.addHydrogens places them correctly: add them with that, then pass add_hydrogens=False.";

/// Refuse a spec that asks for the Rust hydrogen placement. Runs before any I/O.
fn refuse_add_hydrogens(spec: &crate::spec::OutputSpec) -> PyResult<()> {
    if spec.add_hydrogens {
        return Err(pyo3::exceptions::PyValueError::new_err(
            ADD_HYDROGENS_REFUSED,
        ));
    }
    Ok(())
}

/// Scale a specific column of a flat row-major f32 array (in-place).
fn scale_col(flat: &mut [f32], ncols: usize, col: usize, factor: f32) {
    if factor == 1.0 {
        return;
    }
    let mut i = col;
    while i < flat.len() {
        flat[i] *= factor;
        i += ncols;
    }
}

/// Scale all elements of a flat array (in-place).
fn scale_all(flat: &mut [f32], factor: f32) {
    if factor == 1.0 {
        return;
    }
    for v in flat.iter_mut() {
        *v *= factor;
    }
}

/// Parse a PDB file and return raw atom data (low-level)
/// Returns first model only for backward compatibility.
#[pyfunction]
#[pyo3(signature = (path, altloc="all"))]
pub fn parse_pdb(py: Python<'_>, path: String, altloc: &str) -> PyResult<PyObject> {
    let altloc_mode =
        processing::AltlocMode::parse(altloc).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (raw_data, model_ids) = py
        .allow_threads(|| formats::pdb::parse_pdb_file(&path).map_err(|e| e.to_string()))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("PDB parsing failed: {}", e))
        })?;

    // Filter to first model only (legacy behavior)
    let first_model = model_ids.first().copied().unwrap_or(1);
    let filtered = processing::filter_models(&raw_data, &model_ids, &[first_model]);
    let resolved = processing::resolve_altlocs(&filtered, altloc_mode);

    resolved.to_py_dict(py).map(|dict| dict.into_py(py))
}

/// Parse a numbering option (`"auth"` | `"label"`) or raise `ValueError`.
fn parse_numbering(numbering: &str) -> PyResult<formats::mmcif::MmcifNumbering> {
    formats::mmcif::MmcifNumbering::parse(numbering)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

fn detect_mmcif(path: &str, bytes: Option<&[u8]>) -> bool {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".cif") || lower.ends_with(".mmcif") {
        return true;
    }
    if lower.ends_with(".pdb") || lower.ends_with(".ent") || lower.ends_with(".brk") {
        return false;
    }
    if let Some(buf) = bytes {
        let head = &buf[..buf.len().min(4096)];
        let s = String::from_utf8_lossy(head);
        return s.contains("data_") || s.contains("_atom_site.");
    }
    if let Ok(mut f) = std::fs::File::open(path) {
        use std::io::Read;
        let mut buf = [0u8; 4096];
        if let Ok(n) = f.read(&mut buf) {
            let s = String::from_utf8_lossy(&buf[..n]);
            return s.contains("data_") || s.contains("_atom_site.");
        }
    }
    false
}

/// Parse an mmCIF file and return raw atom data (low-level).
///
/// `numbering="auth"` (default) reads `auth_asym_id` / `auth_seq_id`; `"label"`
/// reads `label_asym_id` / `label_seq_id`. Each falls back to the other when its
/// column is absent.
#[pyfunction]
#[pyo3(signature = (path, numbering="auth", altloc="all"))]
pub fn parse_mmcif(
    py: Python<'_>,
    path: String,
    numbering: &str,
    altloc: &str,
) -> PyResult<PyObject> {
    let numbering = parse_numbering(numbering)?;
    let altloc_mode =
        processing::AltlocMode::parse(altloc).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (raw_data, model_ids) = py
        .allow_threads(|| {
            formats::mmcif::parse_mmcif_file_with(&path, numbering).map_err(|e| e.to_string())
        })
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("mmCIF parsing failed: {}", e))
        })?;

    let (resolved, resolved_models) =
        processing::resolve_altlocs_with_models(&raw_data, &model_ids, altloc_mode);

    // One model id per atom (pdbx_PDB_model_num), so altloc resolution can keep
    // models apart.
    let dict = resolved.to_py_dict(py)?;
    dict.set_item("model_ids", resolved_models)?;
    Ok(dict.into_py(py))
}

/// Compute a boolean keep mask for altloc resolution in Rust.
/// Returns `None` when no atoms are dropped (no-op).
#[pyfunction]
#[pyo3(signature = (atom_names, res_ids, chain_ids, occupancies, b_factors, alt_locs=None, insertion_codes=None, model_ids=None, mode="occupancy"))]
pub fn _resolve_altlocs(
    atom_names: Vec<String>,
    res_ids: Vec<i32>,
    chain_ids: Vec<String>,
    occupancies: Vec<f32>,
    b_factors: Vec<f32>,
    alt_locs: Option<Vec<String>>,
    insertion_codes: Option<Vec<String>>,
    model_ids: Option<Vec<usize>>,
    mode: &str,
) -> PyResult<Option<Vec<bool>>> {
    let altloc_mode =
        processing::AltlocMode::parse(mode).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let n = atom_names.len();
    if res_ids.len() != n
        || chain_ids.len() != n
        || occupancies.len() != n
        || b_factors.len() != n
        || alt_locs.as_ref().is_some_and(|v| v.len() != n)
        || insertion_codes.as_ref().is_some_and(|v| v.len() != n)
        || model_ids.as_ref().is_some_and(|v| v.len() != n)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "All per-atom arrays must have the same length",
        ));
    }
    let alt_chars: Vec<char> = alt_locs
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.chars().next().unwrap_or(' '))
        .collect();
    let icode_chars: Vec<char> = insertion_codes
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.chars().next().unwrap_or(' '))
        .collect();
    let models = model_ids.unwrap_or_default();
    Ok(processing::resolve_altlocs_keep_mask(
        n,
        &models,
        &chain_ids,
        &res_ids,
        &icode_chars,
        &atom_names,
        &alt_chars,
        &occupancies,
        &b_factors,
        altloc_mode,
    ))
}

/// Parse a batch of mmCIF files concurrently via Rust rayon (#2642).
///
/// Returns a list of dictionaries matching `paths` 1:1.
/// Each dictionary contains:
/// - `success`: bool (true if parsed successfully, false on error)
/// - `error`: Optional[str] (error message if failed, None if successful)
/// - `element`: List[str]
/// - `atom_name`: List[str]
/// - `chain`: List[str]
/// - `residue`: List[str]
/// - `xyz`: np.ndarray shape (N, 3) float32
/// - `b_factor`: np.ndarray shape (N,) float32
/// - `label_seq_id`: np.ndarray shape (N,) int32
/// - `ligand_flag`: List[bool]
///
/// If `fail_on_ligands` is true, files containing ligand/HETATM atoms return an error for that file.
#[pyfunction]
#[pyo3(signature = (paths, fail_on_ligands=false, numbering="auth"))]
pub fn parse_mmcif_batch(
    py: Python<'_>,
    paths: Vec<String>,
    fail_on_ligands: bool,
    numbering: &str,
) -> PyResult<Vec<PyObject>> {
    let numbering = parse_numbering(numbering)?;
    let batch_results =
        py.allow_threads(|| formats::mmcif::parse_mmcif_batch(&paths, fail_on_ligands, numbering));

    let mut py_results = Vec::with_capacity(batch_results.len());
    for res in batch_results {
        let dict = PyDict::new_bound(py);
        match res {
            Ok(table) => {
                let n_atoms = table.b_factor.len();
                dict.set_item("success", true)?;
                dict.set_item("error", py.None())?;
                dict.set_item("element", table.element)?;
                dict.set_item("atom_name", table.atom_name)?;
                dict.set_item("chain", table.chain)?;
                dict.set_item("residue", table.residue)?;

                let xyz_arr = PyArray1::from_vec_bound(py, table.xyz);
                let xyz_reshaped = xyz_arr.reshape((n_atoms, 3)).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Failed to reshape xyz: {}", e))
                })?;
                dict.set_item("xyz", xyz_reshaped)?;

                dict.set_item("b_factor", PyArray1::from_vec_bound(py, table.b_factor))?;
                dict.set_item(
                    "label_seq_id",
                    PyArray1::from_vec_bound(py, table.label_seq_id),
                )?;
                dict.set_item("ligand_flag", table.ligand_flag)?;
            }
            Err(e) => {
                dict.set_item("success", false)?;
                dict.set_item("error", e)?;
                dict.set_item("element", py.None())?;
                dict.set_item("atom_name", py.None())?;
                dict.set_item("chain", py.None())?;
                dict.set_item("residue", py.None())?;
                dict.set_item("xyz", py.None())?;
                dict.set_item("b_factor", py.None())?;
                dict.set_item("label_seq_id", py.None())?;
                dict.set_item("ligand_flag", py.None())?;
            }
        }
        py_results.push(dict.into_py(py));
    }
    Ok(py_results)
}

/// Parse a PQR file and return raw atom data with charges and radii
#[pyfunction]
pub fn parse_pqr(py: Python<'_>, path: String) -> PyResult<PyObject> {
    let raw_data = py
        .allow_threads(|| formats::pqr::parse_pqr_file(&path).map_err(|e| e.to_string()))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("PQR parsing failed: {}", e))
        })?;

    raw_data.to_py_dict(py).map(|dict| dict.into_py(py))
}

/// Parse a FASTA/A3M alignment into a tokenized MSA.
///
/// Returns a dict: `{"msa": int8 (n_seqs, n_cols), "headers": list[str],
/// "match_mask": list[bool]}`. Tokens index the alphabet
/// `"ACDEFGHIKLMNPQRSTVWY-X"` (gap `-` = 20, unknown/`X` = 21); lowercase
/// (a3m insertion) columns are dropped, so all rows share `n_cols`.
#[pyfunction]
pub fn read_fasta(py: Python<'_>, path: String) -> PyResult<PyObject> {
    let msa = py
        .allow_threads(|| formats::fasta::parse_a3m(&path).map_err(|e| e.to_string()))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("FASTA/A3M parsing failed: {}", e))
        })?;

    let n_seqs = msa.sequences.len();
    let n_cols = msa.sequences.first().map(|s| s.len()).unwrap_or(0);
    if msa.sequences.iter().any(|s| s.len() != n_cols) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ragged records: parse_a3m returned rows of unequal length (not a rectangular MSA)",
        ));
    }
    let mut flat: Vec<i8> = Vec::with_capacity(n_seqs * n_cols);
    for row in &msa.sequences {
        flat.extend_from_slice(row);
    }
    let dict = PyDict::new_bound(py);
    let arr = PyArray1::from_slice_bound(py, &flat).reshape((n_seqs, n_cols))?;
    dict.set_item("msa", arr)?;
    dict.set_item("headers", msa.headers)?;
    dict.set_item("match_mask", msa.match_mask)?;
    Ok(dict.into_py(py))
}

/// Parse a Newick tree into array form.
///
/// Returns a dict: `{"adjacency": f32 (n_nodes, n_nodes) with
/// adjacency[child, parent] = 1.0 (root has a self-loop), "parents": int32
/// (n_nodes,), "post_order": int32 (n_nodes,), "leaf_names": list[str],
/// "n_leaves": int}`. Nodes are ordered leaves-first then internal. Branch
/// lengths are not represented.
#[pyfunction]
pub fn read_newick(py: Python<'_>, path: String) -> PyResult<PyObject> {
    let tree = py
        .allow_threads(|| formats::newick::parse_newick(&path).map_err(|e| e.to_string()))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Newick parsing failed: {}", e))
        })?;

    let n = tree.adjacency.len();
    let mut flat: Vec<f32> = Vec::with_capacity(n * n);
    for row in &tree.adjacency {
        flat.extend_from_slice(row);
    }
    let dict = PyDict::new_bound(py);
    let adj = PyArray1::from_slice_bound(py, &flat).reshape((n, n))?;
    dict.set_item("adjacency", adj)?;
    dict.set_item("parents", PyArray1::from_slice_bound(py, &tree.parents))?;
    dict.set_item(
        "post_order",
        PyArray1::from_slice_bound(py, &tree.post_order),
    )?;
    dict.set_item("leaf_names", tree.leaf_names)?;
    dict.set_item("n_leaves", tree.n_leaves)?;
    Ok(dict.into_py(py))
}

/// Parse a FoldComp file and return AtomicSystem
#[pyfunction]
#[cfg(feature = "foldcomp")]
pub fn parse_foldcomp(py: Python<'_>, path: String) -> Result<PyAtomicSystem, PyErr> {
    py.allow_threads(|| formats::foldcomp::read_foldcomp(&path).map_err(|e| e.to_string()))
        .map(PyAtomicSystem::from_core)
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("FoldComp parsing failed: {}", e))
        })
}

/// Parse an AMBER parm7/prmtop topology (low level).
///
/// Returns a dict of per-atom `atom_names`, `elements` (uppercase), `charges` (e),
/// `masses`, `atom_residue_index`; per-residue `res_names` (verbatim, e.g. `HIE`),
/// `res_ids`, `res_chain_ids`, `res_is_solvent`; `bonds` (N, 2) int64; and
/// `n_atoms` / `n_residues`.
#[pyfunction]
pub fn parse_parm7(py: Python<'_>, path: String) -> PyResult<PyObject> {
    let topo = py
        .allow_threads(|| formats::parm7::parse_parm7(&path))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("parm7 parsing failed: {e}"))
        })?;

    let dict = PyDict::new_bound(py);
    dict.set_item("n_atoms", topo.n_atoms)?;
    dict.set_item("n_residues", topo.n_residues)?;
    dict.set_item("atom_names", &topo.atom_names)?;
    dict.set_item("elements", &topo.elements)?;
    dict.set_item("charges", PyArray1::from_slice_bound(py, &topo.charges))?;
    dict.set_item("masses", PyArray1::from_slice_bound(py, &topo.masses))?;
    let res_of_atom: Vec<i64> = topo
        .atom_residue_index()
        .iter()
        .map(|&r| r as i64)
        .collect();
    dict.set_item(
        "atom_residue_index",
        PyArray1::from_slice_bound(py, &res_of_atom),
    )?;
    dict.set_item("res_names", &topo.res_names)?;
    dict.set_item("res_ids", &topo.res_ids)?;
    dict.set_item("res_chain_ids", &topo.res_chain_ids)?;
    dict.set_item("res_is_solvent", &topo.res_is_solvent)?;
    let flat: Vec<i64> = topo
        .bonds
        .iter()
        .flat_map(|&(a, b)| [a as i64, b as i64])
        .collect();
    dict.set_item(
        "bonds",
        PyArray1::from_slice_bound(py, &flat).reshape((topo.bonds.len(), 2))?,
    )?;
    Ok(dict.into_py(py))
}

/// Parse an AMBER topology plus selected trajectory frames into a structure dict.
///
/// Each selected frame becomes one model, stacked exactly like a multi-model PDB
/// (Atom37 coordinates of shape `(n_frames, n_res, 37, 3)` when more than one frame is
/// selected). `frames=None` reads frame 0 only -- trajectories are routinely many GB,
/// so reading everything must be asked for explicitly. Negative indices count from the
/// end. Residues are classified with the `ForceFieldPrepped` naming convention (a parm7
/// is force-field output by construction), so `HIE`/`CYX`/`ASH`/... resolve to their
/// parent amino acids; water and ions are never protein residues and do not appear in
/// Atom37 output.
///
/// Supported trajectory formats: `.xtc`.
#[pyfunction]
#[pyo3(signature = (topology, trajectory, frames=None, spec=None))]
pub fn parse_amber_trajectory(
    py: Python<'_>,
    topology: String,
    trajectory: String,
    frames: Option<Vec<i64>>,
    spec: Option<Bound<'_, PyOutputSpec>>,
) -> PyResult<PyObject> {
    let spec = spec.map(|s| s.borrow().inner.clone()).unwrap_or_default();
    refuse_add_hydrogens(&spec)?;
    let topo = py
        .allow_threads(|| formats::parm7::parse_parm7(&topology))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("parm7 parsing failed: {e}"))
        })?;

    let frame_coords = read_trajectory_frames(&trajectory, topo.n_atoms, frames)?;
    let (raw_all, model_ids) = topo
        .to_multi_model_raw_atom_data(&frame_coords)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    process_models(
        py,
        &trajectory,
        &raw_all,
        &model_ids,
        &spec,
        ResidueClassificationConfig {
            naming_convention: proxide_rs::chem::ResidueNamingConvention::ForceFieldPrepped,
            ..Default::default()
        },
        None,
    )
}

/// Resolve Python-style frame indices against `n_frames` (None -> frame 0).
#[cfg(feature = "xtc")]
fn resolve_frame_indices(frames: Option<Vec<i64>>, n_frames: usize) -> PyResult<Vec<usize>> {
    let requested = frames.unwrap_or_else(|| vec![0]);
    if requested.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err("frames is empty"));
    }
    requested
        .into_iter()
        .map(|i| {
            let resolved = if i < 0 { n_frames as i64 + i } else { i };
            if resolved < 0 || resolved >= n_frames as i64 {
                Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "frame index {i} out of range for a trajectory with {n_frames} frames"
                )))
            } else {
                Ok(resolved as usize)
            }
        })
        .collect()
}

/// Read the selected frames (flat Å coordinates each), checking the atom count.
#[cfg(feature = "xtc")]
fn read_trajectory_frames(
    trajectory: &str,
    n_atoms: usize,
    frames: Option<Vec<i64>>,
) -> PyResult<Vec<Vec<f32>>> {
    let value_err = |e: String| pyo3::exceptions::PyValueError::new_err(e);
    if !trajectory.to_lowercase().ends_with(".xtc") {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "parse_amber_trajectory supports .xtc trajectories; got {trajectory:?} \
             (AMBER NetCDF .nc/.ncdf, .dcd and .trr are not wired up yet)"
        )));
    }
    let mut reader =
        formats::xtc::XtcReader::open(trajectory).map_err(|e| value_err(e.to_string()))?;
    let traj_atoms = reader.n_atoms().map_err(|e| value_err(e.to_string()))?;
    if traj_atoms != n_atoms {
        return Err(value_err(format!(
            "atom count mismatch: topology has {n_atoms} atoms, trajectory has {traj_atoms}"
        )));
    }
    let n_frames = reader.frame_count().map_err(|e| value_err(e.to_string()))?;
    resolve_frame_indices(frames, n_frames)?
        .into_iter()
        .map(|i| {
            // read_range decodes exactly this frame and converts nm -> Å.
            let mut batch = reader
                .read_range(i..i + 1)
                .map_err(|e| value_err(e.to_string()))?;
            batch
                .coords
                .pop()
                .ok_or_else(|| value_err(format!("frame {i} could not be decoded")))
        })
        .collect()
}

#[cfg(not(feature = "xtc"))]
fn read_trajectory_frames(
    _trajectory: &str,
    _n_atoms: usize,
    _frames: Option<Vec<i64>>,
) -> PyResult<Vec<Vec<f32>>> {
    Err(pyo3::exceptions::PyNotImplementedError::new_err(
        "parse_amber_trajectory requires proxide built with the 'xtc' feature",
    ))
}

/// One format's policy: `{res_name: (layout_residue, {structure_atom: layout_atom})}`.
type FormatPolicy = std::collections::BTreeMap<
    &'static str,
    (
        &'static str,
        std::collections::BTreeMap<&'static str, &'static str>,
    ),
>;

/// Per-format residue alias policies, `{format: {res_name: (layout_residue, {structure_atom: layout_atom})}}`.
/// Private: the writers build their reverse maps from it, so they cannot drift from the formatters.
#[pyfunction]
pub fn _layout_aliases() -> std::collections::BTreeMap<&'static str, FormatPolicy> {
    let mut out = std::collections::BTreeMap::new();
    for (format, policy) in [
        ("Atom14", formatters::residue_policy::ATOM14_ALIASES),
        ("Atom37", formatters::residue_policy::ATOM37_ALIASES),
    ] {
        let table = policy
            .iter()
            .map(|alias| {
                (
                    alias.res_name,
                    (
                        alias.layout_residue,
                        alias.renames.iter().copied().collect(),
                    ),
                )
            })
            .collect();
        out.insert(format, table);
    }
    out
}

/// Residues the writers emit as HETATM. Private, see `_layout_aliases`.
#[pyfunction]
pub fn _hetatm_residues() -> Vec<&'static str> {
    formatters::residue_policy::HETATM_RESIDUES.to_vec()
}

/// Reports disulfide contradictions from the protonation pass for one file.
///
/// A contradiction is an SG-SG pair whose input carries a thiol hydrogen. Its names are
/// kept as written. `contradictions` pairs each one with its model id. With `raise`
/// (parameterize_md, which needs the bonds resolved) this is a ValueError. Otherwise it
/// is one UserWarning for the file. The message names the file, and names the model of
/// each entry when the file has more than one model. Same text either way.
fn report_disulfide_contradictions(
    py: Python,
    source: &str,
    contradictions: &[(
        usize,
        crate::processing::protonation::DisulfideContradiction,
    )],
    multi_model: bool,
    raise: bool,
) -> PyResult<()> {
    if contradictions.is_empty() {
        return Ok(());
    }
    let entries: Vec<String> = contradictions
        .iter()
        .map(|(model, c)| {
            if multi_model {
                format!("model {model}: {c}")
            } else {
                c.to_string()
            }
        })
        .collect();
    let msg = format!(
        "{source}: {} disulfide contradiction(s), the input names are kept: {}",
        entries.len(),
        entries.join("; ")
    );
    if raise {
        return Err(pyo3::exceptions::PyValueError::new_err(msg));
    }
    PyErr::warn_bound(
        py,
        &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
        &msg,
        1,
    )
}

/// Emit a silenceable `UserWarning` when Atom37 formats UNK-typed residues.
fn warn_unk_atom37(py: Python, unk_residues: &[(usize, String)]) -> PyResult<()> {
    if unk_residues.is_empty() {
        return Ok(());
    }
    let (count, summary) = formatters::format_residue_summary(unk_residues);
    let msg = format!(
        "{} residues typed as UNK in Atom37 (atoms still placed by name): {}",
        count, summary
    );
    PyErr::warn_bound(
        py,
        &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
        &msg,
        1,
    )
}

/// Format-cache counters (hits, misses, entries) for tests. Private: not in `__all__`.
#[pyfunction]
pub fn _format_cache_stats() -> (u64, u64, usize) {
    formatters::cache::cache_stats()
}

/// Parse a structure file (PDB/mmCIF) into a format suitable for the Protein class.
///
/// `numbering` (`"auth"` | `"label"`, default `"auth"`) selects the mmCIF chain and
/// residue numbering; it is ignored for PDB input but still validated.
#[pyfunction]
#[pyo3(signature = (path, spec=None, numbering="auth"))]
pub fn parse_structure(
    py: Python,
    path: String,
    spec: Option<Bound<'_, PyOutputSpec>>,
    numbering: &str,
) -> PyResult<PyObject> {
    let spec = spec.map(|s| s.borrow().inner.clone()).unwrap_or_default();
    refuse_add_hydrogens(&spec)?;
    let numbering = parse_numbering(numbering)?;
    let _ = processing::AltlocMode::parse(&spec.altloc)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    // Check cache (only if features are simple). The cache key has no model
    // selection in it, so a parse that selects models is never cached or
    // served from cache: models=[2] would otherwise answer a later
    // all-models request with model 2 alone.
    let should_cache = spec.enable_caching
        && spec.models.is_none()
        && !spec.compute_rbf
        && !spec.compute_electrostatics
        && !spec.compute_vdw
        && !spec.parameterize_md
        && !spec.infer_bonds
        && !spec.add_hydrogens;

    // With caching on, read the file once: the cache key and the parse both use these
    // bytes, so the stored entry always describes what was parsed even if the file
    // changes on disk. With caching off the parser streams the file as before.
    let bytes: Option<Vec<u8>> = if should_cache {
        Some(py.allow_threads(|| std::fs::read(&path)).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Structure parsing failed: {}", e))
        })?)
    } else {
        None
    };

    let is_cif = detect_mmcif(&path, bytes.as_deref());
    // The numbering changes what an mmCIF parse returns, so it is part of the
    // cache key for mmCIF input (PDB parses do not depend on it and share entries).
    let options = if is_cif {
        format!(
            "{};numbering={}",
            formatters::cache::options_key(&spec),
            numbering.as_str()
        )
    } else {
        formatters::cache::options_key(&spec)
    };

    let cache_key = match &bytes {
        Some(buf) => match formatters::CacheKey::from_bytes(&path, buf, &options) {
            Ok(key) => Some(key),
            Err(e) => {
                log::debug!("Not caching {}: cannot fingerprint it ({})", path, e);
                None
            }
        },
        None => None,
    };
    if let Some(key) = &cache_key {
        if let Some(cached) = formatters::get_cached(key) {
            log::debug!("Cache hit for {}", path);
            if let Some(ref unk) = cached.unk_residues {
                warn_unk_atom37(py, unk)?;
            }
            // Caching is off for parameterize_md, so a cached structure read no force
            // field: nothing was skipped, and the key is None as on a fresh parse without one.
            let dict = cached.to_py_dict(py)?;
            dict.set_item("unread_force_field_elements", py.None())?;
            return Ok(dict.into_py(py));
        }
    }

    // 1. Parse PDB or mmCIF: from the buffer when caching, else from the file
    let (raw_data_all, model_ids) = py
        .allow_threads(|| {
            let parsed = match &bytes {
                Some(buf) => {
                    let reader = std::io::Cursor::new(&buf[..]);
                    if is_cif {
                        formats::mmcif::parse_mmcif_from_reader_with(reader, numbering)
                    } else {
                        formats::pdb::parse_pdb_from_reader(reader)
                    }
                }
                None => {
                    if is_cif {
                        formats::mmcif::parse_mmcif_file_with(&path, numbering)
                    } else {
                        formats::pdb::parse_pdb_file(&path)
                    }
                }
            };
            parsed.map_err(|e| e.to_string())
        })
        .map_err(|e: String| {
            pyo3::exceptions::PyValueError::new_err(format!("Structure parsing failed: {}", e))
        })?;

    process_models(
        py,
        &path,
        &raw_data_all,
        &model_ids,
        &spec,
        ResidueClassificationConfig::default(),
        cache_key,
    )
}

/// Everything after file parsing -- model selection, residue processing, H addition,
/// MD parameterization, formatting, multi-model stacking and feature computation --
/// shared by [`parse_structure`] (PDB/mmCIF) and [`parse_amber_trajectory`] (AMBER
/// topology + trajectory frames). `cache_key` enables the parse cache: it is the
/// fingerprint of the file the parse read, taken before parsing, and is only given
/// for file-backed inputs.
fn process_models(
    py: Python,
    source: &str,
    raw_data_all: &RawAtomData,
    model_ids: &[usize],
    spec: &spec::OutputSpec,
    classification: ResidueClassificationConfig,
    cache_key: Option<formatters::CacheKey>,
) -> PyResult<PyObject> {
    // The spec decides how modified residues (MSE) are typed; every input path (PDB, mmCIF,
    // AMBER) goes through here, so this is the one place the option reaches the classifier.
    let mut classification = classification;
    classification.modified_residue_typing = spec.modified_residue_typing;
    let conv = spec.unit_system.conversion_spec();
    let target = spec::OutputFormatTarget::from_str(&spec.output_format_target)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let should_cache = cache_key.is_some()
        && spec.enable_caching
        && spec.models.is_none()
        && !spec.compute_rbf
        && !spec.compute_electrostatics
        && !spec.compute_vdw
        && !spec.parameterize_md
        && !spec.infer_bonds
        && !spec.add_hydrogens;

    // 2. Resolve Altlocs, then Identify and Filter Models
    let altloc_mode = processing::AltlocMode::parse(&spec.altloc)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let resolved_pair;
    let (raw_data_resolved, model_ids_resolved): (&RawAtomData, &[usize]) =
        if altloc_mode == processing::AltlocMode::All {
            (raw_data_all, model_ids)
        } else {
            resolved_pair =
                processing::resolve_altlocs_with_models(raw_data_all, model_ids, altloc_mode);
            (&resolved_pair.0, &resolved_pair.1)
        };

    let split_data = processing::models::split_by_model(raw_data_resolved, model_ids_resolved);

    let mut unique_models = Vec::new();
    for &m in model_ids_resolved.iter() {
        if !unique_models.contains(&m) {
            unique_models.push(m);
        }
    }

    // `selected_ids[k]` is the model id of `models_to_process[k]`.
    let mut models_to_process = Vec::new();
    let mut selected_ids: Vec<usize> = Vec::new();
    if let Some(ref req) = spec.models {
        for (i, &m_id) in unique_models.iter().enumerate() {
            if req.contains(&m_id) && i < split_data.len() {
                models_to_process.push(&split_data[i]);
                selected_ids.push(m_id);
            }
        }
    } else {
        // Default: ALL models
        for (i, data) in split_data.iter().enumerate() {
            models_to_process.push(data);
            selected_ids.push(unique_models[i]);
        }
    }

    if models_to_process.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "No models found matching request",
        ));
    }

    // 3. Process Reference Model (First)
    let ref_raw = models_to_process[0];
    let mut processed = ProcessedStructure::from_raw_with_config(ref_raw.clone(), classification)
        .and_then(|s| s.filter_by_output_spec(spec, classification))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Structure processing failed: {}", e))
        })?;

    // Normalize protonation states based on local topology and pH
    let mut disulfide_contradictions: Vec<(usize, _)> =
        crate::processing::protonation::determine_protonation_states(
            &mut processed,
            spec.ph.unwrap_or(7.0),
        )
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Protonation logic failed: {}", e))
        })?
        .into_iter()
        .map(|c| (selected_ids[0], c))
        .collect();

    // 4. Add Hydrogens / Infer Bonds on Reference
    if spec.add_hydrogens {
        log::debug!("Adding hydrogens to reference model...");
        let all_coords = processed.extract_all_coords();
        let all_elements = &processed.raw_atoms.elements;

        // Infer bonds if not provided
        let mut bonds_for_h = geometry::topology::infer_bonds(&all_coords, all_elements, 1.3);

        log::debug!(
            "Calling add_hydrogens_with_relax. relax={}, max_iter={:?}",
            spec.relax_hydrogens,
            spec.relax_max_iterations
        );
        let num_h_added = geometry::hydrogens::add_hydrogens_with_relax(
            &mut processed,
            &mut bonds_for_h,
            spec.relax_hydrogens,
            spec.relax_max_iterations,
        )
        .map(|(n, _, _)| n)
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Hydrogen addition failed: {}", e))
        })?;

        log::debug!("Added {} hydrogens to reference model", num_h_added);

        // Rebuild topology: H atoms are appended at the END of the atom list,
        // making residue_info ranges non-contiguous. rebuild_topology re-sorts
        // atoms by (chain, residue_id) so each residue's atoms are contiguous
        // again, which is required for parameterization to find all atoms.
        if num_h_added > 0 {
            log::debug!("Rebuilding topology for contiguous residue ranges...");
            let (rebuilt, rebuilt_bonds) = crate::processing::residues::rebuild_topology(
                processed,
                bonds_for_h,
                classification,
            )
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Topology rebuild after H addition failed: {}",
                    e
                ))
            })?;
            processed = rebuilt;
            // bonds_for_h is consumed by rebuild; the rebuilt bonds aren't needed
            // further since parameterization infers bonds from templates.
            let _ = rebuilt_bonds;
        }
    } else if spec.infer_bonds {
        // Bonds will be inferred later in section "Topology" if needed
    }

    // Store parameterized structure for later output
    let mut md_params = None;
    // Elements of the force field that proxide skipped, when the spec allows it
    let mut unread_force_field_elements: Option<Vec<String>> = None;

    // --- MD Parameterization (Moved Up) ---
    // Parameterize *before* formatting/features so we can use the parameters
    if spec.parameterize_md {
        if let Some(ref ff_path) = spec.force_field {
            log::debug!("Parameterizing structure with {}", ff_path);

            let options = forcefield::ParseOptions {
                allow_unread_elements: spec.allow_unread_elements,
            };
            let ff = py
                .allow_threads(|| forcefield::parse_forcefield_xml_with(ff_path, options))
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Force field parsing failed: {}",
                        e
                    ))
                })?;
            unread_force_field_elements = Some(ff.unread_elements.clone().unwrap_or_default());

            let param_options = physics::md_params::ParamOptions {
                auto_terminal_caps: spec.auto_terminal_caps,
                missing_mode: match spec.missing_residue_mode {
                    spec::MissingResidueMode::SkipWarn => {
                        physics::md_params::MissingResidueMode::SkipWarn
                    }
                    spec::MissingResidueMode::Fail => physics::md_params::MissingResidueMode::Fail,
                    spec::MissingResidueMode::GaffFallback => {
                        physics::md_params::MissingResidueMode::GaffFallback
                    }
                    spec::MissingResidueMode::ClosestMatch => {
                        physics::md_params::MissingResidueMode::ClosestMatch
                    }
                },
                water_model: spec.water_model.clone(),
                strict: spec.strict_parameterization,
            };

            // Bonds come from the residue templates, not from distances (FR-6a, debt 4681).
            let params = physics::template_topology::parameterize_with_template_bonds(
                &processed,
                &ff,
                &param_options,
            )
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Parameterization failed: {}", e))
            })?;

            processed.raw_atoms.charges = Some(params.charges.clone());
            processed.raw_atoms.sigmas = Some(params.sigmas.clone());
            processed.raw_atoms.epsilons = Some(params.epsilons.clone());

            log::info!(
                "Parameterized {}/{} atoms. Max terms: proper={}, improper={}",
                params.num_parameterized,
                processed.raw_atoms.num_atoms,
                params.max_proper_terms,
                params.max_improper_terms
            );

            md_params = Some(params);
        } else {
            log::warn!("parameterize_md=true but no force_field path provided");
        }
    }

    // 5. Format and Stack
    let (dict, cached_structure) = match spec.coord_format {
        CoordFormat::Atom37 => {
            let _formatter = formatters::Atom37Formatter;
            let ref_formatted =
                formatters::Atom37Formatter::format(&processed, spec).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Formatting failed: {}", e))
                })?;

            warn_unk_atom37(py, &ref_formatted.unk_residues)?;

            let dict = ref_formatted.to_py_dict(py)?;

            // --- Multi-Model Stacking for Atom37 ---
            if models_to_process.len() > 1 {
                let n_res = ref_formatted.coordinates.len() / (37 * 3);
                let n_models = models_to_process.len();

                let mut all_coords = Vec::with_capacity(n_models * n_res * 37 * 3);
                all_coords.extend_from_slice(&ref_formatted.coordinates);
                // Each model's own mask, stacked like the coordinates. This
                // used to emit only the reference model's mask next to the
                // stacked coordinates, so the shapes disagreed and
                // from_rust_dict fell through to "Full" (debt #2355).
                let mut all_masks = Vec::with_capacity(n_models * n_res * 37);
                all_masks.extend_from_slice(&ref_formatted.atom_mask);
                // Per-model B-factors and occupancies stack like the mask.
                let mut all_b = Vec::with_capacity(n_models * n_res * 37);
                all_b.extend_from_slice(&ref_formatted.b_factors);
                let mut all_occ = Vec::with_capacity(n_models * n_res * 37);
                all_occ.extend_from_slice(&ref_formatted.occupancies);

                for (i, m_raw) in models_to_process.iter().enumerate().skip(1) {
                    // We must process each model to map atoms correctly
                    let mut m_processed =
                        ProcessedStructure::from_raw_with_config((*m_raw).clone(), classification)
                            .and_then(|s| s.filter_by_output_spec(spec, classification))
                            .map_err(|e| {
                                pyo3::exceptions::PyValueError::new_err(format!(
                                    "Processing model {} failed: {}",
                                    i + 1,
                                    e
                                ))
                            })?;

                    // Normalize protonation states based on local topology and pH
                    disulfide_contradictions.extend(
                        crate::processing::protonation::determine_protonation_states(
                            &mut m_processed,
                            spec.ph.unwrap_or(7.0),
                        )
                        .map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "Protonation logic failed for model {}: {}",
                                i + 1,
                                e
                            ))
                        })?
                        .into_iter()
                        .map(|c| (selected_ids[i], c)),
                    );

                    if spec.add_hydrogens {
                        // Re-infer for consistent H addition
                        let all_coords = m_processed.extract_all_coords();
                        let all_elements = &m_processed.raw_atoms.elements;
                        let mut m_bonds =
                            geometry::topology::infer_bonds(&all_coords, all_elements, 1.3);
                        let m_h_added = geometry::hydrogens::add_hydrogens_with_relax(
                            &mut m_processed,
                            &mut m_bonds,
                            spec.relax_hydrogens,
                            spec.relax_max_iterations,
                        )
                        .map(|(n, _, _)| n)
                        .map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "H-add model {}: {}",
                                i + 1,
                                e
                            ))
                        })?;
                        if m_h_added > 0 {
                            let (rebuilt, rebuilt_bonds) =
                                crate::processing::residues::rebuild_topology(
                                    m_processed,
                                    m_bonds,
                                    classification,
                                )
                                .map_err(|e| {
                                    pyo3::exceptions::PyValueError::new_err(format!(
                                        "Topology rebuild after H addition for model {} failed: {}",
                                        i + 1,
                                        e
                                    ))
                                })?;
                            m_processed = rebuilt;
                            let _ = rebuilt_bonds;
                        }
                    }

                    let m_formatted = formatters::Atom37Formatter::format(&m_processed, spec)
                        .map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "Format model {}: {}",
                                i + 1,
                                e
                            ))
                        })?;

                    // Strict check on size
                    if m_formatted.coordinates.len() != ref_formatted.coordinates.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Model {} size mismatch ({} vs {})",
                            i + 1,
                            m_formatted.coordinates.len(),
                            ref_formatted.coordinates.len()
                        )));
                    }
                    // Insertion codes are per residue and the models share one
                    // residue layout, so every model must agree with the reference.
                    if m_formatted.insertion_codes != ref_formatted.insertion_codes {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Model {} insertion codes differ from model 1; \
                             a stacked Atom37 structure needs one set of insertion codes",
                            i + 1
                        )));
                    }
                    all_coords.extend_from_slice(&m_formatted.coordinates);
                    all_masks.extend_from_slice(&m_formatted.atom_mask);
                    all_b.extend_from_slice(&m_formatted.b_factors);
                    all_occ.extend_from_slice(&m_formatted.occupancies);
                }

                // Reshape to (N_models, N_res, 37, 3)
                let flat_array = PyArray1::from_slice_bound(py, &all_coords);
                let shaped = flat_array.reshape((n_models, n_res, 37, 3)).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Reshape failed: {}", e))
                })?;
                let dict_bound = &dict;
                dict_bound.set_item("coordinates", shaped)?;
                let mask_array = PyArray1::from_slice_bound(py, &all_masks);
                let mask_shaped = mask_array.reshape((n_models, n_res, 37)).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Mask reshape failed: {}", e))
                })?;
                dict_bound.set_item("atom_mask", mask_shaped)?;
                for (key, values) in [("b_factors", &all_b), ("occupancies", &all_occ)] {
                    let shaped = PyArray1::from_slice_bound(py, values)
                        .reshape((n_models, n_res, 37))
                        .map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "{key} reshape failed: {e}"
                            ))
                        })?;
                    dict_bound.set_item(key, shaped)?;
                }
                dict_bound.set_item("n_models", n_models)?;
            }

            // The cache stores one model only, so a multi-model result is
            // never cached: a cache hit would otherwise return a different
            // (single-model) structure than the first call did.
            let cached = if should_cache && models_to_process.len() == 1 {
                Some(formatters::CachedStructure {
                    coordinates: ref_formatted.coordinates.clone(),
                    b_factors: Some(ref_formatted.b_factors.clone()),
                    occupancies: Some(ref_formatted.occupancies.clone()),
                    atom_mask: ref_formatted.atom_mask.clone(),
                    aatype: ref_formatted.aatype.clone(),
                    residue_names: Some(ref_formatted.residue_names.clone()),
                    insertion_codes: Some(ref_formatted.insertion_codes.clone()),
                    residue_index: ref_formatted.residue_index.clone(),
                    chain_index: ref_formatted.chain_index.clone(),
                    _num_residues: ref_formatted.aatype.len(),
                    atom_names: None,
                    coord_shape: None,
                    full_per_atom: None,
                    unique_chain_ids: None,
                    unk_residues: Some(ref_formatted.unk_residues.clone()),
                    residue_file_rank: ref_formatted.residue_file_rank.clone(),
                })
            } else {
                None
            };

            (dict, cached)
        }
        CoordFormat::Atom14 => {
            let formatted = formatters::Atom14Formatter::format(&processed, spec).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Formatting failed: {}", e))
            })?;

            // Emit UserWarning if there are unplaced residues
            if !formatted.unplaced_residues.is_empty() {
                let (count, summary) =
                    formatters::format_residue_summary(&formatted.unplaced_residues);
                let msg = format!(
                    "{} residues with atoms but no atom14 layout: {}",
                    count, summary
                );

                PyErr::warn_bound(
                    py,
                    &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
                    &msg,
                    1,
                )?;
            }

            let dict = formatted.to_py_dict(py)?;
            // No multi-model stacking implemented for Atom14 yet
            (dict, None)
        }
        CoordFormat::BackboneOnly => {
            let formatted =
                formatters::BackboneFormatter::format(&processed, spec).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Formatting failed: {}", e))
                })?;
            let dict = formatted.to_py_dict(py)?;
            (dict, None)
        }
        CoordFormat::Full => {
            let formatted = formatters::FullFormatter::format(&processed, spec).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Formatting failed: {}", e))
            })?;

            // Single-model only: a multi-model call warns below, and a cache
            // hit must not silently skip that warning.
            let cached = if should_cache && models_to_process.len() == 1 {
                Some(formatters::CachedStructure {
                    coordinates: formatted.coordinates.clone(),
                    b_factors: Some(formatted.b_factors.clone()),
                    occupancies: Some(formatted.occupancies.clone()),
                    atom_mask: formatted.atom_mask.clone(),
                    aatype: formatted.aatype.clone(),
                    residue_names: None,
                    insertion_codes: None,
                    residue_index: formatted.residue_index.clone(),
                    chain_index: formatted.chain_index.clone(),
                    _num_residues: formatted.aatype.len(),
                    atom_names: Some(formatted.atom_names.clone()),
                    coord_shape: Some(formatted.coord_shape),
                    // The cache-hit dict used to lack these, so a second parse
                    // of the same file returned less than the first
                    // (backlog #5684 / debt #2353).
                    unique_chain_ids: None,
                    unk_residues: None,
                    residue_file_rank: formatted.residue_file_rank.clone(),
                    full_per_atom: Some(formatters::FullPerAtom {
                        atom_residue_ids: formatted.atom_residue_ids.clone(),
                        atom_residue_rows: formatted.atom_residue_rows.clone(),
                        elements: formatted.elements.clone(),
                        res_names: formatted.res_names.clone(),
                        atom_chain_ids: formatted.atom_chain_ids.clone(),
                        insertion_codes: formatted.insertion_codes.clone(),
                        hetero: formatted.hetero.clone(),
                    }),
                })
            } else {
                None
            };

            (formatted.to_py_dict(py)?, cached)
        }
    };

    // Only Atom37 stacks models. Every other format formats the reference
    // model alone; on a multi-model file that used to happen silently (debt
    // #2355), so say so and record which model was used.
    if models_to_process.len() > 1 && spec.coord_format != CoordFormat::Atom37 {
        let msg = format!(
            "{} models present; {:?} output contains only the first of them. Select a \
             model explicitly with OutputSpec(models=[...]) or use CoordFormat.Atom37, \
             which stacks all models.",
            models_to_process.len(),
            spec.coord_format
        );
        PyErr::warn_bound(
            py,
            &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
            &msg,
            1,
        )?;
        dict.set_item("n_models_present", models_to_process.len())?;
    }

    // Downcast to PyDict to add more fields
    let dict_bound = &dict;

    // --- Chain Information ---
    // Expose unique chain IDs corresponding to chain_index
    // chain_index (from formatters) maps to index in this list
    // Build the vocabulary from the SAME map the formatters index through
    // (`processed.chain_indices`, built from sorted chain ids in
    // processing/residues.rs), ordered by index. This used to be the
    // first-appearance order of raw atom chain ids, which disagrees with that
    // map whenever chains are not in sorted order in the file: a file with
    // chain B before A wrote every atom with the other chain's letter
    // (debt #2354 follow-up, found by review 2026-10-01).
    let mut unique_chains: Vec<(usize, String)> = processed
        .chain_indices
        .iter()
        .map(|(cid, &idx)| (idx, cid.clone()))
        .collect();
    unique_chains.sort();
    if let Some(i) = unique_chains
        .iter()
        .enumerate()
        .position(|(i, (idx, _))| i != *idx)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "chain index map is not contiguous at position {i}: {unique_chains:?}"
        )));
    }
    let unique_chains: Vec<String> = unique_chains.into_iter().map(|(_, cid)| cid).collect();

    let unique_chains_list: Vec<&str> = unique_chains.iter().map(|s| s.as_str()).collect();
    dict_bound.set_item("unique_chain_ids", unique_chains_list)?;

    // Disulfide contradictions: raise under parameterize_md, otherwise one warning
    // for the file. A file with contradictions is not cached, so every load reports.
    report_disulfide_contradictions(
        py,
        source,
        &disulfide_contradictions,
        unique_models.len() > 1,
        spec.parameterize_md,
    )?;
    let cached_structure = if disulfide_contradictions.is_empty() {
        cached_structure
    } else {
        None
    };

    // Insert into cache if needed -- after the chain vocabulary exists, so a
    // cache hit returns it too (it used to return chain_ids=None, and the
    // writer then emitted blank chain columns).
    if let (Some(mut cached), Some(key)) = (cached_structure, cache_key) {
        cached.unique_chain_ids = Some(unique_chains.clone());
        formatters::insert_cached(key, cached);
    }

    // Also provide per-atom chain_ids (list of str) for completeness if needed?
    // Or "chain_ids" key usually means unique or per-atom?
    // In RawAtomData it's per-atom.
    // In Atom37 output, we have chain_index (int) per residue.
    // Providing `unique_chain_ids` allows reconstruction.
    dict_bound.set_item("chain_ids", processed.raw_atoms.chain_ids.clone())?; // List[str] per atom

    // --- Geometry Features ---
    if spec.compute_rbf {
        // Extract coordinates
        let ca_coords = processed.extract_ca_coords();
        let backbone_coords = processed.extract_backbone_coords(target);

        // 1. Find neighbors
        let neighbor_indices =
            geometry::neighbors::find_k_nearest_neighbors(&ca_coords, spec.rbf_num_neighbors);

        // Convert neighbors to (N, K) array
        let n_res = neighbor_indices.len();
        let k_neighbors = spec.rbf_num_neighbors;
        let mut flat_neighbors = vec![-1i32; n_res * k_neighbors];

        for (i, neighbors) in neighbor_indices.iter().enumerate() {
            for (j, &neighbor_idx) in neighbors.iter().enumerate() {
                if j < k_neighbors {
                    flat_neighbors[i * k_neighbors + j] = neighbor_idx as i32;
                }
            }
        }

        let neighbors_array = PyArray1::from_slice_bound(py, &flat_neighbors);
        let neighbors_reshaped = neighbors_array.reshape((n_res, k_neighbors)).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Failed to reshape neighbor indices: {}",
                e
            ))
        })?;
        dict_bound.set_item("neighbor_indices", neighbors_reshaped)?;

        // 2. Compute RBF
        let rbf_result = geometry::radial_basis::compute_radial_basis_with_shape(
            &backbone_coords,
            &neighbor_indices,
        );

        // 3. Convert to NumPy (N, K, 400)
        let shape = (rbf_result.shape.0, rbf_result.shape.1, rbf_result.shape.2);
        let flat_array = PyArray1::from_slice_bound(py, &rbf_result.features);
        let rbf_array = flat_array.reshape(shape).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Failed to reshape RBF array: {}", e))
        })?;

        dict_bound.set_item("rbf_features", rbf_array)?;
    }

    // --- Topology (Bonds, Angles, Dihedrals, Impropers) ---
    if spec.infer_bonds {
        let all_coords = processed.extract_all_coords();
        let all_elements = &processed.raw_atoms.elements;

        // Generate full topology with default tolerance 1.3
        let topology =
            proxide_geometry::geometry::topology::generate_topology(&all_coords, all_elements, 1.3);

        // Bonds (N_bonds, 2)
        if !topology.bonds.is_empty() {
            let mut bonds_flat = Vec::with_capacity(topology.bonds.len() * 2);
            for bond in &topology.bonds {
                bonds_flat.push(bond.i);
                bonds_flat.push(bond.j);
            }
            let bonds_array = PyArray1::from_slice_bound(py, &bonds_flat);
            let bonds_reshaped = bonds_array
                .reshape((topology.bonds.len(), 2))
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Failed to reshape bonds: {}",
                        e
                    ))
                })?;
            dict_bound.set_item("bonds", bonds_reshaped)?;
        } else {
            let empty: &[usize] = &[];
            let arr = PyArray1::from_slice_bound(py, empty);
            dict_bound.set_item("bonds", arr.reshape((0, 2)).unwrap())?;
        }

        // Angles (N_angles, 3)
        if !topology.angles.is_empty() {
            let mut angles_flat = Vec::with_capacity(topology.angles.len() * 3);
            for angle in &topology.angles {
                angles_flat.push(angle.i);
                angles_flat.push(angle.j);
                angles_flat.push(angle.k);
            }
            let angles_array = PyArray1::from_slice_bound(py, &angles_flat);
            let angles_reshaped =
                angles_array
                    .reshape((topology.angles.len(), 3))
                    .map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to reshape angles: {}",
                            e
                        ))
                    })?;
            dict_bound.set_item("angles", angles_reshaped)?;
        } else {
            let empty: &[usize] = &[];
            let arr = PyArray1::from_slice_bound(py, empty);
            dict_bound.set_item("angles", arr.reshape((0, 3)).unwrap())?;
        }

        // Proper Dihedrals (N_dihedrals, 4)
        if !topology.proper_dihedrals.is_empty() {
            let mut dihedrals_flat = Vec::with_capacity(topology.proper_dihedrals.len() * 4);
            for dih in &topology.proper_dihedrals {
                dihedrals_flat.push(dih.i);
                dihedrals_flat.push(dih.j);
                dihedrals_flat.push(dih.k);
                dihedrals_flat.push(dih.l);
            }
            let dih_array = PyArray1::from_slice_bound(py, &dihedrals_flat);
            let dih_reshaped = dih_array
                .reshape((topology.proper_dihedrals.len(), 4))
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Failed to reshape dihedrals: {}",
                        e
                    ))
                })?;
            dict_bound.set_item("dihedrals", dih_reshaped)?;
        } else {
            let empty: &[usize] = &[];
            let arr = PyArray1::from_slice_bound(py, empty);
            dict_bound.set_item("dihedrals", arr.reshape((0, 4)).unwrap())?;
        }

        // Improper Dihedrals (N_impropers, 4)
        if !topology.improper_dihedrals.is_empty() {
            let mut impropers_flat = Vec::with_capacity(topology.improper_dihedrals.len() * 4);
            for imp in &topology.improper_dihedrals {
                impropers_flat.push(imp.i);
                impropers_flat.push(imp.j);
                impropers_flat.push(imp.k);
                impropers_flat.push(imp.l);
            }
            let imp_array = PyArray1::from_slice_bound(py, &impropers_flat);
            let imp_reshaped = imp_array
                .reshape((topology.improper_dihedrals.len(), 4))
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Failed to reshape impropers: {}",
                        e
                    ))
                })?;
            dict_bound.set_item("impropers", imp_reshaped)?;
        } else {
            let empty: &[usize] = &[];
            let arr = PyArray1::from_slice_bound(py, empty);
            dict_bound.set_item("impropers", arr.reshape((0, 4)).unwrap())?;
        }
    }

    // --- Molecule Type ---
    // 0=Protein, 1=Ligand, 2=Solvent, 3=Ion
    let mol_type_array = PyArray1::from_slice_bound(py, &processed.molecule_type);
    dict_bound.set_item("molecule_type", mol_type_array)?;
    if spec.compute_electrostatics {
        if let Some(ref charges) = processed.raw_atoms.charges {
            // Ensure charges match atoms
            if charges.len() == processed.raw_atoms.num_atoms {
                let mut backbone_coords = processed.extract_backbone_coords(target);
                let all_coords = processed.extract_all_coords();
                let backbone_charges = processed.extract_backbone_charges(target);

                // Infer missing CB positions (e.g. for Glycine or snippets)
                for res_bb in backbone_coords.iter_mut() {
                    if res_bb[3][0].is_nan() {
                        // 3 is CB_INDEX
                        res_bb[3] = physics::frame::compute_c_beta(res_bb[0], res_bb[1], res_bb[2]);
                    }
                }

                // Compute 3D forces at backbone atoms
                let forces = physics::electrostatics::compute_coulomb_forces_at_backbone(
                    &backbone_coords,
                    &all_coords,
                    &backbone_charges,
                    charges,
                );

                // Project forces onto local backbone frames
                // Result is flat vector (N_res * 5)
                let features = physics::frame::project_backbone_forces(&forces, &backbone_coords);

                // Shape (N_res, 5)
                let shape = (backbone_coords.len(), 5);
                let flat_array = PyArray1::from_slice_bound(py, &features);
                let array = flat_array.reshape(shape).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Failed to reshape electrostatics array: {}",
                        e
                    ))
                })?;

                dict_bound.set_item("electrostatic_features", array)?;
            } else {
                log::warn!("Charge count mismatch, skipping electrostatics");
            }
        } else {
            log::warn!("No charges found in structure, skipping electrostatics");
        }
    }

    if spec.compute_vdw {
        let mut backbone_coords = processed.extract_backbone_coords(target);
        let all_coords = processed.extract_all_coords();

        // Infer missing CB positions
        for res_bb in backbone_coords.iter_mut() {
            if res_bb[3][0].is_nan() {
                // 3 is CB_INDEX
                res_bb[3] = physics::frame::compute_c_beta(res_bb[0], res_bb[1], res_bb[2]);
            }
        }

        // Get LJ parameters - either from structure (parameterize_md) or defaults
        let (all_sigmas, all_epsilons): (Vec<f32>, Vec<f32>) =
            if let (Some(ref sigmas), Some(ref epsilons)) =
                (&processed.raw_atoms.sigmas, &processed.raw_atoms.epsilons)
            {
                (sigmas.clone(), epsilons.clone())
            } else {
                // Use default values for all atoms
                let n_atoms = all_coords.len();
                let default_sigmas = vec![physics::constants::DEFAULT_SIGMA; n_atoms];
                let default_epsilons = vec![physics::constants::DEFAULT_EPSILON; n_atoms];
                (default_sigmas, default_epsilons)
            };

        let backbone_sigmas = processed.extract_backbone_sigmas(target);
        let backbone_epsilons = processed.extract_backbone_epsilons(target);

        // Compute 3D forces
        let forces = physics::vdw::compute_lj_forces_at_backbone(
            &backbone_coords,
            &all_coords,
            &backbone_sigmas,
            &backbone_epsilons,
            &all_sigmas,
            &all_epsilons,
        );

        // Project forces onto local backbone frames
        let features = physics::frame::project_backbone_forces(&forces, &backbone_coords);

        // Shape (N_res, 5)
        let shape = (backbone_coords.len(), 5);
        let flat_array = PyArray1::from_slice_bound(py, &features);
        let array = flat_array.reshape(shape).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Failed to reshape VdW array: {}", e))
        })?;

        dict_bound.set_item("vdw_features", array)?;
    }

    // Force-field elements skipped on purpose: None when no force field was read, else a tuple
    dict_bound.set_item(
        "unread_force_field_elements",
        unread_force_field_elements
            .as_ref()
            .map(|names| pyo3::types::PyTuple::new_bound(py, names)),
    )?;

    // --- Output MD Parameters ---
    if let Some(params) = md_params {
        dict_bound.set_item("charges", PyArray1::from_slice_bound(py, &params.charges))?;
        let mut sigmas_conv = params.sigmas.clone();
        scale_all(&mut sigmas_conv, conv.length);
        dict_bound.set_item("sigmas", PyArray1::from_slice_bound(py, &sigmas_conv))?;
        let mut epsilons_conv = params.epsilons.clone();
        scale_all(&mut epsilons_conv, conv.energy);
        dict_bound.set_item("epsilons", PyArray1::from_slice_bound(py, &epsilons_conv))?;

        if let Some(ref radii) = params.radii {
            let mut radii_flat = radii.clone();
            scale_all(&mut radii_flat, conv.length);
            dict_bound.set_item(
                "gbsa_radii",
                PyArray1::from_slice_bound(py, radii_flat.as_slice()),
            )?;
        }
        if let Some(ref scales) = params.scales {
            dict_bound.set_item(
                "gbsa_scales",
                PyArray1::from_slice_bound(py, scales.as_slice()),
            )?;
        }

        if !params.bonds.is_empty() {
            let mut flat = Vec::with_capacity(params.bonds.len() * 2);
            for b in &params.bonds {
                flat.extend_from_slice(b);
            }
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item("bonds", arr.reshape((params.bonds.len(), 2)).unwrap())?;
        }
        if !params.bond_params.is_empty() {
            let mut flat = Vec::with_capacity(params.bond_params.len() * 2);
            for p in &params.bond_params {
                flat.extend_from_slice(p);
            }
            scale_col(&mut flat, 2, COL_BOND_LENGTH, conv.length);
            scale_col(&mut flat, 2, COL_BOND_K, conv.bond_k);
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "bond_params",
                arr.reshape((params.bond_params.len(), 2)).unwrap(),
            )?;
        }
        if !params.angles.is_empty() {
            let mut flat = Vec::with_capacity(params.angles.len() * 3);
            for x in &params.angles {
                flat.extend_from_slice(x);
            }
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item("angles", arr.reshape((params.angles.len(), 3)).unwrap())?;
        }
        if !params.angle_params.is_empty() {
            let mut flat = Vec::with_capacity(params.angle_params.len() * 2);
            for p in &params.angle_params {
                flat.extend_from_slice(p);
            }
            scale_col(&mut flat, 2, COL_ANGLE_K, conv.angle_k);
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "angle_params",
                arr.reshape((params.angle_params.len(), 2)).unwrap(),
            )?;
        }
        if !params.dihedrals.is_empty() {
            let mut flat = Vec::with_capacity(params.dihedrals.len() * 4);
            for x in &params.dihedrals {
                flat.extend_from_slice(x);
            }
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "dihedrals",
                arr.reshape((params.dihedrals.len(), 4)).unwrap(),
            )?;
        }
        if !params.dihedral_params.is_empty() {
            let mut flat = Vec::with_capacity(params.dihedral_params.len() * 3);
            for p in &params.dihedral_params {
                flat.extend_from_slice(p);
            }
            scale_col(&mut flat, 3, COL_TORSION_K, conv.energy);
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "dihedral_params",
                arr.reshape((params.dihedrals.len(), params.max_proper_terms, 3))
                    .unwrap(),
            )?;
        }
        if !params.impropers.is_empty() {
            let mut flat = Vec::with_capacity(params.impropers.len() * 4);
            for x in &params.impropers {
                flat.extend_from_slice(x);
            }
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "impropers",
                arr.reshape((params.impropers.len(), 4)).unwrap(),
            )?;
        }
        if !params.improper_params.is_empty() {
            let mut flat = Vec::with_capacity(params.improper_params.len() * 3);
            for p in &params.improper_params {
                flat.extend_from_slice(p);
            }
            scale_col(&mut flat, 3, COL_TORSION_K, conv.energy);
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "improper_params",
                arr.reshape((params.impropers.len(), params.max_improper_terms, 3))
                    .unwrap(),
            )?;
        } else {
            // L1: no parameterized impropers. The topology-only list written above has
            // (i, j, k, l) with the centre at index 1, a different meaning from the
            // parameterized `(a, b, centre, c)`. Return an empty (0, 4), not that list.
            let empty: &[usize] = &[];
            let arr = PyArray1::from_slice_bound(py, empty);
            dict_bound.set_item("impropers", arr.reshape((0, 4)).unwrap())?;
            let empty_terms: &[f32] = &[];
            let arr = PyArray1::from_slice_bound(py, empty_terms);
            dict_bound.set_item("improper_params", arr.reshape((0, 0, 3)).unwrap())?;
        }

        if !params.pairs_14.is_empty() {
            let mut flat = Vec::with_capacity(params.pairs_14.len() * 2);
            for x in &params.pairs_14 {
                flat.extend_from_slice(x);
            }
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item("pairs_14", arr.reshape((params.pairs_14.len(), 2)).unwrap())?;
        }

        if !params.resolved_nonbonded_14_params.is_empty() {
            let mut flat = Vec::with_capacity(params.resolved_nonbonded_14_params.len() * 3);
            for x in &params.resolved_nonbonded_14_params {
                flat.extend_from_slice(x);
            }
            scale_col(&mut flat, 3, COL_EXCEPTION_SIGMA, conv.length);
            scale_col(&mut flat, 3, COL_EXCEPTION_EPSILON, conv.energy);
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "exception_14_params",
                arr.reshape((params.resolved_nonbonded_14_params.len(), 3))
                    .unwrap(),
            )?;
        }

        if !params.cmap_torsions.is_empty() {
            let mut flat = Vec::with_capacity(params.cmap_torsions.len() * 5);
            for x in &params.cmap_torsions {
                flat.extend_from_slice(x);
            }
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "cmap_torsions",
                arr.reshape((params.cmap_torsions.len(), 5)).unwrap(),
            )?;
        }

        if !params.cmap_map_indices.is_empty() {
            let arr = PyArray1::from_slice_bound(py, &params.cmap_map_indices);
            dict_bound.set_item("cmap_indices", arr)?;
        }

        if !params.cmap_grids.is_empty() {
            // CMAP energy grids: (N_maps, grid_size, grid_size)
            // Converted by scale_col/scale_all calls above; arrives at Python boundary in the target unit system.
            let n_maps = params.cmap_grids.len();
            let grid_size = params.cmap_grids[0].size;
            let mut flat = Vec::with_capacity(n_maps * grid_size * grid_size);
            for grid in &params.cmap_grids {
                for val in &grid.energies {
                    flat.push(*val);
                }
            }
            scale_all(&mut flat, conv.energy);
            let arr = PyArray1::from_slice_bound(py, &flat);
            dict_bound.set_item(
                "cmap_energy_grids",
                arr.reshape((n_maps, grid_size, grid_size)).unwrap(),
            )?;
        }

        let atom_types: Vec<&str> = params.atom_types.iter().map(|s| s.as_str()).collect();
        dict_bound.set_item("atom_types", atom_types)?;
        dict_bound.set_item("num_parameterized", params.num_parameterized)?;
        dict_bound.set_item("num_skipped", params.num_skipped)?;

        // Never let a caller silently receive charge=0/sigma=0/epsilon=0 for
        // atoms this pipeline didn't confidently parameterize (see
        // `MDParameters::unparameterized_atoms`). Always emit the field --
        // an empty array is the positive "everything was parameterized"
        // signal -- and always warn loudly when it's non-empty (strict mode
        // already turned this into a hard error before we got here).
        dict_bound.set_item(
            "unparameterized_atoms",
            PyArray1::from_slice_bound(py, &params.unparameterized_atoms),
        )?;
        dict_bound.set_item("num_unparameterized", params.unparameterized_atoms.len())?;
        // (residue index, template atom name) for every template atom a residue lacks.
        // Present (possibly empty) only when the parameterizer ran: a Protein without the
        // key has missing-atom status unknown, not "none missing".
        dict_bound.set_item(
            "missing_template_atoms",
            params.missing_template_atoms.clone(),
        )?;
        // (residue index, residue name) for every residue that has a template but does not match
        // it as a graph. Present only when the parameterizer ran, like the lists around it.
        dict_bound.set_item(
            "unmatched_template_residues",
            params.unmatched_template_residues.clone(),
        )?;
        // Gap lists from the same parameterizer run, so they are present (possibly empty) only
        // when it ran. Atom lists index the atoms; bond and angle lists index `bonds` and
        // `angles` above. An absent key is unknown, never "nothing missing".
        dict_bound.set_item("missing_charge_atoms", params.missing_charge_atoms.clone())?;
        dict_bound.set_item(
            "missing_nonbonded_atoms",
            params.missing_nonbonded_atoms.clone(),
        )?;
        dict_bound.set_item("missing_bond_params", params.missing_bond_params.clone())?;
        dict_bound.set_item("missing_angle_params", params.missing_angle_params.clone())?;
        // GBSA atoms with no entry for their type, water included. Present whenever the parameterizer
        // ran; empty for a file without GBSA entries, where radii and scales are absent (FR-12).
        dict_bound.set_item("missing_gbsa_atoms", params.missing_gbsa_atoms.clone())?;
    }

    // --- GAFF Typing (if requested) ---
    if let Some(ref ff) = spec.force_field {
        if ff.to_lowercase() == "gaff" {
            log::info!("Assigning GAFF atom types...");
            let all_coords = processed.extract_all_coords();
            let all_elements = &processed.raw_atoms.elements;
            // Infer topology for typing
            let topology = proxide_geometry::geometry::topology::generate_topology(
                &all_coords,
                all_elements,
                1.3,
            );
            let gaff = proxide_gaff::gaff::GaffParameters::new();
            let types = proxide_gaff::gaff::assign_gaff_types(all_elements, &topology, &gaff);
            dict_bound.set_item("atom_types", types)?;
        }
    }

    Ok(dict.into_py(py))
}

/// Project a parsed structure to MPNNBatch format for training
///
/// This function:
/// 1. Parses the structure file (PDB/mmCIF/FoldComp)
/// 2. Optionally applies Gaussian noising to coordinates
/// 3. Computes RBF features from backbone geometry
/// 4. Optionally computes physics features from force field parameters
///
/// Returns a dict with keys: aatype, residue_index, chain_index, mask,
/// rbf_features, neighbor_indices, physics_features (optional)
///
/// `modified_residue_typing` (`"parent_residue"` | `"unknown"`, default
/// `"parent_residue"`) sets how MSE is typed in `aatype`, as the `OutputSpec` field of
/// the same name does for `parse_structure`.
#[pyfunction]
#[pyo3(signature = (path, num_neighbors=30, noise_std=None, noise_seed=0, compute_physics=false, numbering="auth", modified_residue_typing="parent_residue"))] // gitleaks:allow (signature default, not a secret)
pub fn project_to_mpnn_batch(
    py: Python,
    path: String,
    num_neighbors: usize,
    noise_std: Option<f32>,
    noise_seed: u64,
    compute_physics: bool,
    numbering: &str,
    modified_residue_typing: &str,
) -> PyResult<PyObject> {
    use numpy::PyArray1;
    use numpy::PyArrayMethods;
    let numbering = parse_numbering(numbering)?;
    let classification = ResidueClassificationConfig {
        modified_residue_typing: processing::ModifiedResidueTyping::from_name(
            modified_residue_typing,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?,
        ..Default::default()
    };
    // 1. Parse the structure
    let (raw_data_all, model_ids) = if path.ends_with(".cif") || path.ends_with(".mmcif") {
        formats::mmcif::parse_mmcif_file_with(&path, numbering).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("mmCIF parsing failed: {}", e))
        })?
    } else if path.ends_with(".fcz") {
        // FoldComp
        #[cfg(feature = "foldcomp")]
        {
            let _system = formats::foldcomp::read_foldcomp(&path).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("FoldComp parsing failed: {}", e))
            })?;
        }
        // Convert AtomicSystem to RawAtomData
        return Err(pyo3::exceptions::PyValueError::new_err(
            "FoldComp projection not yet implemented - use parse_structure instead",
        ));
    } else {
        formats::pdb::parse_pdb_file(&path).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("PDB parsing failed: {}", e))
        })?
    };

    // 2. Get first model
    let first_model = model_ids.first().copied().unwrap_or(1);
    let filtered = processing::filter_models(&raw_data_all, &model_ids, &[first_model]);

    // 3. Process structure
    let mut structure = ProcessedStructure::from_raw_with_config(filtered, classification)
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Structure processing failed: {}", e))
        })?;

    // Normalize protonation states
    let default_ph = 7.0; // PDB default
    let contradictions =
        crate::processing::protonation::determine_protonation_states(&mut structure, default_ph)
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Protonation logic failed: {}", e))
            })?;
    // Projection has no parameterisation step to fail, so contradictions only warn.
    // Only the first model is projected, so its id tags the entries; one model, no tag.
    let tagged: Vec<_> = contradictions
        .into_iter()
        .map(|c| (first_model, c))
        .collect();
    report_disulfide_contradictions(py, &path, &tagged, false, false)?;

    // 4. Project to MPNNBatch
    let result = processing::project_to_mpnn_batch(
        &structure,
        num_neighbors,
        noise_std,
        noise_seed,
        compute_physics,
    )
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Projection failed: {}", e)))?;

    // 5. Build Python dict
    let dict = pyo3::types::PyDict::new_bound(py);

    dict.set_item("aatype", PyArray1::from_slice_bound(py, &result.aatype))?;
    dict.set_item(
        "residue_index",
        PyArray1::from_slice_bound(py, &result.residue_index),
    )?;
    dict.set_item(
        "chain_index",
        PyArray1::from_slice_bound(py, &result.chain_index),
    )?;
    dict.set_item("mask", PyArray1::from_slice_bound(py, &result.mask))?;

    // RBF features: reshape to (N_res, K, 400)
    let rbf_array = PyArray1::from_slice_bound(py, &result.rbf_features);
    let rbf_shaped = rbf_array
        .reshape((result.n_residues, result.n_neighbors, 400))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("RBF reshape failed: {}", e))
        })?;
    dict.set_item("rbf_features", rbf_shaped)?;

    // Neighbor indices: reshape to (N_res, K)
    let neighbors_array = PyArray1::from_slice_bound(py, &result.neighbor_indices);
    let neighbors_shaped = neighbors_array
        .reshape((result.n_residues, result.n_neighbors))
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Neighbors reshape failed: {}", e))
        })?;
    dict.set_item("neighbor_indices", neighbors_shaped)?;

    // Physics features if present: reshape to (N_res, 15)
    if let Some(ref feats) = result.physics_features {
        let phys_array = PyArray1::from_slice_bound(py, feats);
        let phys_shaped = phys_array.reshape((result.n_residues, 15)).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Physics reshape failed: {}", e))
        })?;
        dict.set_item("physics_features", phys_shaped)?;
    }

    dict.set_item("n_residues", result.n_residues)?;
    dict.set_item("n_neighbors", result.n_neighbors)?;

    Ok(dict.into_py(py))
}

/// FoldComp Database accessor
#[pyclass]
#[cfg(feature = "foldcomp")]
pub struct FoldCompDatabase {
    inner: formats::foldcomp::db::FoldCompDb,
}

#[pymethods]
#[cfg(feature = "foldcomp")]
impl FoldCompDatabase {
    #[new]
    pub fn new(path: String) -> PyResult<Self> {
        let db = formats::foldcomp::db::FoldCompDb::open(&path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("Failed to open FoldComp database: {}", e))
        })?;
        Ok(FoldCompDatabase { inner: db })
    }

    pub fn get(&self, id: u32) -> PyResult<PyAtomicSystem> {
        self.inner
            .get(id)
            .map(PyAtomicSystem::from_core)
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Failed to retrieve ID {}: {}",
                    id, e
                ))
            })
    }

    pub fn get_by_name(&self, name: String) -> PyResult<PyAtomicSystem> {
        self.inner
            .get_by_name(&name)
            .map(PyAtomicSystem::from_core)
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Failed to retrieve entry {}: {}",
                    name, e
                ))
            })
    }

    pub fn __len__(&self) -> usize {
        self.inner.keys.len()
    }

    pub fn __contains__(&self, name: String) -> bool {
        self.inner.lookup.contains_key(&name)
    }
}
