#![allow(clippy::useless_conversion)]
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

// Import the wrapper modules
mod bindings {
    pub mod atomic_system;
    pub mod conversion;
    pub mod spec;
}

mod py_chemistry;
mod py_forcefield;
mod py_geometry;
mod py_hdf5;
mod py_jaccard;
mod py_parsers;
mod py_stream;
mod py_tmalign;
mod py_trajectory;
mod py_xtc_reader;

// Internal re-exports of core modules
pub(crate) use proxide_rs::{
    chem, forcefield, formats, formatters, geometry, physics, processing, spec,
};

// Import wrapper types
use bindings::atomic_system::PyAtomicSystem;
use bindings::spec::{
    PyCoordFormat, PyErrorMode, PyHydrogenSource, PyMissingResidueMode, PyOutputSpec, PyUnitSystem,
};

/// Fetch wrappers release the GIL while they block on the network: the HTTP
/// client runs on its own runtime thread, which may log through pyo3-log and
/// needs the GIL to do so. Holding it across the download deadlocks.
/// Wrapper for proxide_rs::io::fetching::fetch_rcsb
#[cfg(feature = "fetching")]
#[pyfunction]
#[pyo3(signature = (id, output_dir = ".cache", format_type = "cif"))]
fn fetch_rcsb(py: Python<'_>, id: &str, output_dir: &str, format_type: &str) -> PyResult<String> {
    py.allow_threads(|| proxide_rs::io::fetching::fetch_rcsb(id, output_dir, format_type))
        .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
}

/// Wrapper for proxide_rs::io::fetching::fetch_md_cath
#[cfg(feature = "fetching")]
#[pyfunction]
#[pyo3(signature = (id, output_dir = ".cache"))]
fn fetch_md_cath(py: Python<'_>, id: &str, output_dir: &str) -> PyResult<String> {
    py.allow_threads(|| proxide_rs::io::fetching::fetch_md_cath(id, output_dir))
        .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
}

/// Wrapper for proxide_rs::io::fetching::fetch_afdb
#[cfg(feature = "fetching")]
#[pyfunction]
// Default must match AFDB_DEFAULT_VERSION in src/proxide/io/fetching.py.
#[pyo3(signature = (id, output_dir = ".cache", version = 6))]
fn fetch_afdb(py: Python<'_>, id: &str, output_dir: &str, version: u32) -> PyResult<String> {
    py.allow_threads(|| proxide_rs::io::fetching::fetch_afdb(id, output_dir, version))
        .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
}

/// Wrapper for proxide_rs::io::fetching::fetch_foldcomp_database
#[cfg(feature = "fetching")]
#[pyfunction]
#[pyo3(signature = (db_name, output_dir = ".cache", download_chunks = 1))]
fn fetch_foldcomp_database(
    py: Python<'_>,
    db_name: &str,
    output_dir: &str,
    download_chunks: usize,
) -> PyResult<String> {
    py.allow_threads(|| {
        proxide_rs::io::fetching::fetch_foldcomp_database(db_name, output_dir, download_chunks)
    })
    .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)
}

/// Python module
#[pymodule]
fn _proxider(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyo3_log::init();

    // Initialize fragment library eagerly to avoid GIL deadlock
    proxide_rs::geometry::hydrogens::init_fragment_library();

    // Structure parsing functions (from py_parsers)
    m.add_function(wrap_pyfunction!(py_parsers::parse_pdb, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::parse_mmcif, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::parse_mmcif_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::parse_pqr, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::parse_parm7, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::parse_amber_trajectory, m)?)?;
    #[cfg(feature = "foldcomp")]
    m.add_function(wrap_pyfunction!(py_parsers::parse_foldcomp, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::parse_structure, m)?)?;
    m.add("ADD_HYDROGENS_REFUSED", py_parsers::ADD_HYDROGENS_REFUSED)?;
    m.add_function(wrap_pyfunction!(py_parsers::_resolve_altlocs, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::_format_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::_layout_aliases, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::_hetatm_residues, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::project_to_mpnn_batch, m)?)?;

    // Sequence + tree parsing (from py_parsers) and MinHash distances (from py_jaccard)
    m.add_function(wrap_pyfunction!(py_parsers::read_fasta, m)?)?;
    m.add_function(wrap_pyfunction!(py_parsers::read_newick, m)?)?;
    m.add_function(wrap_pyfunction!(py_jaccard::jaccard_distance_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py_tmalign::tm_align, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_tmalign::tm_scores_fixed_correspondence,
        m
    )?)?;

    // Force field functions (from py_forcefield)
    m.add_function(wrap_pyfunction!(py_forcefield::load_forcefield, m)?)?;

    // Trajectory parsing functions (from py_trajectory)
    #[cfg(feature = "xtc")]
    m.add_function(wrap_pyfunction!(py_trajectory::parse_xtc, m)?)?;
    m.add_function(wrap_pyfunction!(py_trajectory::parse_dcd, m)?)?;
    m.add_function(wrap_pyfunction!(py_trajectory::parse_trr, m)?)?;
    m.add_function(wrap_pyfunction!(py_trajectory::parse_mdc, m)?)?;

    // Lazy/parallel XTC reading (from py_xtc_reader) — stride + atom-selection
    // random-access reads via the XtcReader offset cursor / read_frames_parallel.
    #[cfg(feature = "xtc")]
    m.add_function(wrap_pyfunction!(py_xtc_reader::read_xtc_lazy, m)?)?;
    #[cfg(feature = "xtc")]
    m.add_function(wrap_pyfunction!(py_xtc_reader::read_xtc_parallel, m)?)?;
    #[cfg(feature = "xtc")]
    m.add_function(wrap_pyfunction!(py_xtc_reader::frame_count, m)?)?;
    #[cfg(feature = "xtc")]
    m.add_function(wrap_pyfunction!(py_xtc_reader::n_atoms, m)?)?;
    #[cfg(all(feature = "xtc", feature = "parallel"))]
    m.add_function(wrap_pyfunction!(py_xtc_reader::read_xtc_ca_distogram, m)?)?;

    // HDF5 parsing functions (from py_hdf5)
    #[cfg(feature = "hdf5")]
    {
        m.add_function(wrap_pyfunction!(py_hdf5::parse_mdtraj_h5_metadata, m)?)?;
        m.add_function(wrap_pyfunction!(py_hdf5::parse_mdtraj_h5_frame, m)?)?;
        m.add_function(wrap_pyfunction!(py_hdf5::parse_mdcath_metadata, m)?)?;
        m.add_function(wrap_pyfunction!(py_hdf5::get_mdcath_replicas, m)?)?;
        m.add_function(wrap_pyfunction!(py_hdf5::parse_mdcath_frame, m)?)?;
    }

    // Chemistry utilities (from py_chemistry)
    m.add_function(wrap_pyfunction!(py_chemistry::assign_masses, m)?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::assign_espaloma_charges, m)?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::assign_gaff_atom_types, m)?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::assign_mbondi2_radii, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_chemistry::assign_obc2_scaling_factors,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        py_chemistry::assign_mbondi2_radii_with_provenance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        py_chemistry::assign_obc2_scaling_factors_with_provenance,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::mbondi2_table_info, m)?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::get_water_model, m)?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::compute_bicubic_params, m)?)?;
    m.add_function(wrap_pyfunction!(py_chemistry::parameterize_molecule, m)?)?;
    #[cfg(feature = "ligand-frame")]
    m.add_class::<py_chemistry::PyLigandTopology>()?;
    #[cfg(feature = "ligand-frame")]
    m.add_function(wrap_pyfunction!(
        py_chemistry::canonicalize_ligand_topology,
        m
    )?)?;
    #[cfg(feature = "ligand-frame")]
    m.add_function(wrap_pyfunction!(
        py_chemistry::extract_ligand_frame_coordinates,
        m
    )?)?;

    // General geometry utilities (from py_geometry)
    m.add_function(wrap_pyfunction!(py_geometry::radius_of_gyration, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_geometry::weighted_radius_of_gyration,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_geometry::kabsch_rmsd, m)?)?;
    m.add_function(wrap_pyfunction!(py_geometry::kabsch_rmsd_batch, m)?)?;

    // Register Python wrappers
    m.add_class::<PyAtomicSystem>()?;
    m.add_class::<PyOutputSpec>()?;
    m.add_class::<PyCoordFormat>()?;
    m.add_class::<PyErrorMode>()?;
    m.add_class::<PyMissingResidueMode>()?;
    m.add_class::<PyHydrogenSource>()?;
    m.add_class::<PyUnitSystem>()?;

    #[cfg(feature = "foldcomp")]
    m.add_class::<py_parsers::FoldCompDatabase>()?;

    // Fetching functions (using wrappers)
    #[cfg(feature = "fetching")]
    {
        m.add_function(wrap_pyfunction!(fetch_rcsb, m)?)?;
        m.add_function(wrap_pyfunction!(fetch_md_cath, m)?)?;
        m.add_function(wrap_pyfunction!(fetch_afdb, m)?)?;
        m.add_function(wrap_pyfunction!(fetch_foldcomp_database, m)?)?;
    }

    // Streaming support
    m.add_class::<py_stream::PyTrajectoryIterator>()?;
    m.add_class::<py_stream::PyDcdWriter>()?;

    Ok(())
}
