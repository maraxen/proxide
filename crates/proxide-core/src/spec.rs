//! Output specification for structure formatting
//!
//! Defines the OutputSpec struct that controls how structures are formatted
//! and what optional processing steps should be applied.

use crate::processing::ModifiedResidueTyping;
use proxide_units::UnitSystem;

/// Coordinate format options
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordFormat {
    /// Atom37 format: (N_res, 37, 3) - standard AlphaFold representation
    Atom37,
    /// Atom14 format: (N_res, 14, 3) - reduced representation
    Atom14,
    /// Full format: all atoms with padding
    Full,
    /// Backbone only: (N_res, 4, 3) - N, CA, C, O
    BackboneOnly,
}

/// Output format target for backbone ordering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormatTarget {
    /// General format: 0:N, 1:CA, 2:C, 3:CB, 4:O (standard Atom37)
    #[default]
    General,
    /// MPNN format: 0:N, 1:CA, 2:C, 3:O, 4:CB (PrxteinMPNN compatible)
    Mpnn,
}

impl std::str::FromStr for OutputFormatTarget {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "general" => Ok(Self::General),
            "mpnn" => Ok(Self::Mpnn),
            _ => Err(format!(
                "Invalid output_format_target: {}. Must be 'general' or 'mpnn'",
                s
            )),
        }
    }
}

/// Error handling mode for missing atoms/residues
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorMode {
    /// Log warnings and continue
    Warn,
    /// Skip problematic atoms/residues silently
    Skip,
    /// Fail entire structure on error
    Fail,
}

/// How to handle missing residue templates during parameterization
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingResidueMode {
    /// Skip residue and log warning
    SkipWarn,
    /// Fail with error
    #[default]
    Fail,
    /// Try GAFF fallback (future - not implemented)
    GaffFallback,
    /// Match closest residue by shared atom names
    ClosestMatch,
}

/// Source for hydrogen atom placement
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HydrogenSource {
    /// Use force field templates first, fallback to fragment library
    #[default]
    ForceFieldFirst,
    /// Use fragment library only (geometric placement via Kabsch)
    FragmentLibrary,
    /// Use force field templates only (fail if not defined)
    ForceFieldOnly,
}

/// Output specification for structure formatting.
///
/// Debug is used as a cache key: keep fields deterministic (no unordered collections,
/// pointers or Arc).
#[derive(Debug, Clone)]
pub struct OutputSpec {
    // Format
    pub coord_format: CoordFormat,
    pub output_format_target: String,

    // Filtering
    pub models: Option<Vec<usize>>,
    pub chains: Option<Vec<String>>,
    pub remove_hetatm: bool,
    pub include_hetatm: bool,
    pub remove_solvent: bool,
    pub residue_range: Option<(i32, i32)>,
    /// Alternate-location resolution mode (`"occupancy"`, `"first"`, `"all"`,
    /// or an explicit single-character altloc ID such as `"A"` or `"B"`).
    pub altloc: String,

    // Processing
    /// Must be false. The parsers refuse `true`: the Rust hydrogen placement is wrong and
    /// switched off. Add hydrogens with OpenMM's `Modeller.addHydrogens`.
    pub add_hydrogens: bool,
    pub hydrogen_source: HydrogenSource,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub relax_hydrogens: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub relax_max_iterations: Option<usize>,
    pub infer_bonds: bool,

    // Geometry Features
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub compute_rbf: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub rbf_num_neighbors: usize,

    // Physics Features
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub compute_electrostatics: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub electrostatics_noise: Option<f32>,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub compute_vdw: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub parameterize_md: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub force_field: Option<String>,
    /// Load force-field content proxide does not read, and list it in the structure's
    /// `unread_force_field_elements`. Off by default: such a file is refused.
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub allow_unread_elements: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub auto_terminal_caps: bool,
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub missing_residue_mode: MissingResidueMode,
    /// Water model used to parameterize solvent atoms during
    /// `parameterize_md` (HOH/WAT/TIP3/SOL/DOD are excluded from
    /// force-field residue templates and are otherwise left at
    /// charge=sigma=epsilon=0.0 -- see
    /// `proxide_physics::physics::water::get_water_model` for supported
    /// names). Default `None`: the file's own water template when it has
    /// one, otherwise the built-in `"TIP3P"`. Setting it while the file has
    /// a water template and the structure has water is an error.
    ///
    /// Limitation: a structure file with massless sites cannot be read at
    /// present (PDB, mmCIF and PQR refuse an atom named `M` with no element),
    /// so a four- or five-site water from such a file is unparameterized.
    ///
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub water_model: Option<String>,
    /// If true, `parameterize_md` returns an error instead of a structure
    /// with zeroed parameters when any atom could not be confidently
    /// parameterized (see `unparameterized_atoms` in the output).
    ///
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub strict_parameterization: bool,

    // Environment
    pub ph: Option<f32>,

    // Optional fields
    pub include_b_factors: bool,
    pub include_occupancy: bool,

    // Error handling
    pub error_mode: ErrorMode,

    // Performance
    pub enable_caching: bool,

    // Unit system
    /// Experimental: not covered by proxide's stability guarantee; may change in a minor release.
    pub unit_system: UnitSystem,

    // Residue typing
    /// How a modified residue that is chemically a standard residue (MSE) is typed in the
    /// model-facing arrays: `"parent_residue"` (default, MSE typed MET) or `"unknown"` (MSE gets
    /// the unknown residue index, the pre-0.2.0 typing and the reference LigandMPNN parser's).
    /// The Python layer accepts the names and rejects anything else, so an invalid value is
    /// never stored.
    pub modified_residue_typing: ModifiedResidueTyping,
}

impl OutputSpec {
    /// Effective `include_hetatm` flag after accounting for `remove_hetatm`.
    ///
    /// Returns `true` only when `include_hetatm` is `true` and `remove_hetatm` is `false`.
    pub fn keeps_hetatm(&self) -> bool {
        self.include_hetatm && !self.remove_hetatm
    }
}

impl Default for OutputSpec {
    fn default() -> Self {
        Self {
            coord_format: CoordFormat::Atom37,
            output_format_target: "general".to_string(),
            models: None,
            chains: None,
            remove_hetatm: false,
            include_hetatm: true,
            remove_solvent: false,
            residue_range: None,
            altloc: "occupancy".to_string(),
            add_hydrogens: false,
            hydrogen_source: HydrogenSource::ForceFieldFirst,
            relax_hydrogens: false,
            relax_max_iterations: None,
            infer_bonds: false,
            compute_rbf: false,
            rbf_num_neighbors: 30,
            compute_electrostatics: false,
            electrostatics_noise: None,
            compute_vdw: false,
            parameterize_md: false,
            force_field: None,
            allow_unread_elements: false,
            auto_terminal_caps: true,
            missing_residue_mode: MissingResidueMode::Fail,
            water_model: None,
            strict_parameterization: false,
            ph: Some(7.0),
            include_b_factors: false,
            include_occupancy: false,
            error_mode: ErrorMode::Warn,
            enable_caching: false,
            unit_system: UnitSystem::Amber,
            modified_residue_typing: ModifiedResidueTyping::ParentResidue,
        }
    }
}
