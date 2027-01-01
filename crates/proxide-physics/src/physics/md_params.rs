//! MD Parameterization - Assigns force field parameters to structures
//!
//! This module uses parsed force field data to assign charges, LJ parameters,
//! and GBSA radii to atoms in a ProcessedStructure.

use std::collections::{HashMap, HashSet};
use thiserror::Error;

use super::improper::{assign_impropers, ImproperAtom};
use super::template_match;
use proxide_core::chem::masses::{is_hydrogen, is_massless_element};
use proxide_core::forcefield::{
    ForceField, GBSAOBCParam, HarmonicAngleParam, HarmonicBondParam, NonbondedException,
    ProperTorsionParam, Topology,
};
use proxide_core::processing::ProcessedStructure;
use proxide_geometry::geometry::topology::assign_template_hydrogens;
use proxide_units::{ANGSTROM_TO_NM, KCAL_TO_KJ};

/// Errors during parameterization
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum ParamError {
    #[error("Missing residue template: {0}")]
    MissingTemplate(String),

    #[error("Missing atom in template: residue={0}, atom={1}")]
    _MissingAtom(String, String),

    #[error("Missing nonbonded params for atom type: {0}")]
    _MissingNonbonded(String),

    #[error(
        "{0} atom(s) could not be parameterized (strict mode); see the \
         `unparameterized_atoms` report for indices"
    )]
    UnparameterizedAtoms(usize),

    #[error(
        "{0} atom(s) have no partial charge in the force field (strict mode); see the \
         `missing_charge_atoms` report for indices"
    )]
    MissingCharges(usize),

    #[error(
        "{0} atom(s) have no Lennard-Jones entry in the force field (strict mode); see the \
         `missing_nonbonded_atoms` report for indices"
    )]
    MissingNonbonded(usize),

    #[error(
        "{0} bond(s) have no force-field bond parameter (strict mode); see the \
         `missing_bond_params` report for indices"
    )]
    MissingBondParams(usize),

    #[error(
        "{0} angle(s) have no force-field angle parameter (strict mode); see the \
         `missing_angle_params` report for indices"
    )]
    MissingAngleParams(usize),

    #[error(
        "{count} atom(s) have no GBSA entry for their type in force field {force_field}, which has \
         GBSA entries (strict mode), for example {atoms}; without strict mode, \
         `missing_gbsa_atoms` lists all of them"
    )]
    MissingGbsa {
        count: usize,
        force_field: String,
        /// The first few atoms, with residue and type.
        atoms: String,
    },

    #[error("topology {term} term {indices:?} references atom index >= n_atoms ({n_atoms})")]
    TopologyIndexOutOfRange {
        term: &'static str,
        indices: Vec<usize>,
        n_atoms: usize,
    },

    #[error(transparent)]
    Improper(#[from] super::improper::ImproperError),

    #[error("template {template} is invalid for graph matching: {detail}")]
    InvalidTemplateMatch { template: String, detail: String },

    #[error(
        "water_model is set to {water_model:?}, but force field {force_field} has a water \
         template ({template}); remove one of them"
    )]
    WaterModelWithTemplate {
        water_model: String,
        template: String,
        force_field: String,
    },

    #[error(
        "force field {force_field} has a water template ({template}) whose site {site} has atom \
         type {atom_type}, which proxide cannot identify (the type is not in the file, or it has \
         mass and no element); the structure has water, so its water cannot be parameterized \
         from the file"
    )]
    WaterTemplateUndetermined {
        force_field: String,
        template: String,
        site: String,
        atom_type: String,
    },

    #[error(
        "force field {force_field} has a residue template named like water ({template}) with \
         {composition}; a water template has one O, two H and otherwise only massless sites; \
         the structure has water, so correct the template or give it another name"
    )]
    WaterTemplateMalformed {
        force_field: String,
        template: String,
        composition: String,
    },

    #[error(
        "unknown water_model {0:?}; the supported names are TIP3P, SPCE and TIP4PEW, and the \
         structure has water"
    )]
    UnknownWaterModel(String),

    #[error(
        "force field {force_field} has two different water templates, {first} and {second}; \
         the structure has water, so one cannot be chosen"
    )]
    WaterTemplateAmbiguous {
        force_field: String,
        first: String,
        second: String,
    },

    #[error(
        "water template {template} in force field {force_field} has a site with mass and no \
         element ({site}) besides one O and two H; its water cannot be placed, and the structure has water"
    )]
    WaterTemplateMassSite {
        force_field: String,
        template: String,
        site: String,
    },
}

/// How to handle missing residue templates
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingResidueMode {
    /// Skip residue and log warning (default)
    #[default]
    SkipWarn,
    /// Fail with error
    Fail,
    /// Try GAFF fallback (future - not implemented)
    GaffFallback,
    /// Match closest residue by shared atom names
    ClosestMatch,
}

/// What the name of a residue atom means in the template of its residue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NameMatch {
    /// The index of the template atom with this name.
    Template(usize),
    /// The name is in the template, but an earlier atom has taken that template atom.
    Duplicate,
    /// The template has no atom of this name.
    Unknown,
}

/// Match the atom names of a residue to its template. Exact names are matched over the whole
/// residue first, so that file order does not decide which atom gets a template atom. Then H may
/// take a free H1, and H1 a free H. Parameters and template bonds both use this function.
pub(crate) fn match_template_names(
    names: &[String],
    template: &proxide_core::forcefield::ResidueTemplate,
) -> Vec<NameMatch> {
    let mut index_of: HashMap<&str, usize> = HashMap::new();
    for (t, atom) in template.atoms.iter().enumerate() {
        index_of.insert(atom.name.as_str(), t);
    }
    let mut claimed: HashSet<usize> = HashSet::new();
    let mut claim = |found: Option<&usize>| match found {
        Some(&t) if claimed.insert(t) => NameMatch::Template(t),
        Some(_) => NameMatch::Duplicate,
        None => NameMatch::Unknown,
    };
    let mut out: Vec<NameMatch> = names
        .iter()
        .map(|name| claim(index_of.get(name.as_str())))
        .collect();
    for (slot, name) in out.iter_mut().zip(names) {
        if *slot != NameMatch::Unknown {
            continue;
        }
        *slot = claim(match name.as_str() {
            "H" => index_of.get("H1"),
            "H1" => index_of.get("H"),
            _ => None,
        });
    }
    out
}

/// MD parameters assigned to a structure
#[derive(Debug, Clone)]
pub struct MDParameters {
    /// Partial charges per atom (elementary charge units)
    pub charges: Vec<f32>,
    /// LJ sigma per atom (nm)
    pub sigmas: Vec<f32>,
    /// LJ epsilon per atom (kJ/mol)
    pub epsilons: Vec<f32>,
    /// GBSA radius per atom (nm) - None if GBSA not available
    pub radii: Option<Vec<f32>>,
    /// GBSA scaling factor per atom - None if GBSA not available
    pub scales: Option<Vec<f32>>,
    /// Atom type name per atom
    pub atom_types: Vec<String>,
    /// Number of atoms that were successfully parameterized
    pub num_parameterized: usize,
    /// Number of atoms that were skipped
    pub num_skipped: usize,

    // --- Topology ---
    /// Bonds as [atom1_idx, atom2_idx]
    pub bonds: Vec<[usize; 2]>,
    /// Bond parameters (length, k)
    pub bond_params: Vec<[f32; 2]>,

    /// Angles as [atom1, atom2, atom3]
    pub angles: Vec<[usize; 3]>,
    /// Angle parameters (angle, k)
    pub angle_params: Vec<[f32; 2]>,

    /// Proper dihedrals as [atom1, atom2, atom3, atom4]
    pub dihedrals: Vec<[usize; 4]>,
    /// Dihedral parameters (periodicity, phase, k)
    /// Note: This is now a multi-row array of shape (num_dihedrals * max_proper_terms, 3)
    pub dihedral_params: Vec<[f32; 3]>,
    /// Maximum number of terms per proper dihedral
    pub max_proper_terms: usize,

    /// Improper dihedrals as [atom1, atom2, atom3, atom4]
    pub impropers: Vec<[usize; 4]>,
    /// Improper parameters (periodicity, phase, k)
    /// Note: This is now a multi-row array of shape (num_impropers * max_improper_terms, 3)
    pub improper_params: Vec<[f32; 3]>,
    /// Maximum number of terms per improper dihedral
    pub max_improper_terms: usize,

    /// 1-4 Pairs for scaling (atom1, atom2)
    pub pairs_14: Vec<[usize; 2]>,
    /// Per-pair exception parameters: (type1, type2, chargeProd, sigma, epsilon)
    pub nonbonded_exceptions: Vec<(String, String, f32, f32, f32)>,
    /// Per-atom-pair resolved 1-4 params, row-aligned with pairs_14: [chargeProd, sigma, epsilon].
    /// Uses explicit FF <Exception> override for the atom-type pair if present,
    /// else Lorentz-Berthelot combining rules scaled by ff.lj14scale / ff.coulomb14scale.
    pub resolved_nonbonded_14_params: Vec<[f32; 3]>,

    // --- CMAP ---
    /// CMAP torsions as [atom1, atom2, atom3, atom4, atom5]
    pub cmap_torsions: Vec<[usize; 5]>,
    /// CMAP map indices into cmap_grids
    pub cmap_map_indices: Vec<usize>,
    /// CMAP energy grids
    pub cmap_grids: Vec<proxide_core::forcefield::CMAPGrid>,
    // We'll assume global for now, handled by OpenMM, but we list the pairs.
    /// Indices of atoms this call did NOT confidently parameterize: atoms
    /// with no matching template atom, atoms in a residue with no matching
    /// residue template (only crude element-based LJ fallback, charge left
    /// at 0.0), solvent atoms that couldn't be matched to a water model, and
    /// -- critically -- any atom this function never visits at all (e.g.
    /// ligand/ion atoms, which are outside `residue_info` and are not
    /// handled here; see `parameterize_molecule` for ligands). Empty means
    /// every atom received real force-field- or water-model-sourced values.
    /// See [`ParamOptions::strict`] to turn a non-empty report into a hard
    /// error instead.
    pub unparameterized_atoms: Vec<usize>,
    /// Whole parameter classes this call could not source at all, by name
    /// (one of [`UNPARAMETERIZED_TERM_NAMES`]). Each listed class has an
    /// EMPTY parameter vector -- never a placeholder -- so a consumer that
    /// ignores this list fails on length instead of integrating fabricated
    /// values. Empty for force-field parameterization; see
    /// [`parameterize_molecule`] for the GAFF path, which has no charges or
    /// bonded tables (debt #2352).
    pub unparameterized_terms: Vec<&'static str>,

    // --- Gap reports ---
    // Each list names a place where an array above holds 0.0 only because
    // there was nothing to put there. None of them changes a numeric output.
    /// Atoms matched to a template atom for which no place in the force field gives a charge. The
    /// charge is the last `<NonbondedForce>` entry's (by type or by class) when that entry has
    /// one, else the template's (OpenMM's rule); an atom with neither has no charge. Its entry in
    /// `charges` is 0.0 and means nothing; strict mode refuses the structure instead. A real 0.0
    /// is a charge and is not listed.
    pub missing_charge_atoms: Vec<usize>,
    /// Atoms matched to a template atom with no nonbonded entry for its type
    /// or class. Their `sigmas` and `epsilons` entries are 0.0 and mean nothing;
    /// strict mode refuses the structure instead (debt 4599).
    pub missing_nonbonded_atoms: Vec<usize>,
    /// Indices into `bonds` with no force-field bond entry.
    pub missing_bond_params: Vec<usize>,
    /// Indices into `angles` with no force-field angle entry.
    pub missing_angle_params: Vec<usize>,
    /// Atoms with no GBSA entry for their atom type. Solvent counts. Empty when the force field
    /// has no GBSA entries, then `radii` and `scales` are None without a refusal (FR-12).
    pub missing_gbsa_atoms: Vec<usize>,
    /// Proper dihedrals that matched no force-field entry. These are not in
    /// `dihedrals`. A match whose terms all have k = 0 is not listed.
    pub unmatched_proper_dihedrals: Vec<[usize; 4]>,
    /// `(residue index, template atom name)` for every template atom that the
    /// residue lacks.
    pub missing_template_atoms: Vec<(usize, String)>,
    /// Indices of chain-terminal residues with a chain end that no terminal
    /// template covers: the force field has none, terminal templates are off,
    /// or the residue is both ends of its chain and gets only one variant.
    pub missing_terminal_templates: Vec<usize>,
    /// `(residue index, residue name, reason)` for every residue whose template index is not a
    /// full graph match (see `template_match`). Where the match failed, the atoms keep the
    /// name-based template index. Where it succeeded with external bonds ignored (a chain gap or
    /// an open end), the graph index is kept and the reason says so. `parameterize_with_template_bonds`
    /// also lists a residue with an unbonded contact to another residue, and a residue whose
    /// distance bonds do not fit its template ("bonds taken from the template by atom name").
    pub unmatched_template_residues: Vec<(usize, String, String)>,
}

/// Every name [`MDParameters::unparameterized_terms`] may contain.
pub const UNPARAMETERIZED_TERM_NAMES: [&str; 6] = [
    "charges",
    "bond_params",
    "angle_params",
    "dihedral_params",
    "improper_params",
    "resolved_nonbonded_14_params",
];

/// Options for parameterization
#[derive(Debug, Clone)]
pub struct ParamOptions {
    /// Auto-detect terminal residue variants (NALA, CALA, etc.)
    pub auto_terminal_caps: bool,
    /// How to handle missing residue templates
    pub missing_mode: MissingResidueMode,
    /// Water model used to parameterize solvent atoms (molecule_type == 2,
    /// e.g. `HOH`/`WAT`/`TIP3`/`SOL`/`DOD`), which are excluded from
    /// `residue_info` and therefore invisible to the residue-template loop
    /// above -- without this, solvent silently keeps charge=sigma=epsilon=0.
    /// `None` (default): water takes the file's own water template when the
    /// file has one, and otherwise the built-in `"TIP3P"` model.
    ///
    /// `Some(name)`: passed to [`crate::physics::water::get_water_model`];
    /// supported names are `"TIP3P"`, `"SPCE"`/`"SPC/E"` and `"TIP4PEW"`/
    /// `"TIP4P-EW"`. It is refused, with the file and template named, when
    /// the file has a water template and the structure has water
    /// (`ParamError::WaterModelWithTemplate`); an unknown name is refused
    /// when the structure has water (`ParamError::UnknownWaterModel`).
    /// Water that does not fit the model's sites is listed in
    /// `unparameterized_atoms`; no other model is ever used for it.
    ///
    /// Limitation: a structure file with massless sites (for example an
    /// `amber19/opc.xml` or `tip4pew.xml` water with an `M` site) cannot be
    /// read at present. PDB, mmCIF and PQR refuse an atom named `M`, `EP` or
    /// `EPW` with no element ("unknown element symbol"). Only the Python
    /// three-atom cases and the in-memory Rust tests exercise complete
    /// four- and five-site water.
    pub water_model: Option<String>,
    /// If true, return an error instead of `Ok` with zeroed values for the
    /// gaps the call reports: `Err(ParamError::UnparameterizedAtoms)` when
    /// `unparameterized_atoms` is non-empty, and `Err(ParamError::MissingCharges)`
    /// when `missing_charge_atoms` is non-empty, and `Err(ParamError::MissingNonbonded)`
    /// when `missing_nonbonded_atoms` is non-empty (each checked after the one before).
    /// `Err(ParamError::MissingBondParams)` when `missing_bond_params` is non-empty, and
    /// `Err(ParamError::MissingAngleParams)` when `missing_angle_params` is non-empty (both checked
    /// after the three above).
    /// Note: `strict` does not govern invariant violations such as out-of-range topology
    /// indices, which always error regardless of this flag.
    pub strict: bool,
}

impl Default for ParamOptions {
    fn default() -> Self {
        Self {
            auto_terminal_caps: true,
            missing_mode: MissingResidueMode::SkipWarn,
            water_model: None,
            strict: false,
        }
    }
}

/// Parameterize a structure using force field templates
pub fn parameterize_structure(
    processed: &ProcessedStructure,
    topology: &Topology,
    ff: &ForceField,
    options: &ParamOptions,
) -> Result<MDParameters, ParamError> {
    let n_atoms = processed.raw_atoms.num_atoms;

    // Validate topology indices before processing
    for bond in &topology.bonds {
        if bond.i >= n_atoms || bond.j >= n_atoms {
            return Err(ParamError::TopologyIndexOutOfRange {
                term: "bond",
                indices: vec![bond.i, bond.j],
                n_atoms,
            });
        }
    }

    for angle in &topology.angles {
        if angle.i >= n_atoms || angle.j >= n_atoms || angle.k >= n_atoms {
            return Err(ParamError::TopologyIndexOutOfRange {
                term: "angle",
                indices: vec![angle.i, angle.j, angle.k],
                n_atoms,
            });
        }
    }

    for dih in &topology.proper_dihedrals {
        if dih.i >= n_atoms || dih.j >= n_atoms || dih.k >= n_atoms || dih.l >= n_atoms {
            return Err(ParamError::TopologyIndexOutOfRange {
                term: "proper",
                indices: vec![dih.i, dih.j, dih.k, dih.l],
                n_atoms,
            });
        }
    }

    for imp in &topology.improper_dihedrals {
        if imp.i >= n_atoms || imp.j >= n_atoms || imp.k >= n_atoms || imp.l >= n_atoms {
            return Err(ParamError::TopologyIndexOutOfRange {
                term: "improper",
                indices: vec![imp.i, imp.j, imp.k, imp.l],
                n_atoms,
            });
        }
    }

    // The file's water template, when the structure has water (FR-8), and the refusals of FR-9.
    let water_template = super::water_template::water_template(processed, ff)?;
    if super::water_template::structure_has_water(processed) {
        match (water_template, options.water_model.as_deref()) {
            (Some(template), Some(name)) => {
                return Err(ParamError::WaterModelWithTemplate {
                    water_model: name.to_string(),
                    template: template.name.clone(),
                    force_field: ff.name.clone(),
                })
            }
            (None, Some(name)) if crate::physics::water::get_water_model(name, true).is_err() => {
                return Err(ParamError::UnknownWaterModel(name.to_string()))
            }
            _ => {}
        }
    }

    // Initialize output arrays
    let mut charges = vec![0.0f32; n_atoms];
    let mut sigmas = vec![0.0f32; n_atoms];
    let mut epsilons = vec![0.0f32; n_atoms];
    let mut atom_types = vec![String::new(); n_atoms];

    // GBSA if available
    let has_gbsa = !ff.gbsa_obc_params.is_empty();
    // Filled per atom where an entry matches its type (FR-12). `has_gbsa_entry` records which
    // atoms got one; the list of atoms without one is decided after every fill, and `radii` and
    // `scales` are returned only when that list is empty. The 0.0 here is never returned for a
    // missing value.
    let mut radii = vec![0.0f32; n_atoms];
    let mut scales = vec![0.0f32; n_atoms];
    let mut has_gbsa_entry = vec![false; n_atoms];

    // Build lookup tables
    let gbsa_map = build_gbsa_map(&ff.gbsa_obc_params);

    let mut num_parameterized = 0usize;
    let mut num_skipped = 0usize;

    // Tracks which atoms received a confident, force-field- (or water-
    // model-)sourced charge assignment. Everything left `false` at the end
    // -- unmatched atoms, atoms in a residue with no template at all (which
    // still get a crude element-based LJ fallback below but keep charge
    // 0.0), unhandled solvent, and any atom this function never visits
    // (ligand/ion atoms, which live outside `residue_info`) -- is surfaced
    // via `unparameterized_atoms` rather than silently returned as zeros.
    let mut touched = vec![false; n_atoms];

    // Mapping from (class1, class2) -> BondParam
    // We need atom classes for lookup, so let's store them
    let mut atom_classes = vec![String::new(); n_atoms];
    // Index of each typed atom within its residue template (OpenMM `atomTemplateIndexes`)
    let mut atom_template_index: Vec<Option<usize>> = vec![None; n_atoms];

    let mut missing_charge_atoms: Vec<usize> = Vec::new();
    let mut missing_nonbonded_atoms: Vec<usize> = Vec::new();
    let mut missing_template_atoms: Vec<(usize, String)> = Vec::new();
    let mut missing_terminal_templates: Vec<usize> = Vec::new();
    let mut unmatched_template_residues: Vec<(usize, String, String)> = Vec::new();
    // Solvent is left out of residue graphs; see `template_match::residue_graph`.
    let mut is_solvent = vec![false; n_atoms];
    for &idx in super::water_template::water_molecules(processed, water_template.is_some())
        .iter()
        .flatten()
    {
        is_solvent[idx] = true;
    }

    // Process each residue
    let mut template_graphs = template_match::TemplateGraphCache::new();
    for (res_idx, res_info) in processed.residue_info.iter().enumerate() {
        // Water of a file's water template is parameterized from the water molecules below.
        if super::water_template::is_own_water_residue(res_info, water_template.is_some()) {
            continue;
        }
        // Determine template name (with terminal caps if enabled)
        let (is_n_term, is_c_term) = chain_ends(processed, res_idx);
        // The template choice is shared with the template topology (`template_topology`).
        let choice = choose_residue_template(processed, res_idx, ff, options.auto_terminal_caps);
        let template_name = choice.name;
        // One template covers one end, so a chain end is treated only if the
        // chosen template is the variant for it. A single-residue chain has two
        // ends, and with terminal templates off neither is covered.
        let covers = |prefix: &str| template_name.strip_prefix(prefix) == Some(&res_info.res_name);
        if (is_n_term && !covers("N")) || (is_c_term && !covers("C")) {
            missing_terminal_templates.push(res_idx);
        }

        // Look up template
        let template = match choice.template {
            Some(t) => t,
            None => {
                if options.missing_mode == MissingResidueMode::Fail {
                    return Err(ParamError::MissingTemplate(res_info.res_name.clone()));
                }

                // ClosestMatch is currently a stub, behaves like SkipWarn but could be expanded
                if options.missing_mode == MissingResidueMode::ClosestMatch {
                    // TODO: Implement actual atom-name based matching
                }

                // Apply element-based LJ fallbacks
                for atom_idx in res_info.start_atom..(res_info.start_atom + res_info.num_atoms) {
                    let element = &processed.raw_atoms.elements[atom_idx];
                    let (fb_sigma, fb_epsilon) = if is_hydrogen(element) {
                        (0.1069, 0.065)
                    } else {
                        match element.to_uppercase().as_str() {
                            "C" => (0.34, 0.36),
                            "N" => (0.325, 0.71),
                            "O" => (0.296, 0.88),
                            "S" => (0.356, 1.04),
                            _ => (
                                crate::physics::constants::DEFAULT_SIGMA,
                                crate::physics::constants::DEFAULT_EPSILON,
                            ),
                        }
                    };
                    sigmas[atom_idx] = fb_sigma;
                    epsilons[atom_idx] = fb_epsilon;
                }
                num_skipped += res_info.num_atoms;
                continue;
            }
        };

        // OpenMM's graph match gives each atom its template index. A residue that does not
        // match is listed with the reason, and its atoms keep the name-based index. A template
        // that is itself faulty is an error, not a mismatch.
        let graph_index: Option<Vec<Option<usize>>> = match template_match::match_residue(
            processed,
            topology,
            res_info,
            template,
            ff,
            &is_solvent,
            &mut template_graphs,
        ) {
            Ok(m) => {
                if m.external_ignored {
                    unmatched_template_residues.push((
                        res_idx,
                        res_info.res_name.clone(),
                        "external bonds ignored: chain gap or open end".to_string(),
                    ));
                }
                Some(m.indices)
            }
            Err(template_match::TemplateMatchError::InvalidTemplate(detail)) => {
                return Err(ParamError::InvalidTemplateMatch {
                    template: template.name.clone(),
                    detail,
                });
            }
            Err(e) => {
                unmatched_template_residues.push((res_idx, res_info.res_name.clone(), e.reason()));
                None
            }
        };
        let graph_or_name_index = |atom_idx: usize, name_index: Option<usize>| {
            graph_index
                .as_ref()
                .and_then(|m| m[atom_idx - res_info.start_atom])
                .or(name_index)
        };

        let template_atoms: HashMap<&str, _> = template
            .atoms
            .iter()
            .map(|a| (a.name.as_str(), a))
            .collect();
        let mut local_to_global: HashMap<&str, usize> = HashMap::new();
        let mut claimed_template_atoms: HashSet<String> = HashSet::new();
        let mut unmatched_h_indices: Vec<usize> = Vec::new();

        // PASS 1: match by name. An atom that names an already claimed template atom stays
        // unparameterized and is kept out of the geometric PASS 2.
        let residue_atoms = res_info.start_atom..(res_info.start_atom + res_info.num_atoms);
        let mut matched: Vec<(usize, Option<&_>)> = Vec::with_capacity(res_info.num_atoms);
        let mut duplicates: HashSet<usize> = HashSet::new();
        let names = &processed.raw_atoms.atom_names[residue_atoms.clone()];
        for (atom_idx, found) in residue_atoms
            .clone()
            .zip(match_template_names(names, template))
        {
            matched.push((
                atom_idx,
                match found {
                    NameMatch::Template(t) => {
                        claimed_template_atoms.insert(template.atoms[t].name.clone());
                        Some(&template.atoms[t])
                    }
                    NameMatch::Duplicate => {
                        duplicates.insert(atom_idx);
                        None
                    }
                    NameMatch::Unknown => None,
                },
            ));
        }

        for (atom_idx, template_atom_opt) in matched {
            let atom_name = &processed.raw_atoms.atom_names[atom_idx];
            if duplicates.contains(&atom_idx) {
                num_skipped += 1;
                continue;
            }

            if let Some(template_atom) = template_atom_opt {
                if template_atom.charge.is_none() {
                    missing_charge_atoms.push(atom_idx);
                }
                charges[atom_idx] = template_atom.charge.unwrap_or(0.0);
                atom_types[atom_idx] = template_atom.atom_type.clone();

                let atom_class = if let Some(at) = ff.get_atom_type(&template_atom.atom_type) {
                    at.class.clone()
                } else {
                    template_atom.atom_type.clone()
                };
                atom_classes[atom_idx] = atom_class.clone();
                atom_template_index[atom_idx] = graph_or_name_index(
                    atom_idx,
                    template
                        .atoms
                        .iter()
                        .position(|a| a.name == template_atom.name),
                );

                if let Some(nb) = ff.resolve_nonbonded_lj(&template_atom.atom_type, &atom_class) {
                    sigmas[atom_idx] = nb.sigma;
                    epsilons[atom_idx] = nb.epsilon;
                } else {
                    missing_nonbonded_atoms.push(atom_idx);
                }

                // GBSA entries match the atom type only (FR-12)
                if let Some(gbsa) = gbsa_map.get(&template_atom.atom_type) {
                    radii[atom_idx] = gbsa.radius;
                    scales[atom_idx] = gbsa.scale;
                    has_gbsa_entry[atom_idx] = true;
                }

                local_to_global.insert(atom_name.as_str(), atom_idx);
                touched[atom_idx] = true;
                num_parameterized += 1;
            } else {
                let element = &processed.raw_atoms.elements[atom_idx];
                if is_hydrogen(element) {
                    unmatched_h_indices.push(atom_idx);
                } else {
                    num_skipped += 1;
                }
            }
        }

        // PASS 2: H fallback using geometry crate
        if !unmatched_h_indices.is_empty() {
            let h_mapping = assign_template_hydrogens(
                processed,
                template,
                &local_to_global,
                &mut claimed_template_atoms,
                &unmatched_h_indices,
                ff,
            );

            for (h_idx, t_name) in h_mapping {
                if let Some(template_atom) = template_atoms.get(t_name.as_str()) {
                    if template_atom.charge.is_none() {
                        missing_charge_atoms.push(h_idx);
                    }
                    charges[h_idx] = template_atom.charge.unwrap_or(0.0);
                    atom_types[h_idx] = template_atom.atom_type.clone();

                    let atom_class = if let Some(at) = ff.get_atom_type(&template_atom.atom_type) {
                        at.class.clone()
                    } else {
                        template_atom.atom_type.clone()
                    };
                    atom_classes[h_idx] = atom_class.clone();
                    atom_template_index[h_idx] = graph_or_name_index(
                        h_idx,
                        template
                            .atoms
                            .iter()
                            .position(|a| a.name == template_atom.name),
                    );

                    if let Some(nb) = ff.resolve_nonbonded_lj(&template_atom.atom_type, &atom_class)
                    {
                        sigmas[h_idx] = nb.sigma;
                        epsilons[h_idx] = nb.epsilon;
                    } else {
                        missing_nonbonded_atoms.push(h_idx);
                    }

                    // GBSA entries match the atom type only (FR-12)
                    if let Some(gbsa) = gbsa_map.get(&template_atom.atom_type) {
                        radii[h_idx] = gbsa.radius;
                        scales[h_idx] = gbsa.scale;
                        has_gbsa_entry[h_idx] = true;
                    }
                    touched[h_idx] = true;
                    num_parameterized += 1;
                }
            }
        }

        for template_atom in &template.atoms {
            if !claimed_template_atoms.contains(&template_atom.name) {
                missing_template_atoms.push((res_idx, template_atom.name.clone()));
            }
        }
    }
    // PASS 2 visits a HashMap, so sort for a stable report.
    missing_charge_atoms.sort_unstable();
    missing_nonbonded_atoms.sort_unstable();

    // --- Assign solvent (water) parameters ---
    // Solvent atoms (HOH/WAT/TIP3/SOL/DOD) are intentionally excluded from
    // `residue_info` -- see `proxide_core::processing::residues` -- so the
    // per-residue template loop above never visits them, and they would
    // otherwise keep charge=sigma=epsilon=0.0 forever, silently, even with
    // a force field that happens to define an HOH template (there is
    // currently no multi-force-field merging in this crate, so a protein FF
    // like ff14SB and a water FF like tip3p.xml can't both be loaded into
    // one `ForceField` at once anyway). Parameterize solvent here from the
    // hard-coded `WaterModel` catalog (`crate::physics::water`) instead.
    //
    // Units: `get_water_model` returns AMBER-convention values (Angstroms,
    // kcal/mol -- see doc comment on `WaterModel`). Everything else in this
    // function (charges/sigmas/epsilons parsed from the OpenMM-XML force
    // field via `NonbondedParam`, whose field docs specify nm and kJ/mol)
    // is in OpenMM/GROMACS convention, and the Python boundary applies a
    // single unit-system conversion pass over the whole `sigmas`/`epsilons`
    // arrays assuming they're uniformly in that convention (see
    // `proxide_units::registry` + `py_parsers.rs`'s `conv.*` scaling). So
    // water values are converted right here, at assignment time, to match
    // -- getting this wrong would silently replace one wrong answer with a
    // different wrong answer.
    if let Some(template) = water_template {
        // The file's own water: each molecule takes the template's sites by element, and a
        // molecule that does not fit (FR-10) is left unparameterized. Nothing is placed or moved.
        let sites = super::water_template::water_sites(template, ff);
        let by_role = |role| -> Vec<&super::water_template::WaterSite> {
            sites.iter().filter(|s| s.role == role).collect()
        };
        let oxygen_sites = by_role(super::water_template::SiteRole::Oxygen);
        let hydrogen_sites = by_role(super::water_template::SiteRole::Hydrogen);
        let massless_sites = by_role(super::water_template::SiteRole::Massless);
        // The residue of each atom, built once: a misfit ATOM water looks its residue up by atom.
        let mut residue_of_atom: Vec<Option<usize>> =
            vec![None; processed.raw_atoms.atom_names.len()];
        for (res_idx, info) in processed.residue_info.iter().enumerate() {
            for slot in
                residue_of_atom[info.start_atom..info.start_atom + info.num_atoms].iter_mut()
            {
                *slot = Some(res_idx);
            }
        }
        for molecule in super::water_template::water_molecules(processed, true) {
            let (mut oxygens, mut hydrogens, mut massless) = (Vec::new(), Vec::new(), Vec::new());
            // An atom with an element that is neither O, H nor a massless marker is not a site.
            let mut other: Vec<(String, String)> = Vec::new();
            for &atom_idx in &molecule {
                let element = processed.raw_atoms.elements[atom_idx].trim().to_uppercase();
                if element == "O" {
                    oxygens.push(atom_idx);
                } else if is_hydrogen(&element) {
                    hydrogens.push(atom_idx);
                } else if is_massless_element(&element) {
                    massless.push(atom_idx);
                } else {
                    other.push((processed.raw_atoms.atom_names[atom_idx].clone(), element));
                }
            }
            let fits = oxygens.len() == oxygen_sites.len()
                && hydrogens.len() == hydrogen_sites.len()
                && massless.len() == massless_sites.len()
                && other.is_empty();
            if !fits {
                // An ATOM-record water is also a residue: its reason is listed there, as before.
                if let Some(res_idx) = molecule.first().and_then(|&a| residue_of_atom[a]) {
                    let info = &processed.residue_info[res_idx];
                    let reason = super::water_template::misfit_reason(
                        template,
                        &oxygen_sites,
                        &hydrogen_sites,
                        &massless_sites,
                        (oxygens.len(), hydrogens.len(), massless.len()),
                        &other,
                    );
                    unmatched_template_residues.push((res_idx, info.res_name.clone(), reason));
                }
                continue;
            }
            let pairs = oxygens
                .iter()
                .zip(&oxygen_sites)
                .chain(hydrogens.iter().zip(&hydrogen_sites))
                .chain(massless.iter().zip(&massless_sites));
            for (&atom_idx, site) in pairs {
                // As in the residue-template loop: a missing charge or missing Lennard-Jones
                // values are left at zero and listed, and the values the file has are kept.
                if site.charge.is_none() {
                    missing_charge_atoms.push(atom_idx);
                }
                let atom_class = ff
                    .get_atom_type(&site.atom_type)
                    .map_or_else(|| site.atom_type.clone(), |at| at.class.clone());
                charges[atom_idx] = site.charge.unwrap_or(0.0);
                atom_types[atom_idx] = site.atom_type.clone();
                atom_classes[atom_idx] = atom_class.clone();
                atom_template_index[atom_idx] = Some(site.template_index);
                // Values in the file are already in nm and kJ/mol; no unit conversion applies.
                if let Some(nb) = ff.resolve_nonbonded_lj(&site.atom_type, &atom_class) {
                    sigmas[atom_idx] = nb.sigma;
                    epsilons[atom_idx] = nb.epsilon;
                } else {
                    missing_nonbonded_atoms.push(atom_idx);
                }
                // GBSA entries match the atom type only (FR-12); water counts
                if let Some(gbsa) = gbsa_map.get(&site.atom_type) {
                    radii[atom_idx] = gbsa.radius;
                    scales[atom_idx] = gbsa.scale;
                    has_gbsa_entry[atom_idx] = true;
                }
                touched[atom_idx] = true;
                num_parameterized += 1;
            }
        }
        missing_charge_atoms.sort_unstable();
        missing_nonbonded_atoms.sort_unstable();
    } else if !processed.solvent_atoms.is_empty() {
        match crate::physics::water::get_water_model(
            options.water_model.as_deref().unwrap_or("TIP3P"),
            true,
        ) {
            Ok(model) => {
                let mut i = 0;
                while i < processed.solvent_atoms.len() {
                    let first_idx = processed.solvent_atoms[i];
                    let key = (
                        processed.raw_atoms.chain_ids[first_idx].as_str(),
                        processed.raw_atoms.res_ids[first_idx],
                        processed.raw_atoms.insertion_codes[first_idx],
                    );
                    let mut j = i + 1;
                    while j < processed.solvent_atoms.len() {
                        let idx = processed.solvent_atoms[j];
                        let k = (
                            processed.raw_atoms.chain_ids[idx].as_str(),
                            processed.raw_atoms.res_ids[idx],
                            processed.raw_atoms.insertion_codes[idx],
                        );
                        if k != key {
                            break;
                        }
                        j += 1;
                    }
                    let mol_atoms = &processed.solvent_atoms[i..j];
                    i = j;

                    if mol_atoms.len() != model.atoms.len() {
                        // Atom count doesn't match the chosen model (e.g. an
                        // O-only crystallographic water against TIP3P, which
                        // expects O+H1+H2). Leave unparameterized -- it will
                        // surface via `unparameterized_atoms` -- rather than
                        // guess at missing atoms.
                        continue;
                    }

                    // Assign each atom in this water molecule to a model
                    // site name by element, consuming "H1" before "H2" in
                    // file order. The two hydrogens are physically
                    // equivalent in every model here, so file order is an
                    // arbitrary but stable and harmless choice.
                    let mut slot_names: Vec<&'static str> = Vec::with_capacity(mol_atoms.len());
                    let mut h_seen = 0usize;
                    let mut recognized = true;
                    for &atom_idx in mol_atoms {
                        let element = processed.raw_atoms.elements[atom_idx].to_uppercase();
                        let slot: &'static str = if is_hydrogen(&element) {
                            h_seen += 1;
                            if h_seen == 1 {
                                "H1"
                            } else {
                                "H2"
                            }
                        } else if element == "O" {
                            "O"
                        } else if model.has_virtual_sites && is_massless_element(&element) {
                            "M"
                        } else {
                            recognized = false;
                            break;
                        };
                        slot_names.push(slot);
                    }
                    if !recognized {
                        continue;
                    }

                    for (&atom_idx, &slot) in mol_atoms.iter().zip(slot_names.iter()) {
                        let charge = model.charges.get(slot);
                        let sigma_a = model.sigmas.get(slot);
                        let epsilon_kcal = model.epsilons.get(slot);
                        let (Some(&charge), Some(&sigma_a), Some(&epsilon_kcal)) =
                            (charge, sigma_a, epsilon_kcal)
                        else {
                            continue;
                        };
                        charges[atom_idx] = charge;
                        sigmas[atom_idx] = sigma_a * ANGSTROM_TO_NM;
                        epsilons[atom_idx] = epsilon_kcal * KCAL_TO_KJ;
                        atom_types[atom_idx] = format!("{}-{}", model.name, slot);
                        atom_classes[atom_idx] = atom_types[atom_idx].clone();
                        touched[atom_idx] = true;
                        num_parameterized += 1;
                    }
                }
            }
            Err(e) => {
                log::warn!(
                    "Unknown water model '{}' ({e}); {} solvent atom(s) left unparameterized",
                    options.water_model.as_deref().unwrap_or("TIP3P"),
                    processed.solvent_atoms.len()
                );
            }
        }
    }

    // --- GBSA coverage (FR-12) ---
    // Decided once, after every fill: an atom is listed when no GBSA entry matched its type. It
    // includes atoms this function never visits and solvent given no entry (built-in water has
    // none). A file without GBSA entries lists nothing.
    let missing_gbsa_atoms: Vec<usize> = if has_gbsa {
        (0..n_atoms).filter(|&idx| !has_gbsa_entry[idx]).collect()
    } else {
        Vec::new()
    };
    // `radii` and `scales` are returned only when every atom has its entry; otherwise they are None.
    let gbsa_complete = has_gbsa && missing_gbsa_atoms.is_empty();
    let radii_out = gbsa_complete.then_some(radii);
    let scales_out = gbsa_complete.then_some(scales);

    // --- Unparameterized-atom report ---
    // Never hand back charge=0/sigma=0/epsilon=0 for an atom this function
    // didn't confidently visit without saying so: `touched[i] == false`
    // covers unmatched template atoms, whole residues with no template at
    // all (crude element-based LJ fallback above, charge left at 0.0),
    // unresolved solvent, AND any atom outside `residue_info`/solvent
    // entirely (ligand/ion atoms -- this function never visits those; see
    // `parameterize_molecule` for standalone ligand/GAFF parameterization).
    let unparameterized_atoms: Vec<usize> = (0..n_atoms).filter(|&idx| !touched[idx]).collect();

    if !unparameterized_atoms.is_empty() {
        log::warn!(
            "parameterize_structure: {} of {} atom(s) could not be confidently \
             parameterized (charge/sigma/epsilon may be 0.0 or a crude element-based \
             fallback) -- see MDParameters::unparameterized_atoms for indices",
            unparameterized_atoms.len(),
            n_atoms
        );
        if options.strict {
            return Err(ParamError::UnparameterizedAtoms(
                unparameterized_atoms.len(),
            ));
        }
    }

    // An atom with no charge, neither from the winning <NonbondedForce> entry nor from its
    // template, holds 0.0 in the charge array and is listed in missing_charge_atoms. Strict mode
    // refuses that too. The charges were resolved when the force field was parsed (OpenMM's
    // rule), so this reads the resolved value.
    if !missing_charge_atoms.is_empty() {
        log::warn!(
            "parameterize_structure: {} of {} atom(s) have no partial charge in the force field \
             (the charge array holds 0.0 for them) -- see MDParameters::missing_charge_atoms",
            missing_charge_atoms.len(),
            n_atoms
        );
        if options.strict {
            return Err(ParamError::MissingCharges(missing_charge_atoms.len()));
        }
    }

    // An atom with no Lennard-Jones entry for its type or class holds sigma and epsilon 0.0 and is
    // listed in missing_nonbonded_atoms. Strict mode refuses that as it refuses a missing charge.
    if !missing_nonbonded_atoms.is_empty() {
        log::warn!(
            "parameterize_structure: {} of {} atom(s) have no Lennard-Jones entry in the force field \
             (sigma and epsilon hold 0.0 for them) -- see MDParameters::missing_nonbonded_atoms",
            missing_nonbonded_atoms.len(),
            n_atoms
        );
        if options.strict {
            return Err(ParamError::MissingNonbonded(missing_nonbonded_atoms.len()));
        }
    }

    // A force field with GBSA entries that leave some atom without one (FR-12). A file without
    // GBSA entries has an empty list and is not refused.
    if !missing_gbsa_atoms.is_empty() {
        log::warn!(
            "parameterize_structure: {} of {} atom(s) have no GBSA entry for their atom type \
             (radii and scales are None) -- see MDParameters::missing_gbsa_atoms",
            missing_gbsa_atoms.len(),
            n_atoms
        );
        if options.strict {
            let raw = &processed.raw_atoms;
            let atoms: Vec<String> = missing_gbsa_atoms
                .iter()
                .take(5)
                .map(|&i| {
                    let atom_type = match atom_types[i].as_str() {
                        "" => "no type".to_string(),
                        known => format!("type {known}"),
                    };
                    format!(
                        "atom {} in {} {} of chain {} ({atom_type})",
                        raw.atom_names[i].trim(),
                        raw.res_names[i].trim(),
                        raw.res_ids[i],
                        raw.chain_ids[i].trim(),
                    )
                })
                .collect();
            return Err(ParamError::MissingGbsa {
                count: missing_gbsa_atoms.len(),
                force_field: ff.name.clone(),
                atoms: atoms.join("; "),
            });
        }
    }

    // --- Assign bonded parameters using Topology ---
    let mut bonds_vec = Vec::new();
    let mut bond_params = Vec::new();
    let mut missing_bond_params = Vec::new();
    for bond in &topology.bonds {
        let (i, j) = (bond.i, bond.j);
        bonds_vec.push([i, j]);
        if let Some(params) = lookup_bond(
            (&atom_types[i], &atom_classes[i]),
            (&atom_types[j], &atom_classes[j]),
            ff,
        ) {
            bond_params.push([params.length, params.k]);
        } else {
            missing_bond_params.push(bond_params.len());
            bond_params.push([0.0, 0.0]);
        }
    }

    let mut angles_vec = Vec::new();
    let mut angle_params = Vec::new();
    let mut missing_angle_params = Vec::new();
    for angle in &topology.angles {
        let (i, j, k) = (angle.i, angle.j, angle.k);
        angles_vec.push([i, j, k]);
        if let Some(params) = lookup_angle(
            (&atom_types[i], &atom_classes[i]),
            (&atom_types[j], &atom_classes[j]),
            (&atom_types[k], &atom_classes[k]),
            ff,
        ) {
            angle_params.push([params.angle, params.k]);
        } else {
            missing_angle_params.push(angle_params.len());
            angle_params.push([0.0, 0.0]);
        }
    }

    // A bond or angle with no entry in the force field holds 0.0 and is listed in its report.
    // Strict mode refuses it, as it refuses a missing charge or Lennard-Jones value (FR-6b).
    // A bond or angle inside a water molecule is listed but not refused: water parameters come
    // from the water model, which has no bonded terms here, not from the force field.
    let refused_bonds = missing_bond_params
        .iter()
        .filter(|&&n| !bonds_vec[n].iter().all(|&a| is_solvent[a]))
        .count();
    let refused_angles = missing_angle_params
        .iter()
        .filter(|&&n| !angles_vec[n].iter().all(|&a| is_solvent[a]))
        .count();
    if !missing_bond_params.is_empty() {
        log::warn!(
            "parameterize_structure: {} of {} bond(s) have no force-field bond parameter \
             (the parameter array holds 0.0 for them) -- see MDParameters::missing_bond_params",
            missing_bond_params.len(),
            topology.bonds.len()
        );
        if options.strict && refused_bonds > 0 {
            return Err(ParamError::MissingBondParams(refused_bonds));
        }
    }
    if !missing_angle_params.is_empty() {
        log::warn!(
            "parameterize_structure: {} of {} angle(s) have no force-field angle parameter \
             (the parameter array holds 0.0 for them) -- see MDParameters::missing_angle_params",
            missing_angle_params.len(),
            topology.angles.len()
        );
        if options.strict && refused_angles > 0 {
            return Err(ParamError::MissingAngleParams(refused_angles));
        }
    }

    let mut dihedrals_vec = Vec::new();
    let mut all_proper_terms = Vec::new();
    let mut max_proper_terms = 0;
    let mut unmatched_proper_dihedrals = Vec::new();
    for dih in &topology.proper_dihedrals {
        let proper_matches = lookup_proper(
            &atom_classes[dih.i],
            &atom_types[dih.i],
            &atom_classes[dih.j],
            &atom_types[dih.j],
            &atom_classes[dih.k],
            &atom_types[dih.k],
            &atom_classes[dih.l],
            &atom_types[dih.l],
            ff,
        );

        if proper_matches.is_empty() {
            unmatched_proper_dihedrals.push([dih.i, dih.j, dih.k, dih.l]);
        } else {
            // lookup_proper returns at most one entry, as OpenMM applies one per quadruple. Its
            // terms are all kept, in order, when k != 0 (OpenMM's test: `if tordef.k[i] != 0`).
            let mut terms_collected = Vec::new();
            for params in proper_matches {
                for term in &params.terms {
                    if term.k != 0.0 {
                        terms_collected.push([term.periodicity as f32, term.phase, term.k]);
                    }
                }
            }

            if !terms_collected.is_empty() {
                max_proper_terms = max_proper_terms.max(terms_collected.len());
                dihedrals_vec.push([dih.i, dih.j, dih.k, dih.l]);
                all_proper_terms.push(terms_collected);
            }
        }
    }

    let mut dihedral_params = Vec::with_capacity(dihedrals_vec.len() * max_proper_terms);
    for terms in all_proper_terms {
        for i in 0..max_proper_terms {
            if i < terms.len() {
                dihedral_params.push(terms[i]);
            } else {
                dihedral_params.push([0.0, 0.0, 0.0]);
            }
        }
    }

    // Impropers follow OpenMM's PeriodicTorsionGenerator: candidates from every atom with
    // three or more bonds, rule choice, and the `ordering` atom order (see `improper`).
    let mut residue_of: Vec<Option<usize>> = vec![None; n_atoms];
    for (res_idx, res_info) in processed.residue_info.iter().enumerate() {
        for slot in residue_of
            .iter_mut()
            .skip(res_info.start_atom)
            .take(res_info.num_atoms)
        {
            *slot = Some(res_idx);
        }
    }
    let improper_atoms: Vec<ImproperAtom<'_>> = (0..n_atoms)
        .map(|i| ImproperAtom {
            atom_type: &atom_types[i],
            class: &atom_classes[i],
            element: &processed.raw_atoms.elements[i],
            residue: residue_of[i],
            template_index: atom_template_index[i],
        })
        .collect();
    // Solvent never takes part in an improper. Bond inference runs over the whole system, so
    // a water O next to a carbonyl C is bonded to it; left in, that water would be a
    // candidate outer atom with no residue template. Drop solvent atoms from the adjacency
    // the improper code sees: as centres, and as neighbours. Ligand and ion atoms are not
    // solvent and stay, so an untemplated one still reports `MissingResidueOrTemplate`.
    let improper_adjacency: HashMap<usize, Vec<usize>> = topology
        .adjacency
        .iter()
        .filter(|(centre, _)| !is_solvent[**centre])
        .map(|(centre, neighbours)| {
            (
                *centre,
                neighbours
                    .iter()
                    .copied()
                    .filter(|&n| !is_solvent[n])
                    .collect(),
            )
        })
        .collect();
    let mut assigned =
        assign_impropers(&improper_adjacency, &improper_atoms, &ff.improper_torsions)?;
    // Quads are unique, so this sort is total. It keeps the output order the callers saw
    // before, when impropers came from a sorted topology list.
    assigned.sort_by_key(|a| a.quad);

    let mut impropers_vec = Vec::new();
    let mut all_improper_terms = Vec::new();
    let mut max_improper_terms = 0;
    for assignment in assigned {
        // OpenMM adds one torsion per term with a non-zero k
        let terms_collected: Vec<[f32; 3]> = assignment
            .rule
            .terms
            .iter()
            .filter(|term| term.k != 0.0)
            .map(|term| [term.periodicity as f32, term.phase, term.k])
            .collect();
        if !terms_collected.is_empty() {
            max_improper_terms = max_improper_terms.max(terms_collected.len());
            impropers_vec.push(assignment.quad);
            all_improper_terms.push(terms_collected);
        }
    }

    let mut improper_params = Vec::with_capacity(impropers_vec.len() * max_improper_terms);
    for terms in all_improper_terms {
        for i in 0..max_improper_terms {
            if i < terms.len() {
                improper_params.push(terms[i]);
            } else {
                improper_params.push([0.0, 0.0, 0.0]);
            }
        }
    }

    // --- Nonbonded Exceptions (1-4) ---
    // Pre-compute 1-2 and 1-3 exclusions for filtering 1-4 exceptions
    let mut exclusions_123 = HashSet::new();
    for bond in &topology.bonds {
        let (i, j) = if bond.i < bond.j {
            (bond.i, bond.j)
        } else {
            (bond.j, bond.i)
        };
        exclusions_123.insert((i, j));
    }
    for angle in &topology.angles {
        let (i, k) = if angle.i < angle.k {
            (angle.i, angle.k)
        } else {
            (angle.k, angle.i)
        };
        exclusions_123.insert((i, k));
    }

    // Solvent atoms (water, per `ProcessedStructure::solvent_atoms`) never carry
    // torsion terms in any standard water model (TIP3P/TIP4P/...), so a *real*
    // 1-4 nonbonded exception can never involve one. `topology` here is built
    // purely from distance + covalent-radius inference over the WHOLE system
    // at once (see `proxide_geometry::geometry::topology::infer_bonds`), with
    // no residue-boundary or force-field-template awareness -- so a geometric
    // dihedral chain that touches a solvent atom only exists because two
    // different molecules got spuriously bonded together (e.g. a water's H
    // sitting anomalously close to another water's O, or to a protein atom).
    // Without this filter, such a spurious bond silently fabricates a "scaled
    // 1-4" nonbonded exception with a nonzero energy for atoms that have no
    // real covalent relationship at all. Found via prolix's
    // dhfr_pme_exclusion_census.py (task 260909_dhfr_gap_tranche2): a solvated
    // 1VII system (7507 atoms, only 596 of them protein) reported ~1563-1564
    // `pairs_14` entries, reproduced consistently across separate runs --
    // implausibly high for a 596-atom protein alone (low hundreds at most)
    // *and* including water, which must structurally contribute exactly zero
    // real 1-4 pairs (no water model has torsion terms) -- and at least one
    // entry referenced an atom index that didn't even exist in the 7507-atom
    // system. (An initial OpenMM-side "~40 exceptions" comparison baseline
    // for the same run was later retracted as unreliable -- a separate,
    // unrelated OpenMM/SWIG binding issue on that environment, prolix
    // backlog #5055 -- so it is deliberately not cited here; the anomaly
    // stands on proxide's own numbers alone.) See
    // `test_pairs_14_excludes_spurious_cross_water_bond` below.
    let solvent_set: HashSet<usize> = processed.solvent_atoms.iter().copied().collect();

    let mut pairs_14 = Vec::new();
    let mut seen_14_pairs = HashSet::new();
    let mut nonbonded_exceptions = Vec::new();
    for exc in &ff.exceptions {
        nonbonded_exceptions.push((
            exc.type1.clone(),
            exc.type2.clone(),
            exc.charge_prod,
            exc.sigma,
            exc.epsilon,
        ));
    }

    for dih in &topology.proper_dihedrals {
        if solvent_set.contains(&dih.i)
            || solvent_set.contains(&dih.j)
            || solvent_set.contains(&dih.k)
            || solvent_set.contains(&dih.l)
        {
            continue;
        }

        let pair_key = if dih.i < dih.l {
            (dih.i, dih.l)
        } else {
            (dih.l, dih.i)
        };
        if !seen_14_pairs.contains(&pair_key) && !exclusions_123.contains(&pair_key) {
            seen_14_pairs.insert(pair_key);
            pairs_14.push([dih.i, dih.l]);
        }
    }

    // --- CMAP ---
    let mut cmap_torsions = Vec::new();
    let mut cmap_map_indices = Vec::new();
    if let Some(cmap_data) = &ff.cmap_data {
        for i in 0..processed.num_residues {
            if i == 0 || i + 1 >= processed.num_residues {
                continue;
            }
            let res_prev = &processed.residue_info[i - 1];
            let res_curr = &processed.residue_info[i];
            let res_next = &processed.residue_info[i + 1];

            let find_atom =
                |ri: &proxide_core::processing::ResidueInfo, name: &str| -> Option<usize> {
                    (ri.start_atom..(ri.start_atom + ri.num_atoms))
                        .find(|&idx| processed.raw_atoms.atom_names[idx] == name)
                };

            if let (Some(idx1), Some(idx2), Some(idx3), Some(idx4), Some(idx5)) = (
                find_atom(res_prev, "C"),
                find_atom(res_curr, "N"),
                find_atom(res_curr, "CA"),
                find_atom(res_curr, "C"),
                find_atom(res_next, "N"),
            ) {
                let c1 = &atom_classes[idx1];
                let t2 = &atom_types[idx2];
                let t3 = &atom_types[idx3];
                let t4 = &atom_types[idx4];
                let c5 = &atom_classes[idx5];

                for torsion in &cmap_data.torsions {
                    if torsion.class1 == *c1
                        && torsion.type2 == *t2
                        && torsion.type3 == *t3
                        && torsion.type4 == *t4
                        && torsion.class5 == *c5
                    {
                        cmap_torsions.push([idx1, idx2, idx3, idx4, idx5]);
                        cmap_map_indices.push(torsion.map_index);
                        break;
                    }
                }
            }
        }
    }

    let resolved_nonbonded_14_params = resolve_14_params(
        &pairs_14,
        &charges,
        &sigmas,
        &epsilons,
        &atom_types,
        &ff.exceptions,
        ff.lj14scale,
        ff.coulomb14scale,
    );
    Ok(MDParameters {
        charges,
        sigmas,
        epsilons,
        radii: radii_out,
        scales: scales_out,
        atom_types,
        num_parameterized,
        num_skipped,
        bonds: bonds_vec,
        bond_params,
        angles: angles_vec,
        angle_params,
        dihedrals: dihedrals_vec,
        dihedral_params,
        max_proper_terms,
        impropers: impropers_vec,
        improper_params,
        max_improper_terms,
        pairs_14,
        resolved_nonbonded_14_params,
        nonbonded_exceptions,
        cmap_torsions,
        cmap_map_indices,

        cmap_grids: if let Some(cmap_data) = &ff.cmap_data {
            cmap_data.maps.clone()
        } else {
            Vec::new()
        },
        unparameterized_atoms,
        unparameterized_terms: Vec::new(),
        missing_charge_atoms,
        missing_nonbonded_atoms,
        missing_bond_params,
        missing_angle_params,
        missing_gbsa_atoms,
        unmatched_proper_dihedrals,
        missing_template_atoms,
        missing_terminal_templates,
        unmatched_template_residues,
    })
}

/// Parameterize a molecule using GAFF (for ligands and small molecules)
///
/// This function is for molecules that don't have residue templates.
/// It infers topology from coordinates, assigns GAFF atom types, and
/// looks up LJ parameters from the GAFF parameter set.
///
/// What it does NOT provide, and how that is reported: GAFF supplies no
/// partial charges, and `GaffParameters`' bond/angle tables are empty, so
/// there are no real charges, bonded parameters, or charge-dependent 1-4
/// parameters to return. Those vectors come back EMPTY and are named in
/// [`MDParameters::unparameterized_terms`]. (They used to be all-zero
/// charges and one generic value per bond/angle/dihedral -- 0.15 nm/300,
/// 1.91 rad/100, k=0, k=10 -- reported as fully parameterized; debt #2352.)
/// Topology (`bonds`, `angles`, `dihedrals`, `impropers`, `pairs_14`) is
/// inferred from geometry and is real.
pub fn parameterize_molecule(
    coords: &[[f32; 3]],
    elements: &[String],
    bond_tolerance: f32,
) -> Result<MDParameters, ParamError> {
    use proxide_core::forcefield::topology::Topology;
    use proxide_gaff::gaff::{assign_gaff_types, GaffParameters};

    let n_atoms = elements.len();
    if coords.len() != n_atoms {
        return Err(ParamError::MissingTemplate(format!(
            "Coordinate/element count mismatch: {} vs {}",
            coords.len(),
            n_atoms
        )));
    }

    // Infer topology from coordinates
    let topology =
        proxide_geometry::geometry::topology::generate_topology(coords, elements, bond_tolerance);
    let gaff = GaffParameters::new();

    // Assign GAFF atom types
    let gaff_types = assign_gaff_types(elements, &topology, &gaff);

    // Initialize parameter arrays. No charges: GAFF has none (see doc above).
    let mut sigmas = vec![0.0f32; n_atoms];
    let mut epsilons = vec![0.0f32; n_atoms];
    let mut atom_types = vec![String::new(); n_atoms];
    let mut num_parameterized = 0usize;
    let mut num_skipped = 0usize;
    let mut unparameterized_atoms = Vec::new();

    // Assign LJ parameters from GAFF atom types
    for (i, gaff_type_opt) in gaff_types.iter().enumerate() {
        if let Some(gaff_type) = gaff_type_opt {
            if let Some(type_params) = gaff.atom_types.get(gaff_type) {
                sigmas[i] = type_params.sigma;
                epsilons[i] = type_params.epsilon;
                atom_types[i] = gaff_type.clone();
                num_parameterized += 1;
            } else {
                num_skipped += 1;
                unparameterized_atoms.push(i);
            }
        } else {
            num_skipped += 1;
            unparameterized_atoms.push(i);
        }
    }

    // Convert topology bonds to our format
    let bonds_vec: Vec<[usize; 2]> = topology.bonds.iter().map(|b| [b.i, b.j]).collect();

    // Generate angles from topology
    let angles = Topology::generate_angles(&topology.adjacency);
    let angles_vec: Vec<[usize; 3]> = angles.iter().map(|a| [a.i, a.j, a.k]).collect();

    // Generate dihedrals from topology
    let dihedrals = Topology::generate_proper_dihedrals(&topology.adjacency);
    let dihedrals_vec: Vec<[usize; 4]> = dihedrals.iter().map(|d| [d.i, d.j, d.k, d.l]).collect();

    // Generate impropers from topology
    let impropers = Topology::generate_improper_dihedrals(&topology.adjacency, elements);
    let impropers_vec: Vec<[usize; 4]> = impropers.iter().map(|d| [d.i, d.j, d.k, d.l]).collect();

    // No bond/angle/dihedral/improper parameters: GaffParameters' bonds and
    // angles tables are empty, and there is no dihedral table at all. One
    // generic value per term would be a fabricated measurement, so these stay
    // empty and are named in `unparameterized_terms`.
    //
    // 1-4 pairs from dihedrals are real topology. Their resolved parameters
    // depend on charges (chargeProd), which do not exist, so they are not
    // resolved either.
    let pairs_14: Vec<[usize; 2]> = dihedrals_vec.iter().map(|d| [d[0], d[3]]).collect();

    Ok(MDParameters {
        charges: Vec::new(),
        sigmas,
        epsilons,
        radii: None,
        scales: None,
        atom_types,
        num_parameterized,
        num_skipped,
        bonds: bonds_vec,
        bond_params: Vec::new(),
        angles: angles_vec,
        angle_params: Vec::new(),
        dihedrals: dihedrals_vec,
        dihedral_params: Vec::new(),
        max_proper_terms: 1,
        impropers: impropers_vec,
        improper_params: Vec::new(),
        max_improper_terms: 1,
        resolved_nonbonded_14_params: Vec::new(),
        pairs_14,
        nonbonded_exceptions: Vec::new(),
        cmap_torsions: Vec::new(),
        cmap_map_indices: Vec::new(),
        cmap_grids: Vec::new(),
        unparameterized_atoms,
        unparameterized_terms: UNPARAMETERIZED_TERM_NAMES.to_vec(),
        // The GAFF path names whole absent term classes above instead.
        missing_charge_atoms: Vec::new(),
        missing_nonbonded_atoms: Vec::new(),
        missing_bond_params: Vec::new(),
        missing_angle_params: Vec::new(),
        missing_gbsa_atoms: Vec::new(),
        unmatched_proper_dihedrals: Vec::new(),
        missing_template_atoms: Vec::new(),
        missing_terminal_templates: Vec::new(),
        unmatched_template_residues: Vec::new(),
    })
}

// --- Lookup Helpers ---

/// The first bond entry that names the two atoms, in either order. An entry names an atom by its
/// type or by its class, as the file wrote it (OpenMM's `_findAtomTypes`). Each atom is given as
/// (type, class).
fn lookup_bond<'a>(
    a: (&str, &str),
    b: (&str, &str),
    ff: &'a ForceField,
) -> Option<&'a HarmonicBondParam> {
    ff.harmonic_bonds.iter().find(|e| {
        let forward = e.kind1.names(&e.class1, a.0, a.1) && e.kind2.names(&e.class2, b.0, b.1);
        let reverse = e.kind1.names(&e.class1, b.0, b.1) && e.kind2.names(&e.class2, a.0, a.1);
        forward || reverse
    })
}

/// The first angle entry that names the three atoms, the central one second, in either order.
/// Each atom is given as (type, class), as for `lookup_bond`.
fn lookup_angle<'a>(
    a: (&str, &str),
    b: (&str, &str),
    c: (&str, &str),
    ff: &'a ForceField,
) -> Option<&'a HarmonicAngleParam> {
    ff.harmonic_angles.iter().find(|e| {
        let forward = e.kind1.names(&e.class1, a.0, a.1)
            && e.kind2.names(&e.class2, b.0, b.1)
            && e.kind3.names(&e.class3, c.0, c.1);
        let reverse = e.kind1.names(&e.class1, c.0, c.1)
            && e.kind2.names(&e.class2, b.0, b.1)
            && e.kind3.names(&e.class3, a.0, a.1);
        forward || reverse
    })
}

fn matches(def: &str, cls: &str, typ: &str) -> bool {
    def == cls || def == typ || def == "X" || def.is_empty()
}

#[allow(clippy::too_many_arguments)]
fn lookup_proper<'a>(
    c1: &str,
    t1: &str,
    c2: &str,
    t2: &str,
    c3: &str,
    t3: &str,
    c4: &str,
    t4: &str,
    ff: &'a ForceField,
) -> Vec<&'a ProperTorsionParam> {
    let mut specific_matches: Vec<&'a ProperTorsionParam> = Vec::new();
    let mut wildcard_matches: Vec<&'a ProperTorsionParam> = Vec::new();

    for t in &ff.proper_torsions {
        // Forward match?
        let fwd_match = matches(&t.class2, c2, t2)
            && matches(&t.class3, c3, t3)
            && matches(&t.class1, c1, t1)
            && matches(&t.class4, c4, t4);

        // Reverse match?
        let rev_match = matches(&t.class2, c3, t3)
            && matches(&t.class3, c2, t2)
            && matches(&t.class1, c4, t4)
            && matches(&t.class4, c1, t1);

        if fwd_match || rev_match {
            let has_wildcard = t.class1.is_empty()
                || t.class1 == "X"
                || t.class2.is_empty()
                || t.class2 == "X"
                || t.class3.is_empty()
                || t.class3 == "X"
                || t.class4.is_empty()
                || t.class4 == "X";

            if has_wildcard {
                wildcard_matches.push(t);
            } else {
                specific_matches.push(t);
            }
        }
    }

    // OpenMM's PeriodicTorsionGenerator.createForce (forcefield.py) applies the terms of ONE entry
    // per quadruple: the first specific match, else the first wildcard match. Later matches
    // (duplicates, reversed duplicates, other wildcards) are not added. "First" is file order here.
    // OpenMM iterates a set of entry indices (`propersForAtomType[type2]`), whose order is usually
    // but not always file order. The two agree for every quadruple the shipped files' templates can
    // form; a custom file with overlapping entries can differ.
    specific_matches
        .into_iter()
        .chain(wildcard_matches)
        .take(1)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn resolve_14_params(
    pairs_14: &[[usize; 2]],
    charges: &[f32],
    sigmas: &[f32],
    epsilons: &[f32],
    atom_types: &[String],
    exceptions: &[NonbondedException],
    lj14scale: f32,
    coulomb14scale: f32,
) -> Vec<[f32; 3]> {
    pairs_14
        .iter()
        .map(|&[i, j]| {
            let ti = &atom_types[i];
            let tj = &atom_types[j];
            if let Some(exc) = exceptions
                .iter()
                .find(|e| (&e.type1 == ti && &e.type2 == tj) || (&e.type1 == tj && &e.type2 == ti))
            {
                [exc.charge_prod, exc.sigma, exc.epsilon]
            } else {
                let charge_prod = coulomb14scale * charges[i] * charges[j];
                let sigma = 0.5 * (sigmas[i] + sigmas[j]);
                let epsilon = lj14scale * (epsilons[i] * epsilons[j]).sqrt();
                [charge_prod, sigma, epsilon]
            }
        })
        .collect()
}

/// Build lookup map from atom type -> GBSA params
fn build_gbsa_map(params: &[GBSAOBCParam]) -> HashMap<String, &GBSAOBCParam> {
    params.iter().map(|p| (p.atom_type.clone(), p)).collect()
}

/// The force-field template to use for a residue at the given chain position:
/// `N<name>` at the N terminus, else `C<name>` at the C terminus, when the force
/// field has it; otherwise `base_name`.
pub fn terminal_template_name(
    base_name: &str,
    is_n_term: bool,
    is_c_term: bool,
    ff: &ForceField,
) -> String {
    if is_n_term {
        let n_name = format!("N{}", base_name);
        if ff.get_residue(&n_name).is_some() {
            return n_name;
        }
    }
    if is_c_term {
        let c_name = format!("C{}", base_name);
        if ff.get_residue(&c_name).is_some() {
            return c_name;
        }
    }
    base_name.to_string()
}

/// Whether residue `res_idx` is the first and whether it is the last of its chain.
pub fn chain_ends(processed: &ProcessedStructure, res_idx: usize) -> (bool, bool) {
    let chain_id = &processed.residue_info[res_idx].chain_id;
    let is_n_term = res_idx == 0 || processed.residue_info[res_idx - 1].chain_id != *chain_id;
    let is_c_term = res_idx + 1 == processed.num_residues
        || processed.residue_info[res_idx + 1].chain_id != *chain_id;
    (is_n_term, is_c_term)
}

/// The template a residue uses: the name it is looked up under and the template found.
#[derive(Debug, Clone)]
pub struct TemplateChoice<'a> {
    /// The terminal variant when `auto_terminal_caps` is set and the force field has it (see
    /// [`terminal_template_name`]), else the residue name.
    pub name: String,
    /// The template under `name`, or else under the residue name. `None` when the force field
    /// has neither.
    pub template: Option<&'a proxide_core::forcefield::ResidueTemplate>,
}

/// The template choice of residue `res_idx`. `parameterize_structure` and the template topology
/// both call this, so the two cannot choose different templates.
pub fn choose_residue_template<'a>(
    processed: &ProcessedStructure,
    res_idx: usize,
    ff: &'a ForceField,
    auto_terminal_caps: bool,
) -> TemplateChoice<'a> {
    let res_name = processed.residue_info[res_idx].res_name.as_str();
    let name = if auto_terminal_caps {
        let (is_n_term, is_c_term) = chain_ends(processed, res_idx);
        terminal_template_name(res_name, is_n_term, is_c_term, ff)
    } else {
        res_name.to_string()
    };
    let template = ff.get_residue(&name).or_else(|| ff.get_residue(res_name));
    TemplateChoice { name, template }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::forcefield::{ForceField, NonbondedParam};
    use proxide_core::structure::{AtomRecord, RawAtomData};

    fn make_test_forcefield() -> ForceField {
        let mut ff = ForceField::new("test".to_string());

        // The atom types the templates below use. A template atom whose type is not defined is
        // an error (see template_match), so the test force field must define them.
        for (name, element) in [("N", "N"), ("CX", "C"), ("C", "C")] {
            ff.atom_types.push(proxide_core::forcefield::AtomType {
                name: name.to_string(),
                class: name.to_string(),
                element: element.to_string(),
                mass: 12.011,
                charge: None,
            });
        }

        // Add GBSA param
        ff.gbsa_obc_params.push(GBSAOBCParam {
            atom_type: "N".to_string(),
            charge: None,
            radius: 0.15,
            scale: 0.8,
        });

        // Add a simple ALA template
        ff.residue_templates
            .push(proxide_core::forcefield::ResidueTemplate {
                name: "ALA".to_string(),
                atoms: vec![
                    proxide_core::forcefield::ResidueAtom {
                        name: "N".to_string(),
                        atom_type: "N".to_string(),
                        charge: Some(-0.4157),
                    },
                    proxide_core::forcefield::ResidueAtom {
                        name: "CA".to_string(),
                        atom_type: "CX".to_string(),
                        charge: Some(0.0337),
                    },
                    proxide_core::forcefield::ResidueAtom {
                        name: "C".to_string(),
                        atom_type: "C".to_string(),
                        charge: Some(0.5973),
                    },
                    proxide_core::forcefield::ResidueAtom {
                        name: "N2".to_string(),
                        atom_type: "N".to_string(),
                        charge: Some(-0.4157),
                    },
                ],
                bonds: vec![],
                external_bonds: vec![],
                override_level: None,
            });

        // Add nonbonded params
        ff.nonbonded_params.push(NonbondedParam {
            atom_type: "N".to_string(),
            by_class: false,
            charge: None,
            sigma: 0.325,
            epsilon: 0.711,
        });
        ff.nonbonded_params.push(NonbondedParam {
            atom_type: "CX".to_string(),
            by_class: false,
            charge: None,
            sigma: 0.339,
            epsilon: 0.457,
        });
        ff.nonbonded_params.push(NonbondedParam {
            atom_type: "C".to_string(),
            by_class: false,
            charge: None,
            sigma: 0.339,
            epsilon: 0.359,
        });

        ff.build_indices();
        ff
    }

    fn make_test_structure() -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(3);

        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "N".to_string(),
            alt_loc: ' ',
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "N".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 1.5,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        raw.add_atom(AtomRecord {
            serial: 3,
            atom_name: "C".to_string(),
            alt_loc: ' ',
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 3.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });

        ProcessedStructure::from_raw(raw).unwrap()
    }

    #[test]
    fn test_parameterize_simple() {
        let ff = make_test_forcefield();
        let structure = make_test_structure();
        let options = ParamOptions::default();

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();

        assert_eq!(params.charges.len(), 3);
        assert!((params.charges[0] - (-0.4157)).abs() < 1e-4); // N
        assert!((params.charges[1] - 0.0337).abs() < 1e-4); // CA
        assert!((params.charges[2] - 0.5973).abs() < 1e-4); // C

        assert_eq!(params.atom_types[0], "N");
        assert_eq!(params.atom_types[1], "CX");
        assert_eq!(params.atom_types[2], "C");

        assert_eq!(params.num_parameterized, 3);
        assert_eq!(params.num_skipped, 0);
    }

    #[test]
    fn test_missing_template_skip() {
        let ff = ForceField::new("empty".to_string());
        let structure = make_test_structure();
        let options = ParamOptions {
            auto_terminal_caps: false,
            missing_mode: MissingResidueMode::SkipWarn,
            ..Default::default()
        };

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();

        // All atoms should be skipped (template not found)
        assert_eq!(params.num_skipped, 3);
        assert_eq!(params.num_parameterized, 0);
    }

    #[test]
    fn test_missing_template_fail() {
        let ff = ForceField::new("empty".to_string());
        let structure = make_test_structure();
        let options = ParamOptions {
            auto_terminal_caps: false,
            missing_mode: MissingResidueMode::Fail,
            ..Default::default()
        };

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let result = parameterize_structure(&structure, &topology, &ff, &options);
        assert!(result.is_err());
    }

    #[test]
    fn test_dihedral_and_improper_params() {
        let mut ff = make_test_forcefield();

        // Add Proper Torsion
        ff.proper_torsions
            .push(proxide_core::forcefield::ProperTorsionParam {
                class1: "N".to_string(),
                class2: "CX".to_string(),
                class3: "C".to_string(),
                class4: "N".to_string(),
                terms: vec![proxide_core::forcefield::TorsionTerm {
                    periodicity: 3,
                    phase: 0.0,
                    k: 1.5,
                }],
            });

        // Add Improper
        ff.improper_torsions
            .push(proxide_core::forcefield::ImproperTorsionParam {
                class1: "N".to_string(),
                class2: "N".to_string(),
                class3: "CX".to_string(), // Center
                class4: "C".to_string(),
                terms: vec![proxide_core::forcefield::TorsionTerm {
                    periodicity: 2,
                    phase: std::f32::consts::PI,
                    k: 10.0,
                }],
                ordering: proxide_core::forcefield::ImproperOrdering::Default,
            });

        // Set up 4-atom linear topology: N-CA-C-N2 (names are unique within a residue)
        let mut raw = RawAtomData::with_capacity(4);
        for (i, name) in ["N", "CA", "C", "N2"].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (i + 1) as i32,
                atom_name: name.to_string(),
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                x: i as f32,
                y: 0.0,
                z: 0.0,
                element: (if name.starts_with('N') { "N" } else { "C" }).to_string(),
                ..AtomRecord::default()
            });
        }
        let structure = ProcessedStructure::from_raw(raw).unwrap();

        let bonds = vec![
            proxide_core::forcefield::Bond::new(0, 1),
            proxide_core::forcefield::Bond::new(1, 2),
            proxide_core::forcefield::Bond::new(2, 3),
        ];
        let elements = vec![
            "N".to_string(),
            "C".to_string(),
            "C".to_string(),
            "N".to_string(),
        ];
        let topology = proxide_core::forcefield::Topology::new(bonds, &elements);

        let options = ParamOptions::default();
        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();

        assert!(params.unparameterized_atoms.is_empty());
        assert_eq!(params.dihedrals, vec![[0, 1, 2, 3]]);
        assert_eq!(params.dihedral_params, vec![[3.0, 0.0, 1.5]]);
        assert_eq!(params.pairs_14, vec![[0, 3]]); // Check 1-4 exception scaling logic
    }

    #[test]
    fn test_cmap_params() {
        let mut ff = make_test_forcefield();
        ff.cmap_data = Some(proxide_core::forcefield::CMAPData {
            torsions: vec![proxide_core::forcefield::CMAPTorsion {
                class1: "N".to_string(),
                type2: "CX".to_string(),
                type3: "C".to_string(),
                type4: "N".to_string(),
                class5: "CX".to_string(),
                map_index: 0,
            }],
            maps: vec![proxide_core::forcefield::CMAPGrid {
                size: 24,
                energies: vec![0.0; 24 * 24],
            }],
        });

        let structure = make_test_structure();
        let bonds = vec![
            proxide_core::forcefield::Bond::new(0, 1),
            proxide_core::forcefield::Bond::new(1, 2),
        ];
        let elements = vec!["N".to_string(), "C".to_string(), "C".to_string()];
        let topology = proxide_core::forcefield::Topology::new(bonds, &elements);
        let options = ParamOptions::default();

        let _ = parameterize_structure(&structure, &topology, &ff, &options).unwrap();
    }

    #[test]
    fn test_missing_residue_closest_match_stub() {
        let ff = ForceField::new("empty".to_string());
        let structure = make_test_structure();
        let options = ParamOptions {
            auto_terminal_caps: false,
            missing_mode: MissingResidueMode::ClosestMatch,
            ..Default::default()
        };

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();
        // Should fall back to elements since it's a stub
        assert_eq!(params.num_skipped, 3);
    }

    #[test]
    fn test_param_error_display() {
        assert!(format!("{}", ParamError::MissingTemplate("FOO".into())).contains("FOO"));
        // Using _ to suppress warning and still call Display for coverage
        let _ = format!("{}", ParamError::_MissingAtom("RES".into(), "ATM".into()));
        let _ = format!("{}", ParamError::_MissingNonbonded("TYPE".into()));
    }

    #[test]
    fn test_missing_template_fail_message() {
        let ff = ForceField::new("empty".to_string());
        let structure = make_test_structure();
        let options = ParamOptions {
            auto_terminal_caps: false,
            missing_mode: MissingResidueMode::Fail,
            ..Default::default()
        };

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let result = parameterize_structure(&structure, &topology, &ff, &options);
        assert!(result.is_err());
        assert!(format!("{}", result.unwrap_err()).contains("ALA"));
    }

    #[test]
    fn test_terminal_caps_last_only() {
        let mut ff = make_test_forcefield();
        // Add CALA
        ff.residue_templates
            .push(proxide_core::forcefield::ResidueTemplate {
                name: "CALA".to_string(),
                atoms: vec![
                    proxide_core::forcefield::ResidueAtom {
                        name: "N".to_string(),
                        atom_type: "N".to_string(),
                        charge: Some(-0.6),
                    },
                    proxide_core::forcefield::ResidueAtom {
                        name: "CA".to_string(),
                        atom_type: "CX".to_string(),
                        charge: Some(0.01),
                    },
                    proxide_core::forcefield::ResidueAtom {
                        name: "C".to_string(),
                        atom_type: "C".to_string(),
                        charge: Some(0.5),
                    },
                ],
                bonds: vec![],
                external_bonds: vec![],
                override_level: None,
            });
        ff.build_indices();

        let mut raw = RawAtomData::new();
        // Chain A: 2 residues.
        // Residue 1: N, CA, C (ALA)
        // Residue 2: N, CA, C (ALA) -> Should be CALA
        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "N".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            element: "N".to_string(),
            ..AtomRecord::default()
        });
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "CA".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            x: 1.0,
            y: 0.0,
            z: 0.0,
            element: "C".to_string(),
            ..AtomRecord::default()
        });
        raw.add_atom(AtomRecord {
            serial: 3,
            atom_name: "C".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            x: 2.0,
            y: 0.0,
            z: 0.0,
            element: "C".to_string(),
            ..AtomRecord::default()
        });

        raw.add_atom(AtomRecord {
            serial: 4,
            atom_name: "N".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 2,
            x: 10.0,
            y: 0.0,
            z: 0.0,
            element: "N".to_string(),
            ..AtomRecord::default()
        });
        raw.add_atom(AtomRecord {
            serial: 5,
            atom_name: "CA".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 2,
            x: 11.0,
            y: 0.0,
            z: 0.0,
            element: "C".to_string(),
            ..AtomRecord::default()
        });
        raw.add_atom(AtomRecord {
            serial: 6,
            atom_name: "C".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 2,
            x: 12.0,
            y: 0.0,
            z: 0.0,
            element: "C".to_string(),
            ..AtomRecord::default()
        });

        let structure = ProcessedStructure::from_raw(raw).unwrap();
        let topology = proxide_core::forcefield::Topology::new(
            vec![],
            &[
                "N".to_string(),
                "C".to_string(),
                "C".to_string(),
                "N".to_string(),
                "C".to_string(),
                "C".to_string(),
            ],
        );
        let options = ParamOptions {
            auto_terminal_caps: true,
            missing_mode: MissingResidueMode::SkipWarn,
            ..Default::default()
        };

        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();

        // Residue 2 (atoms 3,4,5): CALA
        assert_eq!(params.charges[3], -0.6);
        assert_eq!(params.charges[4], 0.01);
    }

    #[test]
    fn test_parameterize_molecule_error() {
        let elements = vec!["O".to_string()];
        let coords = vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
        let res = parameterize_molecule(&coords, &elements, 1.3);
        assert!(res.is_err());
        assert!(format!("{}", res.unwrap_err()).contains("mismatch"));
    }

    /// Debt #2352: the GAFF molecule path has no charge or bonded tables. It
    /// used to return all-zero charges and one generic value per bonded term
    /// while reporting the molecule as parameterized. Now: real topology,
    /// empty parameter vectors, and every missing class named.
    #[test]
    fn test_parameterize_molecule_reports_missing_terms_instead_of_fabricating() {
        // Ethanol-like heavy-atom chain C-C-O plus enough geometry for a
        // dihedral: C-C-C-O, ~1.5 A spacing, zig-zag.
        let elements: Vec<String> = ["C", "C", "C", "O"].iter().map(|s| s.to_string()).collect();
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.03, 1.43, 0.0],
            [3.45, 1.43, 0.3],
        ];
        let p = parameterize_molecule(&coords, &elements, 1.3).unwrap();

        assert!(
            !p.bonds.is_empty(),
            "topology is real and must still be returned"
        );
        assert!(!p.angles.is_empty());
        assert!(!p.dihedrals.is_empty());
        assert_eq!(p.pairs_14.len(), p.dihedrals.len());

        assert!(
            p.charges.is_empty(),
            "no charges exist; got {:?}",
            p.charges
        );
        assert!(p.bond_params.is_empty());
        assert!(p.angle_params.is_empty());
        assert!(p.dihedral_params.is_empty());
        assert!(p.improper_params.is_empty());
        assert!(p.resolved_nonbonded_14_params.is_empty());
        assert_eq!(p.unparameterized_terms, UNPARAMETERIZED_TERM_NAMES.to_vec());
    }

    /// One ALA protein residue (atoms 0,1,2; far from the waters) plus two
    /// TIP3P-geometry `HOH` water molecules (atoms 3,4,5 and 6,7,8), well
    /// separated from each other and from the protein so `infer_bonds` can't
    /// spuriously connect them. `is_hetatm: true` on the water atoms is
    /// required: solvent classification only triggers on HETATM records
    /// (see `ProcessedStructure::from_raw_with_config`).
    fn make_water_structure() -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(9);

        for (i, name) in ["N", "CA", "C"].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (i + 1) as i32,
                atom_name: name.to_string(),
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                x: i as f32,
                y: 100.0,
                z: 0.0,
                element: (if *name == "N" { "N" } else { "C" }).to_string(),
                ..AtomRecord::default()
            });
        }

        // r(OH) = 0.9572 A, theta(HOH) = 104.52 deg -- matches the TIP3P
        // model geometry documented on `water::tip3p()`.
        let water_geom: [[f32; 3]; 3] =
            [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2397, 0.9266, 0.0]];
        let names = ["O", "H1", "H2"];
        let elements = ["O", "H", "H"];
        for water_idx in 0..2usize {
            let offset_x = water_idx as f32 * 50.0;
            for atom_idx in 0..3usize {
                raw.add_atom(AtomRecord {
                    serial: (10 + water_idx * 3 + atom_idx) as i32,
                    atom_name: names[atom_idx].to_string(),
                    res_name: "HOH".to_string(),
                    chain_id: "W".to_string(),
                    res_seq: 100 + water_idx as i32,
                    x: water_geom[atom_idx][0] + offset_x,
                    y: water_geom[atom_idx][1],
                    z: water_geom[atom_idx][2],
                    element: elements[atom_idx].to_string(),
                    is_hetatm: true,
                    ..AtomRecord::default()
                });
            }
        }

        ProcessedStructure::from_raw(raw).unwrap()
    }

    #[test]
    fn test_water_oh_bonds_locked() {
        // Locks pre-existing, correct behavior (independent of the solvent
        // parameterization fix): geometric bond inference already finds
        // exactly the 2 O-H bonds per water molecule, with no spurious H-H
        // or cross-molecule bonds, because it works on distance + covalent
        // radii and never consults `residue_info`/`molecule_type` at all.
        let structure = make_water_structure();
        assert_eq!(structure.solvent_atoms.len(), 6); // 2 waters x 3 atoms

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let water_set: HashSet<usize> = structure.solvent_atoms.iter().copied().collect();
        let water_bonds: Vec<_> = topology
            .bonds
            .iter()
            .filter(|b| water_set.contains(&b.i) && water_set.contains(&b.j))
            .collect();
        assert_eq!(water_bonds.len(), 4); // 2 O-H bonds x 2 waters
    }

    #[test]
    fn test_parameterize_solvent_water_tip3p() {
        // Reproduces the diagnosed defect: before the fix, solvent atoms
        // were excluded from `residue_info` and therefore invisible to this
        // function's residue-template loop, so charges/sigmas/epsilons
        // stayed at 0.0 for every water atom no matter what force field was
        // supplied. This asserts the fixed behavior: nonzero charges and a
        // nonzero oxygen epsilon, matching the TIP3P model converted from
        // its native AMBER units (Angstrom, kcal/mol) to the nm/kJ-mol
        // convention used everywhere else in `MDParameters`.
        let ff = make_test_forcefield();
        let structure = make_water_structure();
        let options = ParamOptions::default(); // water_model is None: TIP3P when no file template

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();

        // Atom order: 0,1,2 = ALA N/CA/C; 3,4,5 = water 1 O/H1/H2.
        let o1 = 3;
        let h1a = 4;
        let h1b = 5;

        assert!(
            (params.charges[o1] - (-0.834)).abs() < 1e-4,
            "O charge: {}",
            params.charges[o1]
        );
        assert!((params.charges[h1a] - 0.417).abs() < 1e-4);
        assert!((params.charges[h1b] - 0.417).abs() < 1e-4);

        let expected_sigma_nm = 3.150_61 * ANGSTROM_TO_NM;
        let expected_epsilon_kj = 0.1521 * KCAL_TO_KJ;
        assert!(
            (params.sigmas[o1] - expected_sigma_nm).abs() < 1e-4,
            "O sigma (nm): {}",
            params.sigmas[o1]
        );
        assert!(
            (params.epsilons[o1] - expected_epsilon_kj).abs() < 1e-4,
            "O epsilon (kJ/mol): {}",
            params.epsilons[o1]
        );
        // TIP3P hydrogens carry zero LJ epsilon by design (not to be
        // confused with the "never visited" zero this whole fix addresses).
        assert_eq!(params.epsilons[h1a], 0.0);
        assert_eq!(params.epsilons[h1b], 0.0);

        // Every water atom got parameterized -- none of them are flagged in
        // the unparameterized-atom report.
        for &idx in &structure.solvent_atoms {
            assert!(
                !params.unparameterized_atoms.contains(&idx),
                "water atom {idx} should not be reported as unparameterized"
            );
        }

        // Sanity: the ordinary protein path is untouched by the solvent fix.
        assert!((params.charges[0] - (-0.4157)).abs() < 1e-4); // ALA N
    }

    #[test]
    fn test_pairs_14_excludes_spurious_cross_water_bond() {
        // Bug 2 (task 260909_dhfr_gap_tranche2, proxide side of a prolix-reported
        // anomaly): a solvated 1VII system (7507 atoms, only 596 of them
        // protein) reported ~1563-1564 `pairs_14` entries, reproduced across
        // separate runs -- implausibly high for a 596-atom protein alone, and
        // definitely wrong insofar as it includes any water atom at all
        // (water has zero real 1-4 pairs in every standard water model,
        // independent of any protein-side count) -- and at least one
        // prolix-reported pair referenced an atom index that didn't exist in
        // the 7507-atom system. (A same-run OpenMM-side "~40 exceptions"
        // comparison baseline was later retracted as unreliable -- an
        // unrelated OpenMM/SWIG binding issue, prolix backlog #5055 -- so
        // it's deliberately not relied on here.) Root cause: `topology`
        // is built by pure distance + covalent-radius bond inference over the
        // WHOLE system at once (`infer_bonds`, no residue-boundary or
        // force-field-template awareness), so two DIFFERENT water molecules
        // placed close enough together get a spurious inter-molecular "bond" --
        // and, before the fix, `pairs_14` was built directly from raw geometric
        // `topology.proper_dihedrals` with no check that the resulting chain
        // stayed within a single, real, force-field-bonded molecule. Since water
        // has zero real torsions in every standard water model, ANY water-
        // touching entry in `pairs_14` is definitionally spurious.
        //
        // This test manufactures exactly that spurious bond (water 1's H2 placed
        // 1.0 A from water 2's O -- well inside the O-H bonding threshold of
        // (0.66+0.31)*1.3 = 1.261 A -- while every other inter-water distance
        // stays outside any bonding threshold) and asserts:
        //   1. the spurious bond really does form (sanity: the mechanism fires);
        //   2. it really does create a geometric proper dihedral entirely among
        //      water atoms (sanity: the dihedral-generation step is exercised);
        //   3. `parameterize_structure`'s `pairs_14` contains NO entry touching
        //      any solvent atom (the actual fix -- this would have failed
        //      before it, since the raw geometric dihedral from point 2 would
        //      have been pushed straight into `pairs_14`).
        let ff = make_test_forcefield();
        let mut raw = RawAtomData::with_capacity(6);

        // Water 1: standard TIP3P geometry at the origin.
        let water1_geom: [[f32; 3]; 3] =
            [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2397, 0.9266, 0.0]];
        // Water 2: translated so its O sits exactly 1.0 A from water 1's H2
        // (spurious-bond distance), with every other cross-molecule pair kept
        // outside any bonding threshold (see test docstring for the arithmetic).
        let water2_origin = [-0.2397_f32, 1.9266_f32, 0.0_f32];
        let water2_geom: [[f32; 3]; 3] = [
            water2_origin,
            [
                water2_origin[0] + 0.9572,
                water2_origin[1],
                water2_origin[2],
            ],
            [
                water2_origin[0] - 0.2397,
                water2_origin[1] + 0.9266,
                water2_origin[2],
            ],
        ];
        let names = ["O", "H1", "H2"];
        let elements = ["O", "H", "H"];
        for (water_idx, geom) in [water1_geom, water2_geom].iter().enumerate() {
            for atom_idx in 0..3usize {
                raw.add_atom(AtomRecord {
                    serial: (water_idx * 3 + atom_idx + 1) as i32,
                    atom_name: names[atom_idx].to_string(),
                    res_name: "HOH".to_string(),
                    chain_id: "W".to_string(),
                    res_seq: 100 + water_idx as i32,
                    x: geom[atom_idx][0],
                    y: geom[atom_idx][1],
                    z: geom[atom_idx][2],
                    element: elements[atom_idx].to_string(),
                    is_hetatm: true,
                    ..AtomRecord::default()
                });
            }
        }

        let structure = ProcessedStructure::from_raw(raw).unwrap();
        assert_eq!(structure.solvent_atoms.len(), 6);
        let solvent_set: HashSet<usize> = structure.solvent_atoms.iter().copied().collect();

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        // Sanity 1: the spurious cross-molecule bond (water1 H2 [index 2] --
        // water2 O [index 3]) really did form.
        let has_spurious_bond = topology
            .bonds
            .iter()
            .any(|b| (b.i == 2 && b.j == 3) || (b.i == 3 && b.j == 2));
        assert!(
            has_spurious_bond,
            "expected the manufactured close contact to be inferred as a bond; \
             got bonds: {:?}",
            topology.bonds
        );

        // Sanity 2: that spurious bond really does create a geometric proper
        // dihedral entirely among water atoms (all 4 chain atoms in
        // solvent_set).
        let has_all_water_dihedral = topology.proper_dihedrals.iter().any(|d| {
            solvent_set.contains(&d.i)
                && solvent_set.contains(&d.j)
                && solvent_set.contains(&d.k)
                && solvent_set.contains(&d.l)
        });
        assert!(
            has_all_water_dihedral,
            "expected the spurious bond to produce an all-water geometric \
             dihedral; got dihedrals: {:?}",
            topology.proper_dihedrals
        );

        // The actual fix: parameterize_structure must never surface a pairs_14
        // entry touching a solvent atom, no matter what spurious geometric
        // dihedral the raw distance-based topology contains.
        let options = ParamOptions::default();
        let params = parameterize_structure(&structure, &topology, &ff, &options).unwrap();
        for pair in &params.pairs_14 {
            assert!(
                !solvent_set.contains(&pair[0]) && !solvent_set.contains(&pair[1]),
                "pairs_14 must never include a solvent atom (spurious 1-4 \
                 exception), got pair {:?}",
                pair
            );
        }
    }

    #[test]
    fn test_out_of_range_bond_index_is_an_error() {
        let ff = make_test_forcefield();
        let mut raw = RawAtomData::with_capacity(2);
        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "CA".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            element: "C".to_string(),
            is_hetatm: false,
            ..AtomRecord::default()
        });
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "N".to_string(),
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            x: 1.5,
            y: 0.0,
            z: 0.0,
            element: "N".to_string(),
            is_hetatm: false,
            ..AtomRecord::default()
        });
        let structure = ProcessedStructure::from_raw(raw).unwrap();
        let n_atoms = structure.raw_atoms.num_atoms;

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let mut topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );
        topology
            .bonds
            .push(proxide_core::forcefield::Bond { i: n_atoms, j: 0 });

        let options = ParamOptions::default();
        let result = parameterize_structure(&structure, &topology, &ff, &options);

        match result {
            Err(ParamError::TopologyIndexOutOfRange {
                term,
                indices,
                n_atoms: na,
            }) => {
                assert_eq!(term, "bond");
                assert!(indices.contains(&n_atoms));
                assert_eq!(na, n_atoms);
            }
            _ => panic!(
                "Expected TopologyIndexOutOfRange error for bond, got: {:?}",
                result
            ),
        }
    }

    #[test]
    fn test_out_of_range_proper_index_is_an_error() {
        let ff = make_test_forcefield();
        let mut raw = RawAtomData::with_capacity(4);
        for i in 0..4 {
            raw.add_atom(AtomRecord {
                serial: i + 1,
                atom_name: format!("A{}", i),
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                x: i as f32 * 1.5,
                y: 0.0,
                z: 0.0,
                element: if i == 0 || i == 3 { "C" } else { "N" }.to_string(),
                is_hetatm: false,
                ..AtomRecord::default()
            });
        }
        let structure = ProcessedStructure::from_raw(raw).unwrap();
        let n_atoms = structure.raw_atoms.num_atoms;

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let mut topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );
        topology
            .proper_dihedrals
            .push(proxide_core::forcefield::Dihedral {
                i: 0,
                j: 1,
                k: 2,
                l: n_atoms + 5,
                is_improper: false,
            });

        let options = ParamOptions::default();
        let result = parameterize_structure(&structure, &topology, &ff, &options);

        match result {
            Err(ParamError::TopologyIndexOutOfRange {
                term,
                indices,
                n_atoms: na,
            }) => {
                assert_eq!(term, "proper");
                assert!(indices.contains(&(n_atoms + 5)));
                assert_eq!(na, n_atoms);
            }
            _ => panic!(
                "Expected TopologyIndexOutOfRange error for proper dihedral, got: {:?}",
                result
            ),
        }
    }

    #[test]
    fn test_unparameterized_report_and_strict_mode() {
        // Ligand atoms are, structurally, in exactly the same boat solvent
        // was before this fix: excluded from `residue_info`, so
        // `parameterize_structure` never visits them at all (ligand
        // parameterization is a separate opt-in path -- see
        // `parameterize_molecule` / py_chemistry). This checks the new
        // safety net (task B) catches that silently-zeroed case generically,
        // not just for water.
        let ff = make_test_forcefield();
        let mut raw = RawAtomData::with_capacity(2);
        for (i, name) in ["C1", "C2"].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (i + 1) as i32,
                atom_name: name.to_string(),
                res_name: "LIG".to_string(),
                chain_id: "L".to_string(),
                res_seq: 1,
                x: i as f32 * 1.5,
                y: 200.0,
                z: 0.0,
                element: "C".to_string(),
                is_hetatm: true,
                ..AtomRecord::default()
            });
        }
        let structure = ProcessedStructure::from_raw(raw).unwrap();
        assert_eq!(structure.ligand_groups.len(), 1);
        assert!(structure.residue_info.is_empty());

        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );

        // Lenient (default) mode: still returns Ok, but now says so instead
        // of staying silent.
        let lenient_options = ParamOptions::default();
        let params = parameterize_structure(&structure, &topology, &ff, &lenient_options).unwrap();
        assert_eq!(params.unparameterized_atoms.len(), 2);
        assert!(params.unparameterized_atoms.contains(&0));
        assert!(params.unparameterized_atoms.contains(&1));
        assert_eq!(params.charges[0], 0.0);

        // Strict mode: the exact same input now errors instead of quietly
        // returning zeros.
        let strict_options = ParamOptions {
            strict: true,
            ..Default::default()
        };
        let result = parameterize_structure(&structure, &topology, &ff, &strict_options);
        match result {
            Err(ParamError::UnparameterizedAtoms(n)) => assert_eq!(n, 2),
            other => panic!("expected UnparameterizedAtoms(2), got {other:?}"),
        }
    }

    #[test]
    fn test_parameterize_heavy_water_dod_tip3p() {
        let ff = make_test_forcefield();
        let mut raw = RawAtomData::new();
        for (i, name) in ["N", "CA", "C"].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (i + 1) as i32,
                atom_name: (*name).to_string(),
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                x: i as f32 * 1.5,
                y: 100.0,
                z: 0.0,
                element: (if *name == "N" { "N" } else { "C" }).to_string(),
                ..AtomRecord::default()
            });
        }
        let water_geom: [[f32; 3]; 3] =
            [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2397, 0.9266, 0.0]];
        for (idx, (name, elem)) in [("O", "O"), ("D1", "D"), ("D2", "D")].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (10 + idx) as i32,
                atom_name: (*name).to_string(),
                res_name: "DOD".to_string(),
                chain_id: "W".to_string(),
                res_seq: 100,
                x: water_geom[idx][0],
                y: water_geom[idx][1],
                z: water_geom[idx][2],
                element: (*elem).to_string(),
                is_hetatm: true,
                ..AtomRecord::default()
            });
        }
        let structure = ProcessedStructure::from_raw(raw).unwrap();
        let coords_slice: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        let topology = proxide_geometry::geometry::topology::generate_topology(
            coords_slice,
            &structure.raw_atoms.elements,
            1.3,
        );
        let params =
            parameterize_structure(&structure, &topology, &ff, &ParamOptions::default()).unwrap();
        assert!((params.charges[3] - (-0.834)).abs() < 1e-4);
        assert!((params.charges[4] - 0.417).abs() < 1e-4);
        assert!((params.charges[5] - 0.417).abs() < 1e-4);
        assert!(params.unparameterized_atoms.is_empty());
    }

    // --- FR-4 gap reports ---

    fn atom(name: &str, res_name: &str, res_seq: i32, x: f32) -> AtomRecord {
        AtomRecord {
            atom_name: name.to_string(),
            res_name: res_name.to_string(),
            chain_id: "A".to_string(),
            res_seq,
            x,
            element: name.chars().take(1).collect(),
            ..AtomRecord::default()
        }
    }

    fn structure_of(atoms: Vec<AtomRecord>) -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for a in atoms {
            raw.add_atom(a);
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    fn graph(bonds: &[(usize, usize)], structure: &ProcessedStructure) -> Topology {
        let bonds = bonds
            .iter()
            .map(|&(i, j)| proxide_core::forcefield::Bond::new(i, j))
            .collect();
        Topology::new(bonds, &structure.raw_atoms.elements)
    }

    fn run(
        structure: &ProcessedStructure,
        bonds: &[(usize, usize)],
        ff: &ForceField,
    ) -> MDParameters {
        let topology = graph(bonds, structure);
        parameterize_structure(structure, &topology, ff, &ParamOptions::default()).unwrap()
    }

    fn template_atom(name: &str, atom_type: &str) -> proxide_core::forcefield::ResidueAtom {
        proxide_core::forcefield::ResidueAtom {
            name: name.to_string(),
            atom_type: atom_type.to_string(),
            charge: Some(0.25),
        }
    }

    /// One `XXX` template with the given atoms, all of type `N`.
    fn ff_with_template(names: &[&str]) -> ForceField {
        let mut ff = make_test_forcefield();
        ff.residue_templates
            .push(proxide_core::forcefield::ResidueTemplate {
                name: "XXX".to_string(),
                atoms: names.iter().map(|n| template_atom(n, "N")).collect(),
                bonds: vec![],
                external_bonds: vec![],
                override_level: None,
            });
        ff.build_indices();
        ff
    }

    #[test]
    fn sp_fr4_missing_charge_is_listed() {
        let mut ff = ff_with_template(&["N", "CA"]);
        let last = ff.residue_templates.len() - 1;
        ff.residue_templates[last].atoms[1].charge = None;
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let params = run(&s, &[], &ff);
        assert_eq!(params.missing_charge_atoms, vec![1]);
        assert!(params.missing_nonbonded_atoms.is_empty());
        assert_eq!(params.charges[1], 0.0);
    }

    #[test]
    fn a_geometry_matched_hydrogen_without_a_charge_is_listed() {
        // The template's H1 is bonded to CA and has no charge. The structure's HX1 has another
        // name, so it is not matched by name and only the geometry pass can place it, next to CA.
        // Removing the push in that pass leaves the list empty.
        let mut ff = ff_with_template(&["N", "CA", "H1"]);
        let last = ff.residue_templates.len() - 1;
        // The pass takes an atom's element from its type, so H1 needs a hydrogen type
        ff.atom_types.push(proxide_core::forcefield::AtomType {
            name: "HT".to_string(),
            class: "HT".to_string(),
            element: "H".to_string(),
            mass: 1.008,
            charge: None,
        });
        ff.residue_templates[last].atoms[2].atom_type = "HT".to_string();
        ff.residue_templates[last].atoms[2].charge = None;
        ff.residue_templates[last].bonds = vec![("CA".to_string(), "H1".to_string())];
        ff.build_indices();
        let s = structure_of(vec![
            atom("N", "XXX", 1, 0.0),
            atom("CA", "XXX", 1, 1.5),
            atom("HX1", "XXX", 1, 2.6),
        ]);
        let params = run(&s, &[(1, 2)], &ff);
        assert!(
            !params.unparameterized_atoms.contains(&2),
            "the geometry pass should place HX1: {:?}",
            params.unparameterized_atoms
        );
        assert_eq!(params.missing_charge_atoms, vec![2]);
        assert_eq!(params.charges[2], 0.0);
    }

    #[test]
    fn sp_fr4_missing_nonbonded_is_listed() {
        let mut ff = ff_with_template(&["N", "CA"]);
        let last = ff.residue_templates.len() - 1;
        ff.residue_templates[last].atoms[1].atom_type = "nowhere".to_string();
        // Defined as a type (so the template is valid) but with no nonbonded parameters.
        ff.atom_types.push(proxide_core::forcefield::AtomType {
            name: "nowhere".to_string(),
            class: "nowhere".to_string(),
            element: "C".to_string(),
            mass: 12.011,
            charge: None,
        });
        ff.build_indices();
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let params = run(&s, &[], &ff);
        assert_eq!(params.missing_nonbonded_atoms, vec![1]);
        assert!(params.missing_charge_atoms.is_empty());
    }

    // --- FR-12: GBSA entries match by atom type only ---

    /// A GBSA entry of `type_name` with the given radius (nm) and scale.
    fn gbsa_entry(type_name: &str, radius: f32, scale: f32) -> GBSAOBCParam {
        GBSAOBCParam {
            atom_type: type_name.to_string(),
            charge: None,
            radius,
            scale,
        }
    }

    #[test]
    fn fr12_all_atoms_with_entries_give_the_file_values_unconverted() {
        // Both atoms are type N, which has the entry 0.15 nm and 0.8: values in nm, no conversion.
        let ff = ff_with_template(&["N", "CA"]);
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let params = run(&s, &[], &ff);
        assert_eq!(params.radii, Some(vec![0.15, 0.15]));
        assert_eq!(params.scales, Some(vec![0.8, 0.8]));
        assert!(params.missing_gbsa_atoms.is_empty());
    }

    #[test]
    fn fr12_one_atom_without_an_entry_gives_none_and_lists_it() {
        let mut ff = ff_with_template(&["N", "CA"]);
        let last = ff.residue_templates.len() - 1;
        ff.residue_templates[last].atoms[1].atom_type = "CX".to_string();
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let params = run(&s, &[], &ff);
        assert!(params.radii.is_none(), "{:?}", params.radii);
        assert!(params.scales.is_none(), "{:?}", params.scales);
        assert_eq!(params.missing_gbsa_atoms, vec![1]);
    }

    #[test]
    fn fr12_an_entry_that_names_a_class_does_not_match_an_atom_of_that_type() {
        // CX belongs to class CXclass. The entry names the class, so it must not match CX.
        let mut ff = ff_with_template(&["N", "CA"]);
        let last = ff.residue_templates.len() - 1;
        ff.residue_templates[last].atoms[1].atom_type = "CX".to_string();
        ff.atom_types
            .iter_mut()
            .find(|t| t.name == "CX")
            .expect("CX is defined in the test force field")
            .class = "CXclass".to_string();
        ff.gbsa_obc_params.push(gbsa_entry("CXclass", 0.2, 0.5));
        ff.build_indices();
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let params = run(&s, &[], &ff);
        assert_eq!(params.missing_gbsa_atoms, vec![1]);
        assert!(params.radii.is_none());
    }

    #[test]
    fn fr12_water_without_an_entry_counts_as_missing() {
        // The built-in TIP3P water has no GBSA entry, so its three atoms are listed.
        let ff = make_test_forcefield();
        let s = make_water_structure();
        let topology = graph(&[], &s);
        let params = parameterize_structure(&s, &topology, &ff, &ParamOptions::default()).unwrap();
        assert!(params.radii.is_none());
        for water_atom in [3, 4, 5] {
            assert!(
                params.missing_gbsa_atoms.contains(&water_atom),
                "water atom {water_atom} is not listed: {:?}",
                params.missing_gbsa_atoms
            );
        }
    }

    #[test]
    fn fr12_strict_mode_refuses_and_names_the_list() {
        let mut ff = ff_with_template(&["N", "CA"]);
        let last = ff.residue_templates.len() - 1;
        ff.residue_templates[last].atoms[1].atom_type = "CX".to_string();
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let topology = graph(&[], &s);
        let strict = ParamOptions {
            strict: true,
            ..ParamOptions::default()
        };
        let err = parameterize_structure(&s, &topology, &ff, &strict)
            .expect_err("strict mode must refuse an atom without a GBSA entry");
        let msg = err.to_string();
        for part in [
            "missing_gbsa_atoms",
            "1 atom(s)",
            "CA in XXX",
            "type CX",
            &ff.name,
        ] {
            assert!(msg.contains(part), "{part} is not in: {msg}");
        }
    }

    #[test]
    fn fr12_no_gbsa_entries_gives_none_an_empty_list_and_no_refusal() {
        let mut ff = ff_with_template(&["N", "CA"]);
        ff.gbsa_obc_params.clear();
        ff.build_indices();
        let s = structure_of(vec![atom("N", "XXX", 1, 0.0), atom("CA", "XXX", 1, 1.5)]);
        let topology = graph(&[], &s);
        let strict = ParamOptions {
            strict: true,
            ..ParamOptions::default()
        };
        let params = parameterize_structure(&s, &topology, &ff, &strict)
            .expect("a file without GBSA entries is not refused");
        assert!(params.radii.is_none());
        assert!(params.scales.is_none());
        assert!(params.missing_gbsa_atoms.is_empty());
    }

    #[test]
    fn sp_fr4_missing_bond_and_angle_are_listed() {
        let mut ff = make_test_forcefield();
        ff.harmonic_bonds
            .push(proxide_core::forcefield::HarmonicBondParam {
                class1: "N".to_string(),
                class2: "CX".to_string(),
                kind1: proxide_core::forcefield::KeyKind::Class,
                kind2: proxide_core::forcefield::KeyKind::Class,
                k: 1.0,
                length: 0.1,
            });
        let s = make_test_structure();
        let params = run(&s, &[(0, 1), (1, 2)], &ff);
        let missing: Vec<[usize; 2]> = params
            .missing_bond_params
            .iter()
            .map(|&i| params.bonds[i])
            .collect();
        assert_eq!(missing, vec![[1, 2]]);
        assert_eq!(params.missing_angle_params, vec![0]);
    }

    #[test]
    fn sp_fr4_unmatched_proper_is_listed_and_zero_k_is_not() {
        let mut ff = ff_with_template(&["N", "CA", "C", "CB"]);
        let s = structure_of(vec![
            atom("N", "XXX", 1, 0.0),
            atom("CA", "XXX", 1, 1.5),
            atom("C", "XXX", 1, 3.0),
            atom("CB", "XXX", 1, 4.5),
        ]);
        let chain = [(0, 1), (1, 2), (2, 3)];
        let params = run(&s, &chain, &ff);
        assert_eq!(params.unmatched_proper_dihedrals.len(), 1);

        ff.proper_torsions
            .push(proxide_core::forcefield::ProperTorsionParam {
                class1: "X".to_string(),
                class2: "X".to_string(),
                class3: "X".to_string(),
                class4: "X".to_string(),
                terms: vec![proxide_core::forcefield::TorsionTerm {
                    periodicity: 2,
                    phase: 0.0,
                    k: 0.0,
                }],
            });
        let params = run(&s, &chain, &ff);
        assert!(params.unmatched_proper_dihedrals.is_empty());
        assert!(params.dihedrals.is_empty());
    }

    #[test]
    fn sp_fr4_duplicate_claim_and_missing_template_atom() {
        let ff = ff_with_template(&["H", "CA", "CB"]);
        // Both H and H1 name the single template hydrogen; CB is absent.
        let s = structure_of(vec![
            atom("H", "XXX", 1, 0.0),
            atom("H1", "XXX", 1, 0.5),
            atom("CA", "XXX", 1, 1.5),
        ]);
        let params = run(&s, &[], &ff);
        assert_eq!(params.unparameterized_atoms, vec![1]);
        assert_eq!(params.missing_template_atoms, vec![(0, "CB".to_string())]);
    }

    #[test]
    fn sp_fr4_terminal_fallback_is_listed() {
        let mut ff = ff_with_template(&["N"]);
        let s = structure_of(vec![
            atom("N", "XXX", 1, 0.0),
            atom("N", "XXX", 2, 1.5),
            atom("N", "XXX", 3, 3.0),
        ]);
        // Neither NXXX nor CXXX exists: both ends are listed, the middle is not.
        let params = run(&s, &[], &ff);
        assert_eq!(params.missing_terminal_templates, vec![0, 2]);

        let mut n_term = ff.residue_templates.last().unwrap().clone();
        n_term.name = "NXXX".to_string();
        ff.residue_templates.push(n_term);
        ff.build_indices();
        let params = run(&s, &[], &ff);
        assert_eq!(params.missing_terminal_templates, vec![2]);
    }

    #[test]
    fn sp_fr4_exact_name_beats_alias() {
        let ff = ff_with_template(&["H", "CA"]);
        // H1 comes first in the file, but H is the exact match.
        let s = structure_of(vec![
            atom("H1", "XXX", 1, 0.0),
            atom("H", "XXX", 1, 0.5),
            atom("CA", "XXX", 1, 1.5),
        ]);
        let params = run(&s, &[], &ff);
        assert_eq!(params.unparameterized_atoms, vec![0]);
        assert_eq!(params.charges[1], 0.25);
    }
}

#[cfg(test)]
mod improper_assignment_tests {
    //! Improper assignment checked through the public loader and `parameterize_structure`.
    //! The XML goes through `parse_xml_reader`, so these tests compile against the code on
    //! `main` and fail there where they describe the fix.
    use super::*;
    use proxide_core::forcefield::{parse_xml_reader, Bond, Topology};
    use proxide_core::structure::{AtomRecord, RawAtomData};
    use std::io::Cursor;

    /// Residue `XXX`: CA(CT) C(C) O(O) N(N), so CA is template index 0 and N is index 3.
    /// Atoms 0..4 of the structure are those four, bonded as C(1)-CA(0), C(1)-O(2), C(1)-N(3):
    /// the carbonyl carbon is a centre with three neighbours.
    fn ff_with_impropers(ordering_attr: &str, impropers: &str) -> Result<ForceField, String> {
        let xml = format!(
            r#"<ForceField>
<AtomTypes>
 <Type name="CT" class="CT" element="C" mass="12.011"/>
 <Type name="C" class="C" element="C" mass="12.011"/>
 <Type name="O" class="O" element="O" mass="15.9994"/>
 <Type name="N" class="N" element="N" mass="14.007"/>
</AtomTypes>
<Residues>
 <Residue name="XXX">
  <Atom name="CA" type="CT"/>
  <Atom name="C" type="C"/>
  <Atom name="O" type="O"/>
  <Atom name="N" type="N"/>
 </Residue>
</Residues>
<PeriodicTorsionForce{ordering_attr}>
{impropers}
</PeriodicTorsionForce>
</ForceField>"#
        );
        parse_xml_reader(Cursor::new(xml.into_bytes()), "improper-test".to_string())
            .map_err(|e| e.to_string())
    }

    fn structure() -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(4);
        for (i, (name, element)) in [("CA", "C"), ("C", "C"), ("O", "O"), ("N", "N")]
            .iter()
            .enumerate()
        {
            raw.add_atom(AtomRecord {
                serial: (i + 1) as i32,
                atom_name: name.to_string(),
                res_name: "XXX".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                x: i as f32,
                y: 0.0,
                z: 0.0,
                element: element.to_string(),
                ..AtomRecord::default()
            });
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    fn topology(structure: &ProcessedStructure) -> Topology {
        let bonds = vec![Bond::new(0, 1), Bond::new(1, 2), Bond::new(1, 3)];
        Topology::new(bonds, &structure.raw_atoms.elements)
    }

    fn run(ff: &ForceField) -> MDParameters {
        let s = structure();
        let t = topology(&s);
        let options = ParamOptions {
            auto_terminal_caps: false,
            ..ParamOptions::default()
        };
        parameterize_structure(&s, &t, ff, &options).unwrap()
    }

    const PI: f32 = std::f32::consts::PI;

    #[test]
    fn wildcard_slot_listed_first_does_not_steal_the_specific_atom() {
        // Targets in index order are CA, O, N. The wildcard slot comes first, so a greedy
        // pass gives it CA, and then O has no slot. Trying the outer atoms in every order
        // finds CA in slot 3, N in slot 4 and O in the wildcard.
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="" class3="CT" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        // Default ordering: CA and O are the leading atoms; carbon is never swapped in.
        // The centre is written at index 2, as OpenMM does.
        assert_eq!(params.impropers, vec![[0, 2, 1, 3]]);
        assert_eq!(params.improper_params, vec![[2.0, PI, 4.6]]);
    }

    #[test]
    fn specific_rule_beats_an_earlier_wildcard_rule() {
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="" class3="" class4="" periodicity1="2" phase1="3.14159265358979" k1="1.0"/>
<Improper class1="C" class2="CT" class3="O" class4="N" periodicity1="2" phase1="3.14159265358979" k1="5.0"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        assert_eq!(params.impropers.len(), 1);
        assert_eq!(params.improper_params, vec![[2.0, PI, 5.0]]);
    }

    #[test]
    fn specific_rule_beats_a_later_wildcard_rule() {
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="CT" class3="O" class4="N" periodicity1="2" phase1="3.14159265358979" k1="5.0"/>
<Improper class1="C" class2="" class3="" class4="" periodicity1="2" phase1="3.14159265358979" k1="1.0"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        assert_eq!(params.impropers.len(), 1);
        assert_eq!(params.improper_params, vec![[2.0, PI, 5.0]]);
    }

    #[test]
    fn last_matching_specific_rule_wins_as_in_openmm() {
        // OpenMM's `_matchImproper` keeps overwriting its match with later specific rules;
        // only the permutation loop breaks. So the second specific rule wins.
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="CT" class3="O" class4="N" periodicity1="2" phase1="3.14159265358979" k1="5.0"/>
<Improper class1="C" class2="CT" class3="O" class4="N" periodicity1="2" phase1="3.14159265358979" k1="7.0"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        assert_eq!(params.improper_params, vec![[2.0, PI, 7.0]]);
    }

    #[test]
    fn default_ordering_is_used_when_the_attribute_is_absent() {
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="O" class3="CT" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        // Default: O (non-carbon) and CA swap so the carbon leads: (CA, O, C, N)
        assert_eq!(params.impropers, vec![[0, 2, 1, 3]]);
    }

    #[test]
    fn default_ordering_when_named_explicitly() {
        let ff = ff_with_impropers(
            r#" ordering="default""#,
            r#"<Improper class1="C" class2="O" class3="CT" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>"#,
        )
        .unwrap();
        assert_eq!(run(&ff).impropers, vec![[0, 2, 1, 3]]);
    }

    #[test]
    fn amber_ordering_keeps_the_outer_order_and_centre_at_index_2() {
        // Same rule as above. Amber keeps the slot order, so O leads and CA follows:
        // (O, CA, C, N). Default swapped them.
        let ff = ff_with_impropers(
            r#" ordering="amber""#,
            r#"<Improper class1="C" class2="O" class3="CT" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        assert_eq!(params.impropers, vec![[2, 0, 1, 3]]);
        assert_eq!(params.improper_params, vec![[2.0, PI, 4.6]]);
    }

    #[test]
    fn amber_wildcard_rule_orders_by_residue_and_template_index() {
        // Wildcard rule under amber: CA (template 0) sorts before O (template 2) when the
        // element check fails, so the pair is written in template order.
        let ff = ff_with_impropers(
            r#" ordering="amber""#,
            r#"<Improper class1="C" class2="" class3="O" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        assert_eq!(params.impropers, vec![[0, 2, 1, 3]]);
    }

    #[test]
    fn unknown_ordering_is_a_parse_error_that_names_the_value() {
        let err = ff_with_impropers(
            r#" ordering="charmm""#,
            r#"<Improper class1="C" class2="" class3="" class4="" periodicity1="2" phase1="3.14159265358979" k1="1.0"/>"#,
        )
        .unwrap_err();
        assert!(
            err.contains("charmm"),
            "error does not name the value: {err}"
        );
    }

    /// A residue with real bond lengths (CA-C 1.5, C=O 1.3, C-N 1.6 A), plus a TIP3P-like
    /// water (HOH, HETATM) whose O sits 1.7 A from the carbonyl C, out of the residue's plane.
    /// Distance-based inference bonds the water O to C and nothing else in the residue, so
    /// the carbonyl C has four neighbours: CA, O, N and the water O.
    fn structure_with_water() -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(7);
        let residue = [
            ("CA", "C", [0.0, 0.0, 0.0]),
            ("C", "C", [1.5, 0.0, 0.0]),
            ("O", "O", [2.2, -1.1, 0.0]),
            ("N", "N", [2.4, 1.3, 0.0]),
        ];
        for (i, (name, element, [x, y, z])) in residue.iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (i + 1) as i32,
                atom_name: name.to_string(),
                res_name: "XXX".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                x: *x,
                y: *y,
                z: *z,
                element: element.to_string(),
                ..AtomRecord::default()
            });
        }
        let water = [
            ("O", "O", [1.5, 0.0, 1.7]),
            ("H1", "H", [2.46, 0.0, 1.7]),
            ("H2", "H", [1.26, 0.0, 2.62]),
        ];
        for (i, (name, element, [x, y, z])) in water.iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (5 + i) as i32,
                atom_name: name.to_string(),
                res_name: "HOH".to_string(),
                chain_id: "W".to_string(),
                res_seq: 100,
                x: *x,
                y: *y,
                z: *z,
                element: element.to_string(),
                is_hetatm: true,
                ..AtomRecord::default()
            });
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    /// Bonds inferred from geometry over the whole system, as the loaders do, so the water
    /// that sits next to the carbonyl is bonded to it.
    fn inferred_topology(structure: &ProcessedStructure) -> Topology {
        let coords: &[[f32; 3]] = bytemuck::cast_slice(&structure.raw_atoms.coords);
        proxide_geometry::geometry::topology::generate_topology(
            coords,
            &structure.raw_atoms.elements,
            1.3,
        )
    }

    #[test]
    fn solvent_water_next_to_a_carbonyl_takes_no_improper_term() {
        // M1: with the water bonded to C by inference, C has four neighbours. The water O must
        // not be a candidate outer atom: it has no residue template, so amber ordering would
        // otherwise fail the whole parse. The impropers must match the structure without water.
        let ff = ff_with_impropers(
            r#" ordering="amber""#,
            r#"<Improper class1="C" class2="" class3="CT" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>
<Improper class1="C" class2="O" class3="" class4="" periodicity1="2" phase1="3.14159265358979" k1="2.0"/>"#,
        )
        .unwrap();
        let reference = run(&ff);
        let s = structure_with_water();
        let t = inferred_topology(&s);
        assert!(
            t.adjacency[&1].contains(&4),
            "precondition: the water O must be bonded to the carbonyl C"
        );
        let options = ParamOptions {
            auto_terminal_caps: false,
            ..ParamOptions::default()
        };
        let params = parameterize_structure(&s, &t, &ff, &options).unwrap();
        assert_eq!(params.impropers, reference.impropers);
        assert_eq!(params.improper_params, reference.improper_params);
        assert!(params.impropers.iter().flatten().all(|&a| a < 4));
    }

    #[test]
    fn solvent_water_does_not_change_impropers_under_default_ordering() {
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="" class3="CT" class4="N" periodicity1="2" phase1="3.14159265358979" k1="4.6"/>"#,
        )
        .unwrap();
        let reference = run(&ff);
        let s = structure_with_water();
        let t = inferred_topology(&s);
        let options = ParamOptions {
            auto_terminal_caps: false,
            ..ParamOptions::default()
        };
        let params = parameterize_structure(&s, &t, &ff, &options).unwrap();
        assert_eq!(params.impropers, reference.impropers);
    }

    #[test]
    fn every_nonzero_term_of_a_rule_is_kept() {
        let ff = ff_with_impropers(
            "",
            r#"<Improper class1="C" class2="" class3="" class4="" periodicity1="1" phase1="0.0" k1="0.0" periodicity2="2" phase2="3.14159265358979" k2="4.6" periodicity3="3" phase3="0.0" k3="0.5"/>"#,
        )
        .unwrap();
        let params = run(&ff);
        assert_eq!(params.max_improper_terms, 2);
        assert_eq!(
            params.improper_params,
            vec![[2.0, PI, 4.6], [3.0, 0.0, 0.5]]
        );
    }
}
