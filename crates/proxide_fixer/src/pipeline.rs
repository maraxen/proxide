//! The system preparation pipeline.

use crate::models::Topology;
use crate::prepared::{IncompleteCounts, PrepareError, PreparedSystem, ResidueRef};
use crate::repack::{base_residue_name, RepackError, RepackMode, RepackReport, SidechainRepacker};
use crate::sanitizers::{has_backbone, AtomId};
use proxide_confind::{PreconditionViolation, Severity};
use proxide_core::chem::masses::is_hydrogen;
use proxide_core::forcefield::ForceField;
use proxide_physics::physics::md_params::ParamOptions;
use proxide_rotlib::geometry::{
    map_template_to_charmm_name, standard_residue_template, validate_and_fill_ic, CharmmIdeals,
    ICSource,
};
use proxide_rotlib::RotamerLibrary;
use std::collections::{BTreeSet, HashMap};
use thiserror::Error;

const BACKBONE_HEAVY_ATOMS: [&str; 5] = ["N", "CA", "C", "O", "OXT"];

/// Hydrogens on the backbone N, which do not depend on the side chain.
const AMIDE_HYDROGENS: [&str; 4] = ["H", "H1", "H2", "H3"];

/// Name and position of the non-hydrogen atoms of each residue.
fn heavy_atoms(topology: &Topology) -> Vec<Vec<(String, [f32; 3])>> {
    topology
        .chains
        .iter()
        .flat_map(|c| &c.residues)
        .map(|r| {
            r.atoms
                .iter()
                .filter(|a| !is_hydrogen(&a.element))
                .map(|a| (a.name.clone(), a.coords))
                .collect()
        })
        .collect()
}

/// Remove the hydrogens of every residue whose heavy atoms differ from `before`,
/// and list its changed and new heavy atoms as approximate. Amide hydrogens stay,
/// except on a proline, which has none. The hydrogen step places them again.
/// Returns true if any residue changed.
fn strip_hydrogens_of_changed(
    topology: &mut Topology,
    before: &[Vec<(String, [f32; 3])>],
    report: &mut SystemPrepReport,
) -> bool {
    let after = heavy_atoms(topology);
    let mut any_changed = false;
    let mut changed = before.iter().zip(&after);
    for chain in &mut topology.chains {
        for residue in &mut chain.residues {
            let Some((old, new)) = changed.next() else {
                continue;
            };
            if old == new {
                continue;
            }
            any_changed = true;
            for atom in new.iter().filter(|a| !old.contains(a)) {
                let id = AtomId::new(&chain.id, residue, &atom.0);
                if !report.approximate_atoms.contains(&id) {
                    report.approximate_atoms.push(id);
                }
            }
            let keep_amide = residue.name != "PRO";
            let removed: Vec<AtomId> = residue
                .atoms
                .iter()
                .filter(|a| {
                    is_hydrogen(&a.element)
                        && !(keep_amide && AMIDE_HYDROGENS.contains(&a.name.as_str()))
                })
                .map(|a| AtomId::new(&chain.id, residue, &a.name))
                .collect();
            residue
                .atoms
                .retain(|a| !removed.iter().any(|id| id.atom == a.name));
            report.approximate_atoms.retain(|id| !removed.contains(id));
        }
    }
    any_changed
}

/// Bring the report in line with the structure that will be returned. Only
/// atoms that are still there stay in `approximate_atoms`, and each protonation
/// rename gives the residue's final name. A rename whose residue is gone is dropped.
/// An unassigned titratable residue stays listed only while its final name is
/// still titratable: repack can bond a cysteine, which is then CYX.
fn reconcile_report(topology: &Topology, report: &mut SystemPrepReport) {
    let residue_at = |chain: &str, res_id: i32, insertion_code: char| {
        topology
            .chains
            .iter()
            .filter(|c| c.id == chain)
            .flat_map(|c| &c.residues)
            .find(|r| r.res_id == res_id && r.insertion_code == insertion_code)
    };
    report.approximate_atoms.retain(|id| {
        residue_at(&id.chain, id.res_id, id.insertion_code)
            .is_some_and(|r| r.atoms.iter().any(|a| a.name == id.atom))
    });
    let mut kept = Vec::with_capacity(report.protonation_renames.len());
    for (chain, res_id, insertion_code, _) in report.protonation_renames.drain(..) {
        if let Some(residue) = residue_at(&chain, res_id, insertion_code) {
            kept.push((chain, res_id, insertion_code, residue.name.clone()));
        }
    }
    report.protonation_renames = kept;
    #[cfg(feature = "protonation")]
    report.unassigned_titratable.retain(|id| {
        residue_at(&id.chain, id.res_id, id.insertion_code)
            .is_some_and(|r| crate::protonation_state::is_titratable(&r.name))
    });
}

/// Residue names of the terminal caps, which input may not carry yet.
const CAP_RESIDUE_NAMES: [&str; 4] = ["ACE", "NME", "NHE", "NH2"];

#[derive(Error, Debug)]
pub enum SystemPrepError {
    #[error("disulfide sanitizer failed: {0}")]
    DisulfideError(#[from] crate::sanitizers::disulfide::DisulfideError),

    #[error("capping sanitizer failed: {0}")]
    CappingError(#[from] crate::sanitizers::capping::CappingError),

    #[cfg(feature = "protonation")]
    #[error("protonation-state sanitizer failed: {0}")]
    ProtonationStateError(#[from] crate::protonation_state::ProtonationStateError),

    #[error("hydrogen sanitizer failed: {0}")]
    HydrogenError(#[from] crate::sanitizers::hydrogens::HydrogenError),

    #[error("loop modelling failed: {0}")]
    LoopModelling(#[from] crate::loop_model::LoopModellingError),

    #[error("solvation failed: {0}")]
    Solvation(#[from] crate::solvate::SolvationError),

    #[error("mutation failed: {0:?}")]
    Mutation(crate::mutate::MutationError),

    #[error("mutations need a rotamer library")]
    MutationsNeedLibrary,

    #[error(
        "mutated residue {chain}:{res_id}{insertion_code} could not be rebuilt: {atom} is missing"
    )]
    IncompleteMutation {
        chain: String,
        res_id: i32,
        insertion_code: char,
        atom: String,
    },

    #[error("repack_sidechains needs a rotamer library")]
    RepackNeedsLibrary,

    #[error("repacking failed: {0}")]
    Repack(#[from] RepackError),

    #[error(
        "residue {chain}:{res_id}{insertion_code} is still incomplete after repacking: {atom} is \
         missing"
    )]
    IncompleteRepack {
        chain: String,
        res_id: i32,
        insertion_code: char,
        atom: String,
    },

    #[error("model_loops needs seqres")]
    LoopsNeedSeqres,

    #[error("only one missing loop can be modelled per run, found {0}")]
    MultipleLoops(usize),

    #[error("{option} is set but the '{feature}' feature is not compiled in")]
    FeatureDisabled {
        option: &'static str,
        feature: &'static str,
    },

    #[error("build_solvation_box is not supported yet")]
    SolvationBoxUnsupported,

    #[error(
        "{0} chain break(s) found and capping a break is not supported yet; set cap_breaks = \
         false to leave the peptide bond out"
    )]
    ChainBreak(usize),

    #[error("input with terminal caps is not supported yet: {}", list_residues(.0))]
    CappedInput(Vec<ResidueRef>),

    #[error("the structure has no protein residue")]
    NoProteinResidue,

    #[error("backbone extraction failed: {0}")]
    BackboneExtraction(String),

    #[error("backbone check failed: {0}")]
    Backbone(String),

    #[error("geometry check failed: {0}")]
    Geometry(#[from] proxide_rotlib::RotlibError),

    #[error(transparent)]
    Prepare(#[from] PrepareError),

    #[error("parameterization is incomplete: {counts:?}")]
    Incomplete { counts: IncompleteCounts },
}

fn list_residues(residues: &[ResidueRef]) -> String {
    residues
        .iter()
        .map(|r| format!("{} {}:{}{}", r.name, r.chain, r.res_id, r.insertion_code))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Configuration for the system preparation pipeline.
///
/// The four sanitizer flags default to whether their feature is compiled in, so
/// a default config never fails for a missing feature. A default config does
/// fail on a chain break.
#[derive(Debug, Clone)]
pub struct SystemPrepConfig {
    /// pH for protonation state assignment (default: 7.4).
    pub ph: f32,
    /// Whether to detect and fix disulfide bonds.
    pub detect_disulfides: bool,
    /// Whether to patch and fix termini.
    pub patch_termini: bool,
    /// Whether to cap internal breaks with ACE/NME. Capping is not supported
    /// yet, so a break is an error while this is set.
    pub cap_breaks: bool,
    /// Whether to assign protonation states.
    pub assign_protonation: bool,
    /// Whether to place missing hydrogen atoms.
    pub place_hydrogens: bool,
    /// Whether to rebuild incomplete side chains from the rotamer library.
    /// Complete side chains are not moved. Needs a library.
    pub repack_sidechains: bool,
    /// Whether to model missing loops using Modeller (requires MODELLER_EXEC + MODELLER_KEY).
    pub model_loops: bool,
    /// SEQRES mapping for loop modeling: chain_id -> Vec<(res_id, three_letter_name)>.
    /// Required for model_loops.
    pub seqres: Option<HashMap<String, Vec<(i32, String)>>>,
    /// Solvation configuration (optional). None = skip solvation; Some(...) = run Solvator.
    pub solvate: Option<crate::solvate::SolvationConfig>,
    /// Mutations to apply (default: empty). Mutations run as Step 0, before all other sanitization steps.
    pub mutations: Vec<crate::mutate::MutationRequest>,
    /// Options passed to the parameterizer, water model included.
    pub param_options: ParamOptions,
    /// Return an error when anything is missing from the parameters.
    pub require_complete: bool,
}

impl Default for SystemPrepConfig {
    fn default() -> Self {
        Self {
            ph: 7.4,
            detect_disulfides: cfg!(feature = "disulfide"),
            patch_termini: cfg!(feature = "capping"),
            cap_breaks: cfg!(feature = "capping"),
            assign_protonation: cfg!(feature = "protonation"),
            place_hydrogens: true,
            repack_sidechains: false,
            model_loops: false,
            seqres: None,
            solvate: None,
            mutations: vec![],
            param_options: ParamOptions::default(),
            require_complete: false,
        }
    }
}

/// A step of [`SystemPrep::run`], in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepStep {
    Mutations,
    Disulfides,
    Loops,
    BackboneCheck,
    Termini,
    BreakCaps,
    Protonation,
    Hydrogens,
    Repack,
    Solvation,
    GeometryCheck,
    Parameterization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    Ran,
    Disabled,
    NothingToDo,
}

/// Outcome of the internal-coordinate check for one residue name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeometryStatus {
    Checked {
        /// The CHARMM residue name actually used.
        checked_as: &'static str,
        /// Atoms that use the Engh-Huber fallback.
        fallback_atoms: Vec<String>,
    },
    /// Glycine has no side chain and proline is closed by its own builder.
    NotApplicable,
    /// No residue template exists for this name.
    NotChecked,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeometryCheck {
    pub residue_name: String,
    pub status: GeometryStatus,
}

/// Report from the system preparation pipeline.
#[derive(Debug, Clone, Default)]
pub struct SystemPrepReport {
    /// Every step with what it did.
    pub steps: Vec<(PrepStep, StepStatus)>,
    /// Mutation report (None if no mutations were requested).
    pub mutation: Option<crate::mutate::MutationReport>,
    /// Repack report (None if repacking was not requested).
    pub repack: Option<RepackReport>,
    /// Solvation report (None if solvation was skipped).
    pub solvation: Option<crate::solvate::SolvationReport>,
    /// Warnings from the backbone check.
    pub backbone_warnings: Vec<PreconditionViolation>,
    /// Atoms added by termini patching and hydrogen placement, and atoms added
    /// or moved by repacking. Their coordinates are approximate.
    pub approximate_atoms: Vec<AtomId>,
    /// Whether PROPKA3 assigned the protonation states (`false`: the pH-7.4
    /// rules did). `None` if the protonation step did not run.
    pub used_propka: Option<bool>,
    /// Residues the protonation step renamed: `(chain, res_id, insertion_code, new_name)`.
    pub protonation_renames: Vec<(String, i32, char, String)>,
    /// Template hydrogens that could not be placed.
    pub unplaced_hydrogens: Vec<AtomId>,
    /// Residue names the hydrogen step found no template for.
    pub residues_without_template: Vec<String>,
    /// One entry per protein residue name present.
    pub geometry: Vec<GeometryCheck>,
    /// Consecutive protein residues `(upstream, downstream)` with no C-N bond.
    pub omitted_peptide_bonds: Vec<(ResidueRef, ResidueRef)>,
    /// Titratable side chains PROPKA printed no pKa row for. They keep their
    /// name and count as incomplete.
    pub unassigned_titratable: Vec<ResidueRef>,
}

impl SystemPrepReport {
    fn record(&mut self, step: PrepStep, did_something: bool) {
        let status = if did_something {
            StepStatus::Ran
        } else {
            StepStatus::NothingToDo
        };
        self.steps.push((step, status));
    }

    /// Mark a step that had nothing to do as having run after all.
    fn ran_after_all(&mut self, step: PrepStep) {
        for (s, status) in &mut self.steps {
            if *s == step {
                *status = StepStatus::Ran;
            }
        }
    }

    fn disabled(&mut self, step: PrepStep) {
        self.steps.push((step, StepStatus::Disabled));
    }
}

/// System preparation pipeline: threads sanitizers in dependency order.
pub struct SystemPrep<'a> {
    topology: &'a mut Topology,
    ff: &'a ForceField,
    ideals: &'a CharmmIdeals,
    lib: Option<&'a RotamerLibrary>,
    config: SystemPrepConfig,
    /// The PROPKA program. `propka3` unless a test replaces it.
    #[cfg(feature = "protonation")]
    propka: crate::propka_wrap::PropkaCommand,
}

impl<'a> SystemPrep<'a> {
    /// Create a new SystemPrep instance.
    pub fn new(
        topology: &'a mut Topology,
        ff: &'a ForceField,
        ideals: &'a CharmmIdeals,
        lib: Option<&'a RotamerLibrary>,
        config: SystemPrepConfig,
    ) -> Self {
        Self {
            topology,
            ff,
            ideals,
            lib,
            config,
            #[cfg(feature = "protonation")]
            propka: crate::propka_wrap::PropkaCommand::default(),
        }
    }

    /// Errors that follow from the config alone, before anything is changed.
    fn check_config(&self) -> Result<(), SystemPrepError> {
        let c = &self.config;
        if !c.mutations.is_empty() && self.lib.is_none() {
            return Err(SystemPrepError::MutationsNeedLibrary);
        }
        if c.repack_sidechains && self.lib.is_none() {
            return Err(SystemPrepError::RepackNeedsLibrary);
        }
        if c.model_loops && c.seqres.is_none() {
            return Err(SystemPrepError::LoopsNeedSeqres);
        }
        let gated = [
            (
                "detect_disulfides",
                "disulfide",
                c.detect_disulfides,
                cfg!(feature = "disulfide"),
            ),
            (
                "patch_termini",
                "capping",
                c.patch_termini,
                cfg!(feature = "capping"),
            ),
            (
                "cap_breaks",
                "capping",
                c.cap_breaks,
                cfg!(feature = "capping"),
            ),
            (
                "assign_protonation",
                "protonation",
                c.assign_protonation,
                cfg!(feature = "protonation"),
            ),
        ];
        for (option, feature, requested, compiled) in gated {
            if requested && !compiled {
                return Err(SystemPrepError::FeatureDisabled { option, feature });
            }
        }
        // A non-finite pH is refused here, before any step changes the topology,
        // whether or not PROPKA is installed.
        #[cfg(feature = "protonation")]
        if c.assign_protonation && !c.ph.is_finite() {
            return Err(SystemPrepError::ProtonationStateError(
                crate::protonation_state::ProtonationStateError::NonFinitePh { ph: c.ph },
            ));
        }
        if c.solvate.as_ref().is_some_and(|s| s.build_solvation_box) {
            return Err(SystemPrepError::SolvationBoxUnsupported);
        }
        crate::prepared::check_force_field(self.ff)?;
        Ok(())
    }

    /// Run the full system prep pipeline in order.
    ///
    /// 0. Mutations: point mutations, neighbourhood repack, disulfide re-evaluation
    /// 1. Disulfides: rename CYS to CYX, remove HG
    /// 2. Loop modeling via Modeller (optional)
    /// 3. Backbone check and cap rejection, then `HN`/`H` renaming
    /// 4. Termini patching
    /// 5. Chain-break check (capping a break is not supported yet)
    /// 6. Protonation state names
    /// 7. Hydrogens
    /// 8. Repack of incomplete side chains, with their hydrogens replaced
    ///    (optional)
    /// 9. Solvation and counterions (optional)
    /// 10. CHARMM internal-coordinate check
    /// 11. Conversion, bonds and parameterization
    ///
    /// The topology is changed in place. A config error is returned before any
    /// change; after any other error the topology may be partly prepared.
    pub fn run(&mut self) -> Result<PreparedSystem, SystemPrepError> {
        self.check_config()?;
        let mut report = SystemPrepReport::default();

        self.mutate(&mut report)?;

        if self.config.detect_disulfides {
            let found =
                crate::sanitizers::disulfide::DisulfideSanitizer::new(self.topology).run()?;
            report.record(PrepStep::Disulfides, !found.is_empty());
        } else {
            report.disabled(PrepStep::Disulfides);
        }

        self.model_loops(&mut report)?;

        self.check_backbone(&mut report)?;
        crate::sanitizers::capping::rename_amide_hydrogens(self.topology);

        if self.config.patch_termini {
            let added = crate::sanitizers::capping::CappingSanitizer::new(self.topology).run()?;
            report.record(PrepStep::Termini, !added.is_empty());
            report.approximate_atoms.extend(added);
        } else {
            report.disabled(PrepStep::Termini);
        }

        if self.config.cap_breaks {
            let breaks =
                crate::sanitizers::capping::CappingSanitizer::new(self.topology).detect_breaks();
            if !breaks.is_empty() {
                return Err(SystemPrepError::ChainBreak(breaks.len()));
            }
            report.record(PrepStep::BreakCaps, false);
        } else {
            report.disabled(PrepStep::BreakCaps);
        }

        self.assign_protonation(&mut report)?;

        if self.config.place_hydrogens {
            let placed = self.place_hydrogens(&mut report)?;
            report.record(PrepStep::Hydrogens, placed > 0);
        } else {
            report.disabled(PrepStep::Hydrogens);
        }

        self.repack(&mut report)?;

        if let Some(ref sol_config) = self.config.solvate {
            let mut solvator = crate::solvate::Solvator::new(self.topology, sol_config.clone());
            report.solvation = Some(solvator.run()?);
            report.record(PrepStep::Solvation, true);
        } else {
            report.disabled(PrepStep::Solvation);
        }

        self.check_geometry(&mut report)?;
        reconcile_report(self.topology, &mut report);

        report.record(PrepStep::Parameterization, true);
        let system =
            crate::prepared::prepare(self.topology, self.ff, &self.config.param_options, report)?;
        if self.config.require_complete && !system.is_complete() {
            return Err(SystemPrepError::Incomplete {
                counts: system.incomplete_counts(),
            });
        }
        Ok(system)
    }

    fn mutate(&mut self, report: &mut SystemPrepReport) -> Result<(), SystemPrepError> {
        if self.config.mutations.is_empty() {
            report.record(PrepStep::Mutations, false);
            return Ok(());
        }
        let lib = self.lib.ok_or(SystemPrepError::MutationsNeedLibrary)?;
        let before = heavy_atoms(self.topology);
        let mutation_report = crate::mutate::Mutator::new(self.topology, lib)
            .apply(&self.config.mutations)
            .map_err(SystemPrepError::Mutation)?;
        // The rebuilt residues and their neighbours no longer fit their hydrogens.
        strip_hydrogens_of_changed(self.topology, &before, report);

        // A failed rebuild only warns, so check the side chains are there.
        for request in &self.config.mutations {
            let expected = lib.sidechain_atom_names(&request.target_aa)?;
            let residue = self
                .topology
                .chains
                .iter()
                .filter(|c| c.id == request.chain_id)
                .flat_map(|c| &c.residues)
                .find(|r| r.res_id == request.res_id && r.insertion_code == request.insertion_code);
            let missing = expected
                .iter()
                .find(|name| !residue.is_some_and(|r| r.atoms.iter().any(|a| a.name == **name)));
            if let Some(atom) = missing {
                return Err(SystemPrepError::IncompleteMutation {
                    chain: request.chain_id.clone(),
                    res_id: request.res_id,
                    insertion_code: request.insertion_code,
                    atom: atom.clone(),
                });
            }
        }

        report.mutation = Some(mutation_report);
        report.record(PrepStep::Mutations, true);
        Ok(())
    }

    /// Place the missing hydrogens and return how many were placed.
    fn place_hydrogens(&mut self, report: &mut SystemPrepReport) -> Result<usize, SystemPrepError> {
        let hydrogens =
            crate::sanitizers::hydrogens::HydrogenSanitizer::new(self.topology, self.ff)
                .with_terminal_templates(self.config.param_options.auto_terminal_caps)
                .run()?;
        report.approximate_atoms.extend(hydrogens.added);
        report.unplaced_hydrogens = hydrogens.unplaced;
        report.residues_without_template = hydrogens.missing_template;
        Ok(hydrogens.placed)
    }

    /// Rebuild incomplete side chains. The hydrogens of a rebuilt residue no
    /// longer fit its heavy atoms, so they are removed and, when
    /// `place_hydrogens` is set, placed again.
    fn repack(&mut self, report: &mut SystemPrepReport) -> Result<(), SystemPrepError> {
        if !self.config.repack_sidechains {
            report.disabled(PrepStep::Repack);
            return Ok(());
        }
        let lib = self.lib.ok_or(SystemPrepError::RepackNeedsLibrary)?;
        let before = heavy_atoms(self.topology);
        report.repack = Some(
            SidechainRepacker::new(self.topology, lib)
                .complete_and_repack(RepackMode::CompleteMissingOnly)?,
        );
        self.check_side_chains(lib)?;

        let any_changed = strip_hydrogens_of_changed(self.topology, &before, report);
        // A rebuilt SG can land within bonding distance of another cysteine's SG.
        // Step 1 renames such a pair to CYX; do the same here, before the
        // hydrogens are placed, so neither half gets an HG.
        if any_changed && self.config.detect_disulfides {
            let found =
                crate::sanitizers::disulfide::DisulfideSanitizer::new(self.topology).run()?;
            if !found.is_empty() {
                report.ran_after_all(PrepStep::Disulfides);
            }
        }
        if any_changed && self.config.place_hydrogens && self.place_hydrogens(report)? > 0 {
            report.ran_after_all(PrepStep::Hydrogens);
        }
        report.record(PrepStep::Repack, any_changed);
        Ok(())
    }

    /// Every side-chain heavy atom of each protein residue is present. The names
    /// come from the force-field template, or else from the rotamer library.
    fn check_side_chains(&self, lib: &RotamerLibrary) -> Result<(), SystemPrepError> {
        for chain in &self.topology.chains {
            for residue in chain.residues.iter().filter(|r| has_backbone(r)) {
                let expected: Vec<&str> = match self.ff.get_residue(&residue.name) {
                    Some(template) => template
                        .atoms
                        .iter()
                        .map(|a| a.name.as_str())
                        .filter(|n| !n.starts_with('H'))
                        .collect(),
                    None => match lib.sidechain_atom_names(base_residue_name(&residue.name)) {
                        Ok(names) => names.iter().map(String::as_str).collect(),
                        // No definition of this residue exists; its atoms are
                        // reported as unknown by the parameterizer.
                        Err(_) => continue,
                    },
                };
                let missing = expected
                    .into_iter()
                    .filter(|name| !BACKBONE_HEAVY_ATOMS.contains(name))
                    .find(|name| !residue.atoms.iter().any(|a| a.name == *name));
                if let Some(atom) = missing {
                    return Err(SystemPrepError::IncompleteRepack {
                        chain: chain.id.clone(),
                        res_id: residue.res_id,
                        insertion_code: residue.insertion_code,
                        atom: atom.to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    fn model_loops(&mut self, report: &mut SystemPrepReport) -> Result<(), SystemPrepError> {
        if !self.config.model_loops {
            report.disabled(PrepStep::Loops);
            return Ok(());
        }
        // The content of `seqres` is not used yet.
        let missing = crate::loop_model::detect_missing_loops(self.topology);
        if missing.len() > 1 {
            return Err(SystemPrepError::MultipleLoops(missing.len()));
        }
        if !missing.is_empty() {
            crate::loop_model::LoopModeller::new(self.topology).build_loops(&missing)?;
        }
        report.record(PrepStep::Loops, !missing.is_empty());
        Ok(())
    }

    /// Reject caps, then run the ConFind preconditions on the structure.
    fn check_backbone(&self, report: &mut SystemPrepReport) -> Result<(), SystemPrepError> {
        let caps: Vec<ResidueRef> = self
            .topology
            .chains
            .iter()
            .flat_map(|c| c.residues.iter().map(move |r| (c, r)))
            .filter(|(_, r)| CAP_RESIDUE_NAMES.contains(&r.name.as_str()))
            .map(|(c, r)| ResidueRef::new(&c.id, r))
            .collect();
        if !caps.is_empty() {
            return Err(SystemPrepError::CappedInput(caps));
        }

        let processed =
            crate::convert::to_processed_structure(self.topology).map_err(PrepareError::Convert)?;
        if processed.num_residues == 0 {
            return Err(SystemPrepError::NoProteinResidue);
        }
        let backbone = proxide_confind::extract_f64_backbone(&processed)
            .map_err(|e| SystemPrepError::BackboneExtraction(e.to_string()))?;
        let checked = proxide_confind::check_preconditions(&backbone);
        let errors: Vec<String> = checked
            .errors()
            .map(|v| {
                format!(
                    "{} {}:{}{} {:?}",
                    v.res_name, v.id.chain_id, v.id.res_id, v.id.insertion_code, v.kind
                )
            })
            .collect();
        if !errors.is_empty() {
            return Err(SystemPrepError::Backbone(errors.join("; ")));
        }
        report.backbone_warnings = checked
            .violations
            .into_iter()
            .filter(|v| {
                proxide_confind::PreconditionReport::severity_of(&v.kind) == Severity::Warning
            })
            .collect();
        report.record(PrepStep::BackboneCheck, true);
        Ok(())
    }

    /// Assign protonation-state NAMES only (PROPKA wrap + pH-7.4 fallback). Runs
    /// before hydrogens so that the matching H is placed.
    fn assign_protonation(&mut self, report: &mut SystemPrepReport) -> Result<(), SystemPrepError> {
        #[cfg(feature = "protonation")]
        if self.config.assign_protonation {
            let done = crate::protonation_state::ProtonationStateSanitizer::new(
                self.topology,
                self.config.ph,
            )
            .with_command(self.propka.clone())
            .run()?;
            report.record(PrepStep::Protonation, !done.renamed.is_empty());
            report.used_propka = Some(done.used_propka);
            report.protonation_renames = done.renamed;
            report.unassigned_titratable = done.unassigned;
            return Ok(());
        }
        report.disabled(PrepStep::Protonation);
        Ok(())
    }

    /// Check CHARMM internal coordinates once per protein residue name, on a
    /// throwaway template copy. No atom is moved.
    fn check_geometry(&self, report: &mut SystemPrepReport) -> Result<(), SystemPrepError> {
        let processed =
            crate::convert::to_processed_structure(self.topology).map_err(PrepareError::Convert)?;
        let names: BTreeSet<&str> = processed
            .residue_info
            .iter()
            .map(|r| r.res_name.as_str())
            .collect();
        for name in names {
            let mapped = base_residue_name(name);
            let status = if matches!(mapped, "GLY" | "PRO") {
                GeometryStatus::NotApplicable
            } else if let Some(mut template) = standard_residue_template(mapped) {
                let checked_as = map_template_to_charmm_name(mapped);
                let checked = validate_and_fill_ic(&mut template, self.ideals, checked_as)?;
                let fallback_atoms = checked
                    .entries
                    .iter()
                    .filter(|e| {
                        e.length_source == ICSource::EnghHuberFallback
                            || e.angle_source == ICSource::EnghHuberFallback
                    })
                    .map(|e| e.atom.clone())
                    .collect();
                GeometryStatus::Checked {
                    checked_as,
                    fallback_atoms,
                }
            } else {
                GeometryStatus::NotChecked
            };
            report.geometry.push(GeometryCheck {
                residue_name: name.to_string(),
                status,
            });
        }
        report.record(PrepStep::GeometryCheck, !report.geometry.is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Atom, Chain, Residue};
    use crate::prepared::test_support::{chain, ff14sb, residue, tripeptide, water};
    use crate::solvate::SolvationConfig;
    use proxide_rotlib::geometry::load_charmm_ideals;

    fn ideals() -> CharmmIdeals {
        load_charmm_ideals(&format!(
            "{}/../../src/proxide/assets/charmm/charmm36_protein.xml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("CHARMM36")
    }

    fn rotlib() -> RotamerLibrary {
        RotamerLibrary::load_pb_zst(std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst"
        )))
        .expect("committed rotamer library")
    }

    fn run_with(
        topology: &mut Topology,
        ff: &ForceField,
        lib: Option<&RotamerLibrary>,
        config: SystemPrepConfig,
    ) -> Result<PreparedSystem, SystemPrepError> {
        SystemPrep::new(topology, ff, &ideals(), lib, config).run()
    }

    fn run(
        topology: &mut Topology,
        config: SystemPrepConfig,
    ) -> Result<PreparedSystem, SystemPrepError> {
        run_with(topology, &ff14sb(), None, config)
    }

    fn status(system: &PreparedSystem, step: PrepStep) -> StepStatus {
        system
            .report
            .steps
            .iter()
            .find(|(s, _)| *s == step)
            .expect("every step is listed")
            .1
    }

    /// Move residue `index` of chain 0 far enough to break the chain before it.
    fn break_before(topology: &mut Topology, index: usize) {
        for residue in topology.chains[0].residues.iter_mut().skip(index) {
            for atom in &mut residue.atoms {
                atom.coords[0] += 20.0;
            }
        }
    }

    /// Build a minimal Topology for testing.
    fn build_test_topology() -> Topology {
        Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "ALA".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![
                        Atom {
                            name: "N".to_string(),
                            element: "N".to_string(),
                            coords: [0.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [1.5, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 2,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "C".to_string(),
                            element: "C".to_string(),
                            coords: [2.5, 1.0, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            element: "O".to_string(),
                            coords: [2.5, 2.0, 0.0],
                            alt_loc: ' ',
                            serial: 4,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        }
    }

    #[test]
    fn test_system_prep_default_config() {
        let mut topology = build_test_topology();
        let ff = ForceField::new("test".to_string());
        let ideals = ideals();
        let config = SystemPrepConfig::default();

        let mut sysprep = SystemPrep::new(&mut topology, &ff, &ideals, None, config);
        // Expect this to not crash (feature gates will skip disabled sanitizers)
        let result = sysprep.run();
        assert!(result.is_ok());
    }

    #[test]
    fn test_system_prep_all_disabled() {
        let mut topology = build_test_topology();
        let ff = ForceField::new("test".to_string());
        let ideals = ideals();
        let config = SystemPrepConfig {
            detect_disulfides: false,
            patch_termini: false,
            cap_breaks: false,
            assign_protonation: false,
            place_hydrogens: false,
            repack_sidechains: false,
            ..Default::default()
        };

        let mut sysprep = SystemPrep::new(&mut topology, &ff, &ideals, None, config);
        let result = sysprep.run();
        // Should succeed (nothing to do)
        assert!(result.is_ok());
    }

    #[test]
    fn test_system_prep_config_ph() {
        let config_default = SystemPrepConfig::default();
        assert_eq!(config_default.ph, 7.4);

        let config_custom = SystemPrepConfig {
            ph: 6.5,
            ..Default::default()
        };
        assert_eq!(config_custom.ph, 6.5);
    }

    #[test]
    fn test_solvation_skipped_when_config_none() {
        // When solvate is None in config, solvation should be skipped
        // and report.solvation should be None.
        let mut topology = build_test_topology();
        let ff = ForceField::new("test".to_string());
        let ideals = ideals();
        let config = SystemPrepConfig {
            solvate: None,
            ..Default::default()
        };

        let mut sysprep = SystemPrep::new(&mut topology, &ff, &ideals, None, config);
        let result = sysprep.run();

        assert!(
            result.is_ok(),
            "SystemPrep should succeed when solvation is None"
        );
        let report = result.unwrap();
        assert!(
            report.report.solvation.is_none(),
            "Solvation report should be None when solvate config is None"
        );
    }

    #[test]
    fn mutations_skipped_when_empty() {
        // When mutations vec is empty in config, mutations should be skipped
        // and report.mutation should be None.
        let mut topology = build_test_topology();
        let ff = ForceField::new("test".to_string());
        let ideals = ideals();
        let config = SystemPrepConfig {
            mutations: vec![],
            ..Default::default()
        };

        let mut sysprep = SystemPrep::new(&mut topology, &ff, &ideals, None, config);
        let result = sysprep.run();

        assert!(
            result.is_ok(),
            "SystemPrep should succeed when mutations is empty"
        );
        let report = result.unwrap();
        assert!(
            report.report.mutation.is_none(),
            "Mutation report should be None when mutations config is empty"
        );
    }

    // --- FR-1 ---

    #[test]
    fn sp_fr1_returns_the_final_topology() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        topology.chains[0].residues[1]
            .atoms
            .retain(|a| a.name != "HA");
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        let names = |t: &Topology| -> Vec<String> {
            t.chains
                .iter()
                .flat_map(|c| &c.residues)
                .flat_map(|r| r.atoms.iter().map(|a| a.name.clone()))
                .collect()
        };
        // The caller's borrow is changed in place and the result is a clone.
        assert_eq!(names(&system.topology), names(&topology));
        assert!(names(&system.topology).contains(&"HA".to_string()));
    }

    #[test]
    fn sp_fr1_one_entry_per_atom() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        let n: usize = system.topology.chains[0]
            .residues
            .iter()
            .map(|r| r.atoms.len())
            .sum();
        assert_eq!(system.atoms.len(), n);
        assert!(system.is_complete(), "{:?}", system.incomplete_counts());
    }

    #[test]
    fn sp_fr1_every_step_has_a_status() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let config = SystemPrepConfig {
            place_hydrogens: false,
            ..Default::default()
        };
        let system = run(&mut topology, config).unwrap();
        assert_eq!(system.report.steps.len(), 12);
        assert_eq!(
            status(&system, PrepStep::Mutations),
            StepStatus::NothingToDo
        );
        assert_eq!(status(&system, PrepStep::Hydrogens), StepStatus::Disabled);
        assert_eq!(status(&system, PrepStep::Solvation), StepStatus::Disabled);
        assert_eq!(status(&system, PrepStep::GeometryCheck), StepStatus::Ran);
        assert_eq!(status(&system, PrepStep::Parameterization), StepStatus::Ran);
    }

    // --- FR-3 ---

    /// A tripeptide with a sodium ion and a three-site water.
    fn with_ion_and_water(ff: &ForceField) -> Topology {
        let mut topology = tripeptide(ff);
        topology.chains[0]
            .residues
            .push(water(9, &["O", "H1", "H2"]));
        topology.chains.push(chain(
            "ION",
            vec![Residue {
                name: "NA".to_string(),
                res_id: 1,
                insertion_code: ' ',
                atoms: vec![crate::prepared::test_support::atom(
                    "NA",
                    "Na",
                    [50.0, 0.0, 0.0],
                )],
            }],
        ));
        topology
    }

    #[test]
    fn sp_fr3_ion_is_all_none() {
        let mut topology = with_ion_and_water(&ff14sb());
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        let ion = system.atoms.last().unwrap();
        assert_eq!(ion.molecule_type, 3);
        assert_eq!(
            (&ion.atom_type, ion.charge, ion.sigma, ion.epsilon),
            (&None, None, None, None)
        );
        assert!(!system.is_complete());
        let charge = system.charge_summary();
        assert_eq!(charge.atoms_without_charge, 1);
        // The tripeptide and water are neutral; the ion adds nothing known.
        assert!(charge.known_charge.abs() < 0.01, "{charge:?}");
    }

    #[test]
    fn sp_fr3_tip3p_hydrogen_epsilon_is_a_real_zero() {
        let mut topology = with_ion_and_water(&ff14sb());
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        let hydrogen = &system.atoms[system.atoms.len() - 2];
        assert_eq!(hydrogen.molecule_type, 2);
        assert_eq!(hydrogen.epsilon, Some(0.0));
        assert!(hydrogen.is_known());
    }

    #[test]
    fn sp_fr3_require_complete_errors() {
        let mut topology = with_ion_and_water(&ff14sb());
        let config = SystemPrepConfig {
            require_complete: true,
            ..Default::default()
        };
        match run(&mut topology, config) {
            Err(SystemPrepError::Incomplete { counts }) => assert_eq!(counts.unknown_atoms, 1),
            other => panic!("expected Incomplete, got {other:?}"),
        }
    }

    #[test]
    #[cfg(feature = "capping")]
    fn sp_fr3_require_complete_errors_when_only_a_bond_is_omitted() {
        // Nothing but a peptide bond is missing: atoms, parameters, angles and
        // template atoms are all complete, so this fails only if the
        // `require_complete` gate itself looks at the omitted bond.
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        break_before(&mut topology, 2);
        let config = SystemPrepConfig {
            cap_breaks: false,
            require_complete: true,
            ..Default::default()
        };
        match run(&mut topology, config) {
            Err(SystemPrepError::Incomplete { counts }) => assert_eq!(
                counts,
                crate::prepared::IncompleteCounts {
                    omitted_peptide_bonds: 1,
                    ..Default::default()
                }
            ),
            other => panic!("expected Incomplete, got {other:?}"),
        }
    }

    #[test]
    fn sp_fr3_one_four_of_an_unknown_atom_is_none() {
        let mut ff = ff14sb();
        let ala = ff
            .residue_templates
            .iter_mut()
            .find(|t| t.name == "ALA")
            .unwrap();
        ala.atoms
            .iter_mut()
            .find(|a| a.name == "CA")
            .unwrap()
            .charge = None;
        let mut topology = tripeptide(&ff);
        let system = run_with(&mut topology, &ff, None, SystemPrepConfig::default()).unwrap();
        let unknown: Vec<usize> = (0..system.atoms.len())
            .filter(|&i| !system.atoms[i].is_known())
            .collect();
        assert_eq!(unknown.len(), 1);
        let (with, without): (Vec<_>, Vec<_>) = system
            .pairs_14
            .iter()
            .partition(|p| p.atoms.contains(&unknown[0]));
        assert!(!with.is_empty());
        assert!(with.iter().all(|p| p.params.is_none()));
        assert!(without.iter().all(|p| p.params.is_some()));
    }

    #[test]
    fn sp_fr3_atom_type_is_carried() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        let first = &system.topology.chains[0].residues[0].atoms[0];
        let expected = &ff
            .get_residue("NALA")
            .unwrap()
            .atoms
            .iter()
            .find(|a| a.name == first.name)
            .unwrap()
            .atom_type;
        assert_eq!(system.atoms[0].atom_type.as_ref(), Some(expected));
    }

    #[test]
    fn sp_fr3_dihedrals_have_no_padding_rows() {
        let mut topology = tripeptide(&ff14sb());
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        let all: Vec<_> = system.dihedrals.iter().chain(&system.impropers).collect();
        assert!(!all.is_empty());
        assert!(all.iter().all(|d| !d.terms.is_empty()));
        assert!(all.iter().flat_map(|d| &d.terms).all(|t| t.k != 0.0));
        // Term counts differ between dihedrals, so a padded table would show.
        let counts: BTreeSet<usize> = system.dihedrals.iter().map(|d| d.terms.len()).collect();
        assert!(counts.len() > 1);
    }

    #[test]
    fn sp_fr3_cmap_and_gbsa_force_fields_error() {
        let mut cmap = ff14sb();
        cmap.cmap_data = Some(proxide_core::forcefield::CMAPData {
            torsions: vec![],
            maps: vec![],
        });
        let mut gbsa = ff14sb();
        gbsa.gbsa_obc_params
            .push(proxide_core::forcefield::GBSAOBCParam {
                atom_type: "N".to_string(),
                charge: None,
                radius: 0.15,
                scale: 0.8,
            });
        for ff in [cmap, gbsa] {
            let mut topology = tripeptide(&ff);
            let result = run_with(&mut topology, &ff, None, SystemPrepConfig::default());
            assert!(matches!(
                result,
                Err(SystemPrepError::Prepare(
                    PrepareError::UnsupportedForceField(_)
                ))
            ));
        }
    }

    /// The residue numbers of the chain ends the system lists as untreated.
    fn listed_ends(system: &PreparedSystem) -> Vec<i32> {
        system
            .missing_terminal_templates
            .iter()
            .map(|r| r.res_id)
            .collect()
    }

    #[test]
    fn sp_fr3_single_residue_chain_lists_its_uncovered_c_terminus() {
        let ff = ff14sb();
        let mut topology = Topology {
            chains: vec![chain("A", vec![residue(&ff, "NALA", 1, 0.0)])],
        };
        let config = SystemPrepConfig {
            patch_termini: false,
            ..Default::default()
        };
        // NALA covers the N terminus only; nothing treats the C terminus.
        let system = run(&mut topology, config).unwrap();
        assert_eq!(listed_ends(&system), [1]);
        assert!(!system.is_complete());
    }

    #[test]
    fn sp_fr3_unpatched_ends_without_terminal_templates_are_listed() {
        let ff = ff14sb();
        let mut topology = Topology {
            chains: vec![chain(
                "A",
                vec![
                    residue(&ff, "ALA", 1, 0.0),
                    residue(&ff, "ALA", 2, 3.8),
                    residue(&ff, "ALA", 3, 7.6),
                ],
            )],
        };
        let mut config = SystemPrepConfig {
            patch_termini: false,
            ..Default::default()
        };
        config.param_options.auto_terminal_caps = false;
        let system = run(&mut topology, config).unwrap();
        assert_eq!(listed_ends(&system), [1, 3]);
        assert!(!system.is_complete());
    }

    // --- FR-7 ---

    fn mutation(res_id: i32, target: &str) -> crate::mutate::MutationRequest {
        crate::mutate::MutationRequest {
            chain_id: "A".to_string(),
            res_id,
            insertion_code: ' ',
            target_aa: target.to_string(),
        }
    }

    #[test]
    fn sp_fr7_mutation_without_library_errors() {
        let mut topology = build_test_topology();
        let config = SystemPrepConfig {
            mutations: vec![mutation(1, "LEU")],
            ..Default::default()
        };
        assert!(matches!(
            run(&mut topology, config),
            Err(SystemPrepError::MutationsNeedLibrary)
        ));
        // A config error is returned before anything changes.
        assert_eq!(topology.chains[0].residues[0].atoms.len(), 4);
    }

    #[test]
    fn sp_fr7_repack_without_library_errors() {
        let mut topology = build_test_topology();
        let config = SystemPrepConfig {
            repack_sidechains: true,
            ..Default::default()
        };
        assert!(matches!(
            run(&mut topology, config),
            Err(SystemPrepError::RepackNeedsLibrary)
        ));
        // A config error is returned before anything changes.
        assert_eq!(topology.chains[0].residues[0].atoms.len(), 4);
    }

    #[test]
    fn sp_fr7_incomplete_after_repack_errors() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        // The repacker does not rebuild alanine, so CB stays missing.
        topology.chains[0].residues[1]
            .atoms
            .retain(|a| a.name != "CB");
        let config = SystemPrepConfig {
            repack_sidechains: true,
            ..Default::default()
        };
        let lib = rotlib();
        match run_with(&mut topology, &ff, Some(&lib), config) {
            Err(SystemPrepError::IncompleteRepack { res_id, atom, .. }) => {
                assert_eq!((res_id, atom.as_str()), (2, "CB"));
            }
            other => panic!("expected IncompleteRepack, got {other:?}"),
        }
    }

    #[test]
    fn sp_fr7_repack_rebuilds_a_side_chain_and_replaces_its_hydrogens() {
        let ff = ff14sb();
        let mut topology = Topology {
            chains: vec![chain(
                "A",
                vec![
                    residue(&ff, "NALA", 1, 0.0),
                    residue(&ff, "LEU", 2, 3.8),
                    residue(&ff, "CALA", 3, 7.6),
                ],
            )],
        };
        // Realistic backbone frame for the middle residue, side chain cut back
        // to CB, and hydrogens left at their old positions.
        for atom in &mut topology.chains[0].residues[1].atoms {
            match atom.name.as_str() {
                "N" => atom.coords = [3.3, 1.4, 0.0],
                "C" => atom.coords = [5.3, 0.0, 0.0],
                _ => {}
            }
        }
        topology.chains[0].residues[1]
            .atoms
            .retain(|a| !matches!(a.name.as_str(), "CG" | "CD1" | "CD2"));
        let stale: Vec<[f32; 3]> = topology.chains[0].residues[1]
            .atoms
            .iter()
            .filter(|a| a.name.starts_with("HD"))
            .map(|a| a.coords)
            .collect();
        let config = SystemPrepConfig {
            repack_sidechains: true,
            assign_protonation: false,
            ..Default::default()
        };
        let lib = rotlib();
        let system = run_with(&mut topology, &ff, Some(&lib), config).expect("run");

        assert_eq!(status(&system, PrepStep::Repack), StepStatus::Ran);
        // The only hydrogens placed come from the repack step.
        assert_eq!(status(&system, PrepStep::Hydrogens), StepStatus::Ran);
        assert_eq!(system.report.repack.as_ref().unwrap().residues_completed, 1);
        assert!(system.missing_template_atoms.is_empty());
        assert!(system.report.unplaced_hydrogens.is_empty());
        let replaced: Vec<[f32; 3]> = system.topology.chains[0].residues[1]
            .atoms
            .iter()
            .filter(|a| a.name.starts_with("HD"))
            .map(|a| a.coords)
            .collect();
        assert_eq!(replaced.len(), stale.len());
        assert!(replaced.iter().all(|c| !stale.contains(c)));
    }

    #[test]
    fn sp_fr7_loops_without_seqres_errors() {
        let mut topology = build_test_topology();
        let config = SystemPrepConfig {
            model_loops: true,
            ..Default::default()
        };
        assert!(matches!(
            run(&mut topology, config),
            Err(SystemPrepError::LoopsNeedSeqres)
        ));
    }

    #[test]
    fn sp_fr7_solvation_box_errors() {
        let mut topology = build_test_topology();
        let config = SystemPrepConfig {
            solvate: Some(SolvationConfig {
                build_solvation_box: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(matches!(
            run(&mut topology, config),
            Err(SystemPrepError::SolvationBoxUnsupported)
        ));
    }

    #[test]
    #[cfg(feature = "capping")]
    fn sp_fr7_break_with_caps_errors() {
        let mut topology = tripeptide(&ff14sb());
        break_before(&mut topology, 2);
        assert!(matches!(
            run(&mut topology, SystemPrepConfig::default()),
            Err(SystemPrepError::ChainBreak(1))
        ));
    }

    /// propka3 is absent in CI (see `propka_wrap`'s ENOENT test). With it
    /// installed the PROPKA path would answer instead, so skip then.
    #[cfg(feature = "protonation")]
    fn propka_installed() -> bool {
        std::process::Command::new("propka3")
            .arg("--version")
            .output()
            .is_ok()
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn sp_fr7_ph_other_than_7_4_without_propka_errors() {
        if propka_installed() {
            return;
        }
        let ff = ff14sb();
        for ph in [2.0_f32, 6.5, 13.0] {
            let mut topology = tripeptide(&ff);
            let before = topology.clone();
            let config = SystemPrepConfig {
                ph,
                ..Default::default()
            };
            match run(&mut topology, config) {
                Err(SystemPrepError::ProtonationStateError(
                    crate::protonation_state::ProtonationStateError::PhNeedsPropka { ph: got },
                )) => assert_eq!(got, ph),
                other => panic!("pH {ph}: expected PhNeedsPropka, got {other:?}"),
            }
            assert_eq!(
                format!("{topology:?}"),
                format!("{before:?}"),
                "pH {ph}: nothing changed before the error"
            );
        }
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn sp_fr7_report_records_fallback_and_renames() {
        if propka_installed() {
            return;
        }
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let mut his = residue(&ff, "HIE", 2, 3.8);
        his.name = "HIS".to_string();
        topology.chains[0].residues[1] = his;
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        assert_eq!(system.report.used_propka, Some(false));
        assert_eq!(
            system.report.protonation_renames,
            vec![("A".to_string(), 2, ' ', "HIE".to_string())]
        );
        // Not run at all: no claim either way.
        let config = SystemPrepConfig {
            assign_protonation: false,
            ..Default::default()
        };
        let mut topology = tripeptide(&ff);
        let system = run(&mut topology, config).unwrap();
        assert_eq!(system.report.used_propka, None);
    }

    #[test]
    fn sp_fr7_failed_mutation_rebuild_errors() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        // N, CA and C on one line: no rotamer can be placed in that frame.
        for atom in &mut topology.chains[0].residues[1].atoms {
            match atom.name.as_str() {
                "N" => atom.coords = [2.4, 0.0, 0.0],
                "CA" => atom.coords = [3.8, 0.0, 0.0],
                "C" => atom.coords = [5.3, 0.0, 0.0],
                _ => {}
            }
        }
        let config = SystemPrepConfig {
            mutations: vec![mutation(2, "LEU")],
            ..Default::default()
        };
        let lib = rotlib();
        let result = run_with(&mut topology, &ff, Some(&lib), config);
        assert!(
            matches!(
                result,
                Err(SystemPrepError::IncompleteMutation { res_id: 2, .. })
            ),
            "{result:?}"
        );
    }

    #[test]
    fn sp_fr7_two_loops_errors() {
        let ff = ff14sb();
        let mut topology = Topology {
            chains: vec![chain(
                "A",
                vec![
                    residue(&ff, "NALA", 1, 0.0),
                    residue(&ff, "ALA", 5, 3.8),
                    residue(&ff, "CALA", 9, 7.6),
                ],
            )],
        };
        let config = SystemPrepConfig {
            model_loops: true,
            seqres: Some(HashMap::new()),
            ..Default::default()
        };
        assert!(matches!(
            run(&mut topology, config),
            Err(SystemPrepError::MultipleLoops(2))
        ));
    }

    #[test]
    fn sp_fr7_bonded_sg_is_unmoved_and_order_is_fixed() {
        // Most buried first, then chain index, then residue index.
        let mut order = vec![((1, 0), 2), ((0, 3), 1), ((0, 2), 2), ((0, 1), 2)];
        crate::repack::sort_by_burial(&mut order);
        let members: Vec<(usize, usize)> = order.iter().map(|o| o.0).collect();
        assert_eq!(members, [(0, 1), (0, 2), (1, 0), (0, 3)]);

        let ff = ff14sb();
        let mut topology = Topology {
            chains: vec![chain(
                "A",
                vec![residue(&ff, "CYS", 1, 0.0), residue(&ff, "CYS", 2, 3.8)],
            )],
        };
        for (i, residue) in topology.chains[0].residues.iter_mut().enumerate() {
            let x = i as f32 * 3.8;
            for atom in &mut residue.atoms {
                match atom.name.as_str() {
                    "N" => atom.coords = [x - 0.5, 1.4, 0.0],
                    "C" => atom.coords = [x + 1.5, 0.0, 0.0],
                    "SG" => atom.coords = [1.0 + i as f32 * 2.0, 5.0, 5.0],
                    _ => {}
                }
            }
        }
        let sg = |t: &Topology| -> Vec<[f32; 3]> {
            t.chains[0]
                .residues
                .iter()
                .map(|r| r.atoms.iter().find(|a| a.name == "SG").unwrap().coords)
                .collect()
        };
        let before = sg(&topology);
        let lib = rotlib();
        crate::repack::SidechainRepacker::new(&mut topology, &lib)
            .repack_neighbourhood(&[("A".to_string(), 1, ' ')], 8.0)
            .unwrap();
        assert_eq!(sg(&topology), before);
    }

    /// Crambin with residue 1 named `name`, and PROPKA replaced by `command`.
    #[cfg(feature = "protonation")]
    fn crambin_run_with_propka(
        name: &str,
        capture: &str,
        marker: &std::path::Path,
        config: SystemPrepConfig,
    ) -> (Topology, Result<PreparedSystem, SystemPrepError>) {
        let mut topology = crambin();
        topology.chains[0].residues[0].name = name.to_string();
        let lib = rotlib();
        let ff = ff14sb();
        let ideals = ideals();
        let mut prep = SystemPrep::new(&mut topology, &ff, &ideals, Some(&lib), config);
        prep.propka = crate::propka_wrap::test_support::replay(capture, marker);
        let result = prep.run();
        (topology, result)
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn sp236_propka_no_row_makes_the_result_incomplete() {
        let marker =
            std::env::temp_dir().join(format!("sp236_pipeline_{}.marker", std::process::id()));
        let config = SystemPrepConfig {
            require_complete: false,
            ..Default::default()
        };
        let (_, result) = crambin_run_with_propka("GLU", "1crn_res1_GLU.pka", &marker, config);
        let system = result.expect("prepared");
        assert_eq!(system.report.unassigned_titratable.len(), 1);
        assert_eq!(system.report.unassigned_titratable[0].res_id, 1);
        assert_eq!(system.incomplete_counts().unassigned_titratable, 1);
        assert!(!system.is_complete());
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn sp236_ph_finite_is_checked_before_propka_in_run() {
        let marker =
            std::env::temp_dir().join(format!("sp236_ph_run_{}.marker", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        for ph in [f32::NAN, f32::INFINITY] {
            let config = SystemPrepConfig {
                ph,
                ..Default::default()
            };
            let (_, result) = crambin_run_with_propka("GLU", "1crn_res1_GLU.pka", &marker, config);
            assert!(result.is_err(), "pH {ph} must be an error");
            assert!(!marker.exists(), "PROPKA was run for pH {ph}");
        }
    }

    fn crambin() -> Topology {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../proxide-io/tests/data/1CRN.pdb"
        );
        let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(path).expect("1CRN");
        Topology::from_raw_atom_data(&raw)
    }

    fn residue_mut(topology: &mut Topology, res_id: i32) -> &mut Residue {
        topology.chains[0]
            .residues
            .iter_mut()
            .find(|r| r.res_id == res_id)
            .expect("residue")
    }

    fn coords_of(topology: &Topology, res_id: i32, atom: &str) -> [f32; 3] {
        topology.chains[0]
            .residues
            .iter()
            .find(|r| r.res_id == res_id)
            .and_then(|r| r.atoms.iter().find(|a| a.name == atom))
            .expect("atom")
            .coords
    }

    /// Crambin with residue `res_id` named `name`, then residue `target` mutated
    /// to ALA with its neighbourhood repacked. `res_id` is next to `target`, so
    /// it is in the repacked shell.
    fn mutated_with_neighbour(res_id: i32, name: &str, target: i32) -> PreparedSystem {
        let mut topology = crambin();
        residue_mut(&mut topology, res_id).name = name.to_string();
        let config = SystemPrepConfig {
            repack_sidechains: true,
            mutations: vec![mutation(target, "ALA")],
            ..Default::default()
        };
        run_with(&mut topology, &ff14sb(), Some(&rotlib()), config)
            .unwrap_or_else(|e| panic!("{name} at {res_id}: {e}"))
    }

    /// Heavy atoms of every residue, in topology order: `(res_id, name, atoms)`.
    type AtomTable = Vec<(i32, String, Vec<(String, [f32; 3])>)>;

    /// Heavy atoms of every residue, in topology order, with their coordinates.
    fn heavy_atom_table(topology: &Topology) -> AtomTable {
        topology.chains[0]
            .residues
            .iter()
            .map(|r| {
                let atoms = r
                    .atoms
                    .iter()
                    .filter(|a| !is_hydrogen(&a.element))
                    .map(|a| (a.name.clone(), a.coords))
                    .collect();
                (r.res_id, r.name.clone(), atoms)
            })
            .collect()
    }

    #[test]
    fn sp236_mutation_variants_repack_as_the_standard_residue() {
        // A neighbour named with a variant is repacked exactly as the same
        // residue named with its standard name, and keeps its variant name.
        let input = heavy_atom_table(&crambin());
        for (variant, standard, res_id, target) in [
            ("TYM", "TYR", 29, 28),
            ("HIE", "HIS", 29, 28),
            ("HIP", "HIS", 29, 28),
            ("HID", "HIS", 29, 28),
            ("CYM", "CYS", 3, 2),
            ("CYH", "CYS", 3, 2),
        ] {
            let by_variant = mutated_with_neighbour(res_id, variant, target);
            let by_standard = mutated_with_neighbour(res_id, standard, target);
            let variant_table = heavy_atom_table(&by_variant.topology);
            let standard_table = heavy_atom_table(&by_standard.topology);
            let index = (res_id - 1) as usize;
            // A bonded cysteine is renamed to CYX by the disulfide step in both runs,
            // so for cysteines the test compares with the standard run's name.
            if standard == "TYR" || standard == "HIS" {
                assert_eq!(variant_table[index].1, variant, "{variant} keeps its name");
            } else {
                assert_eq!(
                    variant_table[index].1, standard_table[index].1,
                    "{variant} is named as {standard} is"
                );
            }
            assert_eq!(
                variant_table[index].2, standard_table[index].2,
                "{variant} at {res_id} is repacked as {standard}"
            );
            if standard == "TYR" || standard == "HIS" {
                assert_ne!(
                    variant_table[index].2, input[index].2,
                    "{variant} at {res_id} was not repacked, so the test proves nothing"
                );
            }
        }
    }

    #[test]
    fn sp236_mutation_variants_keep_a_bonded_sg() {
        // CYH 3 is bonded to CYS 40. The repack must not move its SG, whatever
        // its name.
        let mut topology = crambin();
        residue_mut(&mut topology, 3).name = "CYH".to_string();
        let before = coords_of(&topology, 3, "SG");
        let lib = rotlib();
        crate::repack::SidechainRepacker::new(&mut topology, &lib)
            .repack_neighbourhood(&[("A".to_string(), 4, ' ')], 8.0)
            .expect("repack with a CYH neighbour");
        assert_eq!(coords_of(&topology, 3, "SG"), before);
        assert_eq!(residue_mut(&mut topology, 3).name, "CYH");
    }

    /// The longest bond of `system`, in angstrom.
    #[cfg(feature = "disulfide")]
    fn longest_bond(system: &PreparedSystem) -> f32 {
        let coords: Vec<[f32; 3]> = system
            .topology
            .chains
            .iter()
            .flat_map(|c| &c.residues)
            .flat_map(|r| r.atoms.iter().map(|a| a.coords))
            .collect();
        system
            .bonds
            .iter()
            .map(|b| {
                let (x, y) = (coords[b.atoms[0]], coords[b.atoms[1]]);
                (0..3).map(|i| (x[i] - y[i]).powi(2)).sum::<f32>().sqrt()
            })
            .fold(0.0, f32::max)
    }

    /// Names of the hydrogens of residue `res_id`.
    fn hydrogen_names(topology: &Topology, res_id: i32) -> Vec<String> {
        topology.chains[0]
            .residues
            .iter()
            .find(|r| r.res_id == res_id)
            .expect("residue")
            .atoms
            .iter()
            .filter(|a| is_hydrogen(&a.element))
            .map(|a| a.name.clone())
            .collect()
    }

    /// Crambin with its hydrogens placed, unmutated.
    fn prepared_crambin() -> PreparedSystem {
        run(&mut crambin(), SystemPrepConfig::default()).expect("crambin prepared")
    }

    fn repack_config(
        mutations: Vec<crate::mutate::MutationRequest>,
        place: bool,
    ) -> SystemPrepConfig {
        SystemPrepConfig {
            repack_sidechains: true,
            place_hydrogens: place,
            mutations,
            ..Default::default()
        }
    }

    // Without the disulfide feature, the mutation step still renames a bonded
    // pair to CYX and keeps its HG, which CYX has no template for. The result is
    // then reported incomplete, so this test needs the feature.
    #[test]
    #[cfg(feature = "disulfide")]
    fn sp236_mutation_hydrogens_are_placed_again() {
        let prepared = prepared_crambin();
        assert!(
            prepared.is_complete(),
            "control: the unmutated structure is complete"
        );
        assert!(
            longest_bond(&prepared) <= 2.2,
            "control bond {}",
            longest_bond(&prepared)
        );

        let mut topology = prepared.topology.clone();
        let config = repack_config(vec![mutation(10, "ALA")], true);
        let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config).expect("mutated");
        assert!(
            system.is_complete(),
            "mutated: {:?}",
            system.incomplete_counts()
        );
        assert!(
            longest_bond(&system) <= 2.2,
            "mutated: longest bond {}",
            longest_bond(&system)
        );
    }

    #[test]
    fn sp236_mutation_hydrogens_without_placement_are_incomplete() {
        let before = prepared_crambin().topology;
        let neighbour_h = hydrogen_names(&before, 9);
        let mut topology = before;
        let config = repack_config(vec![mutation(10, "ALA")], false);
        let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config).expect("mutated");
        assert!(
            !system.is_complete(),
            "the missing hydrogens must be reported"
        );
        assert_eq!(
            hydrogen_names(&system.topology, 9),
            neighbour_h,
            "residue 9, next to the mutation, keeps its hydrogens"
        );
        let side_chain_h: Vec<String> = hydrogen_names(&system.topology, 10)
            .into_iter()
            .filter(|n| n != "H")
            .collect();
        assert!(
            side_chain_h.is_empty(),
            "no old hydrogens kept: {side_chain_h:?}"
        );
    }

    #[test]
    fn sp236_mutation_hydrogens_neighbour_without_template_is_incomplete() {
        // TYM has no template in ff14SB. Its hydrogens, which the mutation
        // makes stale, are removed and not placed.
        let mut topology = prepared_crambin().topology;
        residue_mut(&mut topology, 29).name = "TYM".to_string();
        let config = repack_config(vec![mutation(28, "ALA")], true);
        let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config).expect("mutated");
        let stale: Vec<String> = hydrogen_names(&system.topology, 29)
            .into_iter()
            .filter(|n| n != "H")
            .collect();
        assert!(stale.is_empty(), "old hydrogens kept on TYM 29: {stale:?}");
        assert!(
            !system.is_complete(),
            "TYM 29 has no template, so the result is incomplete"
        );
    }

    #[test]
    fn sp236_mutation_hydrogens_proline_has_no_amide_hydrogen() {
        let mut topology = prepared_crambin().topology;
        let config = repack_config(vec![mutation(10, "PRO")], true);
        let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config)
            .expect("mutated to proline");
        assert!(
            !hydrogen_names(&system.topology, 10)
                .iter()
                .any(|n| n == "H"),
            "a proline has no amide hydrogen"
        );
    }

    #[test]
    fn sp236_report_live_lists_only_atoms_in_the_structure() {
        // CYS 3 has lost its SG. Repack rebuilds it, and a hydrogen placed and
        // later removed must not stay in the list.
        let mut topology = crambin();
        topology.chains[0].residues[2]
            .atoms
            .retain(|a| a.name != "SG");
        let config = SystemPrepConfig {
            repack_sidechains: true,
            ..Default::default()
        };
        let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config).expect("prepared");
        assert!(
            !system.report.approximate_atoms.is_empty(),
            "the rebuilt SG is listed"
        );
        for id in &system.report.approximate_atoms {
            let present = system
                .topology
                .chains
                .iter()
                .filter(|c| c.id == id.chain)
                .flat_map(|c| &c.residues)
                .any(|r| {
                    r.res_id == id.res_id
                        && r.insertion_code == id.insertion_code
                        && r.atoms.iter().any(|a| a.name == id.atom)
                });
            assert!(
                present,
                "{id:?} is listed but not in the returned structure"
            );
        }
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn sp236_report_live_renames_carry_the_insertion_code_and_final_name() {
        // TYR 29 with insertion code B. Its PROPKA pKa is 10.09, so at pH 10.2
        // it is renamed TYM. The rename must name residue 29 with code B.
        let marker =
            std::env::temp_dir().join(format!("sp236_renames_{}.marker", std::process::id()));
        let mut topology = crambin();
        residue_mut(&mut topology, 29).insertion_code = 'B';
        let ff = ff14sb();
        let ideals = ideals();
        let config = SystemPrepConfig {
            ph: 10.2,
            require_complete: false,
            ..Default::default()
        };
        let mut prep = SystemPrep::new(&mut topology, &ff, &ideals, None, config);
        prep.propka = crate::propka_wrap::test_support::replay("1crn_res1_GLU.pka", &marker);
        let system = prep.run().expect("prepared");
        let renames = &system.report.protonation_renames;
        assert!(
            renames.contains(&("A".to_string(), 29, 'B', "TYM".to_string())),
            "{renames:?}"
        );
        for (chain, res_id, insertion_code, name) in renames {
            let residue = system
                .topology
                .chains
                .iter()
                .filter(|c| &c.id == chain)
                .flat_map(|c| &c.residues)
                .find(|r| r.res_id == *res_id && r.insertion_code == *insertion_code)
                .expect("the listed residue is in the structure");
            assert_eq!(&residue.name, name, "the listed name is the final name");
        }
    }

    /// 1CRN with residue 10 renamed and cut back to CB, repacked under the
    /// default config, with PROPKA not installed (so pH 7.4 uses the fixed rules).
    fn repack_residue_10_as(name: &str) -> PreparedSystem {
        let mut topology = crambin();
        let residue = residue_mut(&mut topology, 10);
        residue.name = name.to_string();
        residue
            .atoms
            .retain(|a| ["N", "CA", "C", "O", "CB"].contains(&a.name.as_str()));
        let config = SystemPrepConfig {
            repack_sidechains: true,
            ..Default::default()
        };
        let lib = rotlib();
        let ff = ff14sb();
        let ideals = ideals();
        let mut prep = SystemPrep::new(&mut topology, &ff, &ideals, Some(&lib), config);
        #[cfg(feature = "protonation")]
        {
            prep.propka = crate::propka_wrap::PropkaCommand {
                program: "proxide-no-such-propka".into(),
                args: Vec::new(),
            };
        }
        prep.run().unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn assert_rebuilt(system: &PreparedSystem, name: &str, atoms: &[&str]) {
        let residue = &system.topology.chains[0].residues[9];
        assert_eq!(residue.name, name);
        for atom in atoms {
            assert!(
                residue.atoms.iter().any(|a| a.name == *atom),
                "{name} lacks {atom}"
            );
            assert!(
                system
                    .report
                    .approximate_atoms
                    .iter()
                    .any(|a| a.res_id == 10 && a.atom == *atom),
                "{name} {atom} is not listed as approximate"
            );
        }
        assert!(system.is_complete(), "{:?}", system.incomplete_counts());
    }

    #[test]
    fn sp_fr7_repack_rebuilds_every_histidine_name() {
        // A bare HIS is only renamed, and so parameterized, by protonation.
        let renamed = cfg!(feature = "protonation").then_some(("HIS", "HIE"));
        let variants = [("HIE", "HIE"), ("HID", "HID"), ("HIP", "HIP")];
        for (input, expected) in renamed.into_iter().chain(variants) {
            let system = repack_residue_10_as(input);
            assert_rebuilt(&system, expected, &["CG", "ND1", "CD2", "CE1", "NE2"]);
        }
    }

    #[test]
    fn sp_fr7_repack_rebuilds_protonation_variants() {
        for (name, atoms) in [
            ("ASH", &["CG", "OD1", "OD2"][..]),
            ("GLH", &["CG", "CD", "OE1", "OE2"][..]),
            ("LYN", &["CG", "CD", "CE", "NZ"][..]),
        ] {
            assert_rebuilt(&repack_residue_10_as(name), name, atoms);
        }
    }

    #[test]
    fn sp_fr7_repack_rebuilds_a_disulfide_cysteine_without_moving_sg() {
        for detect in [cfg!(feature = "disulfide"), false] {
            let mut topology = crambin();
            residue_mut(&mut topology, 3)
                .atoms
                .retain(|a| a.name != "CB");
            let sg = coords_of(&topology, 3, "SG");
            let config = SystemPrepConfig {
                repack_sidechains: true,
                detect_disulfides: detect,
                ..Default::default()
            };
            let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config)
                .unwrap_or_else(|e| panic!("detect={detect}: {e}"));
            assert_eq!(coords_of(&system.topology, 3, "SG"), sg);
            let cb = coords_of(&system.topology, 3, "CB");
            let d2: f32 = (0..3).map(|i| (cb[i] - sg[i]).powi(2)).sum();
            assert!((1.6..2.0).contains(&d2.sqrt()), "CB-SG {}", d2.sqrt());
            if detect {
                assert!(system.is_complete(), "{:?}", system.incomplete_counts());
            }
        }
    }

    #[test]
    #[cfg(feature = "disulfide")]
    fn sp_fr7_repack_bonds_a_rebuilt_sg_that_lands_on_another_cysteine() {
        // Without its SG, CYS3 is rebuilt; the new SG lands near CYS40's SG.
        let mut topology = crambin();
        residue_mut(&mut topology, 3)
            .atoms
            .retain(|a| a.name != "SG");
        let config = SystemPrepConfig {
            repack_sidechains: true,
            ..Default::default()
        };
        let system = run_with(&mut topology, &ff14sb(), Some(&rotlib()), config).unwrap();
        let residues = &system.topology.chains[0].residues;
        let name = |id: i32| {
            residues
                .iter()
                .find(|r| r.res_id == id)
                .unwrap()
                .name
                .clone()
        };
        let sg = |id: i32| {
            let residue = residues.iter().find(|r| r.res_id == id).unwrap();
            residue
                .atoms
                .iter()
                .find(|a| a.name == "SG")
                .unwrap()
                .coords
        };
        let (a, b) = (sg(3), sg(40));
        let d: f32 = (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt();
        assert!(d < 2.5, "rebuilt SG is {d} A from CYS40 SG");
        assert_eq!(name(3), "CYX");
        assert_eq!(name(40), "CYX");
        assert!(system.is_complete(), "{:?}", system.incomplete_counts());
        assert!(system.to_atomic_system().is_ok());
    }

    // --- feature off ---

    #[cfg(not(all(feature = "disulfide", feature = "protonation", feature = "capping")))]
    fn assert_feature_off(config: SystemPrepConfig, feature: &str) {
        let mut topology = build_test_topology();
        match run(&mut topology, config) {
            Err(SystemPrepError::FeatureDisabled { feature: f, .. }) => assert_eq!(f, feature),
            other => panic!("expected FeatureDisabled({feature}), got {other:?}"),
        }
    }

    #[test]
    #[cfg(not(feature = "disulfide"))]
    fn sp_nofeat_disulfide_request_errors() {
        assert_feature_off(
            SystemPrepConfig {
                detect_disulfides: true,
                ..Default::default()
            },
            "disulfide",
        );
    }

    #[test]
    #[cfg(not(feature = "protonation"))]
    fn sp_nofeat_protonation_request_errors() {
        assert_feature_off(
            SystemPrepConfig {
                assign_protonation: true,
                ..Default::default()
            },
            "protonation",
        );
    }

    #[test]
    #[cfg(not(feature = "capping"))]
    fn sp_nofeat_capping_request_errors() {
        assert_feature_off(
            SystemPrepConfig {
                cap_breaks: true,
                ..Default::default()
            },
            "capping",
        );
    }

    // --- FR-8 ---

    #[test]
    fn sp_fr8_missing_ca_errors() {
        let mut topology = tripeptide(&ff14sb());
        topology.chains[0].residues[1]
            .atoms
            .retain(|a| a.name != "CA");
        match run(&mut topology, SystemPrepConfig::default()) {
            Err(SystemPrepError::Backbone(message)) => {
                assert!(message.contains("ALA A:2"), "{message}")
            }
            other => panic!("expected Backbone, got {other:?}"),
        }
    }

    #[test]
    fn sp_fr8_no_protein_errors() {
        let mut topology = Topology {
            chains: vec![chain("A", vec![water(1, &["O", "H1", "H2"])])],
        };
        assert!(matches!(
            run(&mut topology, SystemPrepConfig::default()),
            Err(SystemPrepError::NoProteinResidue)
        ));
    }

    #[test]
    fn sp_fr8_input_ace_errors() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        topology.chains[0]
            .residues
            .insert(0, residue(&ff, "ACE", 0, -3.8));
        match run(&mut topology, SystemPrepConfig::default()) {
            Err(SystemPrepError::CappedInput(caps)) => assert_eq!(caps[0].name, "ACE"),
            other => panic!("expected CappedInput, got {other:?}"),
        }
    }

    #[test]
    fn sp_fr8_warning_is_recorded() {
        let mut topology = tripeptide(&ff14sb());
        break_before(&mut topology, 2);
        let config = SystemPrepConfig {
            cap_breaks: false,
            ..Default::default()
        };
        let system = run(&mut topology, config).unwrap();
        assert_eq!(system.report.backbone_warnings.len(), 1);
        assert!(matches!(
            system.report.backbone_warnings[0].kind,
            proxide_confind::ViolationKind::ChainBreak { .. }
        ));
        assert_eq!(system.report.omitted_peptide_bonds.len(), 1);
    }

    // --- FR-9 gate ---

    /// Run the pipeline on a chain of the named ff14SB templates.
    fn geometry_of(names: &[&str]) -> Vec<GeometryCheck> {
        let ff = ff14sb();
        let residues = names
            .iter()
            .enumerate()
            .map(|(i, n)| residue(&ff, n, i as i32 + 1, 3.8 * i as f32))
            .collect();
        let mut topology = Topology {
            chains: vec![chain("A", residues)],
        };
        let config = SystemPrepConfig {
            assign_protonation: false,
            ..Default::default()
        };
        run(&mut topology, config).unwrap().report.geometry
    }

    fn status_of<'a>(geometry: &'a [GeometryCheck], name: &str) -> &'a GeometryStatus {
        &geometry
            .iter()
            .find(|g| g.residue_name == name)
            .expect("entry")
            .status
    }

    #[test]
    fn sp_c3_hie_reports_hsd() {
        let geometry = geometry_of(&["HIE"]);
        assert!(matches!(
            status_of(&geometry, "HIE"),
            GeometryStatus::Checked {
                checked_as: "HSD",
                ..
            }
        ));
    }

    #[test]
    fn sp_c3_gly_and_proline_are_not_applicable() {
        let geometry = geometry_of(&["GLY", "PRO"]);
        for name in ["GLY", "PRO"] {
            assert_eq!(*status_of(&geometry, name), GeometryStatus::NotApplicable);
        }
    }

    #[test]
    fn sp_c3_unknown_residue_is_not_checked() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        topology.chains[0].residues[1].name = "XYZ".to_string();
        let system = run(&mut topology, SystemPrepConfig::default()).unwrap();
        assert_eq!(
            *status_of(&system.report.geometry, "XYZ"),
            GeometryStatus::NotChecked
        );
    }

    #[test]
    fn sp_c3_ideals_lacking_a_present_residue_errors() {
        let dir = std::env::temp_dir().join(format!("proxide_sp_c3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("no_ala.xml");
        std::fs::write(
            &path,
            // One bond, because a file without bonded geometry is rejected, but no ALA.
            "<ForceField><AtomTypes><Type name=\"C\" class=\"C\" element=\"C\" mass=\"12.01\"/>\
             </AtomTypes><Residues></Residues><HarmonicBondForce>\
             <Bond class1=\"C\" class2=\"C\" length=\"0.15\" k=\"1000.0\"/>\
             </HarmonicBondForce></ForceField>",
        )
        .unwrap();
        let empty = load_charmm_ideals(path.to_str().unwrap()).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let result = SystemPrep::new(
            &mut topology,
            &ff,
            &empty,
            None,
            SystemPrepConfig::default(),
        )
        .run();
        match result {
            Err(SystemPrepError::Geometry(e)) => {
                assert!(e.to_string().contains("ALA"), "{e}")
            }
            other => panic!("expected Geometry, got {other:?}"),
        }
    }

    #[test]
    fn sp_c3_one_entry_per_residue_name() {
        let geometry = geometry_of(&["ALA", "GLY", "ALA", "GLY"]);
        let names: Vec<&str> = geometry.iter().map(|g| g.residue_name.as_str()).collect();
        assert_eq!(names, ["ALA", "GLY"]);
    }

    /// Crambin with CYS 3's SG removed, run with repack on and PROPKA replaced by
    /// the stand-in that replays `capture`.
    #[cfg(feature = "protonation")]
    fn run_without_cys3_sg(
        capture: &str,
        ph: f32,
        marker: &std::path::Path,
    ) -> (PreparedSystem, Topology) {
        let mut topology = crambin();
        residue_mut(&mut topology, 3)
            .atoms
            .retain(|a| a.name != "SG");
        let lib = rotlib();
        let ff = ff14sb();
        let ideals = ideals();
        let config = SystemPrepConfig {
            ph,
            repack_sidechains: true,
            require_complete: false,
            ..Default::default()
        };
        let mut prep = SystemPrep::new(&mut topology, &ff, &ideals, Some(&lib), config);
        prep.propka = crate::propka_wrap::test_support::replay(capture, marker);
        let system = prep.run().expect("prepared");
        (system, topology)
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn review_m3_unassigned_entry_is_dropped_once_repack_bonds_the_cysteine() {
        // PROPKA prints no row for CYS 3 without its SG. Repack rebuilds the SG
        // and renames the residue CYX, so it is not a titratable residue any more.
        let marker = std::env::temp_dir().join(format!("review_m3_{}.marker", std::process::id()));
        let (system, _) = run_without_cys3_sg("1crn_cys3_noSG.pka", 7.4, &marker);
        assert_eq!(system.topology.chains[0].residues[2].name, "CYX");
        assert!(
            system.report.unassigned_titratable.is_empty(),
            "{:?}",
            system.report.unassigned_titratable
        );
        assert_eq!(system.incomplete_counts().unassigned_titratable, 0);
        assert!(system.is_complete(), "{:?}", system.incomplete_counts());
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn review_m3_neighbour_rename_carries_its_final_name_at_ph_11() {
        // At pH 11 PROPKA's pKa 9.51 for CYS 40 makes it CYM. Repack then bonds
        // it to the rebuilt SG of CYS 3, so the final name is CYX.
        let marker = std::env::temp_dir().join(format!("review_m3b_{}.marker", std::process::id()));
        let (system, _) = run_without_cys3_sg("1crn_cys3_noSG.pka", 11.0, &marker);
        let renames = &system.report.protonation_renames;
        assert!(
            renames.contains(&("A".to_string(), 40, ' ', "CYX".to_string())),
            "{renames:?}"
        );
        let name_40 = &system.topology.chains[0]
            .residues
            .iter()
            .find(|r| r.res_id == 40)
            .unwrap()
            .name;
        assert_eq!(name_40, "CYX");
    }

    #[test]
    #[cfg(feature = "protonation")]
    fn review_m6_non_finite_ph_leaves_the_topology_unchanged() {
        // The disulfide step renames CYS 3 and CYS 40 to CYX before the protonation
        // step. A NaN pH must be refused before any of that changes the structure.
        let mut topology = crambin();
        let before = format!("{topology:?}");
        let config = SystemPrepConfig {
            ph: f32::NAN,
            ..Default::default()
        };
        assert!(run(&mut topology, config).is_err());
        assert_eq!(format!("{topology:?}"), before);
    }
}
