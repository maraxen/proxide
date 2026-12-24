//! [`PreparedSystem`]: the final structure with its force-field parameters.
//!
//! A value proxide does not know is `None`, never zero. Bonds come from
//! force-field residue templates, not from interatomic distance.

use crate::convert::{to_processed_structure, ConvertError};
use crate::models::{Residue, Topology};
use crate::pipeline::{SystemPrepError, SystemPrepReport};
use crate::sanitizers::disulfide::DisulfideSanitizer;
use crate::sanitizers::{chain_ends, has_backbone};
use proxide_confind::CHAIN_BREAK_CA_ANGSTROM;
use proxide_core::chem::masses::is_hydrogen;
use proxide_core::forcefield::{Bond as GraphBond, ForceField, Topology as BondGraph};
use proxide_core::processing::ProcessedStructure;
use proxide_physics::physics::md_params::{
    parameterize_structure, terminal_template_name, MDParameters, ParamError, ParamOptions,
};
use proxide_rs::structure::systems::AtomicSystem;
use proxide_units::{KJ_TO_KCAL, NM_TO_ANGSTROM};
use std::collections::{BTreeSet, HashMap, HashSet};
use thiserror::Error;

const PROTEIN: i8 = 0;
const SOLVENT: i8 = 2;
const ION: i8 = 3;

#[derive(Error, Debug)]
pub enum PrepareError {
    #[error(transparent)]
    Convert(#[from] ConvertError),

    #[error("parameterization failed: {0}")]
    Param(#[from] ParamError),

    #[error("force fields with {0} are not supported")]
    UnsupportedForceField(&'static str),
}

/// Parameters of one atom. An atom is known when `charge`, `sigma` and
/// `epsilon` are all `Some`.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomParams {
    /// `None` for an unknown atom.
    pub atom_type: Option<String>,
    /// 0 protein, 1 ligand, 2 solvent, 3 ion.
    pub molecule_type: i8,
    /// Elementary charge units.
    pub charge: Option<f32>,
    /// Nanometres.
    pub sigma: Option<f32>,
    /// kJ/mol.
    pub epsilon: Option<f32>,
}

impl AtomParams {
    pub fn is_known(&self) -> bool {
        self.charge.is_some() && self.sigma.is_some() && self.epsilon.is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondParams {
    pub length: f32,
    pub k: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SystemBond {
    pub atoms: [usize; 2],
    pub params: Option<BondParams>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngleParams {
    pub angle: f32,
    pub k: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SystemAngle {
    pub atoms: [usize; 3],
    pub params: Option<AngleParams>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorsionTerm {
    pub periodicity: f32,
    pub phase: f32,
    pub k: f32,
}

/// A proper or improper dihedral with its own terms, without padding rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemDihedral {
    pub atoms: [usize; 4],
    pub terms: Vec<TorsionTerm>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pair14Params {
    pub charge_prod: f32,
    pub sigma: f32,
    pub epsilon: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pair14 {
    pub atoms: [usize; 2],
    /// `None` when either atom is unknown.
    pub params: Option<Pair14Params>,
}

/// A residue, named for a report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidueRef {
    pub chain: String,
    pub res_id: i32,
    pub insertion_code: char,
    pub name: String,
}

impl ResidueRef {
    pub(crate) fn new(chain: &str, residue: &Residue) -> Self {
        Self {
            chain: chain.to_string(),
            res_id: residue.res_id,
            insertion_code: residue.insertion_code,
            name: residue.name.clone(),
        }
    }
}

/// A template bond that could not be emitted because an end is absent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmittedBond {
    pub residue: ResidueRef,
    pub atom_a: String,
    pub atom_b: String,
}

/// How many gaps of each kind [`PreparedSystem::is_complete`] found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IncompleteCounts {
    pub unknown_atoms: usize,
    pub bonds_without_params: usize,
    pub angles_without_params: usize,
    pub unmatched_proper_dihedrals: usize,
    pub missing_template_atoms: usize,
    pub missing_terminal_templates: usize,
    pub omitted_peptide_bonds: usize,
    pub omitted_template_bonds: usize,
    pub unbonded_atoms: usize,
    pub unpaired_cyx: usize,
    /// Titratable side chains PROPKA gave no pKa row for. See
    /// [`crate::pipeline::SystemPrepReport::unassigned_titratable`].
    pub unassigned_titratable: usize,
}

/// The sum of the charges that are known, and how many atoms have none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChargeSummary {
    /// Elementary charge units. This is the net charge of the system only when
    /// `atoms_without_charge` is zero.
    pub known_charge: f64,
    pub atoms_without_charge: usize,
}

/// The final structure, its force-field parameters and a record of each step.
///
/// Coordinates are in angstrom. Charges, sigma (nm), epsilon (kJ/mol) and
/// bonded values keep the units of `MDParameters`.
#[derive(Debug, Clone)]
pub struct PreparedSystem {
    pub topology: Topology,
    /// One entry per atom, in topology order.
    pub atoms: Vec<AtomParams>,
    pub bonds: Vec<SystemBond>,
    pub angles: Vec<SystemAngle>,
    pub dihedrals: Vec<SystemDihedral>,
    pub impropers: Vec<SystemDihedral>,
    pub unmatched_proper_dihedrals: Vec<[usize; 4]>,
    pub pairs_14: Vec<Pair14>,
    /// Per atom-type pair: (type1, type2, chargeProd, sigma, epsilon).
    pub nonbonded_exceptions: Vec<(String, String, f32, f32, f32)>,
    /// Consecutive protein residues `(upstream, downstream)` with no C-N bond.
    pub omitted_peptide_bonds: Vec<(ResidueRef, ResidueRef)>,
    pub omitted_template_bonds: Vec<OmittedBond>,
    /// Non-ion atoms with no bond.
    pub unbonded_atoms: Vec<usize>,
    /// CYX residues with no disulfide partner.
    pub unpaired_cyx: Vec<ResidueRef>,
    /// `(residue, template atom name)`.
    pub missing_template_atoms: Vec<(ResidueRef, String)>,
    /// Chain-terminal residues whose terminal template is absent.
    pub missing_terminal_templates: Vec<ResidueRef>,
    pub report: SystemPrepReport,
}

impl PreparedSystem {
    pub fn charge_summary(&self) -> ChargeSummary {
        ChargeSummary {
            known_charge: self
                .atoms
                .iter()
                .filter_map(|a| a.charge)
                .map(f64::from)
                .sum(),
            atoms_without_charge: self.atoms.iter().filter(|a| a.charge.is_none()).count(),
        }
    }

    pub fn incomplete_counts(&self) -> IncompleteCounts {
        IncompleteCounts {
            unknown_atoms: self.atoms.iter().filter(|a| !a.is_known()).count(),
            bonds_without_params: self.bonds.iter().filter(|b| b.params.is_none()).count(),
            angles_without_params: self.angles.iter().filter(|a| a.params.is_none()).count(),
            unmatched_proper_dihedrals: self.unmatched_proper_dihedrals.len(),
            missing_template_atoms: self.missing_template_atoms.len(),
            missing_terminal_templates: self.missing_terminal_templates.len(),
            omitted_peptide_bonds: self.omitted_peptide_bonds.len(),
            omitted_template_bonds: self.omitted_template_bonds.len(),
            unbonded_atoms: self.unbonded_atoms.len(),
            unpaired_cyx: self.unpaired_cyx.len(),
            unassigned_titratable: self.report.unassigned_titratable.len(),
        }
    }

    /// True if nothing is missing from atoms, bonds, angles, proper dihedrals
    /// or template atoms. This does not certify impropers or coordinates.
    pub fn is_complete(&self) -> bool {
        self.incomplete_counts() == IncompleteCounts::default()
    }

    /// The system as an [`AtomicSystem`], only when [`Self::is_complete`].
    ///
    /// Coordinates are in angstrom and charges in elementary charge units. Sigma
    /// is converted from nm to angstrom and epsilon from kJ/mol to kcal/mol.
    /// Radii are absent: a force field with GBSA entries is rejected earlier.
    /// Bonded force constants are not carried, only the atom indices.
    ///
    /// # Errors
    ///
    /// [`SystemPrepError::Incomplete`] when anything is missing.
    pub fn to_atomic_system(&self) -> Result<AtomicSystem, SystemPrepError> {
        let incomplete = || SystemPrepError::Incomplete {
            counts: self.incomplete_counts(),
        };
        if !self.is_complete() {
            return Err(incomplete());
        }
        let mut charges = Vec::with_capacity(self.atoms.len());
        let mut sigmas = Vec::with_capacity(self.atoms.len());
        let mut epsilons = Vec::with_capacity(self.atoms.len());
        for atom in &self.atoms {
            let (Some(charge), Some(sigma), Some(epsilon)) =
                (atom.charge, atom.sigma, atom.epsilon)
            else {
                return Err(incomplete());
            };
            charges.push(charge);
            sigmas.push(sigma * NM_TO_ANGSTROM);
            epsilons.push(epsilon * KJ_TO_KCAL);
        }

        let mut system = self.topology.to_atomic_system();
        system.bonds = Some(self.bonds.iter().map(|b| b.atoms).collect());
        system.angles = Some(self.angles.iter().map(|a| a.atoms).collect());
        system.proper_dihedrals = Some(self.dihedrals.iter().map(|d| d.atoms).collect());
        system.impropers = Some(self.impropers.iter().map(|d| d.atoms).collect());
        system.charges = Some(charges);
        system.sigmas = Some(sigmas);
        system.epsilons = Some(epsilons);
        Ok(system)
    }
}

/// Force fields this module cannot carry exactly.
pub(crate) fn check_force_field(ff: &ForceField) -> Result<(), PrepareError> {
    if ff.cmap_data.is_some() {
        return Err(PrepareError::UnsupportedForceField("CMAP torsions"));
    }
    if !ff.gbsa_obc_params.is_empty() {
        return Err(PrepareError::UnsupportedForceField("GBSA entries"));
    }
    Ok(())
}

/// Bonds built from templates, with everything that could not be bonded.
struct TemplateBonds {
    bonds: Vec<GraphBond>,
    omitted_peptide_bonds: Vec<(ResidueRef, ResidueRef)>,
    omitted_template_bonds: Vec<OmittedBond>,
    unbonded_atoms: Vec<usize>,
    unpaired_cyx: Vec<ResidueRef>,
}

struct Placed<'a> {
    chain_idx: usize,
    res_idx: usize,
    chain: &'a str,
    residue: &'a Residue,
    start: usize,
    molecule_type: i8,
}

impl Placed<'_> {
    fn atom(&self, name: &str) -> Option<usize> {
        self.residue
            .atoms
            .iter()
            .position(|a| a.name == name)
            .map(|i| self.start + i)
    }

    fn reference(&self) -> ResidueRef {
        ResidueRef::new(self.chain, self.residue)
    }
}

fn template_bonds(
    topology: &Topology,
    processed: &ProcessedStructure,
    ff: &ForceField,
    auto_terminal_caps: bool,
) -> TemplateBonds {
    let mut placed = Vec::new();
    let mut start = 0usize;
    for (chain_idx, chain) in topology.chains.iter().enumerate() {
        for (res_idx, residue) in chain.residues.iter().enumerate() {
            if !residue.atoms.is_empty() {
                placed.push(Placed {
                    chain_idx,
                    res_idx,
                    chain: &chain.id,
                    residue,
                    start,
                    molecule_type: processed.molecule_type[start],
                });
            }
            start += residue.atoms.len();
        }
    }

    let mut bonds = BTreeSet::new();
    let mut bond = |i: usize, j: usize| {
        bonds.insert((i.min(j), i.max(j)));
    };
    let mut omitted_template_bonds = Vec::new();
    let ends: Vec<Option<(usize, usize)>> = topology
        .chains
        .iter()
        .map(|c| chain_ends(&c.residues))
        .collect();

    // Within a residue.
    for p in &placed {
        match p.molecule_type {
            SOLVENT => {
                let of_element = |hydrogen: bool| -> Vec<usize> {
                    p.residue
                        .atoms
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| {
                            if hydrogen {
                                is_hydrogen(&a.element)
                            } else {
                                a.element.eq_ignore_ascii_case("O")
                            }
                        })
                        .map(|(i, _)| p.start + i)
                        .collect()
                };
                if let ([o], [h1, h2]) = (&of_element(false)[..], &of_element(true)[..]) {
                    bond(*o, *h1);
                    bond(*o, *h2);
                }
            }
            ION => {}
            _ => {
                let name = match ends[p.chain_idx] {
                    Some((first, last))
                        if auto_terminal_caps
                            && p.molecule_type == PROTEIN
                            && has_backbone(p.residue) =>
                    {
                        terminal_template_name(
                            &p.residue.name,
                            p.res_idx == first,
                            p.res_idx == last,
                            ff,
                        )
                    }
                    _ => p.residue.name.clone(),
                };
                let Some(template) = ff
                    .get_residue(&name)
                    .or_else(|| ff.get_residue(&p.residue.name))
                else {
                    continue;
                };
                for (a, b) in &template.bonds {
                    match (p.atom(a), p.atom(b)) {
                        (Some(i), Some(j)) => bond(i, j),
                        _ => omitted_template_bonds.push(OmittedBond {
                            residue: p.reference(),
                            atom_a: a.clone(),
                            atom_b: b.clone(),
                        }),
                    }
                }
            }
        }
    }

    // Peptide bonds between consecutive protein residues of one chain.
    let coords = |i: usize| -> [f64; 3] {
        let c = &processed.raw_atoms.coords;
        [c[3 * i] as f64, c[3 * i + 1] as f64, c[3 * i + 2] as f64]
    };
    let mut omitted_peptide_bonds = Vec::new();
    let protein: Vec<&Placed> = placed
        .iter()
        .filter(|p| p.molecule_type == PROTEIN)
        .collect();
    for pair in protein.windows(2) {
        let (up, down) = (pair[0], pair[1]);
        if up.chain_idx != down.chain_idx {
            continue;
        }
        let close = match (up.atom("CA"), down.atom("CA")) {
            (Some(i), Some(j)) => {
                let (a, b) = (coords(i), coords(j));
                let d2: f64 = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum();
                d2.sqrt() <= CHAIN_BREAK_CA_ANGSTROM
            }
            _ => false,
        };
        match (up.atom("C"), down.atom("N")) {
            (Some(c), Some(n)) if close => bond(c, n),
            _ => omitted_peptide_bonds.push((up.reference(), down.reference())),
        }
    }

    // Disulfides. Detection is the sanitizer's own; it only reads.
    let mut copy = topology.clone();
    let mut paired: HashSet<(usize, i32, char)> = HashSet::new();
    let by_key: HashMap<(usize, i32, char), &Placed> = protein
        .iter()
        .map(|p| {
            (
                (p.chain_idx, p.residue.res_id, p.residue.insertion_code),
                *p,
            )
        })
        .collect();
    for pair in DisulfideSanitizer::new(&mut copy).detect() {
        let a = (pair.chain_idx_a, pair.res_a, pair.ins_a);
        let b = (pair.chain_idx_b, pair.res_b, pair.ins_b);
        let (Some(pa), Some(pb)) = (by_key.get(&a), by_key.get(&b)) else {
            continue;
        };
        if pa.residue.name != "CYX" || pb.residue.name != "CYX" {
            continue;
        }
        if let (Some(i), Some(j)) = (pa.atom("SG"), pb.atom("SG")) {
            bond(i, j);
            paired.insert(a);
            paired.insert(b);
        }
    }
    let unpaired_cyx = protein
        .iter()
        .filter(|p| {
            p.residue.name == "CYX"
                && !paired.contains(&(p.chain_idx, p.residue.res_id, p.residue.insertion_code))
        })
        .map(|p| p.reference())
        .collect();

    let bonded: HashSet<usize> = bonds.iter().flat_map(|&(i, j)| [i, j]).collect();
    let unbonded_atoms = (0..processed.raw_atoms.num_atoms)
        .filter(|&i| processed.molecule_type[i] != ION && !bonded.contains(&i))
        .collect();

    TemplateBonds {
        bonds: bonds
            .into_iter()
            .map(|(i, j)| GraphBond::new(i, j))
            .collect(),
        omitted_peptide_bonds,
        omitted_template_bonds,
        unbonded_atoms,
        unpaired_cyx,
    }
}

fn torsions(quads: &[[usize; 4]], rows: &[[f32; 3]], rows_per_quad: usize) -> Vec<SystemDihedral> {
    quads
        .iter()
        .enumerate()
        .map(|(n, &atoms)| SystemDihedral {
            atoms,
            terms: rows[n * rows_per_quad..(n + 1) * rows_per_quad]
                .iter()
                // Padding rows have k = 0; collected terms never do.
                .filter(|row| row[2] != 0.0)
                .map(|row| TorsionTerm {
                    periodicity: row[0],
                    phase: row[1],
                    k: row[2],
                })
                .collect(),
        })
        .collect()
}

fn atom_params(params: &MDParameters, molecule_type: &[i8]) -> Vec<AtomParams> {
    let unparameterized: HashSet<usize> = params.unparameterized_atoms.iter().copied().collect();
    let no_charge: HashSet<usize> = params.missing_charge_atoms.iter().copied().collect();
    let no_nonbonded: HashSet<usize> = params.missing_nonbonded_atoms.iter().copied().collect();
    molecule_type
        .iter()
        .enumerate()
        .map(|(i, &molecule_type)| {
            let matched = !unparameterized.contains(&i);
            let charge = (matched && !no_charge.contains(&i)).then(|| params.charges[i]);
            let lj = matched && !no_nonbonded.contains(&i);
            let sigma = lj.then(|| params.sigmas[i]);
            let epsilon = lj.then(|| params.epsilons[i]);
            let known = charge.is_some() && lj;
            AtomParams {
                atom_type: known.then(|| params.atom_types[i].clone()),
                molecule_type,
                charge,
                sigma,
                epsilon,
            }
        })
        .collect()
}

/// Convert, bond and parameterize the final structure.
pub(crate) fn prepare(
    topology: &Topology,
    ff: &ForceField,
    options: &ParamOptions,
    mut report: SystemPrepReport,
) -> Result<PreparedSystem, PrepareError> {
    check_force_field(ff)?;
    let processed = to_processed_structure(topology)?;
    let built = template_bonds(topology, &processed, ff, options.auto_terminal_caps);

    let mut graph = BondGraph::new(built.bonds, &processed.raw_atoms.elements);
    // These come out in hash order.
    graph.angles.sort_by_key(|a| (a.i, a.j, a.k));
    graph.proper_dihedrals.sort_by_key(|d| (d.i, d.j, d.k, d.l));
    graph
        .improper_dihedrals
        .sort_by_key(|d| (d.i, d.j, d.k, d.l));

    let params = parameterize_structure(&processed, &graph, ff, options)?;
    let atoms = atom_params(&params, &processed.molecule_type);

    let no_bond: HashSet<usize> = params.missing_bond_params.iter().copied().collect();
    let bonds = params
        .bonds
        .iter()
        .zip(&params.bond_params)
        .enumerate()
        .map(|(n, (&atoms, &[length, k]))| SystemBond {
            atoms,
            params: (!no_bond.contains(&n)).then_some(BondParams { length, k }),
        })
        .collect();
    let no_angle: HashSet<usize> = params.missing_angle_params.iter().copied().collect();
    let angles = params
        .angles
        .iter()
        .zip(&params.angle_params)
        .enumerate()
        .map(|(n, (&atoms, &[angle, k]))| SystemAngle {
            atoms,
            params: (!no_angle.contains(&n)).then_some(AngleParams { angle, k }),
        })
        .collect();
    let pairs_14 = params
        .pairs_14
        .iter()
        .zip(&params.resolved_nonbonded_14_params)
        .map(|(&[i, j], &[charge_prod, sigma, epsilon])| Pair14 {
            atoms: [i, j],
            params: (atoms[i].is_known() && atoms[j].is_known()).then_some(Pair14Params {
                charge_prod,
                sigma,
                epsilon,
            }),
        })
        .collect();

    let flat: Vec<ResidueRef> = {
        let by_key: HashMap<(&str, i32, char), &Residue> = topology
            .chains
            .iter()
            .flat_map(|c| {
                c.residues
                    .iter()
                    .map(move |r| ((c.id.as_str(), r.res_id, r.insertion_code), r))
            })
            .collect();
        processed
            .residue_info
            .iter()
            .map(|info| {
                let key = (info.chain_id.as_str(), info.res_id, info.insertion_code);
                ResidueRef::new(&info.chain_id, by_key[&key])
            })
            .collect()
    };

    report.omitted_peptide_bonds = built.omitted_peptide_bonds.clone();

    Ok(PreparedSystem {
        topology: topology.clone(),
        bonds,
        angles,
        dihedrals: torsions(
            &params.dihedrals,
            &params.dihedral_params,
            params.max_proper_terms,
        ),
        impropers: torsions(
            &params.impropers,
            &params.improper_params,
            params.max_improper_terms,
        ),
        unmatched_proper_dihedrals: params.unmatched_proper_dihedrals,
        pairs_14,
        nonbonded_exceptions: params.nonbonded_exceptions,
        atoms,
        omitted_peptide_bonds: built.omitted_peptide_bonds,
        omitted_template_bonds: built.omitted_template_bonds,
        unbonded_atoms: built.unbonded_atoms,
        unpaired_cyx: built.unpaired_cyx,
        missing_template_atoms: params
            .missing_template_atoms
            .into_iter()
            .map(|(res, atom)| (flat[res].clone(), atom))
            .collect(),
        missing_terminal_templates: params
            .missing_terminal_templates
            .into_iter()
            .map(|res| flat[res].clone())
            .collect(),
        report,
    })
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::models::{Atom, Chain};
    use proxide_core::forcefield::parse_forcefield_xml;

    pub(crate) fn ff14sb() -> ForceField {
        parse_forcefield_xml(&format!(
            "{}/../../src/proxide/assets/amber/ff14SB.xml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("ff14SB.xml")
    }

    pub(crate) fn atom(name: &str, element: &str, coords: [f32; 3]) -> Atom {
        Atom {
            name: name.to_string(),
            element: element.to_string(),
            coords,
            alt_loc: ' ',
            serial: 1,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        }
    }

    /// Every atom of `template`, with CA at `(x, 0, 0)`. Bonds come from names,
    /// so the other coordinates only need to be finite.
    pub(crate) fn residue(ff: &ForceField, template: &str, res_id: i32, x: f32) -> Residue {
        let template_atoms = &ff.get_residue(template).expect("template").atoms;
        let name = match template.len() {
            4 => &template[1..],
            _ => template,
        };
        Residue {
            name: name.to_string(),
            res_id,
            insertion_code: ' ',
            atoms: template_atoms
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let offset = if a.name == "CA" {
                        0.0
                    } else {
                        0.1 + 0.05 * i as f32
                    };
                    let element = a.name.chars().take(1).collect::<String>();
                    atom(&a.name, &element, [x + offset, offset, 0.0])
                })
                .collect(),
        }
    }

    pub(crate) fn water(res_id: i32, names: &[&str]) -> Residue {
        Residue {
            name: "HOH".to_string(),
            res_id,
            insertion_code: ' ',
            atoms: names
                .iter()
                .enumerate()
                .map(|(i, n)| atom(n, &n[..1], [40.0 + i as f32, 0.0, 0.0]))
                .collect(),
        }
    }

    pub(crate) fn chain(id: &str, residues: Vec<Residue>) -> Chain {
        Chain {
            id: id.to_string(),
            residues,
        }
    }

    /// NALA-ALA-CALA, fully atomed.
    pub(crate) fn tripeptide(ff: &ForceField) -> Topology {
        Topology {
            chains: vec![chain(
                "A",
                vec![
                    residue(ff, "NALA", 1, 0.0),
                    residue(ff, "ALA", 2, 3.8),
                    residue(ff, "CALA", 3, 7.6),
                ],
            )],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn run(topology: &Topology, ff: &ForceField) -> PreparedSystem {
        prepare(
            topology,
            ff,
            &ParamOptions::default(),
            SystemPrepReport::default(),
        )
        .expect("prepare")
    }

    fn index(system: &PreparedSystem, res_id: i32, name: &str) -> usize {
        let mut i = 0;
        for chain in &system.topology.chains {
            for residue in &chain.residues {
                for atom in &residue.atoms {
                    if residue.res_id == res_id && atom.name == name {
                        return i;
                    }
                    i += 1;
                }
            }
        }
        panic!("no atom {res_id} {name}");
    }

    fn bonded(system: &PreparedSystem, i: usize, j: usize) -> bool {
        system.bonds.iter().any(|b| b.atoms == [i.min(j), i.max(j)])
    }

    #[test]
    fn sp_atomic_units_are_converted() {
        let ff = ff14sb();
        let system = run(&tripeptide(&ff), &ff);
        let atomic = system.to_atomic_system().expect("complete");

        assert_eq!(atomic.num_atoms, system.atoms.len());
        assert_eq!(atomic.atom_mask, vec![1.0; system.atoms.len()]);
        let coords: Vec<f32> = system.topology.chains[0]
            .residues
            .iter()
            .flat_map(|r| &r.atoms)
            .flat_map(|a| a.coords)
            .collect();
        assert_eq!(atomic.coordinates, coords);
        let charges = atomic.charges.expect("charges");
        let sigmas = atomic.sigmas.expect("sigmas");
        let epsilons = atomic.epsilons.expect("epsilons");
        for (i, atom) in system.atoms.iter().enumerate() {
            assert_eq!(Some(charges[i]), atom.charge);
            // 1 nm = 10 angstrom; 1 kcal = 4.184 kJ.
            assert!((sigmas[i] - atom.sigma.unwrap() * 10.0).abs() < 1e-5);
            assert!((epsilons[i] - atom.epsilon.unwrap() / 4.184).abs() < 1e-6);
        }
        assert_eq!(atomic.bonds.expect("bonds").len(), system.bonds.len());
        assert_eq!(atomic.angles.expect("angles").len(), system.angles.len());
        assert_eq!(
            atomic.proper_dihedrals.expect("dihedrals").len(),
            system.dihedrals.len()
        );
        assert_eq!(
            atomic.impropers.expect("impropers").len(),
            system.impropers.len()
        );
        assert!(atomic.radii.is_none());
    }

    #[test]
    fn sp_atomic_incomplete_system_errors() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        topology.chains[0].residues.push(water(9, &["O"]));
        let system = run(&topology, &ff);
        match system.to_atomic_system() {
            Err(SystemPrepError::Incomplete { counts }) => {
                assert_eq!(counts, system.incomplete_counts());
                assert_eq!(counts.unknown_atoms, 1);
            }
            other => panic!("expected Incomplete, got {:?}", other.map(|a| a.num_atoms)),
        }
    }

    #[test]
    fn sp_atomic_omitted_bond_alone_makes_the_system_incomplete() {
        // Every atom is parameterized; only the peptide bond 2-3 is omitted.
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        for atom in &mut topology.chains[0].residues[2].atoms {
            atom.coords[0] += 20.0;
        }
        let system = run(&topology, &ff);
        assert!(system
            .atoms
            .iter()
            .all(|a| { a.charge.is_some() && a.sigma.is_some() && a.epsilon.is_some() }));
        let counts = system.incomplete_counts();
        assert_eq!(counts.omitted_peptide_bonds, 1);
        assert_eq!(counts.unknown_atoms, 0);
        match system.to_atomic_system() {
            Err(SystemPrepError::Incomplete { counts: got }) => assert_eq!(got, counts),
            other => panic!("expected Incomplete, got {:?}", other.map(|a| a.num_atoms)),
        }
    }

    #[test]
    fn sp_atomic_residue_and_chain_indices_are_kept() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let mut second = tripeptide(&ff).chains.remove(0);
        second.id = "B".to_string();
        for atom in second.residues.iter_mut().flat_map(|r| &mut r.atoms) {
            atom.coords[1] += 50.0;
        }
        topology.chains.push(second);
        let system = run(&topology, &ff);
        let atomic = system.to_atomic_system().expect("complete");

        let mut residues = Vec::new();
        let mut chains = Vec::new();
        for (c, chain) in topology.chains.iter().enumerate() {
            for (r, residue) in chain.residues.iter().enumerate() {
                for _ in &residue.atoms {
                    residues.push((c * 3 + r) as i32);
                    chains.push(c as i32);
                }
            }
        }
        assert_eq!(atomic.residue_index, Some(residues));
        assert_eq!(atomic.chain_index, Some(chains));
        assert_eq!(
            atomic.unique_chain_ids,
            Some(vec!["A".to_string(), "B".to_string()])
        );
    }

    #[test]
    fn sp_fr5_template_bonds_and_sorted_terms() {
        let ff = ff14sb();
        let system = run(&tripeptide(&ff), &ff);
        let templates = ["NALA", "ALA", "CALA"];
        let expected: usize = templates
            .iter()
            .map(|t| ff.get_residue(t).unwrap().bonds.len())
            .sum::<usize>()
            + 2;
        assert_eq!(system.bonds.len(), expected);
        assert!(system.omitted_template_bonds.is_empty());
        assert!(system.unbonded_atoms.is_empty());
        assert!(system.angles.windows(2).all(|w| w[0].atoms < w[1].atoms));
        assert!(system.dihedrals.windows(2).all(|w| w[0].atoms < w[1].atoms));
        assert!(system.impropers.windows(2).all(|w| w[0].atoms < w[1].atoms));
        assert!(system.is_complete(), "{:?}", system.incomplete_counts());
    }

    #[test]
    fn sp_fr5_peptide_bond_present_and_absent_across_a_break() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        for atom in &mut topology.chains[0].residues[2].atoms {
            atom.coords[0] += 20.0;
        }
        let system = run(&topology, &ff);
        let c1 = index(&system, 1, "C");
        let n2 = index(&system, 2, "N");
        assert!(bonded(&system, c1, n2));
        let c2 = index(&system, 2, "C");
        let n3 = index(&system, 3, "N");
        assert!(!bonded(&system, c2, n3));
    }

    fn two_cys(ff: &ForceField, name: &str) -> Topology {
        let mut a = residue(ff, name, 1, 0.0);
        let mut b = residue(ff, name, 2, 30.0);
        for (r, x) in [(&mut a, 0.0), (&mut b, 2.0)] {
            let sg = r.atoms.iter_mut().find(|a| a.name == "SG").unwrap();
            sg.coords = [x, 9.0, 0.0];
        }
        Topology {
            chains: vec![chain("A", vec![a]), chain("B", vec![b])],
        }
    }

    #[test]
    fn sp_fr5_disulfide_bond_only_between_two_cyx() {
        let ff = ff14sb();
        for (name, expected) in [("CYX", true), ("CYS", false)] {
            let system = run(&two_cys(&ff, name), &ff);
            let a = index(&system, 1, "SG");
            let b = index(&system, 2, "SG");
            assert_eq!(bonded(&system, a, b), expected, "{name}");
        }
    }

    #[test]
    fn sp_fr5_water_bonds_have_no_params() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        topology.chains[0]
            .residues
            .push(water(9, &["O", "H1", "H2"]));
        let system = run(&topology, &ff);
        let o = index(&system, 9, "O");
        let water_bonds: Vec<&SystemBond> = system
            .bonds
            .iter()
            .filter(|b| b.atoms.contains(&o))
            .collect();
        assert_eq!(water_bonds.len(), 2);
        assert!(water_bonds.iter().all(|b| b.params.is_none()));
        let angle = system.angles.iter().find(|a| a.atoms[1] == o).unwrap();
        assert!(angle.params.is_none());
    }

    #[test]
    fn sp_fr5_unbonded_atom_and_template_bond_are_listed() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        let middle = &mut topology.chains[0].residues[1];
        middle.atoms.retain(|a| a.name != "CB");
        topology.chains[0].residues.push(water(9, &["O"]));
        let system = run(&topology, &ff);
        assert!(system
            .omitted_template_bonds
            .iter()
            .any(|b| b.residue.res_id == 2 && (b.atom_a == "CB" || b.atom_b == "CB")));
        // The three methyl hydrogens lost their parent; the water O has no H.
        for (res_id, name) in [(2, "HB1"), (2, "HB2"), (2, "HB3"), (9, "O")] {
            assert!(system
                .unbonded_atoms
                .contains(&index(&system, res_id, name)));
        }
        assert!(!system.is_complete());
    }

    #[test]
    fn sp_fr5_omitted_peptide_bond_is_listed() {
        let ff = ff14sb();
        let mut topology = tripeptide(&ff);
        for atom in &mut topology.chains[0].residues[2].atoms {
            atom.coords[0] += 20.0;
        }
        let system = run(&topology, &ff);
        let pairs: Vec<(i32, i32)> = system
            .omitted_peptide_bonds
            .iter()
            .map(|(a, b)| (a.res_id, b.res_id))
            .collect();
        assert_eq!(pairs, vec![(2, 3)]);
        assert_eq!(system.report.omitted_peptide_bonds.len(), 1);
        assert!(!system.is_complete());
    }

    #[test]
    fn sp_fr5_unpaired_cyx_is_listed() {
        let ff = ff14sb();
        let topology = Topology {
            chains: vec![chain("A", vec![residue(&ff, "CYX", 1, 0.0)])],
        };
        let system = run(&topology, &ff);
        assert_eq!(system.unpaired_cyx.len(), 1);
        assert_eq!(system.unpaired_cyx[0].res_id, 1);
        assert!(!system.is_complete());
    }
}
