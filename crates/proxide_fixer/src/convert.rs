//! Exact conversion of a fixer [`Topology`] into a [`ProcessedStructure`].
//!
//! Atom `i` of the result is atom `i` of the topology (chain, residue, atom
//! order). Input that cannot be converted exactly is refused.

use crate::models::{Residue, Topology};
use proxide_core::processing::residues::SOLVENT_RESIDUE_NAMES;
use proxide_core::processing::ProcessedStructure;
use proxide_core::structure::{AtomRecord, RawAtomData};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

/// Why a topology cannot be converted exactly.
#[derive(Error, Debug)]
pub enum ConvertError {
    #[error("topology has no atoms")]
    Empty,

    #[error("atom {atom} of residue {chain}:{res_id}{insertion_code} has a non-finite coordinate")]
    NonFiniteCoordinate {
        chain: String,
        res_id: i32,
        insertion_code: char,
        atom: String,
    },

    #[error("two residues are numbered {chain}:{res_id}{insertion_code}")]
    DuplicateResidue {
        chain: String,
        res_id: i32,
        insertion_code: char,
    },

    #[error("residue {chain}:{res_id}{insertion_code} has two atoms named {atom}")]
    DuplicateAtomName {
        chain: String,
        res_id: i32,
        insertion_code: char,
        atom: String,
    },

    #[error(
        "protein residues of chain {chain} are not in increasing order at \
         {res_id}{insertion_code}"
    )]
    ResidueOrder {
        chain: String,
        res_id: i32,
        insertion_code: char,
    },

    #[error("protein residues of chain {chain} are split across several chain entries")]
    SplitChain { chain: String },

    #[error("structure processing failed: {0}")]
    Structure(String),
}

/// True if the residue is named as water or as an ion.
fn is_water_or_ion(residue: &Residue) -> bool {
    SOLVENT_RESIDUE_NAMES.contains(&residue.name.as_str()) || crate::solvate::is_ion(residue)
}

/// Convert `topology`, keeping atom order.
pub fn to_processed_structure(topology: &Topology) -> Result<ProcessedStructure, ConvertError> {
    let n_atoms = topology
        .chains
        .iter()
        .flat_map(|c| &c.residues)
        .map(|r| r.atoms.len())
        .sum::<usize>();
    if n_atoms == 0 {
        return Err(ConvertError::Empty);
    }

    let mut raw = RawAtomData::with_capacity(n_atoms);
    let mut residue_keys = HashSet::new();
    for chain in &topology.chains {
        for residue in &chain.residues {
            let at = || (chain.id.clone(), residue.res_id, residue.insertion_code);
            if !residue_keys.insert(at()) {
                let (chain, res_id, insertion_code) = at();
                return Err(ConvertError::DuplicateResidue {
                    chain,
                    res_id,
                    insertion_code,
                });
            }
            let water_or_ion = is_water_or_ion(residue);
            let mut names = HashSet::new();
            for atom in &residue.atoms {
                if atom.coords.iter().any(|c| !c.is_finite()) {
                    let (chain, res_id, insertion_code) = at();
                    return Err(ConvertError::NonFiniteCoordinate {
                        chain,
                        res_id,
                        insertion_code,
                        atom: atom.name.clone(),
                    });
                }
                if !names.insert(atom.name.as_str()) {
                    let (chain, res_id, insertion_code) = at();
                    return Err(ConvertError::DuplicateAtomName {
                        chain,
                        res_id,
                        insertion_code,
                        atom: atom.name.clone(),
                    });
                }
                raw.add_atom(AtomRecord {
                    serial: atom.serial,
                    atom_name: atom.name.clone(),
                    alt_loc: atom.alt_loc,
                    res_name: residue.name.clone(),
                    chain_id: chain.id.clone(),
                    res_seq: residue.res_id,
                    i_code: residue.insertion_code,
                    x: atom.coords[0],
                    y: atom.coords[1],
                    z: atom.coords[2],
                    occupancy: atom.occupancy,
                    temp_factor: atom.b_factor,
                    element: atom.element.clone(),
                    charge: None,
                    radius: None,
                    is_hetatm: atom.is_hetatm || water_or_ion,
                });
            }
        }
    }

    let processed = ProcessedStructure::from_raw(raw).map_err(ConvertError::Structure)?;
    check_protein_order(topology, &processed)?;
    Ok(processed)
}

/// The parameterizer takes chain ends from `from_raw`'s sorted residue list, so
/// the protein residues of a chain must sit in one `Chain` entry, in that order.
fn check_protein_order(
    topology: &Topology,
    processed: &ProcessedStructure,
) -> Result<(), ConvertError> {
    let mut atom_idx = 0usize;
    // chain id -> index of the `Chain` entry that holds its protein residues
    let mut protein_entry: HashMap<&str, usize> = HashMap::new();
    for (entry, chain) in topology.chains.iter().enumerate() {
        let mut previous: Option<(i32, char)> = None;
        for residue in &chain.residues {
            let first = atom_idx;
            atom_idx += residue.atoms.len();
            if residue.atoms.is_empty() || processed.molecule_type[first] != 0 {
                continue;
            }
            if *protein_entry.entry(chain.id.as_str()).or_insert(entry) != entry {
                return Err(ConvertError::SplitChain {
                    chain: chain.id.clone(),
                });
            }
            let key = (residue.res_id, residue.insertion_code);
            if previous.is_some_and(|p| key <= p) {
                return Err(ConvertError::ResidueOrder {
                    chain: chain.id.clone(),
                    res_id: residue.res_id,
                    insertion_code: residue.insertion_code,
                });
            }
            previous = Some(key);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Atom, Chain};

    fn atom(name: &str, x: f32) -> Atom {
        Atom {
            name: name.to_string(),
            element: name.chars().take(1).collect(),
            coords: [x, 0.0, 0.0],
            alt_loc: ' ',
            serial: 1,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        }
    }

    fn residue(name: &str, res_id: i32, atoms: &[&str]) -> Residue {
        Residue {
            name: name.to_string(),
            res_id,
            insertion_code: ' ',
            atoms: atoms
                .iter()
                .enumerate()
                .map(|(i, n)| atom(n, res_id as f32 + i as f32 * 0.1))
                .collect(),
        }
    }

    fn topology(chains: Vec<(&str, Vec<Residue>)>) -> Topology {
        Topology {
            chains: chains
                .into_iter()
                .map(|(id, residues)| Chain {
                    id: id.to_string(),
                    residues,
                })
                .collect(),
        }
    }

    fn ala(res_id: i32) -> Residue {
        residue("ALA", res_id, &["N", "CA", "C"])
    }

    fn error_of(t: &Topology) -> ConvertError {
        to_processed_structure(t).expect_err("conversion must fail")
    }

    #[test]
    fn sp_fr2_atom_order_is_kept() {
        // Chain B before chain A: from_raw sorts residues but not atoms.
        let t = topology(vec![("B", vec![ala(1)]), ("A", vec![ala(1), ala(2)])]);
        let processed = to_processed_structure(&t).unwrap();
        let xs: Vec<f32> = t
            .chains
            .iter()
            .flat_map(|c| &c.residues)
            .flat_map(|r| &r.atoms)
            .map(|a| a.coords[0])
            .collect();
        let got: Vec<f32> = processed
            .raw_atoms
            .coords
            .iter()
            .step_by(3)
            .copied()
            .collect();
        assert_eq!(got, xs);
        assert_eq!(processed.raw_atoms.chain_ids[0], "B");
        assert!(processed.raw_atoms.charges.is_none());
        assert!(processed.raw_atoms.radii.is_none());
    }

    #[test]
    fn sp_fr2_empty_topology_errors() {
        assert!(matches!(
            error_of(&topology(vec![("A", vec![])])),
            ConvertError::Empty
        ));
    }

    #[test]
    fn sp_fr2_non_finite_coordinate_errors() {
        let mut t = topology(vec![("A", vec![ala(1)])]);
        t.chains[0].residues[0].atoms[1].coords[2] = f32::NAN;
        assert!(matches!(
            error_of(&t),
            ConvertError::NonFiniteCoordinate { atom, .. } if atom == "CA"
        ));
    }

    #[test]
    fn sp_fr2_duplicate_residue_errors() {
        let t = topology(vec![("A", vec![ala(1), residue("GLY", 1, &["N"])])]);
        assert!(matches!(
            error_of(&t),
            ConvertError::DuplicateResidue { res_id: 1, .. }
        ));
    }

    #[test]
    fn sp_fr2_duplicate_atom_name_errors() {
        let t = topology(vec![("A", vec![residue("ALA", 1, &["N", "CA", "CA"])])]);
        assert!(matches!(
            error_of(&t),
            ConvertError::DuplicateAtomName { atom, .. } if atom == "CA"
        ));
    }

    #[test]
    fn sp_fr2_protein_residue_order_errors() {
        let t = topology(vec![("A", vec![ala(2), ala(1)])]);
        assert!(matches!(
            error_of(&t),
            ConvertError::ResidueOrder { res_id: 1, .. }
        ));
    }

    #[test]
    fn sp_fr2_atom_record_water_is_solvent() {
        // is_hetatm is false on every atom here.
        let t = topology(vec![(
            "A",
            vec![ala(1), residue("HOH", 2, &["O"]), residue("NA", 3, &["NA"])],
        )]);
        let processed = to_processed_structure(&t).unwrap();
        assert_eq!(processed.molecule_type, vec![0, 0, 0, 2, 3]);
        assert_eq!(processed.num_residues, 1);
    }

    #[test]
    fn sp_fr2_split_protein_chain_errors() {
        // A later water-only entry of the same chain id is allowed.
        let ok = topology(vec![
            ("A", vec![ala(1)]),
            ("A", vec![residue("HOH", 9, &["O"])]),
        ]);
        assert!(to_processed_structure(&ok).is_ok());
        let split = topology(vec![("A", vec![ala(1)]), ("A", vec![ala(2)])]);
        assert!(matches!(
            error_of(&split),
            ConvertError::SplitChain { chain } if chain == "A"
        ));
    }
}
