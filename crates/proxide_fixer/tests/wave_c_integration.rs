//! System prep on real structures (spec 261222 sysprep Wave C, FR-10).
//!
//! Every input file is required: a missing one fails the test.

use proxide_core::forcefield::{parse_forcefield_xml, ForceField};
use proxide_fixer::models::Topology;
use proxide_fixer::mutate::MutationRequest;
use proxide_fixer::pipeline::{SystemPrep, SystemPrepConfig};
use proxide_fixer::prepared::PreparedSystem;
use proxide_fixer::solvate::SolvationConfig;
use proxide_rotlib::geometry::{load_charmm_ideals, CharmmIdeals};
use proxide_rotlib::RotamerLibrary;
use std::collections::HashSet;

fn repo_path(relative: &str) -> String {
    format!("{}/../../{relative}", env!("CARGO_MANIFEST_DIR"))
}

fn inputs() -> (ForceField, CharmmIdeals, RotamerLibrary) {
    let ff = parse_forcefield_xml(&repo_path("src/proxide/assets/amber/ff14SB.xml"))
        .expect("ff14SB.xml");
    let ideals = load_charmm_ideals(&repo_path("src/proxide/assets/charmm/charmm36_protein.xml"))
        .expect("charmm36_protein.xml");
    let lib = RotamerLibrary::load_pb_zst(std::path::Path::new(&repo_path(
        "data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst",
    )))
    .expect("committed rotamer library");
    (ff, ideals, lib)
}

fn load(relative: &str) -> Topology {
    let (raw, _) = proxide_io::formats::pdb::parse_pdb_file(repo_path(relative))
        .unwrap_or_else(|e| panic!("{relative}: {e}"));
    Topology::from_raw_atom_data(&raw)
}

fn prepare(topology: &mut Topology, config: SystemPrepConfig) -> PreparedSystem {
    let (ff, ideals, lib) = inputs();
    let system = SystemPrep::new(topology, &ff, &ideals, Some(&lib), config)
        .run()
        .expect("run");
    for chain in &system.topology.chains {
        for residue in &chain.residues {
            let mut names = HashSet::new();
            for atom in &residue.atoms {
                assert!(
                    names.insert(atom.name.as_str()),
                    "duplicate {} in {} {}",
                    atom.name,
                    residue.name,
                    residue.res_id
                );
            }
        }
    }
    system
}

fn residue_names(system: &PreparedSystem, name: &str) -> usize {
    system
        .topology
        .chains
        .iter()
        .flat_map(|c| &c.residues)
        .filter(|r| r.name == name)
        .count()
}

/// Sum of the protein charges; every protein atom must be known.
fn protein_charge(system: &PreparedSystem) -> f32 {
    system
        .atoms
        .iter()
        .filter(|a| a.molecule_type == 0)
        .map(|a| a.charge.expect("every protein atom is known"))
        .sum()
}

#[test]
fn case_one_5awl_mutated_and_solvated() {
    let mut topology = load("tests/data/5awl.pdb");
    let config = SystemPrepConfig {
        mutations: vec![MutationRequest {
            chain_id: "A".to_string(),
            res_id: 6,
            insertion_code: ' ',
            target_aa: "LEU".to_string(),
        }],
        solvate: Some(SolvationConfig {
            keep_crystal_waters: true,
            neutralize: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let system = prepare(&mut topology, config);

    assert_eq!(residue_names(&system, "LEU"), 1);
    assert_eq!(system.report.solvation.as_ref().unwrap().waters_kept, 9);
    assert_eq!(residue_names(&system, "HOH"), 9);
    assert_eq!(residue_names(&system, "NA"), 2);
    // ASP and GLU keep their names (no ASH or GLH).
    assert_eq!(residue_names(&system, "ASP"), 1);
    assert_eq!(residue_names(&system, "GLU"), 1);
    assert!((protein_charge(&system) + 2.0).abs() < 0.01);
    assert!(system
        .atoms
        .iter()
        .filter(|a| a.molecule_type == 0)
        .all(|a| a.is_known()));
    // Two ions and nine O-only waters.
    let non_protein: Vec<_> = system
        .atoms
        .iter()
        .filter(|a| a.molecule_type != 0)
        .collect();
    assert_eq!(non_protein.len(), 11);
    assert!(non_protein
        .iter()
        .all(|a| !a.is_known() && a.charge.is_none() && a.sigma.is_none() && a.epsilon.is_none()));
    assert!(!system.is_complete());
}

#[test]
fn case_three_1crn_is_complete() {
    let mut topology = load("crates/proxide-io/tests/data/1CRN.pdb");
    let config = SystemPrepConfig {
        solvate: None,
        ..Default::default()
    };
    let system = prepare(&mut topology, config);

    assert!(system.bonds.iter().all(|b| b.params.is_some()));
    assert!(system.angles.iter().all(|a| a.params.is_some()));
    assert_eq!(system.unmatched_proper_dihedrals, Vec::<[usize; 4]>::new());
    assert_eq!(system.missing_template_atoms, vec![]);
    assert_eq!(system.omitted_template_bonds, vec![]);
    assert_eq!(system.omitted_peptide_bonds, vec![]);
    assert_eq!(system.missing_terminal_templates, vec![]);
    assert!(system.is_complete(), "{:?}", system.incomplete_counts());

    let names: Vec<&str> = system
        .topology
        .chains
        .iter()
        .flat_map(|c| &c.residues)
        .flat_map(|r| r.atoms.iter().map(|a| a.name.as_str()))
        .collect();
    let disulfides = system
        .bonds
        .iter()
        .filter(|b| names[b.atoms[0]] == "SG" && names[b.atoms[1]] == "SG")
        .count();
    assert_eq!(disulfides, 3);
    assert!(protein_charge(&system).abs() < 0.01);

    let atomic = system.to_atomic_system().expect("complete");
    let charges = atomic.charges.expect("charges");
    assert_eq!(charges.len(), system.atoms.len());
    for (charge, atom) in charges.iter().zip(&system.atoms) {
        assert_eq!(Some(*charge), atom.charge);
    }
}

#[test]
fn case_two_1crn_mutated_and_solvated() {
    let mut topology = load("crates/proxide-io/tests/data/1CRN.pdb");
    let config = SystemPrepConfig {
        mutations: vec![MutationRequest {
            chain_id: "A".to_string(),
            res_id: 10,
            insertion_code: ' ',
            target_aa: "ALA".to_string(),
        }],
        solvate: Some(SolvationConfig {
            keep_crystal_waters: true,
            neutralize: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let system = prepare(&mut topology, config);

    let mutated = system
        .topology
        .chains
        .iter()
        .flat_map(|c| &c.residues)
        .find(|r| r.res_id == 10)
        .expect("residue 10");
    assert_eq!(mutated.name, "ALA");

    let names: Vec<&str> = system
        .topology
        .chains
        .iter()
        .flat_map(|c| &c.residues)
        .flat_map(|r| r.atoms.iter().map(|a| a.name.as_str()))
        .collect();
    let disulfides = system
        .bonds
        .iter()
        .filter(|b| names[b.atoms[0]] == "SG" && names[b.atoms[1]] == "SG")
        .count();
    assert_eq!(disulfides, 3);
    assert_eq!(residue_names(&system, "NA"), 1);
    assert!((protein_charge(&system) + 1.0).abs() < 0.01);
    assert!(!system.is_complete());
}
