use proxide_core::processing::residues::{rebuild_topology, ResidueClassificationConfig};
use proxide_core::structure::{AtomRecord, RawAtomData};
use proxide_geometry::geometry::topology::infer_bonds;
use proxide_io::formats::pdb::parse_pdb_file;
use proxide_rs::geometry::hydrogens::{add_hydrogens, init_fragment_library};
use proxide_rs::processing::residues::ProcessedStructure;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("proxide_rs is two levels below the workspace root")
        .to_path_buf()
}

fn assert_residues_contiguous(structure: &ProcessedStructure) {
    let mut seen_residues: HashSet<(&str, i32, char)> = HashSet::new();
    let mut prev_key: Option<(&str, i32, char)> = None;
    for i in 0..structure.raw_atoms.num_atoms {
        let key = (
            structure.raw_atoms.chain_ids[i].as_str(),
            structure.raw_atoms.res_ids[i],
            structure.raw_atoms.insertion_codes[i],
        );
        if prev_key != Some(key) {
            assert!(
                seen_residues.insert(key),
                "residue {:?} is non-contiguous at atom {}",
                key,
                i
            );
            prev_key = Some(key);
        }
    }

    for res in &structure.residue_info {
        assert!(res.start_atom + res.num_atoms <= structure.raw_atoms.num_atoms);
        for idx in res.start_atom..(res.start_atom + res.num_atoms) {
            assert_eq!(structure.raw_atoms.chain_ids[idx], res.chain_id);
            assert_eq!(structure.raw_atoms.res_ids[idx], res.res_id);
            assert_eq!(structure.raw_atoms.insertion_codes[idx], res.insertion_code);
        }
    }
}

#[test]
fn test_add_hydrogens_basic() {
    init_fragment_library();

    // Construct a minimal RawAtomData
    let mut raw_atoms = RawAtomData::new();
    raw_atoms.add_atom(AtomRecord {
        serial: 1,
        atom_name: "CA".to_string(),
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
        element: "C".to_string(),
        charge: None,
        radius: None,
        is_hetatm: false,
    });

    let mut structure = ProcessedStructure::from_raw(raw_atoms).unwrap();

    let mut bonds = Vec::new();

    let result = add_hydrogens(&mut structure, &mut bonds);
    assert!(result.is_ok());
    // Should add hydrogens if fragment exists
}

#[test]
fn test_icode_ligand_add_hydrogens_keeps_52_52a_52b_contiguous() {
    init_fragment_library();
    let path = workspace_root().join("tests/data/icode_ligand.pdb");
    let (raw, _) = parse_pdb_file(&path).expect("parse icode_ligand.pdb");
    let config = ResidueClassificationConfig::default();
    let mut structure = ProcessedStructure::from_raw_with_config(raw, config).unwrap();
    let coords = structure.extract_all_coords();
    let mut bonds = infer_bonds(&coords, &structure.raw_atoms.elements, 1.3);

    let added = add_hydrogens(&mut structure, &mut bonds).expect("add_hydrogens");
    assert!(added > 0, "expected hydrogens to be added");

    let (rebuilt, _rebuilt_bonds) = rebuild_topology(structure, bonds, config).unwrap();
    assert_residues_contiguous(&rebuilt);

    // Verify 52, 52A, 52B in chain A are in order and each received hydrogens inside its slice.
    let res52: Vec<_> = rebuilt
        .residue_info
        .iter()
        .filter(|r| r.chain_id == "A" && r.res_id == 52)
        .collect();
    assert_eq!(res52.len(), 3);
    assert_eq!(
        res52
            .iter()
            .map(|r| (r.res_name.as_str(), r.insertion_code))
            .collect::<Vec<_>>(),
        vec![("GLY", ' '), ("SER", 'A'), ("THR", 'B')]
    );
    for r in res52 {
        let h_count = (r.start_atom..(r.start_atom + r.num_atoms))
            .filter(|&i| rebuilt.raw_atoms.elements[i] == "H")
            .count();
        assert!(
            h_count > 0,
            "expected added hydrogens in residue 52{} ({})",
            r.insertion_code,
            r.res_name
        );
    }
}

#[test]
fn test_non_icode_add_hydrogens_rebuild_topology_unchanged() {
    init_fragment_library();
    let path = workspace_root().join("tests/data/5awl.pdb");
    let (raw, _) = parse_pdb_file(&path).expect("parse 5awl.pdb");
    let config = ResidueClassificationConfig::default();
    let mut structure = ProcessedStructure::from_raw_with_config(raw, config).unwrap();
    let coords = structure.extract_all_coords();
    let mut bonds = infer_bonds(&coords, &structure.raw_atoms.elements, 1.3);

    let added = add_hydrogens(&mut structure, &mut bonds).expect("add_hydrogens");
    assert!(added > 0);

    let (rebuilt, _rebuilt_bonds) = rebuild_topology(structure, bonds, config).unwrap();
    assert_residues_contiguous(&rebuilt);
    assert!(rebuilt.raw_atoms.insertion_codes.iter().all(|&c| c == ' '));
    // Residues remain sorted by (chain_id, res_id)
    for pair in rebuilt.residue_info.windows(2) {
        assert!(
            (&pair[0].chain_id, pair[0].res_id) <= (&pair[1].chain_id, pair[1].res_id),
            "residues out of order: {:?} vs {:?}",
            (pair[0].chain_id.as_str(), pair[0].res_id),
            (pair[1].chain_id.as_str(), pair[1].res_id)
        );
    }
}
