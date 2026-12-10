//! Solvent removal utilities
//!
//! Provides functions to identify and filter solvent molecules (water, ions)
//! from protein structures.

#![allow(dead_code)]

use proxide_core::processing::ProcessedStructure;
use proxide_core::structure::RawAtomData;

/// Common solvent residue names
pub const SOLVENT_RESIDUES: &[&str] = &[
    "HOH", "WAT", "TIP3", "TIP4", "TIP5", "SOL", "DOD", "D2O", "HDO", "SPC", "SPCE",
];

/// Common ion residue names
pub const ION_RESIDUES: &[&str] = &[
    "NA", "CL", "K", "MG", "CA", "ZN", "FE", "CU", "MN", "CO", "NI", "NA+", "CL-", "K+", "MG2+",
    "CA2+", "ZN2+", "FE2+", "FE3+",
];

/// Check if a residue name is a solvent
pub fn is_solvent(res_name: &str) -> bool {
    SOLVENT_RESIDUES.contains(&res_name.trim().to_uppercase().as_str())
}

/// Check if a residue name is an ion
pub fn is_ion(res_name: &str) -> bool {
    let name = res_name.trim().to_uppercase();
    // Check both short (element) and ionized forms
    ION_RESIDUES
        .iter()
        .any(|&ion| ion.to_uppercase() == name || name.len() <= 2 && ion.starts_with(&name))
}

/// Remove solvent atoms from RawAtomData
/// Returns a new RawAtomData with solvent atoms removed.
pub fn remove_solvent(raw: &RawAtomData) -> RawAtomData {
    raw.filter_atoms(|i| !is_solvent(&raw.res_names[i]))
}

/// Remove both solvent and ion atoms from RawAtomData
pub fn remove_solvent_and_ions(raw: &RawAtomData) -> RawAtomData {
    raw.filter_atoms(|i| {
        let res_name = &raw.res_names[i];
        !is_solvent(res_name) && !is_ion(res_name)
    })
}

/// Get solvent atom indices from a ProcessedStructure
pub fn get_solvent_indices(structure: &ProcessedStructure) -> &[usize] {
    &structure.solvent_atoms
}

/// Get ion atom indices from a ProcessedStructure
pub fn get_ion_indices(structure: &ProcessedStructure) -> &[usize] {
    &structure.ion_atoms
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::structure::AtomRecord;

    #[test]
    fn test_is_solvent() {
        assert!(is_solvent("HOH"));
        assert!(is_solvent("WAT"));
        assert!(is_solvent("TIP3"));
        assert!(is_solvent("hoh")); // Case insensitive
        assert!(!is_solvent("ALA"));
        assert!(!is_solvent("GLY"));
    }

    #[test]
    fn test_is_ion() {
        assert!(is_ion("NA"));
        assert!(is_ion("CL"));
        assert!(is_ion("ZN"));
        assert!(is_ion("na")); // Case insensitive
        assert!(!is_ion("ALA"));
    }

    #[test]
    fn test_remove_solvent() {
        let mut raw = RawAtomData::new();

        // Add protein atom
        raw.add_atom(AtomRecord {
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

        // Add water atom
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "O".to_string(),
            alt_loc: ' ',
            res_name: "HOH".to_string(),
            chain_id: "A".to_string(),
            res_seq: 100,
            i_code: ' ',
            x: 10.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 30.0,
            element: "O".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });

        let filtered = remove_solvent(&raw);

        assert_eq!(filtered.num_atoms, 1);
        assert_eq!(filtered.res_names[0], "ALA");
        assert_eq!(filtered.ter_before, vec![false]);
    }

    #[test]
    fn test_solvent_and_ion_filters_propagate_ter_before() {
        let mut raw = RawAtomData::new();
        let mk = |serial: i32, name: &str, res_name: &str, res_seq: i32, het: bool| AtomRecord {
            serial,
            atom_name: name.to_string(),
            alt_loc: ' ',
            res_name: res_name.to_string(),
            chain_id: "A".to_string(),
            res_seq,
            i_code: ' ',
            x: serial as f32,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: name.chars().next().unwrap().to_string(),
            charge: Some(0.1 * serial as f32),
            radius: None,
            is_hetatm: het,
        };
        raw.add_atom(mk(1, "CA", "ALA", 1, false));
        raw.add_atom_with_ter(mk(2, "O", "HOH", 100, true), true);
        raw.add_atom(mk(3, "NA", "NA", 101, true));
        raw.add_atom(mk(4, "CA", "GLY", 2, false));

        let no_solv = remove_solvent(&raw);
        assert_eq!(no_solv.res_names, vec!["ALA", "NA", "GLY"]);
        assert_eq!(no_solv.ter_before, vec![false, true, false]);
        assert_eq!(no_solv.charges.as_deref(), Some(&[0.1, 0.3, 0.4][..]));

        let no_solv_ions = remove_solvent_and_ions(&raw);
        assert_eq!(no_solv_ions.res_names, vec!["ALA", "GLY"]);
        assert_eq!(no_solv_ions.ter_before, vec![false, true]);
        assert_eq!(no_solv_ions.charges.as_deref(), Some(&[0.1, 0.4][..]));
    }
}
