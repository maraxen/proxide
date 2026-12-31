//! Atom37 coordinate formatter
//!
//! Converts ProcessedStructure into standardized (N_res, 37, 3) coordinate arrays
//! compatible with AlphaFold and ProteinTuple conventions.
//!
//! Unplaced slots are zero-filled: coordinates where `atom_mask == 0` are 0.0 and
//! carry no meaning. Use `atom_mask`, never NaN tests, to find missing atoms.

use super::residue_policy::{
    lookup_alias_for_type, rename_layout_atom, AliasPolicy, ATOM37_ALIASES,
};
use proxide_core::chem::{build_atom_order, build_standard_atom_mask, RESTYPE_1TO3};
use proxide_core::processing::ProcessedStructure;
use proxide_core::spec::OutputSpec;
use std::collections::HashMap;

/// Formatted structure in Atom37 representation
#[derive(Debug)]
pub struct FormattedAtom37 {
    /// (N_res,) file rank of each residue, or None when the structure has no file order.
    pub residue_file_rank: Option<Vec<i32>>,
    /// Source B-factor per slot: flat (N_res * 37); 0.0 where the slot is unplaced (see atom_mask).
    pub b_factors: Vec<f32>,
    /// Source occupancy per slot: flat (N_res * 37); 0.0 where the slot is unplaced.
    pub occupancies: Vec<f32>,
    pub coordinates: Vec<f32>, // Flat (N_res * 37 * 3) - reshaped in Python
    pub atom_mask: Vec<f32>,   // Flat (N_res * 37)
    pub aatype: Vec<i8>,       // (N_res,) residue type indices (0-20)
    pub residue_index: Vec<i32>, // (N_res,) PDB residue numbers
    pub chain_index: Vec<i32>, // (N_res,) chain indices
    pub residue_names: Vec<String>, // (N_res,) as-read residue names
    /// (N_res,) one character per residue; `' '` for a blank insertion code.
    pub insertion_codes: Vec<String>,
    /// `(residue_index, res_name)` for UNK-typed residues whose atoms were still placed by name.
    pub unk_residues: Vec<(usize, String)>,
}

/// Atom37 formatter - converts to standardized (N_res, 37, 3) representation
pub struct Atom37Formatter;

impl Atom37Formatter {
    /// Format a ProcessedStructure into Atom37 representation with this format's
    /// alias policy.
    pub fn format(
        processed: &ProcessedStructure,
        spec: &OutputSpec,
    ) -> Result<FormattedAtom37, String> {
        Self::format_with_policy(processed, spec, ATOM37_ALIASES)
    }

    /// Format a ProcessedStructure into Atom37 representation, applying the
    /// `policy` aliases (layout residue and atom renames) to the residues it names.
    pub fn format_with_policy(
        processed: &ProcessedStructure,
        _spec: &OutputSpec,
        policy: AliasPolicy,
    ) -> Result<FormattedAtom37, String> {
        let num_residues = processed.num_residues;
        let atom_order = build_atom_order();
        let standard_mask = build_standard_atom_mask();

        log::debug!("Formatting Atom37 for {} residues", num_residues);

        // Pre-allocate output arrays
        let mut coordinates = vec![0.0f32; num_residues * 37 * 3];
        let mut atom_mask = vec![0.0f32; num_residues * 37];
        let mut aatype = vec![0i8; num_residues];
        let mut residue_index = vec![0i32; num_residues];
        let mut chain_index = vec![0i32; num_residues];
        let mut residue_names: Vec<String> = Vec::with_capacity(num_residues);
        let mut insertion_codes: Vec<String> = Vec::with_capacity(num_residues);
        let mut b_factors = vec![0.0f32; num_residues * 37];
        let mut occupancies = vec![0.0f32; num_residues * 37];
        let mut unk_residues: Vec<(usize, String)> = Vec::new();

        // Process each residue
        for (res_idx, res_info) in processed.residue_info.iter().enumerate() {
            // Set residue metadata
            aatype[res_idx] = res_info.res_type as i8;
            residue_names.push(res_info.res_name.clone());
            insertion_codes.push(res_info.insertion_code.to_string());
            residue_index[res_idx] = res_info.res_id;

            if res_info.num_atoms > 0 && res_info.res_type >= RESTYPE_1TO3.len() {
                unk_residues.push((res_idx, res_info.res_name.clone()));
            }

            // Map chain to index
            chain_index[res_idx] = *processed
                .chain_indices
                .get(&res_info.chain_id)
                .unwrap_or(&0) as i32;

            // Build atom name -> local index mapping for this residue
            let atom_renames: &[(&str, &str)] =
                lookup_alias_for_type(policy, &res_info.res_name, res_info.res_type)
                    .map_or(&[], |alias| alias.renames);
            let mut residue_atoms: HashMap<String, usize> = HashMap::new();
            let start = res_info.start_atom;
            let end = start + res_info.num_atoms;

            for local_idx in 0..(end - start) {
                let global_idx = start + local_idx;
                let atom_name =
                    rename_layout_atom(&processed.raw_atoms.atom_names[global_idx], atom_renames);
                residue_atoms.insert(atom_name, global_idx);
            }

            // Fill in atom37 positions
            for (atom_name, &atom_type_idx) in atom_order.iter() {
                let coord_base = (res_idx * 37 + atom_type_idx) * 3;
                let mask_idx = res_idx * 37 + atom_type_idx;

                // Check if this atom type is expected for this residue type
                let is_expected = if res_info.res_type < standard_mask.len() {
                    standard_mask[res_info.res_type][atom_type_idx] == 1
                } else {
                    false // Unknown residue type
                };

                if let Some(&global_idx) = residue_atoms.get(atom_name) {
                    // Atom is present - copy coordinates
                    coordinates[coord_base] = processed.raw_atoms.coords[global_idx * 3];
                    coordinates[coord_base + 1] = processed.raw_atoms.coords[global_idx * 3 + 1];
                    coordinates[coord_base + 2] = processed.raw_atoms.coords[global_idx * 3 + 2];
                    atom_mask[mask_idx] = 1.0;
                    b_factors[mask_idx] = processed.raw_atoms.b_factors[global_idx];
                    occupancies[mask_idx] = processed.raw_atoms.occupancy[global_idx];
                } else if is_expected {
                    // Expected atom is missing - log warning
                    log::warn!(
                        "Missing expected atom {} in residue {} {} (chain {})",
                        atom_name,
                        res_info.res_name,
                        res_info.res_id,
                        res_info.chain_id
                    );
                    // Coordinates already initialized to 0.0, mask already 0.0
                } else {
                    // Atom not expected for this residue type - leave as zeros
                    // No warning needed
                }
            }
        }

        if !unk_residues.is_empty() {
            let (count, summary) = super::format_residue_summary(&unk_residues);
            log::debug!(
                "Atom37: {} residues typed as UNK (atoms still placed by name): {}",
                count,
                summary
            );
        }

        let residue_file_rank = proxide_core::processing::residues::residue_file_ranks(processed)?;
        Ok(FormattedAtom37 {
            residue_file_rank,
            coordinates,
            atom_mask,
            aatype,
            residue_index,
            chain_index,
            residue_names,
            insertion_codes,
            b_factors,
            occupancies,
            unk_residues,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::chem::UNK_RESTYPE_INDEX;
    use proxide_core::spec::OutputSpec;
    use proxide_core::structure::{AtomRecord, RawAtomData};

    fn create_test_spec() -> OutputSpec {
        OutputSpec::default()
    }

    #[test]
    fn test_atom37_single_residue_ala() {
        // Create minimal ALA residue with N, CA, C, CB, O
        let mut raw = RawAtomData::with_capacity(5);

        let atoms = [
            ("N", 0.0, 0.0, 0.0),
            ("CA", 1.0, 0.0, 0.0),
            ("C", 2.0, 0.0, 0.0),
            ("CB", 1.0, 1.0, 0.0),
            ("O", 3.0, 0.0, 0.0),
        ];

        for (i, (name, x, y, z)) in atoms.iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: i as i32 + 1,
                atom_name: name.to_string(),
                alt_loc: ' ',
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                i_code: ' ',
                x: *x,
                y: *y,
                z: *z,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: "C".to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }

        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let spec = create_test_spec();
        let formatted = Atom37Formatter::format(&processed, &spec).unwrap();

        // Verify dimensions
        assert_eq!(formatted.coordinates.len(), 37 * 3);
        assert_eq!(formatted.atom_mask.len(), 37);
        assert_eq!(formatted.aatype.len(), 1);

        // Check aatype (ALA = 0)
        assert_eq!(formatted.aatype[0], 0);
        assert!(formatted.unk_residues.is_empty());

        // Check that N, CA, C, CB, O are present
        let atom_order = build_atom_order();
        for atom_name in &["N", "CA", "C", "CB", "O"] {
            let idx = atom_order[*atom_name];
            assert_eq!(
                formatted.atom_mask[idx], 1.0,
                "Atom {} should be present",
                atom_name
            );
        }

        // Check coordinates for CA (index 1)
        let ca_idx = atom_order["CA"];
        assert_eq!(formatted.coordinates[ca_idx * 3], 1.0);
        assert_eq!(formatted.coordinates[ca_idx * 3 + 1], 0.0);
        assert_eq!(formatted.coordinates[ca_idx * 3 + 2], 0.0);
    }

    #[test]
    fn test_atom37_missing_atoms() {
        // GLY with only backbone (no CB)
        let mut raw = RawAtomData::with_capacity(4);

        let atoms = [
            ("N", 0.0, 0.0, 0.0),
            ("CA", 1.0, 0.0, 0.0),
            ("C", 2.0, 0.0, 0.0),
            ("O", 3.0, 0.0, 0.0),
        ];

        for (i, (name, x, y, z)) in atoms.iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: i as i32 + 1,
                atom_name: name.to_string(),
                alt_loc: ' ',
                res_name: "GLY".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                i_code: ' ',
                x: *x,
                y: *y,
                z: *z,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: "C".to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }

        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let spec = create_test_spec();
        let formatted = Atom37Formatter::format(&processed, &spec).unwrap();

        // GLY should not have CB - check mask
        let atom_order = build_atom_order();
        let cb_idx = atom_order["CB"];
        assert_eq!(formatted.atom_mask[cb_idx], 0.0, "GLY should not have CB");

        // Coordinates for missing atoms should be zero
        assert_eq!(formatted.coordinates[cb_idx * 3], 0.0);
        assert_eq!(formatted.coordinates[cb_idx * 3 + 1], 0.0);
        assert_eq!(formatted.coordinates[cb_idx * 3 + 2], 0.0);
    }

    #[test]
    fn test_atom37_multi_chain() {
        let mut raw = RawAtomData::with_capacity(2);

        // Chain A, residue 1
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

        // Chain B, residue 1
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "GLY".to_string(),
            chain_id: "B".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 10.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });

        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let spec = create_test_spec();
        let formatted = Atom37Formatter::format(&processed, &spec).unwrap();

        // Should have 2 residues
        assert_eq!(formatted.aatype.len(), 2);

        // Check chain indices are different
        assert_ne!(formatted.chain_index[0], formatted.chain_index[1]);

        // Check residue types
        assert_eq!(formatted.aatype[0], 0); // ALA
        assert_eq!(formatted.aatype[1], 7); // GLY
    }

    #[test]
    fn test_atom37_unknown_residue() {
        let mut raw = RawAtomData::with_capacity(1);

        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "UNK".to_string(),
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

        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let spec = create_test_spec();
        let formatted = Atom37Formatter::format(&processed, &spec).unwrap();

        // Unknown residue should have type 20
        assert_eq!(formatted.aatype[0], UNK_RESTYPE_INDEX as i8);
        assert_eq!(formatted.unk_residues, vec![(0, "UNK".to_string())]);

        // CA should still be present
        let atom_order = build_atom_order();
        let ca_idx = atom_order["CA"];
        assert_eq!(formatted.atom_mask[ca_idx], 1.0);
    }

    #[test]
    fn test_atom37_custom_unk_residue_reports_name_and_places_atoms() {
        let mut raw = RawAtomData::with_capacity(2);
        for (i, (name, elem, x)) in [("N", "N", 0.0), ("CA", "C", 1.5)].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: i as i32 + 1,
                atom_name: (*name).to_string(),
                alt_loc: ' ',
                res_name: "XYZ".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                i_code: ' ',
                x: *x,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: (*elem).to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }
        let processed = ProcessedStructure::from_raw(raw).unwrap();
        let formatted = Atom37Formatter::format(&processed, &create_test_spec()).unwrap();
        assert_eq!(formatted.aatype[0], UNK_RESTYPE_INDEX as i8);
        assert_eq!(formatted.unk_residues, vec![(0, "XYZ".to_string())]);
        let atom_order = build_atom_order();
        assert_eq!(formatted.atom_mask[atom_order["N"]], 1.0);
        assert_eq!(formatted.atom_mask[atom_order["CA"]], 1.0);
    }

    #[test]
    fn icode_ligand_insertion_codes_per_residue_match_the_file() {
        use crate::formatters::icode_fixture::{
            expected_protein_residues, load_processed, read_file_atoms,
        };

        let processed = load_processed();
        let formatted = Atom37Formatter::format(&processed, &create_test_spec()).unwrap();
        let expected = expected_protein_residues(&read_file_atoms());

        let codes: Vec<String> = expected.iter().map(|(_, _, c)| c.to_string()).collect();
        assert_eq!(formatted.insertion_codes, codes);
        let res_seqs: Vec<i32> = expected.iter().map(|(_, n, _)| *n).collect();
        assert_eq!(formatted.residue_index, res_seqs);
        // The brief's literal expectation for T1: 51, 52, 52A, 52B, MSE 53, 54, B1, B2.
        assert_eq!(
            formatted.insertion_codes,
            [" ", " ", "A", "B", " ", " ", " ", " "]
        );
        assert_eq!(
            formatted.insertion_codes.len(),
            formatted.residue_names.len()
        );
    }

    fn mse_raw() -> proxide_core::structure::RawAtomData {
        use proxide_core::structure::{AtomRecord, RawAtomData};
        let atoms: [(&str, &str, f32, f32, f32); 8] = [
            ("N", "N", 0.0, 0.0, 0.0),
            ("CA", "C", 1.0, 0.0, 0.0),
            ("C", "C", 2.0, 0.0, 0.0),
            ("O", "O", 3.0, 0.0, 0.0),
            ("CB", "C", 1.0, 1.0, 0.0),
            ("CG", "C", 1.0, 2.0, 0.0),
            ("SE", "Se", 1.0, 3.0, 0.0),
            ("CE", "C", 2.0, 3.0, 0.0),
        ];
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for (i, (name, element, x, y, z)) in atoms.iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: i as i32 + 1,
                atom_name: name.to_string(),
                alt_loc: ' ',
                res_name: "MSE".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                i_code: ' ',
                x: *x,
                y: *y,
                z: *z,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: element.to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }
        raw
    }

    #[test]
    fn test_atom37_mse_typed_met_with_se_in_sd() {
        use proxide_core::chem::{build_atom_order, build_resname_to_idx};
        let processed = proxide_core::processing::ProcessedStructure::from_raw(mse_raw()).unwrap();
        let formatted = Atom37Formatter::format(&processed, &OutputSpec::default()).unwrap();

        assert_eq!(formatted.aatype[0], build_resname_to_idx()["MET"] as i8);
        let sd = build_atom_order()["SD"];
        assert_eq!(formatted.atom_mask[sd], 1.0);
        assert_eq!(&formatted.coordinates[sd * 3..sd * 3 + 3], &[1.0, 3.0, 0.0]);
        let mask_sum: f32 = formatted.atom_mask.iter().sum();
        assert_eq!(mask_sum, 8.0);
    }

    #[test]
    fn test_atom37_mse_unknown_typing_is_x_with_no_selenium_in_sd() {
        use proxide_core::chem::{build_atom_order, UNK_RESTYPE_INDEX};
        use proxide_core::processing::{
            ModifiedResidueTyping, ProcessedStructure, ResidueClassificationConfig,
        };
        let config = ResidueClassificationConfig {
            modified_residue_typing: ModifiedResidueTyping::Unknown,
            ..Default::default()
        };
        let processed = ProcessedStructure::from_raw_with_config(mse_raw(), config).unwrap();
        let formatted = Atom37Formatter::format(&processed, &OutputSpec::default()).unwrap();

        // Pre-0.2.0 layout: unknown type, and the MSE alias is withheld, so the selenium
        // atom is not renamed into the SD slot (an X residue carries no side-chain atom there).
        assert_eq!(formatted.aatype[0], UNK_RESTYPE_INDEX as i8);
        let sd = build_atom_order()["SD"];
        assert_eq!(formatted.atom_mask[sd], 0.0);
        assert_eq!(&formatted.coordinates[sd * 3..sd * 3 + 3], &[0.0, 0.0, 0.0]);
        // Negative control: the default places SD, so only the option changes that.
        let default_processed = ProcessedStructure::from_raw(mse_raw()).unwrap();
        let default_formatted =
            Atom37Formatter::format(&default_processed, &OutputSpec::default()).unwrap();
        assert_eq!(default_formatted.atom_mask[sd], 1.0);
        assert_ne!(default_formatted.aatype[0], formatted.aatype[0]);
    }
}
