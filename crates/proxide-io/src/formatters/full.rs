//! Full coordinate formatter
//!
//! Converts ProcessedStructure into padded (N_res, max_atoms, 3) arrays
//! that include ALL atoms, not just the standard 37.
//!
//! This format is useful for workflows that need access to all atoms
//! (e.g., ligands, non-standard residues, hydrogens).

use proxide_core::processing::ProcessedStructure;
use proxide_core::spec::OutputSpec;

#[cfg(feature = "parallel")]
use orx_parallel::{ParIter, ParallelizableCollection};

/// Maximum atoms per residue for padding
/// Set to 27 which covers most amino acids with hydrogens
const _MAX_ATOMS_PER_RESIDUE: usize = 27;

/// Formatted structure with all atoms (padded representation)
#[derive(Debug)]
pub struct FormattedFull {
    /// Source B-factor per atom: (N_atoms). Same order as `coordinates`.
    pub b_factors: Vec<f32>,
    /// Source occupancy per atom: (N_atoms).
    pub occupancies: Vec<f32>,
    /// Coordinates: (N_res * max_atoms * 3) flattened
    pub coordinates: Vec<f32>,
    /// Atom mask: (N_res * max_atoms) - 1.0 for present atoms
    pub atom_mask: Vec<f32>,
    /// Atom names per residue: (N_res * max_atoms) - empty string for absent
    pub atom_names: Vec<String>,
    /// Residue type indices: (N_res)
    pub aatype: Vec<i8>,
    /// Residue indices: (N_res) - PDB numbering
    pub residue_index: Vec<i32>,
    /// Chain indices: (N_res)
    pub chain_index: Vec<i32>,
    /// Atom-level residue IDs: (N_atoms)
    pub atom_residue_ids: Vec<i32>,
    /// Row of each atom in the residue arrays above (`aatype`, `residue_index`, ...): (N_atoms).
    /// -1 for an atom that is in no residue row (waters, ligands, ions). Taken from the parser's
    /// residue ranges, not from matching residue numbers, so it is exact for any numbering order.
    pub atom_residue_rows: Vec<i32>,
    /// Per-atom element symbols as the parser resolved them: (N_atoms).
    /// Passed through so Python never re-derives elements from atom names
    /// (debt #2353).
    pub elements: Vec<String>,
    /// Per-atom residue names as read: (N_atoms) (backlog #5684).
    pub res_names: Vec<String>,
    /// Per-atom chain ids as read: (N_atoms) (backlog #5684). `chain_index`
    /// stays per-residue.
    pub atom_chain_ids: Vec<String>,
    /// Per-atom insertion codes as read, one character each (`' '` = blank):
    /// (N_atoms). Same order as `atom_chain_ids`.
    pub insertion_codes: Vec<String>,
    /// Per-atom HETATM flag from the source record type: (N_atoms). `None`
    /// unless the parser read the flag from ATOM/HETATM records (writer spec
    /// D1); parm7's residue-name heuristic gives `None`.
    pub hetero: Option<Vec<bool>>,
    /// Shape info: (num_residues, max_atoms_in_any_residue, 3)
    pub coord_shape: (usize, usize, usize),
}

/// Full formatter - returns all atoms as flat array
///
/// Unlike Atom37/Atom14, this outputs ALL atoms including hydrogens
/// as a flat (N_atoms, 3) array.
pub struct FullFormatter;

impl FullFormatter {
    /// Format a ProcessedStructure into full atom representation
    ///
    /// Returns a flat (N_atoms, 3) coordinate array containing all atoms
    /// including any hydrogens added by add_hydrogens().
    pub fn format(
        processed: &ProcessedStructure,
        _spec: &OutputSpec,
    ) -> Result<FormattedFull, String> {
        let num_atoms = processed.raw_atoms.num_atoms;
        let num_residues = processed.num_residues;

        log::debug!(
            "Formatting Full for {} atoms ({} residues)",
            num_atoms,
            num_residues
        );

        // Output is flat (N_atoms, 3) - directly copy all coords
        let coordinates = processed.raw_atoms.coords.clone();
        let atom_mask = vec![1.0f32; num_atoms]; // All atoms are valid
        let atom_names = processed.raw_atoms.atom_names.clone();

        // Build aatype from residue info (need to map atoms to residues)
        let mut aatype = vec![0i8; num_residues];
        for (res_idx, res_info) in processed.residue_info.iter().enumerate() {
            aatype[res_idx] = res_info.res_type as i8;
        }

        // Residue indices
        // WASM: guarded by num_threads(1) via orx-parallel; see #[cfg(all(target_arch = "wasm32", target_os = "unknown"))] below.
        #[cfg(feature = "parallel")]
        let residue_index: Vec<i32> = {
            let par = processed.residue_info.par().map(|r| r.res_id);
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            let par = par.num_threads(proxide_parallel_rt::num_threads());
            par.collect()
        };
        #[cfg(not(feature = "parallel"))]
        let residue_index: Vec<i32> = processed.residue_info.iter().map(|r| r.res_id).collect();

        // Chain indices
        #[cfg(feature = "parallel")]
        let chain_index: Vec<i32> = {
            let par = processed
                .residue_info
                .par()
                .map(|r| *processed.chain_indices.get(&r.chain_id).unwrap_or(&0) as i32);
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            let par = par.num_threads(proxide_parallel_rt::num_threads());
            par.collect()
        };
        #[cfg(not(feature = "parallel"))]
        let chain_index: Vec<i32> = processed
            .residue_info
            .iter()
            .map(|r| *processed.chain_indices.get(&r.chain_id).unwrap_or(&0) as i32)
            .collect();

        // Atom residue IDs (per atom)
        let atom_residue_ids = processed.raw_atoms.res_ids.clone();
        let atom_residue_rows = residue_rows_per_atom(processed)?;

        Ok(FormattedFull {
            coordinates,
            atom_mask,
            atom_names,
            aatype,
            residue_index,
            atom_residue_ids,
            atom_residue_rows,
            elements: processed.raw_atoms.elements.clone(),
            res_names: processed.raw_atoms.res_names.clone(),
            atom_chain_ids: processed.raw_atoms.chain_ids.clone(),
            insertion_codes: processed
                .raw_atoms
                .insertion_codes
                .iter()
                .map(|c| c.to_string())
                .collect(),
            hetero: processed
                .raw_atoms
                .hetero_from_records
                .then(|| processed.raw_atoms.is_hetatm.clone()),
            b_factors: processed.raw_atoms.b_factors.clone(),
            occupancies: processed.raw_atoms.occupancy.clone(),
            chain_index,
            coord_shape: (num_atoms, 3, 1), // Flat shape indicator
        })
    }
}

/// Row of each atom in `residue_info`, from the parser's residue ranges.
///
/// A residue row owns the atoms `start_atom .. start_atom + num_atoms`. Each of those atoms must
/// carry that row's residue number, chain and insertion code, and no atom may be claimed by two
/// rows. Otherwise the ranges do not describe the residues and this returns an error rather than
/// a guessed map. Atoms outside every row get -1.
pub fn residue_rows_per_atom(processed: &ProcessedStructure) -> Result<Vec<i32>, String> {
    let raw = &processed.raw_atoms;
    let n = raw.num_atoms;
    let mut rows = vec![-1i32; n];
    for (r, res) in processed.residue_info.iter().enumerate() {
        let label = format!(
            "{} {}{} chain {}",
            res.res_name, res.res_id, res.insertion_code, res.chain_id
        );
        let end = res
            .start_atom
            .checked_add(res.num_atoms)
            .filter(|&e| e <= n)
            .ok_or_else(|| format!("residue row {r} ({label}) points past the atom list"))?;
        for a in res.start_atom..end {
            if raw.res_ids[a] != res.res_id
                || raw.chain_ids[a] != res.chain_id
                || raw.insertion_codes[a] != res.insertion_code
            {
                return Err(format!(
                    "residue row {r} ({label}) covers atom {a}, which belongs to another residue; \
                     its atoms are not one contiguous range in the file"
                ));
            }
            if rows[a] != -1 {
                return Err(format!(
                    "atom {a} is claimed by residue rows {} and {r}",
                    rows[a]
                ));
            }
            rows[a] = r as i32;
        }
    }
    Ok(rows)
}

impl FormattedFull {}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::spec::OutputSpec;
    use proxide_core::structure::{AtomRecord, RawAtomData};

    fn create_test_spec() -> OutputSpec {
        OutputSpec::default()
    }

    #[test]
    fn test_full_single_residue() {
        // Create ALA with 5 atoms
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
        let formatted = FullFormatter::format(&processed, &spec).unwrap();

        // Verify dimensions - now flat (N_atoms, 3, 1)
        assert_eq!(formatted.coord_shape.0, 5); // 5 atoms total
        assert_eq!(formatted.coord_shape.1, 3); // 3D coordinates
        assert_eq!(formatted.coord_shape.2, 1); // flat indicator

        // Check aatype (ALA = 0) - 1 residue
        assert_eq!(formatted.aatype.len(), 1);
        assert_eq!(formatted.aatype[0], 0);

        // All 5 atoms have mask = 1
        assert_eq!(formatted.atom_mask.len(), 5);
        for (i, mask) in formatted.atom_mask.iter().enumerate() {
            assert_eq!(*mask, 1.0, "Atom {} should be present", i);
        }

        // Check atom names
        assert_eq!(formatted.atom_names[0], "N");
        assert_eq!(formatted.atom_names[1], "CA");
    }

    #[test]
    fn icode_ligand_full_per_atom_codes_and_hetero_match_the_file() {
        use crate::formatters::icode_fixture::{
            file_atom_key, load_processed, read_file_atoms, AtomKey,
        };
        use std::collections::HashMap;

        let processed = load_processed();
        let formatted = FullFormatter::format(&processed, &create_test_spec()).unwrap();
        let file = read_file_atoms();

        // Every atom of the file is written, and every per-atom array has one entry per atom.
        assert_eq!(formatted.atom_names.len(), file.len());
        assert_eq!(formatted.insertion_codes.len(), file.len());
        let hetero = formatted
            .hetero
            .as_ref()
            .expect("the PDB reader sets hetero_from_records, so hetero is Some");
        assert_eq!(hetero.len(), file.len());

        let mut expected: HashMap<AtomKey, (char, bool)> = HashMap::new();
        for atom in &file {
            let previous = expected.insert(file_atom_key(atom), (atom.icode, atom.hetatm));
            assert!(
                previous.is_none(),
                "duplicate atom key {:?}",
                file_atom_key(atom)
            );
        }

        for (i, atom_name) in formatted.atom_names.iter().enumerate() {
            let key: AtomKey = (
                formatted.atom_chain_ids[i].clone(),
                formatted.atom_residue_ids[i],
                formatted.res_names[i].clone(),
                atom_name.clone(),
            );
            let (icode, is_hetatm) = expected
                .get(&key)
                .unwrap_or_else(|| panic!("output atom {:?} is not in the file", key));
            assert_eq!(
                formatted.insertion_codes[i],
                icode.to_string(),
                "icode of {:?}",
                key
            );
            assert_eq!(hetero[i], *is_hetatm, "hetero of {:?}", key);
        }

        // Sanity: the fixture has both record types and at least one non-blank code.
        assert!(hetero.iter().any(|&h| h) && hetero.iter().any(|&h| !h));
        assert!(formatted.insertion_codes.iter().any(|c| c != " "));
    }

    #[test]
    fn test_full_multi_residue() {
        let mut raw = RawAtomData::with_capacity(9);

        // Residue 1: 5 atoms
        for (i, name) in ["N", "CA", "C", "CB", "O"].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: i as i32 + 1,
                atom_name: name.to_string(),
                alt_loc: ' ',
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                i_code: ' ',
                x: i as f32,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: "C".to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }

        // Residue 2: 4 atoms (GLY, no CB)
        for (i, name) in ["N", "CA", "C", "O"].iter().enumerate() {
            raw.add_atom(AtomRecord {
                serial: (i + 5) as i32 + 1,
                atom_name: name.to_string(),
                alt_loc: ' ',
                res_name: "GLY".to_string(),
                chain_id: "A".to_string(),
                res_seq: 2,
                i_code: ' ',
                x: (i + 10) as f32,
                y: 0.0,
                z: 0.0,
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
        let formatted = FullFormatter::format(&processed, &spec).unwrap();

        // Should have 9 atoms total in flat format
        assert_eq!(formatted.coord_shape.0, 9); // 9 atoms total
        assert_eq!(formatted.coord_shape.1, 3); // 3D
        assert_eq!(formatted.coord_shape.2, 1); // flat indicator

        // Should have 2 residues in aatype
        assert_eq!(formatted.aatype.len(), 2);

        // Check residue types
        assert_eq!(formatted.aatype[0], 0); // ALA
        assert_eq!(formatted.aatype[1], 7); // GLY

        // All 9 atoms have mask = 1 (no padding in flat format)
        assert_eq!(formatted.atom_mask.len(), 9);
        for mask in &formatted.atom_mask {
            assert_eq!(*mask, 1.0);
        }
    }
}
