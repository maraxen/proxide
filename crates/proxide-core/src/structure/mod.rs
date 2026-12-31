//! Core data structures for protein parsing
//!
//! This module defines Rust structures for raw atom data
//! matching biotite's AtomArray format.
//!
//! Note: Some utilities like with_capacity are for optional optimization.

#![allow(dead_code)]

pub mod systems;
// Note: systems module is available but not re-exported to avoid unused import warnings
// Use structure::systems::* directly if needed

/// Raw atom data from PDB/mmCIF parsing
/// Matches biotite's AtomArray - variable-length, ALL atoms
#[derive(Clone, Debug)]
pub struct RawAtomData {
    /// Coordinates (N_atoms, 3) flattened
    pub coords: Vec<f32>,

    /// Atom names for each atom
    pub atom_names: Vec<String>,

    /// Element symbols for each atom
    pub elements: Vec<String>,

    /// Serial numbers from PDB
    pub serial_numbers: Vec<i32>,

    /// Alternate location indicators
    pub alt_locs: Vec<char>,

    /// Residue names (repeated per atom in that residue)
    pub res_names: Vec<String>,

    /// Residue sequence numbers (repeated per atom)
    pub res_ids: Vec<i32>,

    /// Insertion codes
    pub insertion_codes: Vec<char>,

    /// Chain IDs (as strings, repeated per atom)
    pub chain_ids: Vec<String>,

    /// Temperature factors (B-factors)
    pub b_factors: Vec<f32>,

    /// Occupancy values
    pub occupancy: Vec<f32>,

    /// Optional: charges (for PQR format or MD parameterization)
    pub charges: Option<Vec<f32>>,

    /// Optional: radii (for PQR format or GBSA)
    pub radii: Option<Vec<f32>>,

    /// Optional: LJ sigma parameters (from MD parameterization)
    pub sigmas: Option<Vec<f32>>,

    /// Optional: LJ epsilon parameters (from MD parameterization)
    pub epsilons: Option<Vec<f32>>,

    /// Total number of atoms
    pub num_atoms: usize,

    /// HETATM flag. Parsers that read the record type (PDB, PQR, mmCIF with a
    /// `group_PDB` column) set it from the file; parm7 derives it from a
    /// residue-name list, so `hetero_from_records` distinguishes the two.
    pub is_hetatm: Vec<bool>,

    /// True only when `is_hetatm` came from the source file's ATOM/HETATM
    /// record type (see `hetero_from_records` in the writer spec, D1). False
    /// for every other producer, including parm7, whose flag is a heuristic.
    pub hetero_from_records: bool,

    /// True when these atoms were read from a file and are in the file's order
    /// (PDB, PQR and mmCIF set it). Residue file ranks (`ResidueInfo::file_rank`)
    /// are assigned only when it is set; every other producer leaves it false, so
    /// its residues have no file rank (None) rather than an order it does not have.
    pub file_order: bool,

    /// Per-atom flag (`ter_before.len() == num_atoms`) that is `true` when an
    /// explicit `TER` record preceded this atom in the source file (including
    /// across a `MODEL`/`ENDMDL` boundary when `TER` preceded `ENDMDL`, debt
    /// #3215 / #3228). `MODEL`/`ENDMDL` boundaries without an explicit `TER`
    /// leave `ter_before == false` (model separation is tracked by `model_ids`).
    /// Populated by PDB and PQR parsers; `false` for mmCIF, parm7, and HDF5.
    pub ter_before: Vec<bool>,
}

impl RawAtomData {
    /// Create a new empty RawAtomData
    pub fn new() -> Self {
        Self {
            coords: Vec::new(),
            atom_names: Vec::new(),
            elements: Vec::new(),
            serial_numbers: Vec::new(),
            alt_locs: Vec::new(),
            res_names: Vec::new(),
            res_ids: Vec::new(),
            insertion_codes: Vec::new(),
            chain_ids: Vec::new(),
            b_factors: Vec::new(),
            occupancy: Vec::new(),
            charges: None,
            radii: None,
            sigmas: None,
            epsilons: None,
            num_atoms: 0,
            is_hetatm: Vec::new(),
            hetero_from_records: false,
            file_order: false,
            ter_before: Vec::new(),
        }
    }

    /// Create with known capacity
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            coords: Vec::with_capacity(capacity * 3),
            atom_names: Vec::with_capacity(capacity),
            elements: Vec::with_capacity(capacity),
            serial_numbers: Vec::with_capacity(capacity),
            alt_locs: Vec::with_capacity(capacity),
            res_names: Vec::with_capacity(capacity),
            res_ids: Vec::with_capacity(capacity),
            insertion_codes: Vec::with_capacity(capacity),
            chain_ids: Vec::with_capacity(capacity),
            b_factors: Vec::with_capacity(capacity),
            occupancy: Vec::with_capacity(capacity),
            charges: None,
            radii: None,
            sigmas: None,
            epsilons: None,
            num_atoms: 0,
            is_hetatm: Vec::with_capacity(capacity),
            hetero_from_records: false,
            file_order: false,
            ter_before: Vec::with_capacity(capacity),
        }
    }

    /// Add an atom to the structure with `ter_before = false`.
    pub fn add_atom(&mut self, atom: AtomRecord) {
        self.add_atom_with_ter(atom, false);
    }

    /// Add an atom to the structure with an explicit `ter_before` flag.
    pub fn add_atom_with_ter(&mut self, atom: AtomRecord, ter_before: bool) {
        self.coords.push(atom.x);
        self.coords.push(atom.y);
        self.coords.push(atom.z);
        self.atom_names.push(atom.atom_name);
        self.elements.push(atom.element);
        self.serial_numbers.push(atom.serial);
        self.alt_locs.push(atom.alt_loc);
        self.res_names.push(atom.res_name);
        self.res_ids.push(atom.res_seq);
        self.insertion_codes.push(atom.i_code);
        self.chain_ids.push(atom.chain_id);
        self.b_factors.push(atom.temp_factor);
        self.occupancy.push(atom.occupancy);
        self.is_hetatm.push(atom.is_hetatm);
        self.ter_before.push(ter_before);

        // Handle optional fields
        if let Some(charge) = atom.charge {
            self.charges
                .get_or_insert_with(|| Vec::with_capacity(self.num_atoms + 1))
                .push(charge);
        }

        if let Some(radius) = atom.radius {
            self.radii
                .get_or_insert_with(|| Vec::with_capacity(self.num_atoms + 1))
                .push(radius);
        }

        self.num_atoms += 1;
    }

    /// Copy atom `src_idx` from `src` into `self` with an explicit `ter_before` flag.
    ///
    /// Copies all per-atom fields and any non-empty optional physics vectors,
    /// zero-padding when an optional vector is shorter than `src.num_atoms`.
    pub fn push_atom_from(&mut self, src: &RawAtomData, src_idx: usize, ter_before: bool) {
        let cap_hint = self.coords.capacity() / 3;
        self.coords
            .extend_from_slice(&src.coords[src_idx * 3..src_idx * 3 + 3]);
        self.atom_names.push(src.atom_names[src_idx].clone());
        self.elements.push(src.elements[src_idx].clone());
        self.serial_numbers.push(src.serial_numbers[src_idx]);
        self.alt_locs.push(src.alt_locs[src_idx]);
        self.res_names.push(src.res_names[src_idx].clone());
        self.res_ids.push(src.res_ids[src_idx]);
        self.insertion_codes.push(src.insertion_codes[src_idx]);
        self.chain_ids.push(src.chain_ids[src_idx].clone());
        self.b_factors.push(src.b_factors[src_idx]);
        self.occupancy.push(src.occupancy[src_idx]);
        self.is_hetatm.push(src.is_hetatm[src_idx]);
        self.ter_before.push(ter_before);

        if let Some(ref c) = src.charges {
            if !c.is_empty() {
                self.charges
                    .get_or_insert_with(|| Vec::with_capacity(cap_hint))
                    .push(c.get(src_idx).copied().unwrap_or(0.0));
            }
        }
        if let Some(ref r) = src.radii {
            if !r.is_empty() {
                self.radii
                    .get_or_insert_with(|| Vec::with_capacity(cap_hint))
                    .push(r.get(src_idx).copied().unwrap_or(0.0));
            }
        }
        if let Some(ref s) = src.sigmas {
            if !s.is_empty() {
                self.sigmas
                    .get_or_insert_with(|| Vec::with_capacity(cap_hint))
                    .push(s.get(src_idx).copied().unwrap_or(0.0));
            }
        }
        if let Some(ref e) = src.epsilons {
            if !e.is_empty() {
                self.epsilons
                    .get_or_insert_with(|| Vec::with_capacity(cap_hint))
                    .push(e.get(src_idx).copied().unwrap_or(0.0));
            }
        }

        self.num_atoms += 1;
    }

    /// Return a filtered copy keeping only atoms where `predicate(atom_idx)` is `true`,
    /// preserving `hetero_from_records`, `file_order` and propagating `ter_before` across dropped atoms.
    pub fn filter_atoms<F>(&self, predicate: F) -> RawAtomData
    where
        F: FnMut(usize) -> bool,
    {
        let keep_mask: Vec<bool> = (0..self.num_atoms).map(predicate).collect();
        let kept_count = keep_mask.iter().filter(|&&k| k).count();
        let mut filtered = RawAtomData::with_capacity(kept_count);
        filtered.hetero_from_records = self.hetero_from_records;
        filtered.file_order = self.file_order;

        let mut pending_ter = false;
        for (i, &keep) in keep_mask.iter().enumerate() {
            if self.ter_before.get(i).copied().unwrap_or(false) {
                pending_ter = true;
            }
            if !keep {
                continue;
            }
            let ter = pending_ter && filtered.num_atoms > 0;
            pending_ter = false;
            filtered.push_atom_from(self, i, ter);
        }

        filtered
    }
}

impl Default for RawAtomData {
    fn default() -> Self {
        Self::new()
    }
}

/// Atom record from PDB/mmCIF parsing
#[derive(Clone, Debug)]
pub struct AtomRecord {
    pub serial: i32,
    pub atom_name: String,
    pub alt_loc: char,
    pub res_name: String,
    pub chain_id: String,
    pub res_seq: i32,
    pub i_code: char,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub occupancy: f32,
    pub temp_factor: f32,
    pub element: String,
    pub charge: Option<f32>,
    pub radius: Option<f32>,
    pub is_hetatm: bool,
}

impl Default for AtomRecord {
    fn default() -> Self {
        Self {
            serial: 0,
            atom_name: String::new(),
            alt_loc: ' ',
            res_name: String::new(),
            chain_id: String::new(),
            res_seq: 0,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: String::new(),
            charge: None,
            radius: None,
            is_hetatm: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raw_atom_data_creation() {
        let data = RawAtomData::new();
        assert_eq!(data.num_atoms, 0);
        assert!(data.coords.is_empty());
        assert!(data.atom_names.is_empty());
    }

    #[test]
    fn test_add_atom() {
        let mut data = RawAtomData::new();
        let atom = AtomRecord {
            serial: 1,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 1.0,
            y: 2.0,
            z: 3.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        };

        data.add_atom(atom);

        assert_eq!(data.num_atoms, 1);
        assert_eq!(data.coords.len(), 3);
        assert_eq!(data.atom_names[0], "CA");
        assert_eq!(data.res_names[0], "ALA");
    }
}
