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

    /// Residue file rank of each atom: the position of its residue in the file, from
    /// 0, counted within its model (waters, ligands and ions count). Set once by a
    /// reader, on the complete atom list and before any atom is dropped, by
    /// [`RawAtomData::assign_file_ranks`]. `None` for a source with no file order, and
    /// after [`RawAtomData::add_atom`] adds an atom, whose residue rank is not known.
    pub residue_file_rank: Option<Vec<u32>>,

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
            residue_file_rank: None,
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
            residue_file_rank: None,
            ter_before: Vec::with_capacity(capacity),
        }
    }

    /// Add an atom to the structure with `ter_before = false`.
    pub fn add_atom(&mut self, atom: AtomRecord) {
        self.add_atom_with_ter(atom, false);
    }

    /// Add an atom to the structure with an explicit `ter_before` flag.
    pub fn add_atom_with_ter(&mut self, atom: AtomRecord, ter_before: bool) {
        // An atom of a residue that already has atoms here takes that residue's rank. Any
        // other atom leaves the field unknown: its residue's file position is not known.
        let rank = self
            .residue_file_rank
            .as_ref()
            .map(|_| self.existing_residue_rank(&atom.chain_id, atom.res_seq, atom.i_code));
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
        let kept = match (rank.flatten(), self.residue_file_rank.as_mut()) {
            (Some(r), Some(ranks)) => {
                ranks.push(r);
                true
            }
            _ => false,
        };
        if !kept {
            self.residue_file_rank = None;
        }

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

    /// The file rank of the residue with this key, from its most recent atom here.
    ///
    /// Scans backwards, so the usual case (atoms added next to their residue) is short.
    fn existing_residue_rank(&self, chain_id: &str, res_seq: i32, i_code: char) -> Option<u32> {
        let ranks = self.residue_file_rank.as_ref()?;
        (0..self.num_atoms)
            .rev()
            .find(|&i| {
                self.res_ids[i] == res_seq
                    && self.insertion_codes[i] == i_code
                    && self.chain_ids[i] == chain_id
            })
            .map(|i| ranks[i])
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
        // A copied atom keeps its residue's rank. Destination without ranks stays without them.
        let rank = src.residue_file_rank.as_ref().map(|ranks| ranks[src_idx]);
        match (rank, self.residue_file_rank.as_mut()) {
            (Some(r), Some(dst)) => dst.push(r),
            (None, Some(_)) => self.residue_file_rank = None,
            _ => {}
        }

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

    /// Number each atom's residue by its position in the file, counted within its model.
    ///
    /// `model_ids` gives the model of each atom, or is empty for a single model. Call this
    /// once, on the complete atom list a reader produced, before any atom is dropped. Altloc
    /// resolution, model selection and output filters then keep the rank of every residue
    /// they keep, so dropping one residue never moves another's rank. A residue is numbered at
    /// its first atom; its key is (model, chain, residue number, insertion code).
    pub fn assign_file_ranks(&mut self, model_ids: &[usize]) -> Result<(), String> {
        if !model_ids.is_empty() && model_ids.len() != self.num_atoms {
            return Err(format!(
                "{} model ids given for {} atoms",
                model_ids.len(),
                self.num_atoms
            ));
        }
        let mut next_rank: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
        let mut rank_of: std::collections::HashMap<(usize, String, i32, char), u32> =
            std::collections::HashMap::new();
        let mut ranks = Vec::with_capacity(self.num_atoms);
        for i in 0..self.num_atoms {
            let model = model_ids.get(i).copied().unwrap_or(0);
            let key = (
                model,
                self.chain_ids[i].clone(),
                self.res_ids[i],
                self.insertion_codes[i],
            );
            let rank = match rank_of.get(&key) {
                Some(&r) => r,
                None => {
                    let counter = next_rank.entry(model).or_insert(0);
                    let r = *counter;
                    *counter = counter
                        .checked_add(1)
                        .ok_or("more residues than fit in a u32 file rank")?;
                    rank_of.insert(key, r);
                    r
                }
            };
            ranks.push(rank);
        }
        self.residue_file_rank = Some(ranks);
        Ok(())
    }

    /// Return a filtered copy keeping only atoms where `predicate(atom_idx)` is `true`,
    /// preserving `hetero_from_records`, the residue file ranks and propagating `ter_before` across dropped atoms.
    pub fn filter_atoms<F>(&self, predicate: F) -> RawAtomData
    where
        F: FnMut(usize) -> bool,
    {
        let keep_mask: Vec<bool> = (0..self.num_atoms).map(predicate).collect();
        let kept_count = keep_mask.iter().filter(|&&k| k).count();
        let mut filtered = RawAtomData::with_capacity(kept_count);
        filtered.hetero_from_records = self.hetero_from_records;
        filtered.residue_file_rank = self
            .residue_file_rank
            .as_ref()
            .map(|_| Vec::with_capacity(kept_count));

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
