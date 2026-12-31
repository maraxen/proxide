//! Residue processing and grouping
//!
//! Groups atoms by residue and builds residue-level metadata
//!
//! Note: Some fields are used for debugging/future features.

#![allow(dead_code)]

use crate::chem::masses::is_hydrogen;
use crate::chem::{
    build_resname_to_idx, chem_comp_type, is_peptide_linking_type, resolve_variant_alias,
    AliasMatchConfig, ResidueNamingConvention, UNK_RESTYPE_INDEX,
};
use crate::spec::OutputFormatTarget;
use crate::structure::RawAtomData;
use std::collections::{HashMap, HashSet};

// Using hardcoded constants for now to avoid circular dependencies during the refactor.
// They should be moved to a shared 'constants' crate eventually.
const DEFAULT_SIGMA: f32 = 3.5;
const DEFAULT_EPSILON: f32 = 0.1;

/// Residue names classed as solvent (water) when the record is not protein.
pub const SOLVENT_RESIDUE_NAMES: [&str; 7] = ["HOH", "WAT", "TIP3", "SOL", "DOD", "D2O", "HDO"];

/// Residue identifier (unique combination of chain, resid, insertion code)
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResidueId {
    pub chain_id: String,
    pub res_id: i32,
    pub insertion_code: char,
}

/// Information about a single residue
#[derive(Debug, Clone)]
pub struct ResidueInfo {
    pub res_id: i32,
    pub res_name: String,
    pub res_type: usize, // Index into residue types (0-20)
    pub chain_id: String,
    pub insertion_code: char,
    pub start_atom: usize, // Index of first atom
    pub num_atoms: usize,  // Number of atoms in this residue
    /// Position of this residue in the file, from 0, among all residues of the model
    /// (waters, ligands and ions count). `None` when the atoms have no file order.
    pub file_rank: Option<usize>,
}

/// Residue type used for the model-facing arrays (`aatype`, one-hot) when a
/// residue's as-read name is a chemically equivalent standard residue. MSE
/// (selenomethionine) is typed MET; the residue keeps `res_name` "MSE" for
/// provenance and for writers.
fn model_residue_type_name(res_name: &str) -> Option<&'static str> {
    match res_name {
        "MSE" => Some("MET"),
        _ => None,
    }
}

/// Information about a ligand
#[derive(Debug, Clone)]
pub struct LigandInfo {
    pub res_name: String,
    pub atom_indices: Vec<usize>,
    pub chain_id: String,
    pub res_id: i32,
}

/// Configuration for how [`ProcessedStructure::from_raw_with_config`]
/// classifies residues whose name matches a known CHARMM/AMBER
/// protonation-variant/disulfide-state alias (e.g. `HSD`, `CYX`). See
/// [`crate::chem::ResidueNamingConvention`] for the tradeoff between the two
/// modes -- the default (`Standard` + strict atom-composition check) is safe
/// for files of unknown provenance.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResidueClassificationConfig {
    pub naming_convention: ResidueNamingConvention,
    pub alias_match: AliasMatchConfig,
    pub modified_residue_typing: ModifiedResidueTyping,
}

/// How a modified residue that is chemically a standard residue (MSE, selenomethionine)
/// is typed in the model-facing arrays (`aatype`, one-hot).
///
/// `res_name` keeps the as-read name either way, so writers and provenance never lose it.
/// The default is [`Self::ParentResidue`] (AlphaFold convention, since proxide 0.2.0).
/// [`Self::Unknown`] reproduces the pre-0.2.0 typing, which is also what the reference
/// LigandMPNN parser does (token X for MSE), so a consumer that must match that parser
/// byte for byte can ask for it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModifiedResidueTyping {
    /// MSE is typed MET.
    #[default]
    ParentResidue,
    /// MSE is typed with the unknown residue index, like any residue with no table entry.
    Unknown,
}

impl ModifiedResidueTyping {
    /// The Python-facing name, the inverse of [`Self::from_name`].
    pub fn as_name(self) -> &'static str {
        match self {
            Self::ParentResidue => "parent_residue",
            Self::Unknown => "unknown",
        }
    }

    /// Parse the Python-facing name (`"parent_residue"` or `"unknown"`); an unrecognised
    /// name is an error naming the accepted values, never a silent default.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "parent_residue" => Ok(Self::ParentResidue),
            "unknown" => Ok(Self::Unknown),
            other => Err(format!(
                "unknown modified_residue_typing {other:?}; expected \"parent_residue\" or \"unknown\""
            )),
        }
    }
}

/// Processed structure with residue-level organization
#[derive(Debug)]
pub struct ProcessedStructure {
    pub raw_atoms: RawAtomData,
    pub residue_info: Vec<ResidueInfo>,
    pub chain_indices: HashMap<String, usize>, // chain_id -> index

    // HETATM components
    pub ligand_groups: Vec<LigandInfo>,
    pub solvent_atoms: Vec<usize>,
    pub ion_atoms: Vec<usize>,

    // Per-atom molecule type: 0=protein, 1=ligand, 2=solvent, 3=ion
    pub molecule_type: Vec<i8>,

    pub num_residues: usize,
    pub num_chains: usize,

    /// Residue-boundary indices (0-based indices `r` into `residue_info`, with
    /// `1 <= r < residue_info.len()`) immediately preceded by an explicit PDB
    /// `TER` record (debt #3215). Empty when no `TER` records were present.
    pub ter_positions: Vec<usize>,
}

impl ProcessedStructure {
    /// Create a ProcessedStructure from RawAtomData, using the default
    /// residue-classification config (`Standard` naming convention, strict
    /// atom-composition check). See [`Self::from_raw_with_config`] to opt into
    /// `ForceFieldPrepped` mode for files of known simulation-tool provenance.
    pub fn from_raw(raw_atoms: RawAtomData) -> Result<Self, String> {
        Self::from_raw_with_config(raw_atoms, ResidueClassificationConfig::default())
    }

    /// Create a ProcessedStructure from RawAtomData with an explicit
    /// residue-classification config. See [`ResidueClassificationConfig`].
    pub fn from_raw_with_config(
        raw_atoms: RawAtomData,
        config: ResidueClassificationConfig,
    ) -> Result<Self, String> {
        if raw_atoms.num_atoms == 0 {
            return Err("No atoms in structure".to_string());
        }

        // Build residue ID to atom indices mapping
        let mut residue_atoms: HashMap<ResidueId, Vec<usize>> = HashMap::new();

        for i in 0..raw_atoms.num_atoms {
            let res_id = ResidueId {
                chain_id: raw_atoms.chain_ids[i].clone(),
                res_id: raw_atoms.res_ids[i],
                insertion_code: raw_atoms.insertion_codes[i],
            };
            residue_atoms.entry(res_id).or_default().push(i);
        }

        // The file rank of each residue is the rank its atoms carry (see
        // `RawAtomData::assign_file_ranks`). Atoms of one residue must agree.
        let mut file_rank_of: HashMap<ResidueId, usize> = HashMap::new();
        if let Some(ranks) = raw_atoms.residue_file_rank.as_ref() {
            if ranks.len() != raw_atoms.num_atoms {
                return Err(format!(
                    "{} file ranks for {} atoms",
                    ranks.len(),
                    raw_atoms.num_atoms
                ));
            }
            for (res_id, atoms) in &residue_atoms {
                let rank = ranks[atoms[0]];
                if atoms.iter().any(|&i| ranks[i] != rank) {
                    return Err(format!(
                        "residue {} {}{} has atoms with different file ranks",
                        res_id.chain_id, res_id.res_id, res_id.insertion_code
                    ));
                }
                file_rank_of.insert(res_id.clone(), rank as usize);
            }
        }

        // Precompute cumulative TER-segment index per atom in source order so
        // `ter_positions` detects explicit `TER` boundaries even across dropped
        // HETATMs/waters, mid-residue `TER` records, or out-of-order residue
        // numbering (e.g. `51-100, TER, 1-50`, debt #3228).
        let has_any_ter = raw_atoms.ter_before.iter().any(|&b| b);
        let atom_seg: Vec<usize> = if has_any_ter {
            let mut seg = 0usize;
            let mut segs = Vec::with_capacity(raw_atoms.num_atoms);
            for i in 0..raw_atoms.num_atoms {
                if raw_atoms.ter_before.get(i).copied().unwrap_or(false) {
                    seg += 1;
                }
                segs.push(seg);
            }
            segs
        } else {
            Vec::new()
        };

        // Sort residues by chain and residue number
        let mut residue_ids: Vec<_> = residue_atoms.keys().cloned().collect();
        residue_ids.sort_by(|a, b| {
            a.chain_id
                .cmp(&b.chain_id)
                .then(a.res_id.cmp(&b.res_id))
                .then(a.insertion_code.cmp(&b.insertion_code))
        });

        // Initialize classification containers
        let mut residue_info = Vec::with_capacity(residue_ids.len());
        let mut residue_segs: Vec<(usize, usize)> = if has_any_ter {
            Vec::with_capacity(residue_ids.len())
        } else {
            Vec::new()
        };
        let mut ligand_groups = Vec::new();
        let mut solvent_atoms = Vec::new();
        let mut ion_atoms = Vec::new();
        let mut molecule_type = vec![0i8; raw_atoms.num_atoms];

        let resname_to_idx = build_resname_to_idx();
        for res_id in &residue_ids {
            let atom_indices = &residue_atoms[res_id];
            let start_atom = atom_indices[0];
            let res_name = &raw_atoms.res_names[start_atom];
            let is_hetatm = raw_atoms.is_hetatm[start_atom];

            // Observed heavy atom names (!is_hydrogen) for this residue
            // instance, used by the CHARMM/AMBER alias-resolution
            // atom-composition check below. Computed regardless of is_hetatm,
            // since a variant name (e.g. HSD) can in principle arrive under
            // either record type.
            let observed_heavy_atoms: HashSet<&str> = atom_indices
                .iter()
                .filter(|&&idx| !is_hydrogen(&raw_atoms.elements[idx]))
                .map(|&idx| raw_atoms.atom_names[idx].as_str())
                .collect();

            // Try the two "this is really a protein residue" resolution paths
            // BEFORE trusting the raw is_hetatm flag, so a residue like the
            // CHARMM/AMBER protonation-variant `HSD` (which real-world QM/MM
            // structure-prep tools frequently tag HETATM) is recognized as
            // HIS rather than silently dropped into ligand_groups:
            //   1. `resolve_variant_alias` (see chem::residues) -- known
            //      simulation-tool naming conventions, atom-verified by
            //      default (or trusted unconditionally under
            //      ForceFieldPrepped, per `config`).
            //   2. Genuine CCD (`chem::ccd`) peptide-linking type -- catches
            //      real, unambiguous non-canonical residues (MSE, D-amino
            //      acids, etc.) regardless of the file's HETATM flag.
            let alias_resolved = resolve_variant_alias(
                res_name,
                &observed_heavy_atoms,
                config.naming_convention,
                &config.alias_match,
            );
            let ccd_is_protein = chem_comp_type(res_name)
                .map(is_peptide_linking_type)
                .unwrap_or(false);

            // Name to use for res_type lookup: the alias's canonical parent if
            // resolved; otherwise the residue's own (verbatim) name, but ONLY
            // if it's a plain ATOM record or a genuine CCD-recognized protein
            // residue -- this preserves today's exact behavior for ordinary
            // ATOM records and un-recognized HETATM records alike.
            let type_lookup_name = alias_resolved
                .or_else(|| (!is_hetatm || ccd_is_protein).then_some(res_name.as_str()))
                .map(|name| match config.modified_residue_typing {
                    ModifiedResidueTyping::ParentResidue => {
                        model_residue_type_name(name).unwrap_or(name)
                    }
                    // `name` has no entry in the residue table (MSE is deliberately not in
                    // it), so the lookup below yields UNK_RESTYPE_INDEX.
                    ModifiedResidueTyping::Unknown => name,
                });

            if let Some(type_lookup_name) = type_lookup_name {
                // Protein residue.
                for &idx in atom_indices {
                    molecule_type[idx] = 0;
                }

                let res_type = resname_to_idx
                    .get(type_lookup_name)
                    .copied()
                    .unwrap_or(UNK_RESTYPE_INDEX);

                residue_info.push(ResidueInfo {
                    res_id: res_id.res_id,
                    // Preserve the ORIGINAL, as-read name (e.g. "HSD"), not
                    // the resolved canonical parent -- downstream consumers
                    // that care about protonation/disulfide state (e.g.
                    // force-field parameterization) must not lose it.
                    res_name: res_name.clone(),
                    res_type,
                    chain_id: res_id.chain_id.clone(),
                    insertion_code: res_id.insertion_code,
                    start_atom,
                    num_atoms: atom_indices.len(),
                    file_rank: file_rank_of.get(res_id).copied(),
                });
                if has_any_ter {
                    let (lo, hi) = atom_indices
                        .iter()
                        .map(|&idx| atom_seg[idx])
                        .fold((usize::MAX, 0usize), |(lo, hi), s| (lo.min(s), hi.max(s)));
                    residue_segs.push((lo, hi));
                }
            } else {
                // HETATM Processing
                let is_solvent = SOLVENT_RESIDUE_NAMES.contains(&res_name.as_str());

                if is_solvent {
                    // Solvent (2)
                    for &idx in atom_indices {
                        molecule_type[idx] = 2;
                        solvent_atoms.push(idx);
                    }
                } else if atom_indices.len() == 1 && res_name.len() <= 2 {
                    // Heuristic: single atom, short name (e.g. "CL", "ZN") -> Ion (3)
                    let idx = atom_indices[0];
                    molecule_type[idx] = 3;
                    ion_atoms.push(idx);
                } else {
                    // Ligand (1)
                    for &idx in atom_indices {
                        molecule_type[idx] = 1;
                    }

                    ligand_groups.push(LigandInfo {
                        res_name: res_name.clone(),
                        atom_indices: atom_indices.clone(),
                        chain_id: res_id.chain_id.clone(),
                        res_id: res_id.res_id,
                    });
                }
            }
        }

        // Build chain index mapping based on protein residues
        // But also include chains from ligands/solvent if needed?
        // For now, let's keep chain indices mapped to all unique chain IDs encountered
        // in residue_ids (which includes everything)
        let mut chain_ids: Vec<_> = residue_ids.iter().map(|r| r.chain_id.clone()).collect();
        chain_ids.sort();
        chain_ids.dedup();

        let chain_indices: HashMap<String, usize> = chain_ids
            .iter()
            .enumerate()
            .map(|(i, chain)| (chain.clone(), i))
            .collect();

        // Compute counts before moving values
        let num_residues = residue_info.len();
        let num_chains = chain_indices.len();

        // Map atom-level TER segments onto residue-boundary indices (1..num_residues).
        // Comparing [lo, hi] segment intervals handles normal TER, intervening
        // HETATMs/waters, mid-residue TER (both adjacent boundaries severed),
        // and out-of-order chains such as `51-100, TER, 1-50` (debt #3228).
        let mut ter_positions = Vec::new();
        if has_any_ter && num_residues > 1 {
            for r in 1..num_residues {
                let (prev_lo, prev_hi) = residue_segs[r - 1];
                let (curr_lo, curr_hi) = residue_segs[r];
                if prev_lo != curr_hi || prev_hi != curr_lo {
                    ter_positions.push(r);
                }
            }
        }

        log::debug!(
            "Processed structure: {} atoms -> {} residues, {} ligands, {} solvent atoms",
            raw_atoms.num_atoms,
            num_residues,
            ligand_groups.len(),
            solvent_atoms.len()
        );

        Ok(ProcessedStructure {
            raw_atoms,
            residue_info,
            chain_indices,
            ligand_groups,
            solvent_atoms,
            ion_atoms,
            molecule_type,
            num_residues,
            num_chains,
            ter_positions,
        })
    }

    /// Get atom indices for a specific residue
    pub fn get_residue_atoms(&self, residue_idx: usize) -> Vec<usize> {
        if residue_idx >= self.residue_info.len() {
            return Vec::new();
        }

        let res = &self.residue_info[residue_idx];
        (res.start_atom..res.start_atom + res.num_atoms).collect()
    }

    /// Row of each atom in `residue_info`, or `None` for an atom whose (chain, residue number,
    /// insertion code) has no row: waters, ligands and ions, which are not residues.
    ///
    /// Each residue row is looked up by its own key, so this is exact whatever the file order:
    /// the atoms of one residue need not be contiguous, and rows need not follow the sorted order
    /// of the residue arrays. Keys are unique per row by construction (rows come from a map keyed
    /// by [`ResidueId`]).
    pub fn atom_residue_rows(&self) -> Vec<Option<usize>> {
        let raw = &self.raw_atoms;
        let mut row_of: HashMap<(&str, i32, char), usize> =
            HashMap::with_capacity(self.residue_info.len());
        for (row, res) in self.residue_info.iter().enumerate() {
            row_of.insert((res.chain_id.as_str(), res.res_id, res.insertion_code), row);
        }
        (0..raw.num_atoms)
            .map(|i| {
                row_of
                    .get(&(
                        raw.chain_ids[i].as_str(),
                        raw.res_ids[i],
                        raw.insertion_codes[i],
                    ))
                    .copied()
            })
            .collect()
    }

    /// Extract AlphaFold-style backbone coordinates (N, CA, C, CB, O)
    /// Returns (N_res, 5, 3) array. Missing atoms are NaN.
    pub fn extract_backbone_coords(&self, target: OutputFormatTarget) -> Vec<[[f32; 3]; 5]> {
        let mut backbone = vec![[[f32::NAN; 3]; 5]; self.num_residues];

        let (idx_cb, idx_o) = match target {
            OutputFormatTarget::General => (3, 4),
            OutputFormatTarget::Mpnn => (4, 3),
        };

        for (i, res) in self.residue_info.iter().enumerate() {
            for atom_idx in res.start_atom..(res.start_atom + res.num_atoms) {
                let name = &self.raw_atoms.atom_names[atom_idx];
                let coords = [
                    self.raw_atoms.coords[atom_idx * 3],
                    self.raw_atoms.coords[atom_idx * 3 + 1],
                    self.raw_atoms.coords[atom_idx * 3 + 2],
                ];

                // Map to 0..4 indices
                match name.as_str() {
                    "N" => backbone[i][0] = coords,
                    "CA" => backbone[i][1] = coords,
                    "C" => backbone[i][2] = coords,
                    "CB" => backbone[i][idx_cb] = coords,
                    "O" => backbone[i][idx_o] = coords,
                    _ => {}
                }
            }
        }
        backbone
    }

    /// Extract CA coordinates for neighbor search
    /// Returns (N_res, 3). Missing CA is NaN.
    pub fn extract_ca_coords(&self) -> Vec<[f32; 3]> {
        let mut ca_coords = vec![[f32::NAN; 3]; self.num_residues];

        for (i, res) in self.residue_info.iter().enumerate() {
            for atom_idx in res.start_atom..(res.start_atom + res.num_atoms) {
                if self.raw_atoms.atom_names[atom_idx] == "CA" {
                    ca_coords[i] = [
                        self.raw_atoms.coords[atom_idx * 3],
                        self.raw_atoms.coords[atom_idx * 3 + 1],
                        self.raw_atoms.coords[atom_idx * 3 + 2],
                    ];
                    break;
                }
            }
        }
        ca_coords
    }

    /// Extract all atom positions as (N_atoms, 3)
    pub fn extract_all_coords(&self) -> Vec<[f32; 3]> {
        let n = self.raw_atoms.num_atoms;
        let mut coords = Vec::with_capacity(n);
        for i in 0..n {
            coords.push([
                self.raw_atoms.coords[i * 3],
                self.raw_atoms.coords[i * 3 + 1],
                self.raw_atoms.coords[i * 3 + 2],
            ]);
        }
        coords
    }

    /// Extract charges at backbone positions (N_res * 5)
    pub fn extract_backbone_charges(&self, target: OutputFormatTarget) -> Vec<f32> {
        let mut values = vec![0.0f32; self.num_residues * 5];
        let (idx_cb, idx_o) = match target {
            OutputFormatTarget::General => (3, 4),
            OutputFormatTarget::Mpnn => (4, 3),
        };
        if let Some(ref data) = self.raw_atoms.charges {
            for (i, res) in self.residue_info.iter().enumerate() {
                for atom_idx in res.start_atom..(res.start_atom + res.num_atoms) {
                    if atom_idx >= data.len() {
                        continue;
                    }
                    let val = data[atom_idx];
                    match self.raw_atoms.atom_names[atom_idx].as_str() {
                        "N" => values[i * 5] = val,
                        "CA" => values[i * 5 + 1] = val,
                        "C" => values[i * 5 + 2] = val,
                        "CB" => values[i * 5 + idx_cb] = val,
                        "O" => values[i * 5 + idx_o] = val,
                        _ => {}
                    }
                }
            }
        }
        values
    }

    /// Extract sigmas at backbone positions (N_res * 5)
    pub fn extract_backbone_sigmas(&self, target: OutputFormatTarget) -> Vec<f32> {
        // Default sigma? Or 0.0?
        // Using DEFAULT_SIGMA if missing might be safer if used in VdW equation
        let mut values = vec![DEFAULT_SIGMA; self.num_residues * 5];
        let (idx_cb, idx_o) = match target {
            OutputFormatTarget::General => (3, 4),
            OutputFormatTarget::Mpnn => (4, 3),
        };
        if let Some(ref data) = self.raw_atoms.sigmas {
            for (i, res) in self.residue_info.iter().enumerate() {
                for atom_idx in res.start_atom..(res.start_atom + res.num_atoms) {
                    if atom_idx >= data.len() {
                        continue;
                    }
                    let val = data[atom_idx];
                    match self.raw_atoms.atom_names[atom_idx].as_str() {
                        "N" => values[i * 5] = val,
                        "CA" => values[i * 5 + 1] = val,
                        "C" => values[i * 5 + 2] = val,
                        "CB" => values[i * 5 + idx_cb] = val,
                        "O" => values[i * 5 + idx_o] = val,
                        _ => {}
                    }
                }
            }
        }
        values
    }

    /// Extract epsilons at backbone positions (N_res * 5)
    pub fn extract_backbone_epsilons(&self, target: OutputFormatTarget) -> Vec<f32> {
        let mut values = vec![DEFAULT_EPSILON; self.num_residues * 5];
        let (idx_cb, idx_o) = match target {
            OutputFormatTarget::General => (3, 4),
            OutputFormatTarget::Mpnn => (4, 3),
        };
        if let Some(ref data) = self.raw_atoms.epsilons {
            for (i, res) in self.residue_info.iter().enumerate() {
                for atom_idx in res.start_atom..(res.start_atom + res.num_atoms) {
                    if atom_idx >= data.len() {
                        continue;
                    }
                    let val = data[atom_idx];
                    match self.raw_atoms.atom_names[atom_idx].as_str() {
                        "N" => values[i * 5] = val,
                        "CA" => values[i * 5 + 1] = val,
                        "C" => values[i * 5 + 2] = val,
                        "CB" => values[i * 5 + idx_cb] = val,
                        "O" => values[i * 5 + idx_o] = val,
                        _ => {}
                    }
                }
            }
        }
        values
    }

    /// Filter out solvent (`molecule_type == 2`) and/or non-protein `HETATM` atoms
    /// (`molecule_type == 1 | 3`) according to `spec`, preserving rescued protein
    /// `HETATM` residues (such as `MSE`/`HSD`, `molecule_type == 0`).
    ///
    /// Rebuilds residue/chain metadata only when at least one atom is dropped.
    pub fn filter_by_output_spec(
        self,
        spec: &crate::spec::OutputSpec,
        config: ResidueClassificationConfig,
    ) -> Result<Self, String> {
        let keep_hetatm = spec.keeps_hetatm();
        if !spec.remove_solvent && keep_hetatm {
            return Ok(self);
        }

        let n = self.raw_atoms.num_atoms;
        let keep_mask: Vec<bool> = (0..n)
            .map(|i| match self.molecule_type[i] {
                2 => !spec.remove_solvent,
                1 | 3 => keep_hetatm,
                _ => true,
            })
            .collect();

        let kept_count = keep_mask.iter().filter(|&&k| k).count();
        if kept_count == n {
            return Ok(self);
        }

        let filtered = self.raw_atoms.filter_atoms(|i| keep_mask[i]);
        Self::from_raw_with_config(filtered, config)
    }
}

/// File rank of each residue of `structure`, in residue order, for the formatted output.
///
/// `None` unless the structure came from a file in file order, and then one rank per
/// residue. A rank that does not fit in `i32` is an error, not a truncated value.
pub fn residue_file_ranks(structure: &ProcessedStructure) -> Result<Option<Vec<i32>>, String> {
    if structure.raw_atoms.residue_file_rank.is_none() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(structure.residue_info.len());
    for info in &structure.residue_info {
        let Some(rank) = info.file_rank else {
            return Err(format!(
                "residue {} {}{} has no file rank although its atoms are in file order",
                info.chain_id, info.res_id, info.insertion_code
            ));
        };
        let rank = i32::try_from(rank).map_err(|_| {
            format!(
                "file rank {rank} of residue {} does not fit in i32",
                info.res_id
            )
        })?;
        out.push(rank);
    }
    Ok(Some(out))
}

/// Rebuild ProcessedStructure and Bonds by sorting atoms to ensure contiguous residues.
/// This is necessary after adding atoms (like Hydrogens) which are appended to the end.
///
/// `config` must be the config the structure was first classified with. The rebuild
/// classifies residues again, so a different config (it used to be the default) would
/// silently re-type them, e.g. `ModifiedResidueTyping::Unknown` MSE back to MET.
pub fn rebuild_topology(
    structure: ProcessedStructure,
    bonds: Vec<[usize; 2]>,
    config: ResidueClassificationConfig,
) -> Result<(ProcessedStructure, Vec<[usize; 2]>), String> {
    let n = structure.raw_atoms.num_atoms;
    if n == 0 {
        return Ok((structure, bonds));
    }

    // 1. Create permutation
    let mut indices: Vec<usize> = (0..n).collect();

    // Sort key: (ChainID, ResID, InsertionCode, AtomOrder/Index)
    indices.sort_by(|&a, &b| {
        let chain_a = &structure.raw_atoms.chain_ids[a];
        let chain_b = &structure.raw_atoms.chain_ids[b];
        let res_a = structure.raw_atoms.res_ids[a];
        let res_b = structure.raw_atoms.res_ids[b];
        let icode_a = structure.raw_atoms.insertion_codes[a];
        let icode_b = structure.raw_atoms.insertion_codes[b];

        chain_a
            .cmp(chain_b)
            .then(res_a.cmp(&res_b))
            .then(icode_a.cmp(&icode_b))
            .then(a.cmp(&b)) // Stable relative order
    });

    // 2. Build mapping (Old -> New)
    let mut old_to_new = vec![0usize; n];
    for (new_idx, &old_idx) in indices.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
    }

    // 3. Permute RawAtomData while preserving TER boundaries in sorted residue order
    let ter_res_set: HashSet<usize> = structure.ter_positions.iter().copied().collect();
    let first_atom_to_res: HashMap<usize, usize> = structure
        .residue_info
        .iter()
        .enumerate()
        .map(|(r, info)| (info.start_atom, r))
        .collect();
    let old_molecule_type = structure.molecule_type;
    let old_raw = structure.raw_atoms;
    let mut new_raw = RawAtomData::with_capacity(n);
    // A permutation keeps every atom, so the flag's provenance carries over.
    new_raw.hetero_from_records = old_raw.hetero_from_records;
    // The ranks follow their atoms through the permutation (pushed by `push_atom_from`).
    new_raw.residue_file_rank = old_raw
        .residue_file_rank
        .as_ref()
        .map(|_| Vec::with_capacity(n));

    for (new_idx, &old_idx) in indices.iter().enumerate() {
        let ter = match first_atom_to_res.get(&old_idx) {
            Some(&r) => r > 0 && ter_res_set.contains(&r),
            None => {
                new_idx > 0
                    && old_molecule_type[old_idx] != 0
                    && old_raw.ter_before.get(old_idx).copied().unwrap_or(false)
            }
        };
        new_raw.push_atom_from(&old_raw, old_idx, ter);
    }

    // 4. Remap Bonds
    let mut new_bonds = Vec::with_capacity(bonds.len());
    for bond in bonds {
        let (i, j) = (bond[0], bond[1]);
        if i < n && j < n {
            new_bonds.push([old_to_new[i], old_to_new[j]]);
        }
    }

    // 5. Build new ProcessedStructure. Each residue keeps the rank its atoms carried.
    let new_structure = ProcessedStructure::from_raw_with_config(new_raw, config)?;

    Ok((new_structure, new_bonds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::AtomRecord;

    #[test]
    fn test_residue_grouping() {
        let mut raw = RawAtomData::with_capacity(6);

        // Add 2 residues (ALA and GLY) with 3 atoms each
        for i in 0..3 {
            raw.add_atom(AtomRecord {
                serial: i + 1,
                atom_name: if i == 0 {
                    "N".to_string()
                } else if i == 1 {
                    "CA".to_string()
                } else {
                    "C".to_string()
                },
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

        for i in 0..3 {
            raw.add_atom(AtomRecord {
                serial: i + 4,
                atom_name: if i == 0 {
                    "N".to_string()
                } else if i == 1 {
                    "CA".to_string()
                } else {
                    "C".to_string()
                },
                alt_loc: ' ',
                res_name: "GLY".to_string(),
                chain_id: "A".to_string(),
                res_seq: 2,
                i_code: ' ',
                x: i as f32 + 3.0,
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

        assert_eq!(processed.num_residues, 2);
        assert_eq!(processed.num_chains, 1);
        assert_eq!(processed.residue_info[0].res_name, "ALA");
        assert_eq!(processed.residue_info[1].res_name, "GLY");
        assert_eq!(processed.residue_info[0].num_atoms, 3);
        assert_eq!(processed.residue_info[1].num_atoms, 3);
    }

    #[test]
    fn test_multi_chain() {
        let mut raw = RawAtomData::with_capacity(2);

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

        assert_eq!(processed.num_residues, 2);
        assert_eq!(processed.num_chains, 2);
        assert!(processed.chain_indices.contains_key("A"));
        assert!(processed.chain_indices.contains_key("B"));
    }

    #[test]
    fn test_hetatm_grouping() {
        let mut raw = RawAtomData::with_capacity(5);

        // Protein residue (ATOM)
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

        // Ligand (HETATM, not water, multi-atom)
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "C1".to_string(),
            alt_loc: ' ',
            res_name: "LIG".to_string(),
            chain_id: "A".to_string(),
            res_seq: 100,
            i_code: ' ',
            x: 10.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });

        // Solvent (HETATM, water)
        raw.add_atom(AtomRecord {
            serial: 3,
            atom_name: "O".to_string(),
            alt_loc: ' ',
            res_name: "HOH".to_string(),
            chain_id: "A".to_string(),
            res_seq: 200,
            i_code: ' ',
            x: 20.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "O".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });

        // Ion (HETATM, single atom, short name)
        raw.add_atom(AtomRecord {
            serial: 4,
            atom_name: "ZN".to_string(),
            alt_loc: ' ',
            res_name: "ZN".to_string(),
            chain_id: "A".to_string(),
            res_seq: 300,
            i_code: ' ',
            x: 30.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "ZN".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });

        let processed = ProcessedStructure::from_raw(raw).unwrap();

        // Only protein residue in residue_info
        assert_eq!(processed.num_residues, 1);
        assert_eq!(processed.residue_info[0].res_name, "ALA");

        // Ligand grouping
        assert_eq!(processed.ligand_groups.len(), 1);
        assert_eq!(processed.ligand_groups[0].res_name, "LIG");

        // Solvent atoms
        assert_eq!(processed.solvent_atoms.len(), 1);

        // Ion atoms
        assert_eq!(processed.ion_atoms.len(), 1);

        // Molecule type assignment
        assert_eq!(processed.molecule_type[0], 0); // Protein
        assert_eq!(processed.molecule_type[1], 1); // Ligand
        assert_eq!(processed.molecule_type[2], 2); // Solvent
        assert_eq!(processed.molecule_type[3], 3); // Ion
    }

    /// Builds one residue's worth of AtomRecords from a bare atom-name list.
    /// Element is derived as the atom name's first character, which is
    /// correct for every heavy-atom name used by these tests (no hydrogens
    /// are constructed here, so the element != "H" filter in `from_raw` is a
    /// no-op by construction -- exactly what these tests want to exercise).
    fn make_residue_atoms(
        res_name: &str,
        atom_names: &[&str],
        is_hetatm: bool,
        serial_start: i32,
    ) -> Vec<AtomRecord> {
        atom_names
            .iter()
            .enumerate()
            .map(|(i, name)| AtomRecord {
                serial: serial_start + i as i32,
                atom_name: name.to_string(),
                alt_loc: ' ',
                res_name: res_name.to_string(),
                chain_id: "A".to_string(),
                res_seq: 1,
                i_code: ' ',
                x: i as f32,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: name[0..1].to_string(),
                charge: None,
                radius: None,
                is_hetatm,
            })
            .collect()
    }

    #[test]
    fn test_charmm_his_variant_recognized_as_protein_via_alias() {
        // Real CHARMM HSD: exactly His's heavy-atom set, tagged HETATM (as
        // real QM/MM structure-prep tools commonly do) -- must resolve to HIS
        // under the default (Standard) config, not be dropped as a ligand.
        let his_atoms = crate::chem::residues::get_residue_atoms()["HIS"].clone();
        let mut raw = RawAtomData::with_capacity(his_atoms.len());
        for atom in make_residue_atoms("HSD", &his_atoms, true, 1) {
            raw.add_atom(atom);
        }

        let processed = ProcessedStructure::from_raw(raw).unwrap();

        assert_eq!(processed.num_residues, 1);
        assert!(
            processed.ligand_groups.is_empty(),
            "HSD must not be dropped as a ligand"
        );
        assert_eq!(
            processed.residue_info[0].res_name, "HSD",
            "original name must be preserved"
        );
        let his_idx = build_resname_to_idx()["HIS"];
        assert_eq!(processed.residue_info[0].res_type, his_idx);
        assert_eq!(processed.molecule_type[0], 0);
    }

    #[test]
    fn test_real_ccd_collision_recognized_as_protein_but_not_misaliased() {
        // Real CCD CYM is S-methylcysteine: CYS's heavy atoms plus an extra
        // methyl carbon ("CM"). Must NOT be aliased to CYS (the atom check
        // rejects it), but IS a genuine CCD peptide-linking residue, so it
        // should still land in residue_info (as UNK type), not ligand_groups.
        let mut atoms: Vec<&str> = crate::chem::residues::get_residue_atoms()["CYS"].clone();
        atoms.push("CM");
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for atom in make_residue_atoms("CYM", &atoms, true, 1) {
            raw.add_atom(atom);
        }

        let processed = ProcessedStructure::from_raw(raw).unwrap();

        assert_eq!(processed.num_residues, 1);
        assert!(processed.ligand_groups.is_empty());
        assert_eq!(processed.residue_info[0].res_name, "CYM");
        assert_eq!(
            processed.residue_info[0].res_type, UNK_RESTYPE_INDEX,
            "must not be misaliased to CYS's type"
        );
    }

    #[test]
    fn test_unrelated_ccd_ligand_with_variant_name_stays_a_ligand() {
        // Stand-in for the REAL CCD HSD (an unrelated small molecule, NOT
        // histidine) -- atom names that don't remotely match His's imidazole
        // ring template. Real CCD also says HSD is NON-POLYMER, so this must
        // land in ligand_groups, not be aliased and not be CCD-rescued.
        let atoms = ["C1", "C2", "O1", "O2", "O3"];
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for atom in make_residue_atoms("HSD", &atoms, true, 1) {
            raw.add_atom(atom);
        }

        let processed = ProcessedStructure::from_raw(raw).unwrap();

        assert_eq!(processed.num_residues, 0);
        assert_eq!(processed.ligand_groups.len(), 1);
        assert_eq!(processed.ligand_groups[0].res_name, "HSD");
    }

    #[test]
    fn test_force_field_prepped_convention_trusts_alias_unconditionally() {
        // Same mismatched atom set as the collision test above, but under
        // ForceFieldPrepped the caller asserts the file's provenance is known
        // simulation output -- the alias should apply with no atom check.
        let mut atoms: Vec<&str> = crate::chem::residues::get_residue_atoms()["CYS"].clone();
        atoms.push("CM");
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for atom in make_residue_atoms("CYM", &atoms, true, 1) {
            raw.add_atom(atom);
        }

        let config = ResidueClassificationConfig {
            naming_convention: ResidueNamingConvention::ForceFieldPrepped,
            alias_match: AliasMatchConfig::default(),
            modified_residue_typing: ModifiedResidueTyping::default(),
        };
        let processed = ProcessedStructure::from_raw_with_config(raw, config).unwrap();

        assert_eq!(processed.num_residues, 1);
        assert!(processed.ligand_groups.is_empty());
        let cys_idx = build_resname_to_idx()["CYS"];
        assert_eq!(processed.residue_info[0].res_type, cys_idx);
    }

    fn mse_structure(config: ResidueClassificationConfig) -> ProcessedStructure {
        let atoms = ["N", "CA", "C", "O", "CB", "CG", "SE", "CE"];
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for atom in make_residue_atoms("MSE", &atoms, true, 1) {
            raw.add_atom(atom);
        }
        ProcessedStructure::from_raw_with_config(raw, config).unwrap()
    }

    #[test]
    fn test_mse_unknown_typing_is_unk_and_keeps_name() {
        // The option reproduces the pre-0.2.0 typing: a CCD-recognised protein residue
        // with no table entry gets UNK_RESTYPE_INDEX, and the as-read name survives.
        let config = ResidueClassificationConfig {
            modified_residue_typing: ModifiedResidueTyping::Unknown,
            ..Default::default()
        };
        let processed = mse_structure(config);

        assert_eq!(processed.num_residues, 1);
        assert!(processed.ligand_groups.is_empty());
        assert_eq!(processed.molecule_type[0], 0);
        assert_eq!(processed.residue_info[0].res_name, "MSE");
        assert_eq!(processed.residue_info[0].res_type, UNK_RESTYPE_INDEX);
        // Negative control: the default still types it MET, so the option is what moved it.
        let default_typed = mse_structure(ResidueClassificationConfig::default());
        assert_eq!(
            default_typed.residue_info[0].res_type,
            build_resname_to_idx()["MET"]
        );
        assert_ne!(
            default_typed.residue_info[0].res_type,
            processed.residue_info[0].res_type
        );
    }

    #[test]
    fn test_modified_residue_typing_from_name() {
        assert_eq!(
            ModifiedResidueTyping::from_name("parent_residue"),
            Ok(ModifiedResidueTyping::ParentResidue)
        );
        assert_eq!(
            ModifiedResidueTyping::from_name("unknown"),
            Ok(ModifiedResidueTyping::Unknown)
        );
        for typing in [
            ModifiedResidueTyping::ParentResidue,
            ModifiedResidueTyping::Unknown,
        ] {
            assert_eq!(
                ModifiedResidueTyping::from_name(typing.as_name()),
                Ok(typing)
            );
        }
        let err = ModifiedResidueTyping::from_name("met").unwrap_err();
        assert!(
            err.contains("parent_residue") && err.contains("unknown"),
            "{err}"
        );
    }

    #[test]
    fn test_mse_recognized_as_protein_via_ccd_alone() {
        // MSE (selenomethionine) is deliberately NOT in the alias table --
        // it's an unambiguous, genuine CCD entry, so the CCD path (Part 2)
        // alone must recognize it as protein, regardless of HETATM tagging.
        let atoms = ["N", "CA", "C", "O", "CB", "CG", "SE", "CE"];
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for atom in make_residue_atoms("MSE", &atoms, true, 1) {
            raw.add_atom(atom);
        }

        let processed = ProcessedStructure::from_raw(raw).unwrap();

        assert_eq!(processed.num_residues, 1);
        assert!(processed.ligand_groups.is_empty());
        assert_eq!(processed.residue_info[0].res_name, "MSE");
        assert_eq!(
            processed.residue_info[0].res_type,
            build_resname_to_idx()["MET"]
        );
        assert_eq!(processed.molecule_type[0], 0);
    }

    #[test]
    fn test_rebuild_topology_keeps_icode_residues_contiguous() {
        // Must-fire (#3592): residues 52, 52A, 52B share res_seq=52 with different
        // insertion codes. Appended atoms (such as added hydrogens) at the end of
        // RawAtomData must sort into their respective insertion-code residue block,
        // not after all 52/52A/52B heavy atoms.
        let mut raw = RawAtomData::new();
        for (serial, atom_name, res_name, i_code, elem) in [
            (1, "CA", "GLY", ' ', "C"),
            (2, "CA", "SER", 'A', "C"),
            (3, "CA", "THR", 'B', "C"),
            // Appended hydrogens at the end (as add_hydrogens produces):
            (4, "HA", "GLY", ' ', "H"),
            (5, "HA", "SER", 'A', "H"),
            (6, "HA", "THR", 'B', "H"),
        ] {
            raw.add_atom(AtomRecord {
                serial,
                atom_name: atom_name.to_string(),
                alt_loc: ' ',
                res_name: res_name.to_string(),
                chain_id: "A".to_string(),
                res_seq: 52,
                i_code,
                x: serial as f32,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: elem.to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }
        let structure = ProcessedStructure::from_raw(raw).unwrap();
        let bonds = vec![[0, 3], [1, 4], [2, 5]];
        let (rebuilt, rebuilt_bonds) =
            rebuild_topology(structure, bonds, ResidueClassificationConfig::default()).unwrap();

        let keys: Vec<(i32, char, &str)> = (0..rebuilt.raw_atoms.num_atoms)
            .map(|i| {
                (
                    rebuilt.raw_atoms.res_ids[i],
                    rebuilt.raw_atoms.insertion_codes[i],
                    rebuilt.raw_atoms.atom_names[i].as_str(),
                )
            })
            .collect();
        assert_eq!(
            keys,
            vec![
                (52, ' ', "CA"),
                (52, ' ', "HA"),
                (52, 'A', "CA"),
                (52, 'A', "HA"),
                (52, 'B', "CA"),
                (52, 'B', "HA"),
            ]
        );
        assert_eq!(rebuilt.residue_info.len(), 3);
        for res in &rebuilt.residue_info {
            assert_eq!(res.num_atoms, 2);
            for &icode in
                &rebuilt.raw_atoms.insertion_codes[res.start_atom..(res.start_atom + res.num_atoms)]
            {
                assert_eq!(icode, res.insertion_code);
            }
        }
        assert_eq!(rebuilt_bonds, vec![[0, 1], [2, 3], [4, 5]]);
    }

    #[test]
    fn test_rebuild_topology_non_icode_unchanged() {
        // Must-not-fire (#3592): when all insertion codes are blank (' '),
        // rebuild_topology preserves the exact relative order by (chain, res_id, index).
        let mut raw = RawAtomData::new();
        for (serial, res_seq, atom_name, elem) in [
            (1, 1, "N", "N"),
            (2, 1, "CA", "C"),
            (3, 2, "N", "N"),
            (4, 2, "CA", "C"),
            (5, 1, "H", "H"),
            (6, 2, "H", "H"),
        ] {
            raw.add_atom(AtomRecord {
                serial,
                atom_name: atom_name.to_string(),
                alt_loc: ' ',
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq,
                i_code: ' ',
                x: serial as f32,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: elem.to_string(),
                charge: None,
                radius: None,
                is_hetatm: false,
            });
        }
        let structure = ProcessedStructure::from_raw(raw).unwrap();
        let bonds = vec![[0, 4], [2, 5]];
        let (rebuilt, rebuilt_bonds) =
            rebuild_topology(structure, bonds, ResidueClassificationConfig::default()).unwrap();

        let keys: Vec<(i32, &str)> = (0..rebuilt.raw_atoms.num_atoms)
            .map(|i| {
                (
                    rebuilt.raw_atoms.res_ids[i],
                    rebuilt.raw_atoms.atom_names[i].as_str(),
                )
            })
            .collect();
        assert_eq!(
            keys,
            vec![(1, "N"), (1, "CA"), (1, "H"), (2, "N"), (2, "CA"), (2, "H"),]
        );
        assert_eq!(rebuilt_bonds, vec![[0, 2], [3, 5]]);
    }

    fn make_mixed_hetatm_raw() -> RawAtomData {
        let mut raw = RawAtomData::new();
        // Protein residue (ATOM)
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
        // Rescued protein HETATM (MSE)
        for (i, (name, elem)) in [
            ("N", "N"),
            ("CA", "C"),
            ("C", "C"),
            ("O", "O"),
            ("CB", "C"),
            ("CG", "C"),
            ("SE", "SE"),
            ("CE", "C"),
        ]
        .iter()
        .enumerate()
        {
            raw.add_atom(AtomRecord {
                serial: 2 + i as i32,
                atom_name: (*name).to_string(),
                alt_loc: ' ',
                res_name: "MSE".to_string(),
                chain_id: "A".to_string(),
                res_seq: 2,
                i_code: ' ',
                x: 2.0 + i as f32,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: (*elem).to_string(),
                charge: None,
                radius: None,
                is_hetatm: true,
            });
        }
        // Ligand (HETATM, molecule_type == 1)
        raw.add_atom(AtomRecord {
            serial: 10,
            atom_name: "C1".to_string(),
            alt_loc: ' ',
            res_name: "LIG".to_string(),
            chain_id: "A".to_string(),
            res_seq: 100,
            i_code: ' ',
            x: 20.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });
        raw.add_atom(AtomRecord {
            serial: 11,
            atom_name: "C2".to_string(),
            alt_loc: ' ',
            res_name: "LIG".to_string(),
            chain_id: "A".to_string(),
            res_seq: 100,
            i_code: ' ',
            x: 21.5,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });
        // Ion (HETATM, molecule_type == 3)
        raw.add_atom(AtomRecord {
            serial: 12,
            atom_name: "ZN".to_string(),
            alt_loc: ' ',
            res_name: "ZN".to_string(),
            chain_id: "A".to_string(),
            res_seq: 200,
            i_code: ' ',
            x: 30.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "ZN".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });
        // Solvent (HETATM, molecule_type == 2)
        raw.add_atom(AtomRecord {
            serial: 13,
            atom_name: "O".to_string(),
            alt_loc: ' ',
            res_name: "HOH".to_string(),
            chain_id: "A".to_string(),
            res_seq: 300,
            i_code: ' ',
            x: 40.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "O".to_string(),
            charge: None,
            radius: None,
            is_hetatm: true,
        });
        raw
    }

    #[test]
    fn test_filter_by_output_spec_default_preserves_all() {
        let cfg = ResidueClassificationConfig::default();
        let structure = ProcessedStructure::from_raw_with_config(make_mixed_hetatm_raw(), cfg)
            .unwrap()
            .filter_by_output_spec(&crate::spec::OutputSpec::default(), cfg)
            .unwrap();
        assert_eq!(structure.raw_atoms.num_atoms, 13);
        assert_eq!(structure.solvent_atoms.len(), 1);
        assert_eq!(structure.ion_atoms.len(), 1);
        assert_eq!(structure.ligand_groups.len(), 1);
        assert_eq!(structure.num_residues, 2);
    }

    #[test]
    fn test_filter_by_output_spec_remove_solvent_only() {
        let cfg = ResidueClassificationConfig::default();
        let spec = crate::spec::OutputSpec {
            remove_solvent: true,
            ..Default::default()
        };
        let structure = ProcessedStructure::from_raw_with_config(make_mixed_hetatm_raw(), cfg)
            .unwrap()
            .filter_by_output_spec(&spec, cfg)
            .unwrap();
        assert_eq!(structure.raw_atoms.num_atoms, 12);
        assert!(structure.solvent_atoms.is_empty());
        assert_eq!(structure.ion_atoms.len(), 1);
        assert_eq!(structure.ligand_groups.len(), 1);
        assert_eq!(structure.num_residues, 2);
    }

    #[test]
    fn test_filter_by_output_spec_exclude_hetatm_keeps_rescued_mse() {
        let cfg = ResidueClassificationConfig::default();
        for spec in [
            crate::spec::OutputSpec {
                include_hetatm: false,
                ..Default::default()
            },
            crate::spec::OutputSpec {
                remove_hetatm: true,
                ..Default::default()
            },
        ] {
            let structure = ProcessedStructure::from_raw_with_config(make_mixed_hetatm_raw(), cfg)
                .unwrap()
                .filter_by_output_spec(&spec, cfg)
                .unwrap();
            assert_eq!(structure.raw_atoms.num_atoms, 10);
            assert!(structure.ligand_groups.is_empty());
            assert!(structure.ion_atoms.is_empty());
            assert_eq!(structure.solvent_atoms.len(), 1);
            assert_eq!(structure.num_residues, 2);
            assert_eq!(structure.residue_info[1].res_name, "MSE");
        }
    }

    #[test]
    fn test_rebuild_topology_guards_shorter_optional_physics_vectors() {
        let cfg = ResidueClassificationConfig::default();
        let mut raw = RawAtomData::new();
        // Two heavy atoms with PQR-style charges/radii (and sigmas/epsilons),
        // followed by an appended H atom that has no entries in those vectors.
        for (serial, res_seq, atom_name, elem, charge, radius) in [
            (1, 1, "CA", "C", Some(-0.25), Some(1.7)),
            (2, 2, "CA", "C", Some(0.5), Some(1.8)),
        ] {
            raw.add_atom(AtomRecord {
                serial,
                atom_name: atom_name.to_string(),
                alt_loc: ' ',
                res_name: "ALA".to_string(),
                chain_id: "A".to_string(),
                res_seq,
                i_code: ' ',
                x: serial as f32,
                y: 0.0,
                z: 0.0,
                occupancy: 1.0,
                temp_factor: 20.0,
                element: elem.to_string(),
                charge,
                radius,
                is_hetatm: false,
            });
        }
        raw.sigmas = Some(vec![3.1, 3.2]);
        raw.epsilons = Some(vec![0.1, 0.2]);
        // Append H atom belonging to residue 1 without pushing to charges/radii/sigmas/epsilons
        raw.add_atom(AtomRecord {
            serial: 3,
            atom_name: "H1".to_string(),
            alt_loc: ' ',
            res_name: "ALA".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 1.5,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: "H".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });

        let structure = ProcessedStructure::from_raw_with_config(raw, cfg).unwrap();
        let (rebuilt, _) = rebuild_topology(structure, vec![[0, 2]], cfg).unwrap();

        assert_eq!(rebuilt.raw_atoms.num_atoms, 3);
        assert_eq!(rebuilt.raw_atoms.atom_names, vec!["CA", "H1", "CA"]);
        assert_eq!(
            rebuilt.raw_atoms.charges.as_deref(),
            Some(&[-0.25, 0.0, 0.5][..])
        );
        assert_eq!(
            rebuilt.raw_atoms.radii.as_deref(),
            Some(&[1.7, 0.0, 1.8][..])
        );
        assert_eq!(
            rebuilt.raw_atoms.sigmas.as_deref(),
            Some(&[3.1, 0.0, 3.2][..])
        );
        assert_eq!(
            rebuilt.raw_atoms.epsilons.as_deref(),
            Some(&[0.1, 0.0, 0.2][..])
        );
    }

    fn mk_backbone_atom(
        serial: i32,
        atom_name: &str,
        res_name: &str,
        chain_id: &str,
        res_seq: i32,
        is_hetatm: bool,
    ) -> AtomRecord {
        AtomRecord {
            serial,
            atom_name: atom_name.to_string(),
            alt_loc: ' ',
            res_name: res_name.to_string(),
            chain_id: chain_id.to_string(),
            res_seq,
            i_code: ' ',
            x: serial as f32,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: atom_name.chars().next().unwrap_or('C').to_string(),
            charge: None,
            radius: None,
            is_hetatm,
        }
    }

    #[test]
    fn test_out_of_order_chain_ter_preserved_and_survives_rebuild_topology() {
        // Out-of-order residue numbering in a single chain: 51-52, TER, 1-2.
        let mut raw = RawAtomData::new();
        raw.add_atom(mk_backbone_atom(1, "CA", "ALA", "A", 51, false));
        raw.add_atom(mk_backbone_atom(2, "CA", "ALA", "A", 52, false));
        raw.add_atom_with_ter(mk_backbone_atom(3, "CA", "ALA", "A", 1, false), true);
        raw.add_atom(mk_backbone_atom(4, "CA", "ALA", "A", 2, false));

        let cfg = ResidueClassificationConfig::default();
        let processed = ProcessedStructure::from_raw_with_config(raw, cfg).unwrap();
        let res_ids: Vec<i32> = processed.residue_info.iter().map(|r| r.res_id).collect();
        assert_eq!(res_ids, vec![1, 2, 51, 52]);
        // Boundary r=2 separates res 2 (post-TER segment) from res 51 (pre-TER segment).
        assert_eq!(processed.ter_positions, vec![2]);

        // Appending a hydrogen atom and rebuilding topology must keep the TER boundary at r=2
        // and must NOT leave a stray ter_before[0] = true on res 1.
        let mut with_h = processed;
        with_h
            .raw_atoms
            .add_atom(mk_backbone_atom(5, "HA", "ALA", "A", 1, false));
        with_h.molecule_type.push(0);
        let (rebuilt, _) = rebuild_topology(with_h, vec![[2, 4]], cfg).unwrap();
        assert_eq!(rebuilt.ter_positions, vec![2]);
        assert!(!rebuilt.raw_atoms.ter_before[0]);
        assert_eq!(
            rebuilt.raw_atoms.ter_before.iter().filter(|&&b| b).count(),
            1
        );
    }

    #[test]
    fn test_filter_by_output_spec_propagates_ter_across_dropped_solvent_and_hetatm() {
        let mut raw = RawAtomData::new();
        // Leading water with TER before first protein residue (dropped -> ter_before[0] stays false)
        raw.add_atom(mk_backbone_atom(1, "O", "HOH", "A", 900, true));
        raw.add_atom_with_ter(mk_backbone_atom(2, "CA", "ALA", "A", 1, false), true);
        // TER followed by dropped water before next protein residue -> TER propagates to res 2
        raw.add_atom_with_ter(mk_backbone_atom(3, "O", "HOH", "A", 901, true), true);
        raw.add_atom(mk_backbone_atom(4, "CA", "GLY", "A", 2, false));
        // Dropped ligand followed by TER before res 3 -> TER propagates to res 3
        raw.add_atom(mk_backbone_atom(5, "C1", "LIG", "A", 902, true));
        raw.add_atom(mk_backbone_atom(6, "C2", "LIG", "A", 902, true));
        raw.add_atom_with_ter(mk_backbone_atom(7, "CA", "SER", "A", 3, false), true);

        let cfg = ResidueClassificationConfig::default();
        let spec = crate::spec::OutputSpec {
            remove_solvent: true,
            remove_hetatm: true,
            ..Default::default()
        };
        let filtered = ProcessedStructure::from_raw_with_config(raw, cfg)
            .unwrap()
            .filter_by_output_spec(&spec, cfg)
            .unwrap();

        assert_eq!(filtered.raw_atoms.num_atoms, 3);
        assert_eq!(filtered.raw_atoms.ter_before, vec![false, true, true]);
        assert_eq!(filtered.ter_positions, vec![1, 2]);
    }
}

#[cfg(test)]
mod atom_residue_rows_tests {
    use super::*;
    use crate::structure::AtomRecord;

    fn atom(
        serial: i32,
        name: &str,
        res: &str,
        chain: &str,
        seq: i32,
        icode: char,
        hetatm: bool,
    ) -> AtomRecord {
        AtomRecord {
            serial,
            atom_name: name.to_string(),
            alt_loc: ' ',
            res_name: res.to_string(),
            chain_id: chain.to_string(),
            res_seq: seq,
            i_code: icode,
            x: serial as f32,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: name.chars().next().unwrap().to_string(),
            charge: None,
            radius: None,
            is_hetatm: hetatm,
        }
    }

    fn build(atoms: Vec<AtomRecord>) -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for a in atoms {
            raw.add_atom(a);
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    /// Every atom with a row sits in that row's residue, and every row is named by its atoms.
    fn assert_rows_match_keys(p: &ProcessedStructure, rows: &[Option<usize>]) {
        for (i, row) in rows.iter().enumerate() {
            if let Some(r) = row {
                let res = &p.residue_info[*r];
                assert_eq!(res.chain_id, p.raw_atoms.chain_ids[i], "atom {i}: chain");
                assert_eq!(res.res_id, p.raw_atoms.res_ids[i], "atom {i}: number");
                assert_eq!(
                    res.insertion_code, p.raw_atoms.insertion_codes[i],
                    "atom {i}: icode"
                );
            }
        }
    }

    #[test]
    fn contiguous_residues_map_to_their_rows() {
        let p = build(vec![
            atom(1, "N", "ALA", "A", 1, ' ', false),
            atom(2, "CA", "ALA", "A", 1, ' ', false),
            atom(3, "N", "GLY", "A", 2, ' ', false),
        ]);
        let rows = p.atom_residue_rows();
        assert_eq!(rows, vec![Some(0), Some(0), Some(1)]);
        assert_rows_match_keys(&p, &rows);
    }

    #[test]
    fn scattered_atoms_of_one_residue_share_its_row() {
        // ALA 1 has atoms 0 and 2 in the file; GLY 2 sits between them.
        let p = build(vec![
            atom(1, "N", "ALA", "A", 1, ' ', false),
            atom(2, "N", "GLY", "A", 2, ' ', false),
            atom(3, "C", "ALA", "A", 1, ' ', false),
        ]);
        let rows = p.atom_residue_rows();
        assert_eq!(rows, vec![Some(0), Some(1), Some(0)]);
        assert_rows_match_keys(&p, &rows);
    }

    #[test]
    fn descending_insertion_codes_map_by_code_not_file_order() {
        // 6B is read before 6A. Rows are sorted by insertion code, so 6A is row 0.
        let p = build(vec![
            atom(1, "N", "SER", "A", 6, 'B', false),
            atom(2, "N", "ILE", "A", 6, 'A', false),
            atom(3, "C", "SER", "A", 6, 'B', false),
        ]);
        let rows = p.atom_residue_rows();
        assert_eq!(rows, vec![Some(1), Some(0), Some(1)]);
        assert_rows_match_keys(&p, &rows);
    }

    #[test]
    fn chain_b_before_chain_a_maps_each_atom_to_its_chain() {
        let p = build(vec![
            atom(1, "N", "ALA", "B", 1, ' ', false),
            atom(2, "N", "SER", "A", 1, ' ', false),
            atom(3, "C", "ALA", "B", 1, ' ', false),
        ]);
        let rows = p.atom_residue_rows();
        assert_eq!(rows[0], rows[2]);
        assert_ne!(rows[0], rows[1]);
        assert_rows_match_keys(&p, &rows);
    }

    #[test]
    fn a_water_is_in_no_row() {
        let p = build(vec![
            atom(1, "N", "ALA", "A", 1, ' ', false),
            atom(2, "O", "HOH", "A", 100, ' ', true),
        ]);
        let rows = p.atom_residue_rows();
        assert_eq!(rows, vec![Some(0), None]);
        assert_rows_match_keys(&p, &rows);
    }
}

#[cfg(test)]
mod file_rank_tests {
    //! Residue file rank (FR-13, FR-14). Expected ranks are written by hand from the atom order.
    use super::*;
    use crate::spec::OutputSpec;
    use crate::structure::AtomRecord;

    fn rec(name: &str, res: &str, chain: &str, seq: i32, icode: char, hetatm: bool) -> AtomRecord {
        AtomRecord {
            serial: 0,
            atom_name: name.to_string(),
            alt_loc: ' ',
            res_name: res.to_string(),
            chain_id: chain.to_string(),
            res_seq: seq,
            i_code: icode,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 20.0,
            element: name.chars().next().unwrap().to_string(),
            charge: None,
            radius: None,
            is_hetatm: hetatm,
        }
    }

    fn raw_of(recs: Vec<AtomRecord>, file_order: bool) -> RawAtomData {
        let mut raw = RawAtomData::with_capacity(recs.len());
        for r in recs {
            raw.add_atom(r);
        }
        if file_order {
            raw.assign_file_ranks(&[]).unwrap();
        }
        raw
    }

    /// (residue number, insertion code, file rank) of each protein residue, in returned order.
    fn ranks(p: &ProcessedStructure) -> Vec<(i32, char, Option<usize>)> {
        p.residue_info
            .iter()
            .map(|r| (r.res_id, r.insertion_code, r.file_rank))
            .collect()
    }

    #[test]
    fn dropping_a_residue_before_the_rank_is_counted_keeps_later_ranks() {
        // The altloc failure: a residue only present in an altloc filter's dropped atoms must
        // not shift the ranks after it. Ranks are assigned on the whole file, then the filter runs.
        let recs = vec![
            rec("N", "ALA", "A", 1, ' ', false),
            rec("O", "HOH", "A", 100, ' ', true),
            rec("N", "ALA", "A", 2, ' ', false),
        ];
        let mut raw = raw_of(recs, false);
        raw.assign_file_ranks(&[]).unwrap();
        let kept = raw.filter_atoms(|i| raw.res_names[i] != "HOH");
        let p = ProcessedStructure::from_raw(kept).unwrap();
        assert_eq!(ranks(&p), vec![(1, ' ', Some(0)), (2, ' ', Some(2))]);
    }

    #[test]
    fn a_residue_with_atoms_of_two_ranks_is_an_error() {
        let recs = vec![
            rec("N", "ALA", "A", 1, ' ', false),
            rec("CA", "ALA", "A", 1, ' ', false),
        ];
        let mut raw = raw_of(recs, false);
        raw.residue_file_rank = Some(vec![0, 1]);
        assert!(ProcessedStructure::from_raw(raw).is_err());
    }

    #[test]
    fn rank_is_file_position_of_first_atom_and_water_counts() {
        // File: residue 5, water 100, residue 6, then a second block of residue 5.
        let recs = vec![
            rec("N", "ALA", "A", 5, ' ', false),
            rec("O", "HOH", "A", 100, ' ', true),
            rec("N", "ALA", "A", 6, ' ', false),
            rec("CA", "ALA", "A", 5, ' ', false),
        ];
        let p = ProcessedStructure::from_raw(raw_of(recs, true)).unwrap();
        // Returned sorted: 5 then 6. Ranks: 5 -> 0, water -> 1, 6 -> 2.
        assert_eq!(ranks(&p), vec![(5, ' ', Some(0)), (6, ' ', Some(2))]);
    }

    #[test]
    fn insertion_codes_are_separate_residues_with_their_own_rank() {
        // File: 112B, 112A, 112. Returned sorted: 112 (blank), 112A, 112B.
        let recs = vec![
            rec("N", "ALA", "A", 112, 'B', false),
            rec("N", "ALA", "A", 112, 'A', false),
            rec("N", "ALA", "A", 112, ' ', false),
        ];
        let p = ProcessedStructure::from_raw(raw_of(recs, true)).unwrap();
        assert_eq!(
            ranks(&p),
            vec![
                (112, ' ', Some(2)),
                (112, 'A', Some(1)),
                (112, 'B', Some(0))
            ]
        );
    }

    #[test]
    fn no_file_order_gives_no_rank() {
        let recs = vec![
            rec("N", "ALA", "A", 2, ' ', false),
            rec("N", "ALA", "A", 1, ' ', false),
        ];
        let p = ProcessedStructure::from_raw(raw_of(recs, false)).unwrap();
        assert_eq!(ranks(&p), vec![(1, ' ', None), (2, ' ', None)]);
    }

    #[test]
    fn filter_by_output_spec_keeps_ranks_with_gaps() {
        // File: residue 1, water 100, residue 2. Removing the water leaves ranks 0 and 2.
        let recs = vec![
            rec("N", "ALA", "A", 1, ' ', false),
            rec("O", "HOH", "A", 100, ' ', true),
            rec("N", "ALA", "A", 2, ' ', false),
        ];
        let p = ProcessedStructure::from_raw(raw_of(recs, true)).unwrap();
        let spec = OutputSpec {
            remove_solvent: true,
            ..Default::default()
        };
        let filtered = p
            .filter_by_output_spec(&spec, ResidueClassificationConfig::default())
            .unwrap();
        assert_eq!(filtered.raw_atoms.num_atoms, 2);
        assert_eq!(ranks(&filtered), vec![(1, ' ', Some(0)), (2, ' ', Some(2))]);
    }

    #[test]
    fn rebuild_topology_keeps_each_residue_rank_when_atoms_are_resorted() {
        // File: residue 2 (N), residue 1 (N), residue 2 (CA). Residue 2 is in two blocks, so
        // rebuild_topology moves its atoms. Ranks: 2 -> 0, 1 -> 1, and they must stay so.
        let recs = vec![
            rec("N", "ALA", "A", 2, ' ', false),
            rec("N", "ALA", "A", 1, ' ', false),
            rec("CA", "ALA", "A", 2, ' ', false),
        ];
        let p = ProcessedStructure::from_raw(raw_of(recs, true)).unwrap();
        assert_eq!(ranks(&p), vec![(1, ' ', Some(1)), (2, ' ', Some(0))]);
        let (rebuilt, _) =
            rebuild_topology(p, Vec::new(), ResidueClassificationConfig::default()).unwrap();
        assert_eq!(ranks(&rebuilt), vec![(1, ' ', Some(1)), (2, ' ', Some(0))]);
    }

    #[test]
    fn rebuild_topology_without_file_order_stays_none() {
        let recs = vec![
            rec("N", "ALA", "A", 2, ' ', false),
            rec("N", "ALA", "A", 1, ' ', false),
            rec("CA", "ALA", "A", 2, ' ', false),
        ];
        let p = ProcessedStructure::from_raw(raw_of(recs, false)).unwrap();
        let (rebuilt, _) =
            rebuild_topology(p, Vec::new(), ResidueClassificationConfig::default()).unwrap();
        assert_eq!(ranks(&rebuilt), vec![(1, ' ', None), (2, ' ', None)]);
    }
}
