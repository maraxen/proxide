pub mod capping;
pub mod capping_groups;
pub mod disulfide;
pub mod hydrogens;
pub mod stereo;

use crate::models::Residue;

/// One atom of a topology, named by its residue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomId {
    pub chain: String,
    pub res_id: i32,
    pub insertion_code: char,
    pub atom: String,
}

impl AtomId {
    pub(crate) fn new(chain: &str, residue: &Residue, atom: &str) -> Self {
        Self {
            chain: chain.to_string(),
            res_id: residue.res_id,
            insertion_code: residue.insertion_code,
            atom: atom.to_string(),
        }
    }
}

/// True if the residue has all of the backbone atoms N, CA and C.
pub(crate) fn has_backbone(residue: &Residue) -> bool {
    ["N", "CA", "C"]
        .iter()
        .all(|name| residue.atoms.iter().any(|a| a.name == *name))
}

/// Indices of the first and last residues of a chain that have N, CA and C.
pub(crate) fn chain_ends(residues: &[Residue]) -> Option<(usize, usize)> {
    Some((
        residues.iter().position(has_backbone)?,
        residues.iter().rposition(has_backbone)?,
    ))
}
