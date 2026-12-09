pub mod altloc;
pub mod residues;
pub use altloc::{
    resolve_altlocs, resolve_altlocs_keep_mask, resolve_altlocs_with_models, AltlocMode,
};
pub use residues::{
    ModifiedResidueTyping, ProcessedStructure, ResidueClassificationConfig, ResidueId, ResidueInfo,
};
