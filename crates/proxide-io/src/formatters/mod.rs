//! Coordinate formatters for protein structures
//!
//! This module provides formatters to convert ProcessedStructure into various
//! standard coordinate representations (Atom37, Atom14, Full, Custom, etc.)

pub mod atom14;
pub mod atom37;
pub mod backbone;
pub mod cache;
pub mod custom;
pub mod full;
#[cfg(test)]
pub(crate) mod icode_fixture;
pub mod residue_policy;

pub use atom14::Atom14Formatter;
pub use atom37::Atom37Formatter;
pub use backbone::BackboneFormatter;
pub use cache::{get_cached, insert_cached, CacheKey, CachedStructure, FullPerAtom};
pub use full::FullFormatter;
// Note: CustomFormatter and cache_size/clear_cache are available but not re-exported
// Use formatters::custom::CustomFormatter or formatters::cache::* directly if needed

/// Format `(residue_index, res_name)` diagnostic entries into `(count, summary)`.
///
/// Renders up to 10 entries (`RES#0XYZ, ...`) with a ` (+N more)` suffix when truncated.
pub fn format_residue_summary(residues: &[(usize, String)]) -> (usize, String) {
    let count = residues.len();
    let names: Vec<String> = residues
        .iter()
        .take(10)
        .map(|(idx, name)| format!("RES#{}{}", idx, name))
        .collect();
    let suffix = if count > 10 {
        format!(" (+{} more)", count - 10)
    } else {
        String::new()
    };
    (count, format!("{}{}", names.join(", "), suffix))
}
