//! Three-letter <-> one-letter amino acid code lookup.
//!
//! Built on the canonical [`proxide_core::chem::residues::RESTYPE_1TO3`]
//! table rather than a new residue-code table — that table already holds
//! every `(one_letter, three_letter)` pair this crate needs; TM-align's
//! sequence-identity fields (`seqID1`/`seqID2`/`seqID_ali`) just need the
//! reverse (three -> one) direction, which this module derives.

use proxide_core::chem::residues::{build_variant_alias_table, RESTYPE_1TO3};
use std::collections::HashMap;
use std::sync::OnceLock;

/// One-letter code for a three-letter residue name (e.g. `"ALA"` -> `'A'`).
///
/// Returns `'X'` for unrecognized residues, matching TM-align's own
/// convention for non-standard residues (`basic_fun.h`'s `aa3to1`).
pub fn three_to_one(res_name: &str) -> char {
    // Variant names (CYX, HID, HIE, HIP, ...) resolve through the core alias table, so
    // the variant list lives in one place. Files written from Full output carry them.
    let upper = res_name.to_ascii_uppercase();
    let parent: &str = match variant_aliases().get(upper.as_str()) {
        Some(&parent) => parent,
        None => upper.as_str(),
    };
    RESTYPE_1TO3
        .iter()
        .find(|&&(_, three)| three.eq_ignore_ascii_case(parent))
        .and_then(|&(one, _)| one.chars().next())
        .unwrap_or('X')
}

fn variant_aliases() -> &'static HashMap<&'static str, &'static str> {
    static ALIASES: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    ALIASES.get_or_init(build_variant_alias_table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_residues_map_correctly() {
        assert_eq!(three_to_one("ALA"), 'A');
        assert_eq!(three_to_one("GLY"), 'G');
        assert_eq!(three_to_one("TRP"), 'W');
        assert_eq!(three_to_one("ala"), 'A'); // case-insensitive
    }

    #[test]
    fn variant_names_resolve_to_their_parent_residue() {
        // Written from Full output: disulfide CYS is CYX, His variants are HID/HIE/HIP.
        assert_eq!(three_to_one("CYX"), 'C');
        assert_eq!(three_to_one("HID"), 'H');
        assert_eq!(three_to_one("HIE"), 'H');
        assert_eq!(three_to_one("HIP"), 'H');
        assert_eq!(three_to_one("ASH"), 'D');
        assert_eq!(three_to_one("GLH"), 'E');
        assert_eq!(three_to_one("LYN"), 'K');
        assert_eq!(three_to_one("cyx"), 'C');
    }

    #[test]
    fn unknown_residue_maps_to_x() {
        assert_eq!(three_to_one("XYZ"), 'X');
        assert_eq!(three_to_one("HOH"), 'X'); // water, not an amino acid
    }

    #[test]
    fn every_restype_1to3_entry_round_trips() {
        for &(one, three) in RESTYPE_1TO3.iter() {
            assert_eq!(three_to_one(three), one.chars().next().unwrap());
        }
    }
}
