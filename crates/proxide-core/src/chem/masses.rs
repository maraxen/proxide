//! Atomic mass assignment and element inference utilities
//!
//! Provides functions to assign atomic masses and infer elements from atom names.
//! Used for MD simulations and structure file parsing.

use crate::chem::ccd::{chem_comp_type, is_peptide_linking_type};
use crate::chem::elements::canonical_element_symbol;
use crate::chem::residues::RESTYPE_1TO3;

/// Get atomic mass for an element symbol (in amu/Da)
///
/// Returns `None` when the element has no tabulated mass. A mass is never
/// guessed or defaulted to carbon (see project hard rule on unknown values,
/// ledger A1).
pub fn get_mass(element: &str) -> Option<f32> {
    match element {
        "H" => Some(1.008),
        "C" => Some(12.011),
        "N" => Some(14.007),
        "O" => Some(15.999),
        "S" => Some(32.06),
        "P" => Some(30.97),
        "F" => Some(18.998),
        "Cl" => Some(35.45),
        "Br" => Some(79.904),
        "I" => Some(126.90),
        "Na" => Some(22.990),
        "K" => Some(39.098),
        "Ca" => Some(40.078),
        "Mg" => Some(24.305),
        "Zn" => Some(65.38),
        "Fe" => Some(55.845),
        "Cu" => Some(63.546),
        "Mn" => Some(54.938),
        "Se" => Some(78.971),
        // IUPAC 2021 conventional standard atomic weight.
        "Si" => Some(28.085),
        // Deuterium (2H), IUPAC: 2.014 amu.
        "D" => Some(2.014),
        // Tritium (3H), IUPAC/AME2020: 3.016 amu.
        "T" => Some(3.016),
        _ => None,
    }
}

/// Assign atomic masses based on atom names
///
/// Infers the element from the first character(s) of the atom name
/// and looks up the mass from the standard atomic masses table.
///
/// # Arguments
/// * `atom_names` - List of atom names (e.g., ["N", "CA", "C", "O", "H"])
///
/// # Returns
/// * List of masses in amu
///
/// # Errors
/// Returns an error if an element cannot be inferred from an atom name,
/// or if an inferred element has no tabulated atomic mass. A mass is
/// never guessed or defaulted (see the project hard rule on unknown values,
/// ledger A1).
pub fn assign_masses(atom_names: &[String]) -> Result<Vec<f32>, String> {
    atom_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let elem = infer_element(name).ok_or_else(|| {
                format!("cannot infer an element from atom name {name:?} at index {i}")
            })?;
            get_mass(elem).ok_or_else(|| {
                format!(
                    "no tabulated mass for element {elem:?} from atom name {name:?} at index {i}"
                )
            })
        })
        .collect()
}

/// Infer element from atom name
///
/// Follows PDB conventions where element is typically the first 1-2 characters.
/// Public so format parsers (e.g. `proxide-io`'s PDB reader) can reuse this
/// two-letter-aware logic instead of reimplementing a naive first-character-only
/// fallback -- see backlog #5052 (prolix), where a duplicated, wrong version of
/// this exact inference in `proxide-io/src/formats/pdb.rs` mis-elementized a
/// chloride ion ("Cl") as carbon ("C").
///
/// Strips a leading digit before inference: PDB hydrogen-naming conventions
/// commonly prefix a remoteness/branch digit onto the element letter(s), e.g.
/// "1HB", "2HG1", "1CL" -- without stripping it, `"1HB".chars().next()` is
/// `'1'`, which matches no element and silently falls through to the "C"
/// default (sprint 24, decision g; task 260922_autonomous-loop). Digits
/// elsewhere in the name (e.g. the trailing branch index in "HG1") are left
/// alone -- only a *leading* digit is a PDB naming-convention prefix, not
/// part of the element.
///
/// Returns `None` when the name does not determine an element: empty names,
/// names of only digits, and any other leading letter. This used to return
/// `"C"`, which made "carbon" and "unknown" the same value (ledger A1). Callers
/// must decide what unknown means for them; parsers raise.
pub fn infer_element(atom_name: &str) -> Option<&'static str> {
    let name = atom_name.trim();
    let name = name.trim_start_matches(|c: char| c.is_ascii_digit());
    if name.is_empty() {
        return None;
    }

    // Check for common two-character elements first
    if name.len() >= 2 {
        let two_char = &name[..2];
        match two_char {
            "Cl" | "CL" => return Some("Cl"),
            "Br" | "BR" => return Some("Br"),
            "Na" | "NA" => return Some("Na"),
            "Mg" | "MG" => return Some("Mg"),
            "Zn" | "ZN" => return Some("Zn"),
            "Fe" | "FE" => return Some("Fe"),
            "Cu" | "CU" => return Some("Cu"),
            "Mn" | "MN" => return Some("Mn"),
            "Se" | "SE" => return Some("Se"),
            "Si" | "SI" => return Some("Si"),
            _ => {}
        }
    }

    // Default: use first character
    let first = name.chars().next()?;
    match first {
        'H' | 'h' => Some("H"),
        'D' | 'd' if name.len() == 1 => Some("D"),
        'C' | 'c' => Some("C"),
        'N' | 'n' => Some("N"),
        'O' | 'o' => Some("O"),
        'S' | 's' => Some("S"),
        'P' | 'p' => Some("P"),
        'F' | 'f' => Some("F"),
        'I' | 'i' => Some("I"),
        'K' | 'k' => Some("K"),
        _ => None,
    }
}

/// Return `true` when `element` denotes any hydrogen isotope (`"H"`, `"D"`, or `"T"`),
/// matched ASCII case-insensitively after trimming surrounding whitespace.
pub fn is_hydrogen(element: &str) -> bool {
    let trimmed = element.trim();
    trimmed.eq_ignore_ascii_case("H")
        || trimmed.eq_ignore_ascii_case("D")
        || trimmed.eq_ignore_ascii_case("T")
}

/// Return `true` when `element` marks a massless site: the element is absent (an empty string),
/// or it is `"EP"`, the label `parm7` gives an extra point (AMBER's ATOMIC_NUMBER 0 or -1).
/// Any other element, including one proxide does not know, is a real atom, not a massless site.
pub fn is_massless_element(element: &str) -> bool {
    let trimmed = element.trim();
    trimmed.is_empty() || trimmed.eq_ignore_ascii_case("EP")
}

/// Check whether `(stripped_atom_name, atom_base, res_name, is_hetatm)` identifies
/// a monoatomic ion whose element could otherwise collide with protein atom names
/// (e.g. `HETATM ... CA CA` -> `"Ca"` vs protein `ATOM ... CA ALA` -> `"C"`).
fn infer_ion_element(
    stripped: &str,
    atom_base: &str,
    res: &str,
    is_hetatm: bool,
) -> Option<&'static str> {
    if res.is_empty() {
        return None;
    }
    let res_upper = res.to_ascii_uppercase();

    // Unambiguous ion residue names (including PQR/PDB files that emit ions as ATOM).
    match res_upper.as_str() {
        "CA" if atom_base.eq_ignore_ascii_case("CA") => return Some("Ca"),
        "CAL" | "CA2"
            if stripped.eq_ignore_ascii_case(&res_upper)
                || atom_base.eq_ignore_ascii_case("CA") =>
        {
            return Some("Ca");
        }
        "SOD" if stripped.eq_ignore_ascii_case("SOD") || atom_base.eq_ignore_ascii_case("NA") => {
            return Some("Na");
        }
        "POT" if stripped.eq_ignore_ascii_case("POT") || atom_base.eq_ignore_ascii_case("K") => {
            return Some("K");
        }
        "CLA" if stripped.eq_ignore_ascii_case("CLA") || atom_base.eq_ignore_ascii_case("CL") => {
            return Some("Cl");
        }
        "MG2" if stripped.eq_ignore_ascii_case("MG2") || atom_base.eq_ignore_ascii_case("MG") => {
            return Some("Mg");
        }
        "ZN2" if stripped.eq_ignore_ascii_case("ZN2") || atom_base.eq_ignore_ascii_case("ZN") => {
            return Some("Zn");
        }
        "FE2" | "FE3"
            if stripped.eq_ignore_ascii_case(&res_upper)
                || atom_base.eq_ignore_ascii_case("FE") =>
        {
            return Some("Fe");
        }
        "CU1" | "CU2"
            if stripped.eq_ignore_ascii_case(&res_upper)
                || atom_base.eq_ignore_ascii_case("CU") =>
        {
            return Some("Cu");
        }
        "MN2" | "MN3"
            if stripped.eq_ignore_ascii_case(&res_upper)
                || atom_base.eq_ignore_ascii_case("MN") =>
        {
            return Some("Mn");
        }
        "IOD" if stripped.eq_ignore_ascii_case("IOD") || atom_base.eq_ignore_ascii_case("I") => {
            return Some("I");
        }
        _ => {}
    }

    // General HETATM single-element residue: `res_name` is an IUPAC symbol and
    // matches the atom name base (e.g. `HETATM ... ZN ZN`, `HETATM ... AU AU`,
    // `HETATM ... CD CD`, `HETATM ... HG HG`).
    if is_hetatm {
        if let Some(sym) = canonical_element_symbol(&res_upper) {
            if !matches!(sym, "X" | "H" | "D" | "T") && atom_base.eq_ignore_ascii_case(&res_upper) {
                return Some(sym);
            }
        }
    }

    None
}

/// Return `true` when `res_name` / `is_hetatm` indicates a context where `D*`
/// atom names represent deuterium rather than an unknown/arbitrary ligand symbol.
fn is_deuterium_context(stripped: &str, res: &str, is_hetatm: bool) -> bool {
    if stripped.eq_ignore_ascii_case("D") {
        return true;
    }
    if res.eq_ignore_ascii_case("DOD")
        || res.eq_ignore_ascii_case("D2O")
        || res.eq_ignore_ascii_case("HDO")
    {
        return true;
    }
    if !is_hetatm {
        return true;
    }
    let res_upper = res.to_ascii_uppercase();
    if matches!(
        res_upper.as_str(),
        "ACE"
            | "NME"
            | "NH2"
            | "HSD"
            | "HSE"
            | "HSP"
            | "HID"
            | "HIE"
            | "HIP"
            | "ASH"
            | "GLH"
            | "LYN"
            | "CYX"
            | "CYM"
    ) {
        return true;
    }
    if RESTYPE_1TO3.iter().any(|(_, three)| *three == res_upper) {
        return true;
    }
    chem_comp_type(&res_upper).is_some_and(is_peptide_linking_type)
}

/// Infer element from an atom name using residue name and `HETATM` record context.
///
/// Extends [`infer_element`] for blank-element-column parsing in PDB, mmCIF, and PQR:
/// - `HETATM` / ion residues (`CA`, `NA`, `CL`, `ZN`, `MG`, `FE`, `CU`, `MN`, `K`,
///   `CAL`, `SOD`, `CLA`, `POT`, etc.) infer the ion element (e.g. `HETATM CA/CA` ->
///   `Some("Ca")`) while protein `ATOM CA/ALA` and `HETATM CA/MSE` stay `Some("C")`.
/// - Heavy water (`DOD`, `D2O`, `HDO`), `ATOM` polymer residues, and peptide/cap
///   `HETATM` residues resolve deuterated `D*` atom names (`D`, `D1`, `DA`, `DH`,
///   `1DB2`, ...) to `Some("D")`, while leaving `CD`/`CD1`/`CG` as `Some("C")` and
///   unknown `HETATM` `D*` names (e.g. `HETATM D1/ION`) as `None`.
pub fn infer_element_with_context(
    atom_name: &str,
    res_name: &str,
    is_hetatm: bool,
) -> Option<&'static str> {
    let name = atom_name.trim();
    let stripped = name.trim_start_matches(|c: char| c.is_ascii_digit());
    if stripped.is_empty() {
        return None;
    }
    let res = res_name.trim();
    let atom_base = stripped.trim_end_matches(|c: char| c.is_ascii_digit());

    if let Some(ion_elem) = infer_ion_element(stripped, atom_base, res, is_hetatm) {
        return Some(ion_elem);
    }

    if stripped.starts_with(['D', 'd']) && is_deuterium_context(stripped, res, is_hetatm) {
        return Some("D");
    }

    infer_element(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_assign_masses() {
        let names = vec![
            "N".to_string(),
            "CA".to_string(),
            "C".to_string(),
            "O".to_string(),
            "H".to_string(),
        ];
        let masses = assign_masses(&names).unwrap();

        assert!((masses[0] - 14.007).abs() < 0.001); // N
        assert!((masses[1] - 12.011).abs() < 0.001); // CA -> C
        assert!((masses[2] - 12.011).abs() < 0.001); // C
        assert!((masses[3] - 15.999).abs() < 0.001); // O
        assert!((masses[4] - 1.008).abs() < 0.001); // H
    }

    #[test]
    fn test_infer_element() {
        assert_eq!(infer_element("CA"), Some("C")); // Alpha carbon
        assert_eq!(infer_element("N"), Some("N"));
        assert_eq!(infer_element("CL"), Some("Cl"));
        assert_eq!(infer_element("Na"), Some("Na"));
        assert_eq!(infer_element("FE"), Some("Fe"));
    }

    #[test]
    fn test_infer_element_comprehensive_corpus() {
        // Comprehensive conformance test for all supported atoms, both ALL-CAPS (PDB format)
        // and title-case (canonical). This is the guard against silent element-inference bugs.
        // See tests/test_element_inference_conformance.py for the structural anti-pattern scan.

        // Single-letter elements (PDB form: all-caps, canonical: uppercase)
        assert_eq!(infer_element("H"), Some("H"));
        assert_eq!(infer_element("h"), Some("H"));
        assert_eq!(infer_element("C"), Some("C"));
        assert_eq!(infer_element("c"), Some("C"));
        assert_eq!(infer_element("N"), Some("N"));
        assert_eq!(infer_element("n"), Some("N"));
        assert_eq!(infer_element("O"), Some("O"));
        assert_eq!(infer_element("o"), Some("O"));
        assert_eq!(infer_element("S"), Some("S"));
        assert_eq!(infer_element("s"), Some("S"));
        assert_eq!(infer_element("P"), Some("P"));
        assert_eq!(infer_element("p"), Some("P"));
        assert_eq!(infer_element("F"), Some("F"));
        assert_eq!(infer_element("f"), Some("F"));
        assert_eq!(infer_element("I"), Some("I"));
        assert_eq!(infer_element("i"), Some("I"));
        assert_eq!(infer_element("K"), Some("K"));
        assert_eq!(infer_element("k"), Some("K"));

        // Two-letter elements: PDB names are ALL-CAPS, must map to title-case canonical form
        // (implemented for PDB format + title-case, not bare lowercase, per real-world PDB usage)
        assert_eq!(infer_element("CL"), Some("Cl"));
        assert_eq!(infer_element("Cl"), Some("Cl"));
        assert_eq!(infer_element("BR"), Some("Br"));
        assert_eq!(infer_element("Br"), Some("Br"));
        assert_eq!(infer_element("NA"), Some("Na"));
        assert_eq!(infer_element("Na"), Some("Na"));
        assert_eq!(infer_element("MG"), Some("Mg"));
        assert_eq!(infer_element("Mg"), Some("Mg"));
        assert_eq!(infer_element("ZN"), Some("Zn"));
        assert_eq!(infer_element("Zn"), Some("Zn"));
        assert_eq!(infer_element("FE"), Some("Fe"));
        assert_eq!(infer_element("Fe"), Some("Fe"));
        assert_eq!(infer_element("CU"), Some("Cu"));
        assert_eq!(infer_element("Cu"), Some("Cu"));
        assert_eq!(infer_element("MN"), Some("Mn"));
        assert_eq!(infer_element("Mn"), Some("Mn"));
        assert_eq!(infer_element("SE"), Some("Se"));
        assert_eq!(infer_element("Se"), Some("Se"));

        // Critical edge case: CA (alpha carbon, protein backbone) must stay "C", not "Ca"
        assert_eq!(infer_element("CA"), Some("C"));
        assert_eq!(infer_element("Ca"), Some("C")); // title-case variant must also be "C"
        assert_eq!(infer_element("ca"), Some("C"));
    }

    #[test]
    fn test_infer_element_leading_digit_stripped() {
        // Sprint 24 decision g (task 260922_autonomous-loop): PDB hydrogen
        // naming conventions prefix a remoteness/branch digit onto the
        // element letter(s) (e.g. "1HB", "2HG1"). Without stripping the
        // leading digit, `infer_element` silently fell through to the "C"
        // default -- a latent bug at proxide-io/src/formats/pdb.rs:68 (blank
        // element column + digit-prefixed hydrogen name) predating this fix.
        assert_eq!(infer_element("1HB"), Some("H"));
        assert_eq!(infer_element("2HG1"), Some("H"));
        assert_eq!(infer_element("1CL"), Some("Cl"));
        assert_eq!(infer_element("2Cl"), Some("Cl"));
        assert_eq!(infer_element("3HD1"), Some("H"));

        // Not digit-prefixed: unaffected, including the critical CA case.
        assert_eq!(infer_element("CA"), Some("C"));
        assert_eq!(infer_element("HB"), Some("H"));

        // A name that is nothing but digits is unknown, like an empty name.
        assert_eq!(infer_element("1"), None);
    }

    #[test]
    fn unknown_names_are_not_carbon() {
        for name in ["", "   ", "1", "QZ", "XX", "D1", "EPW", "AU", "LI"] {
            assert_eq!(infer_element(name), None, "{name:?} must be unknown");
        }
    }

    #[test]
    fn assign_masses_refuses_unknown_names_and_names_them() {
        let err = assign_masses(&["CA".to_string(), "QZ".to_string()]).unwrap_err();
        assert!(err.contains("QZ") && err.contains("index 1"), "{err}");
    }

    #[test]
    fn get_mass_deuterium_and_title_case_symbols() {
        assert!((get_mass("Zn").unwrap() - 65.38).abs() < 1e-3);
        assert!((get_mass("Cl").unwrap() - 35.45).abs() < 1e-3);
        // Deuterium: 2.014 amu; Tritium: 3.016 amu, not the carbon fallback.
        assert!((get_mass("D").unwrap() - 2.014).abs() < 1e-3);
        assert!((get_mass("T").unwrap() - 3.016).abs() < 1e-3);
    }

    #[test]
    fn test_get_mass_untabulated_returns_none() {
        // Untabulated elements must return None, never default mass 12.0.
        for elem in [
            "", "X", "AU", "Au", "LI", "Li", "U", "He", "Ne", "Ar", "Kr", "Xe", "Rn", "foo",
        ] {
            assert_eq!(get_mass(elem), None, "{elem:?} must return None");
        }
    }

    #[test]
    fn test_is_hydrogen_isotopes_and_case() {
        for sym in ["H", "h", "D", "d", "T", "t", " H ", " d ", "\tT\n"] {
            assert!(is_hydrogen(sym), "{sym:?} must be hydrogen");
        }
        for sym in ["", "  ", "C", "N", "O", "He", "Hg", "Na", "Ca", "HD", "D1"] {
            assert!(!is_hydrogen(sym), "{sym:?} must not be hydrogen");
        }
    }

    #[test]
    fn test_infer_element_with_context_ions_and_controls() {
        // HETATM single-atom ions resolve to their ion element.
        for (atom, res, want) in [
            ("CA", "CA", "Ca"),
            ("NA", "NA", "Na"),
            ("CL", "CL", "Cl"),
            ("ZN", "ZN", "Zn"),
            ("MG", "MG", "Mg"),
            ("FE", "FE", "Fe"),
            ("CU", "CU", "Cu"),
            ("MN", "MN", "Mn"),
            ("K", "K", "K"),
            ("CAL", "CAL", "Ca"),
            ("SOD", "SOD", "Na"),
            ("CLA", "CLA", "Cl"),
            ("POT", "POT", "K"),
            ("AU", "AU", "Au"),
            ("CD", "CD", "Cd"),
            ("HG", "HG", "Hg"),
        ] {
            assert_eq!(
                infer_element_with_context(atom, res, true),
                Some(want),
                "HETATM {atom}/{res}"
            );
        }

        // Known ion residue CA also resolves to Ca when emitted as ATOM (e.g. PQR).
        assert_eq!(infer_element_with_context("CA", "CA", false), Some("Ca"));

        // Negative controls: protein ATOM CA and HETATM modified/ligand CA stay C.
        assert_eq!(infer_element_with_context("CA", "ALA", false), Some("C"));
        assert_eq!(infer_element_with_context("CA", "MSE", true), Some("C"));
        assert_eq!(infer_element_with_context("CA", "LIG", true), Some("C"));
        assert_eq!(infer_element_with_context("AU", "ION", true), None);
    }

    #[test]
    fn test_infer_element_with_context_deuterium_and_heavy_water() {
        // Heavy water (DOD / D2O / HDO)
        for res in ["DOD", "D2O", "HDO"] {
            assert_eq!(infer_element_with_context("O", res, true), Some("O"));
            for atom in ["D", "D1", "D2", "1D", "2D"] {
                assert_eq!(
                    infer_element_with_context(atom, res, true),
                    Some("D"),
                    "{atom} in {res}"
                );
            }
        }

        // Neutron-diffraction protein ATOM records & peptide HETATM caps
        for (atom, res, het) in [
            ("D", "ALA", false),
            ("D1", "ALA", false),
            ("DA", "GLY", false),
            ("DH2", "TRP", false),
            ("1DB2", "PHE", false),
            ("2DG1", "ILE", false),
            ("DA", "MSE", true),
            ("1DH3", "ACE", true),
            ("DH3", "NME", true),
            ("DB1", "HSD", true),
        ] {
            assert_eq!(
                infer_element_with_context(atom, res, het),
                Some("D"),
                "{atom}/{res} het={het}"
            );
        }

        // Carbon/nitrogen/oxygen/sulfur delta names stay heavy elements.
        assert_eq!(infer_element_with_context("CD", "PRO", false), Some("C"));
        assert_eq!(infer_element_with_context("CD1", "LEU", false), Some("C"));
        assert_eq!(infer_element_with_context("CG", "GLU", false), Some("C"));
        assert_eq!(infer_element_with_context("ND1", "HIS", false), Some("N"));
        assert_eq!(infer_element_with_context("OD1", "ASP", false), Some("O"));

        // Non-deuterium HETATM D1 stays unknown.
        assert_eq!(infer_element_with_context("D1", "ION", true), None);
        assert_eq!(infer_element_with_context("D", "ION", true), Some("D"));
    }
}
