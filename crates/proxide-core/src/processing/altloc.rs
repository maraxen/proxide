//! Canonical alternate-location (altloc) deduplication for `RawAtomData`.
//!
//! Groups atoms by `(model_id, chain_id, res_seq, i_code, atom_name)` (deliberately
//! excluding `res_name` so microheterogeneous conformers at the same position
//! collapse together) and filters surviving atoms via [`RawAtomData::filter_atoms`]
//! so `ter_before` and all per-atom fields remain aligned.

use crate::structure::RawAtomData;
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::HashMap;

/// Alternate-location resolution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AltlocMode {
    /// Keep highest-occupancy conformer per atom key; tie-break alphabetically
    /// by `alt_loc`, then lower `b_factor`, then first encountered index.
    #[default]
    Occupancy,
    /// Keep the first encountered conformer per atom key.
    First,
    /// Preserve all altloc atoms (no-op).
    All,
    /// Keep blank altloc (`' '`) or atoms matching a specific altloc ID (e.g. `'A'`).
    Specific(char),
}

impl AltlocMode {
    /// Parse a string altloc mode (`"occupancy"`, `"first"`, `"all"`, or a
    /// single alphanumeric altloc identifier such as `"A"` or `"B"`).
    pub fn parse(mode: &str) -> Result<Self, String> {
        match mode {
            "occupancy" => Ok(Self::Occupancy),
            "first" => Ok(Self::First),
            "all" => Ok(Self::All),
            other => {
                let mut chars = other.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    if ch.is_ascii_alphanumeric() {
                        return Ok(Self::Specific(ch));
                    }
                }
                Err(format!(
                    "Invalid altloc mode {other:?}; expected \"occupancy\", \"first\", \"all\", \
                     or a single alphanumeric altloc ID (e.g. \"A\", \"B\")"
                ))
            }
        }
    }

    /// Return the canonical string representation of this mode.
    pub fn as_str(&self) -> String {
        match self {
            Self::Occupancy => "occupancy".to_string(),
            Self::First => "first".to_string(),
            Self::All => "all".to_string(),
            Self::Specific(c) => c.to_string(),
        }
    }
}

fn better_occupancy(
    occupancy: &[f32],
    alt_locs: &[char],
    b_factors: &[f32],
    cand: usize,
    best: usize,
) -> bool {
    // Finite occupancy always beats NaN; only compare finite occupancies directly.
    match (occupancy[cand].is_nan(), occupancy[best].is_nan()) {
        (false, true) => return true,
        (true, false) => return false,
        (false, false) => {
            let occ_cmp = occupancy[cand].total_cmp(&occupancy[best]);
            if occ_cmp != Ordering::Equal {
                return occ_cmp == Ordering::Greater;
            }
        }
        (true, true) => {}
    }
    let alt_cand = alt_locs.get(cand).copied().unwrap_or(' ');
    let alt_best = alt_locs.get(best).copied().unwrap_or(' ');
    if alt_cand != alt_best {
        return alt_cand < alt_best;
    }
    // Lower finite B-factor always beats NaN B-factor.
    match (b_factors[cand].is_nan(), b_factors[best].is_nan()) {
        (false, true) => return true,
        (true, false) => return false,
        (false, false) => {
            let b_cmp = b_factors[cand].total_cmp(&b_factors[best]);
            if b_cmp != Ordering::Equal {
                return b_cmp == Ordering::Less;
            }
        }
        (true, true) => {}
    }
    cand < best
}

/// Compute a boolean keep mask for altloc resolution over parallel per-atom slices.
///
/// Returns `None` when no atoms need to be dropped (a no-op), or `Some(mask)`
/// where `mask.len() == num_atoms`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_altlocs_keep_mask(
    num_atoms: usize,
    model_ids: &[usize],
    chain_ids: &[String],
    res_ids: &[i32],
    insertion_codes: &[char],
    atom_names: &[String],
    alt_locs: &[char],
    occupancy: &[f32],
    b_factors: &[f32],
    mode: AltlocMode,
) -> Option<Vec<bool>> {
    if num_atoms == 0 || mode == AltlocMode::All {
        return None;
    }

    let has_models = model_ids.len() == num_atoms;
    let mut chosen_by_key: HashMap<(usize, &str, i32, char, &str), usize> =
        HashMap::with_capacity(num_atoms);

    match mode {
        AltlocMode::All => return None,
        AltlocMode::Occupancy => {
            for i in 0..num_atoms {
                let model = if has_models { model_ids[i] } else { 0 };
                let i_code = insertion_codes.get(i).copied().unwrap_or(' ');
                let key = (
                    model,
                    chain_ids[i].as_str(),
                    res_ids[i],
                    i_code,
                    atom_names[i].as_str(),
                );
                match chosen_by_key.entry(key) {
                    Entry::Vacant(e) => {
                        e.insert(i);
                    }
                    Entry::Occupied(mut e) => {
                        let best = *e.get();
                        if better_occupancy(occupancy, alt_locs, b_factors, i, best) {
                            *e.get_mut() = i;
                        }
                    }
                }
            }
        }
        AltlocMode::First => {
            for i in 0..num_atoms {
                let model = if has_models { model_ids[i] } else { 0 };
                let i_code = insertion_codes.get(i).copied().unwrap_or(' ');
                let key = (
                    model,
                    chain_ids[i].as_str(),
                    res_ids[i],
                    i_code,
                    atom_names[i].as_str(),
                );
                chosen_by_key.entry(key).or_insert(i);
            }
        }
        AltlocMode::Specific(target) => {
            for i in 0..num_atoms {
                let alt = alt_locs.get(i).copied().unwrap_or(' ');
                if alt != ' ' && alt != target {
                    continue;
                }
                let model = if has_models { model_ids[i] } else { 0 };
                let i_code = insertion_codes.get(i).copied().unwrap_or(' ');
                let key = (
                    model,
                    chain_ids[i].as_str(),
                    res_ids[i],
                    i_code,
                    atom_names[i].as_str(),
                );
                match chosen_by_key.entry(key) {
                    Entry::Vacant(e) => {
                        e.insert(i);
                    }
                    Entry::Occupied(mut e) => {
                        let best = *e.get();
                        let best_alt = alt_locs.get(best).copied().unwrap_or(' ');
                        // Prefer exact target match over blank altloc if both exist.
                        if alt == target && best_alt != target {
                            *e.get_mut() = i;
                        }
                    }
                }
            }
        }
    }

    if chosen_by_key.len() == num_atoms {
        return None;
    }

    let mut keep_mask = vec![false; num_atoms];
    for &idx in chosen_by_key.values() {
        keep_mask[idx] = true;
    }
    Some(keep_mask)
}

/// Resolve alternate conformations in `raw` together with parallel `model_ids`.
///
/// Filters via [`RawAtomData::filter_atoms`] so `ter_before`, `hetero_from_records`,
/// `alt_locs`, `insertion_codes`, `charges`, `radii`, and all per-atom fields stay aligned.
pub fn resolve_altlocs_with_models(
    raw: &RawAtomData,
    model_ids: &[usize],
    mode: AltlocMode,
) -> (RawAtomData, Vec<usize>) {
    let Some(keep_mask) = resolve_altlocs_keep_mask(
        raw.num_atoms,
        model_ids,
        &raw.chain_ids,
        &raw.res_ids,
        &raw.insertion_codes,
        &raw.atom_names,
        &raw.alt_locs,
        &raw.occupancy,
        &raw.b_factors,
        mode,
    ) else {
        return (raw.clone(), model_ids.to_vec());
    };

    let resolved = raw.filter_atoms(|i| keep_mask[i]);
    let resolved_models = if model_ids.len() == raw.num_atoms {
        model_ids
            .iter()
            .zip(keep_mask.iter())
            .filter_map(|(&m, &keep)| keep.then_some(m))
            .collect()
    } else {
        model_ids.to_vec()
    };
    (resolved, resolved_models)
}

/// Resolve alternate conformations in `raw` without separate `model_ids`.
pub fn resolve_altlocs(raw: &RawAtomData, mode: AltlocMode) -> RawAtomData {
    resolve_altlocs_with_models(raw, &[], mode).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::AtomRecord;

    #[allow(clippy::too_many_arguments)]
    fn atom(
        serial: i32,
        name: &str,
        alt_loc: char,
        res_name: &str,
        chain_id: &str,
        res_seq: i32,
        i_code: char,
        occ: f32,
        b: f32,
    ) -> AtomRecord {
        AtomRecord {
            serial,
            atom_name: name.to_string(),
            alt_loc,
            res_name: res_name.to_string(),
            chain_id: chain_id.to_string(),
            res_seq,
            i_code,
            x: serial as f32,
            y: 0.0,
            z: 0.0,
            occupancy: occ,
            temp_factor: b,
            element: "C".to_string(),
            charge: Some(serial as f32 * 0.1),
            radius: Some(1.5),
            is_hetatm: false,
        }
    }

    #[test]
    fn parse_altloc_mode_accepts_valid_and_rejects_invalid() {
        assert_eq!(
            AltlocMode::parse("occupancy").unwrap(),
            AltlocMode::Occupancy
        );
        assert_eq!(AltlocMode::parse("first").unwrap(), AltlocMode::First);
        assert_eq!(AltlocMode::parse("all").unwrap(), AltlocMode::All);
        assert_eq!(AltlocMode::parse("A").unwrap(), AltlocMode::Specific('A'));
        assert_eq!(AltlocMode::parse("B").unwrap(), AltlocMode::Specific('B'));
        assert_eq!(AltlocMode::parse("1").unwrap(), AltlocMode::Specific('1'));

        for bad in ["", " ", ".", "?", "AB", "invalid", "Occupancy"] {
            assert!(AltlocMode::parse(bad).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn occupancy_first_explicit_and_all_modes_with_tiebreak() {
        let mut raw = RawAtomData::new();
        raw.add_atom(atom(1, "N", ' ', "ALA", "A", 1, ' ', 1.0, 10.0));
        // Equal occupancy 0.50: A has worse B-factor than B, but alphabetical alt_loc tiebreak picks A.
        raw.add_atom(atom(2, "CA", 'B', "ALA", "A", 1, ' ', 0.5, 5.0));
        raw.add_atom(atom(3, "CA", 'A', "ALA", "A", 1, ' ', 0.5, 20.0));
        // Higher occupancy wins over alt_loc order.
        raw.add_atom(atom(4, "CB", 'A', "ALA", "A", 1, ' ', 0.3, 5.0));
        raw.add_atom(atom(5, "CB", 'B', "ALA", "A", 1, ' ', 0.7, 30.0));

        let occ = resolve_altlocs(&raw, AltlocMode::Occupancy);
        assert_eq!(occ.serial_numbers, vec![1, 3, 5]);
        assert_eq!(occ.alt_locs, vec![' ', 'A', 'B']);

        let first = resolve_altlocs(&raw, AltlocMode::First);
        assert_eq!(first.serial_numbers, vec![1, 2, 4]);
        assert_eq!(first.alt_locs, vec![' ', 'B', 'A']);

        let only_a = resolve_altlocs(&raw, AltlocMode::Specific('A'));
        assert_eq!(only_a.serial_numbers, vec![1, 3, 4]);
        assert_eq!(only_a.alt_locs, vec![' ', 'A', 'A']);

        let only_b = resolve_altlocs(&raw, AltlocMode::Specific('B'));
        assert_eq!(only_b.serial_numbers, vec![1, 2, 5]);
        assert_eq!(only_b.alt_locs, vec![' ', 'B', 'B']);

        let all = resolve_altlocs(&raw, AltlocMode::All);
        assert_eq!(all.serial_numbers, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn microheterogeneity_excludes_res_name_from_key() {
        let mut raw = RawAtomData::new();
        raw.add_atom(atom(1, "N", ' ', "SER", "A", 10, ' ', 1.0, 10.0));
        raw.add_atom(atom(2, "CB", 'A', "SER", "A", 10, ' ', 0.4, 10.0));
        raw.add_atom(atom(3, "OG", 'A', "SER", "A", 10, ' ', 0.4, 10.0));
        raw.add_atom(atom(4, "CB", 'B', "CYS", "A", 10, ' ', 0.6, 10.0));
        raw.add_atom(atom(5, "SG", 'B', "CYS", "A", 10, ' ', 0.6, 10.0));

        let occ = resolve_altlocs(&raw, AltlocMode::Occupancy);
        assert_eq!(occ.serial_numbers, vec![1, 3, 4, 5]);

        let only_a = resolve_altlocs(&raw, AltlocMode::Specific('A'));
        assert_eq!(only_a.serial_numbers, vec![1, 2, 3]);
        assert!(only_a.res_names.iter().all(|r| r == "SER"));

        let only_b = resolve_altlocs(&raw, AltlocMode::Specific('B'));
        assert_eq!(only_b.serial_numbers, vec![1, 4, 5]);
    }

    #[test]
    fn insertion_codes_models_and_ter_before_preserved() {
        let mut raw = RawAtomData::new();
        raw.hetero_from_records = true;
        // Model 1: res 17 and 17A, with TER before 17A's first atom (which is altloc A, dropped)
        raw.add_atom(atom(1, "CA", 'A', "ALA", "A", 17, ' ', 0.6, 10.0));
        raw.add_atom(atom(2, "CA", 'B', "ALA", "A", 17, ' ', 0.4, 10.0));
        raw.add_atom_with_ter(atom(3, "CA", 'A', "GLY", "A", 17, 'A', 0.3, 10.0), true);
        raw.add_atom(atom(4, "CA", 'B', "GLY", "A", 17, 'A', 0.7, 10.0));
        // Model 2: same chain/res_seq/i_code, must stay separate from model 1
        raw.add_atom(atom(5, "CA", 'A', "ALA", "A", 17, ' ', 0.2, 10.0));
        raw.add_atom(atom(6, "CA", 'B', "ALA", "A", 17, ' ', 0.8, 10.0));

        let models = vec![1, 1, 1, 1, 2, 2];
        let (resolved, resolved_models) =
            resolve_altlocs_with_models(&raw, &models, AltlocMode::Occupancy);

        assert_eq!(resolved.serial_numbers, vec![1, 4, 6]);
        assert_eq!(resolved_models, vec![1, 1, 2]);
        // TER before dropped atom 3 propagated onto kept atom 4!
        assert_eq!(resolved.ter_before, vec![false, true, false]);
        assert!(resolved.hetero_from_records);
        assert_eq!(resolved.charges, Some(vec![0.1, 0.4, 0.6]));
        assert_eq!(resolved.radii, Some(vec![1.5, 1.5, 1.5]));
    }

    #[test]
    fn nan_occupancy_and_b_factor_lose_to_finite_values() {
        let mut occ_nan = RawAtomData::new();
        occ_nan.add_atom(atom(1, "CA", 'A', "ALA", "A", 1, ' ', f32::NAN, 10.0));
        occ_nan.add_atom(atom(2, "CA", 'B', "ALA", "A", 1, ' ', 0.5, 10.0));
        assert_eq!(
            resolve_altlocs(&occ_nan, AltlocMode::Occupancy).serial_numbers,
            vec![2]
        );

        let mut occ_nan_second = RawAtomData::new();
        occ_nan_second.add_atom(atom(1, "CA", 'A', "ALA", "A", 1, ' ', 0.5, 10.0));
        occ_nan_second.add_atom(atom(2, "CA", 'B', "ALA", "A", 1, ' ', f32::NAN, 10.0));
        assert_eq!(
            resolve_altlocs(&occ_nan_second, AltlocMode::Occupancy).serial_numbers,
            vec![1]
        );

        // Same occupancy & alt_loc: finite B-factor must beat NaN (even -NaN).
        let mut b_nan = RawAtomData::new();
        b_nan.add_atom(atom(1, "CA", 'A', "ALA", "A", 1, ' ', 0.5, -f32::NAN));
        b_nan.add_atom(atom(2, "CA", 'A', "ALA", "A", 1, ' ', 0.5, 20.0));
        assert_eq!(
            resolve_altlocs(&b_nan, AltlocMode::Occupancy).serial_numbers,
            vec![2]
        );
    }
}
