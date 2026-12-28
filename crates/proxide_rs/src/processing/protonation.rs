use crate::processing::residues::ProcessedStructure;
use proxide_core::chem::masses::is_hydrogen;
use proxide_geometry::geometry::cell_list::CellList;
use std::fmt;

// Coordinates passed to this module by `extract_all_coords` are in Angstrom,
// so every distance constant below is in Angstrom.

/// SG-SG distance cutoff for a disulfide bond. A real bond is ~2.05 A.
/// Same value as the `threshold` in `crates/proxide_fixer/src/sanitizers/disulfide.rs`.
const DISULFIDE_SG_SG_CUTOFF_A: f32 = 2.5;

/// Donor-acceptor distance cutoff for a histidine N-H...O/N hydrogen bond.
const HBOND_DONOR_ACCEPTOR_CUTOFF_A: f32 = 3.5;

/// Length of the predicted N-H bond used to place the histidine hydrogen.
const HBOND_NH_LENGTH_A: f32 = 1.0;

/// A hydrogen this close to an SG (and in the same residue) is a thiol hydrogen.
const THIOL_HYDROGEN_SG_CUTOFF_A: f32 = 1.6;

/// A residue as the input names it, for messages and reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidueSite {
    pub res_name: String,
    pub chain_id: String,
    pub res_id: i32,
    pub insertion_code: char,
}

impl fmt::Display for ResidueSite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} chain {} {}",
            self.res_name, self.chain_id, self.res_id
        )?;
        if self.insertion_code != ' ' {
            write!(f, "{}", self.insertion_code)?;
        }
        Ok(())
    }
}

/// An SG-SG pair within the disulfide cutoff where the input carries a thiol hydrogen
/// on at least one partner. Both residues keep their input names. The caller decides
/// whether this is an error (parameterisation) or a warning.
#[derive(Debug, Clone, PartialEq)]
pub struct DisulfideContradiction {
    /// Partner with the lower SG atom index.
    pub first: ResidueSite,
    pub second: ResidueSite,
    pub distance_a: f32,
    /// The partner(s) whose SG carries a thiol hydrogen. Never empty.
    pub thiol_hydrogen_on: Vec<ResidueSite>,
}

impl fmt::Display for DisulfideContradiction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let holders: Vec<String> = self
            .thiol_hydrogen_on
            .iter()
            .map(|r| r.to_string())
            .collect();
        write!(
            f,
            "{} and {} form an SG-SG bond ({:.2} A), but {} carries a thiol hydrogen",
            self.first,
            self.second,
            self.distance_a,
            holders.join(" and ")
        )
    }
}

/// Normalizes a single residue's name across both the ResidueInfo and its constituent RawAtoms
fn rename_residue(processed: &mut ProcessedStructure, res_idx: usize, new_name: &str) {
    processed.residue_info[res_idx].res_name = new_name.to_string();
    let start = processed.residue_info[res_idx].start_atom;
    let num = processed.residue_info[res_idx].num_atoms;
    for name in &mut processed.raw_atoms.res_names[start..(start + num)] {
        *name = new_name.to_string();
    }
}

/// Determine protonation states for titratable residues based on local topology and pH.
///
/// Follows OpenMM's rules for HIS, CYS, ASP, GLU and LYS, with two differences. A HIS with
/// no hydrogens and no H-bond signal is HIE here, where OpenMM falls back to HID. And the
/// HIS H-bond angle is measured at the donor (donor-to-acceptor against donor-to-H), where
/// OpenMM measures it at the hydrogen, so this accepts a wider cone than OpenMM does.
///
/// Disulfides are paired one-to-one: SG pairs are taken closest first (ties by atom
/// index), and a residue is used at most once. A pair is renamed CYX on both residues,
/// unless either SG carries a thiol hydrogen. Such a pair keeps the input names and is
/// returned as a [`DisulfideContradiction`].
pub fn determine_protonation_states(
    processed: &mut ProcessedStructure,
    ph: f32,
) -> Result<Vec<DisulfideContradiction>, String> {
    // Check if we even need to bother with topology checks
    let has_titratable = processed.residue_info.iter().any(|r| {
        matches!(
            r.res_name.as_str(),
            "HIS" | "CYS" | "CYX" | "ASP" | "GLU" | "LYS"
        )
    });

    if !has_titratable {
        return Ok(Vec::new());
    }

    let all_coords = processed.extract_all_coords();
    // `query_neighbors` searches only the 27 cells around the query point, so the
    // cell size must be at least the largest query radius used below.
    let cell_size_a = DISULFIDE_SG_SG_CUTOFF_A.max(HBOND_DONOR_ACCEPTOR_CUTOFF_A);
    let cell_list = CellList::new(&all_coords, cell_size_a);
    let residue_of = residue_of_atoms(processed);

    // Renames are gathered first and applied after every residue has been read.
    let mut updates: Vec<(usize, &'static str)> = Vec::new();
    let mut contradictions = Vec::new();

    for pair in pair_disulfides(processed, &all_coords, &cell_list, &residue_of) {
        let thiol_holders: Vec<ResidueSite> = (0..2)
            .filter(|&k| has_thiol_hydrogen(processed, &all_coords, pair.residue[k], pair.sg[k]))
            .map(|k| residue_site(processed, pair.residue[k]))
            .collect();
        if thiol_holders.is_empty() {
            updates.push((pair.residue[0], "CYX"));
            updates.push((pair.residue[1], "CYX"));
        } else {
            contradictions.push(DisulfideContradiction {
                first: residue_site(processed, pair.residue[0]),
                second: residue_site(processed, pair.residue[1]),
                distance_a: pair.distance_a,
                thiol_hydrogen_on: thiol_holders,
            });
        }
    }

    for (res_idx, res_info) in processed.residue_info.iter().enumerate() {
        let name = res_info.res_name.as_str();

        match name {
            "ASP" => {
                let pka = 4.4;
                if ph < pka {
                    updates.push((res_idx, "ASH"));
                }
            }
            "GLU" => {
                let pka = 4.4;
                if ph < pka {
                    updates.push((res_idx, "GLH"));
                }
            }
            "LYS" => {
                let pka = 10.5;
                if ph > pka {
                    updates.push((res_idx, "LYN"));
                }
            }
            "HIS" => {
                // HIS determination is the most complex
                let result =
                    determine_histidine_state(res_info, processed, &all_coords, &cell_list, ph);
                updates.push((res_idx, result));
            }
            _ => {}
        }
    }

    let modifications = updates.len();
    for (res_idx, new_name) in updates {
        rename_residue(processed, res_idx, new_name);
    }

    if modifications > 0 {
        log::debug!(
            "Normalized {} titratable residues based on pH {}",
            modifications,
            ph
        );
    }

    Ok(contradictions)
}

/// An SG-SG pair chosen for a disulfide: atom indices and their residues.
#[derive(Debug, Clone, Copy)]
struct SgPair {
    sg: [usize; 2],
    residue: [usize; 2],
    distance_a: f32,
}

/// Residue index of every atom, or `None` for an atom outside every residue.
fn residue_of_atoms(processed: &ProcessedStructure) -> Vec<Option<usize>> {
    let mut out = vec![None; processed.raw_atoms.atom_names.len()];
    for (ri, r) in processed.residue_info.iter().enumerate() {
        for slot in out.iter_mut().skip(r.start_atom).take(r.num_atoms) {
            *slot = Some(ri);
        }
    }
    out
}

/// Pairs CYS/CYX SG atoms of different residues within the disulfide cutoff.
///
/// Every SG conformer is a candidate (altloc "all"). Pairs are taken closest first,
/// ties broken by atom index, and a residue is used at most once. So three SG in a row
/// give one pair and one free residue, and both residues of a pair are decided together.
fn pair_disulfides(
    processed: &ProcessedStructure,
    all_coords: &[[f32; 3]],
    cell_list: &CellList,
    residue_of: &[Option<usize>],
) -> Vec<SgPair> {
    let is_cys = |name: &str| matches!(name, "CYS" | "CYX");
    let mut candidates: Vec<SgPair> = Vec::new();

    for (ri, r) in processed.residue_info.iter().enumerate() {
        if !is_cys(&r.res_name) {
            continue;
        }
        let span = r.start_atom..(r.start_atom + r.num_atoms);
        for sg in span.filter(|&i| processed.raw_atoms.atom_names[i] == "SG") {
            for nb in
                cell_list.query_neighbors(&all_coords[sg], all_coords, DISULFIDE_SG_SG_CUTOFF_A)
            {
                // Each unordered SG pair once: the lower index is the one that finds it.
                if nb <= sg || processed.raw_atoms.atom_names[nb] != "SG" {
                    continue;
                }
                let Some(rj) = residue_of[nb] else { continue };
                if rj == ri || !is_cys(&processed.residue_info[rj].res_name) {
                    continue;
                }
                candidates.push(SgPair {
                    sg: [sg, nb],
                    residue: [ri, rj],
                    distance_a: distance(&all_coords[sg], &all_coords[nb]),
                });
            }
        }
    }

    candidates.sort_by(|a, b| a.distance_a.total_cmp(&b.distance_a).then(a.sg.cmp(&b.sg)));

    let mut taken = vec![false; processed.residue_info.len()];
    let mut pairs = Vec::new();
    for c in candidates {
        let [ra, rb] = c.residue;
        if taken[ra] || taken[rb] {
            continue;
        }
        taken[ra] = true;
        taken[rb] = true;
        pairs.push(c);
    }
    pairs
}

/// Alternate-location labels are compatible when either is blank or both are equal.
/// A blank label is shared by every conformer, so it matches any.
fn alt_loc_compatible(a: char, b: char) -> bool {
    a == ' ' || b == ' ' || a == b
}

/// True when `residue` has a thiol hydrogen on its SG atom `sg`: a hydrogen (element H,
/// D or T) named HG, HG1, DG or DG1, or any such hydrogen within
/// `THIOL_HYDROGEN_SG_CUTOFF_A` of SG. A hydrogen in another alternate conformer
/// (labels both non-blank and different) does not count.
fn has_thiol_hydrogen(
    processed: &ProcessedStructure,
    all_coords: &[[f32; 3]],
    residue: usize,
    sg: usize,
) -> bool {
    let r = &processed.residue_info[residue];
    let sg_alt = processed.raw_atoms.alt_locs[sg];
    (r.start_atom..(r.start_atom + r.num_atoms)).any(|k| {
        is_hydrogen(&processed.raw_atoms.elements[k])
            && alt_loc_compatible(processed.raw_atoms.alt_locs[k], sg_alt)
            && (matches!(
                processed.raw_atoms.atom_names[k].as_str(),
                "HG" | "HG1" | "DG" | "DG1"
            ) || distance(&all_coords[k], &all_coords[sg]) <= THIOL_HYDROGEN_SG_CUTOFF_A)
    })
}

fn residue_site(processed: &ProcessedStructure, residue: usize) -> ResidueSite {
    let r = &processed.residue_info[residue];
    ResidueSite {
        res_name: r.res_name.clone(),
        chain_id: r.chain_id.clone(),
        res_id: r.res_id,
        insertion_code: r.insertion_code,
    }
}

fn determine_histidine_state(
    res_info: &crate::processing::residues::ResidueInfo,
    processed: &ProcessedStructure,
    all_coords: &[[f32; 3]],
    cell_list: &CellList,
    ph: f32,
) -> &'static str {
    // Collect coordinates and statuses for the ring
    let mut cg = None;
    let mut nd1 = None;
    let mut ce1 = None;
    let mut ne2 = None;
    let mut cd2 = None;

    let mut hd1_exists = false;
    let mut he2_exists = false;

    let span = res_info.start_atom..(res_info.start_atom + res_info.num_atoms);
    for (offset, atom_name) in processed.raw_atoms.atom_names[span.clone()]
        .iter()
        .enumerate()
    {
        let i = span.start + offset;
        match atom_name.as_str() {
            "CG" => cg = Some(i),
            "ND1" => nd1 = Some(i),
            "CE1" => ce1 = Some(i),
            "NE2" => ne2 = Some(i),
            "CD2" => cd2 = Some(i),
            "HD1" | "DD1" => hd1_exists = true,
            "HE2" | "DE2" => he2_exists = true,
            _ => {}
        }
    }

    // 1. Check existing hydrogens first
    if hd1_exists && he2_exists {
        return "HIP";
    } else if hd1_exists {
        return "HID";
    } else if he2_exists {
        return "HIE";
    }

    // 2. Fallback to pH if we can't do structural analysis
    if nd1.is_none() || ne2.is_none() || cg.is_none() || ce1.is_none() || cd2.is_none() {
        return if ph <= 6.5 { "HIP" } else { "HIE" }; // Most common neutral
    }

    let p_cg = &all_coords[cg.unwrap()];
    let p_nd1 = &all_coords[nd1.unwrap()];
    let p_ce1 = &all_coords[ce1.unwrap()];
    let p_ne2 = &all_coords[ne2.unwrap()];
    let p_cd2 = &all_coords[cd2.unwrap()];

    // 3. Low pH default
    if ph <= 6.5 {
        return "HIP";
    }

    // 4. H-Bond Scoring
    // ND1 is bonded to CG and CE1; NE2 to CE1 and CD2.
    let h_nd1_pred = predicted_hydrogen(p_nd1, p_cg, p_ce1, HBOND_NH_LENGTH_A);
    let h_ne2_pred = predicted_hydrogen(p_ne2, p_ce1, p_cd2, HBOND_NH_LENGTH_A);

    let nd1_forms_hbond = check_h_bond(
        p_nd1,
        &h_nd1_pred,
        cell_list,
        all_coords,
        processed,
        res_info,
    );
    let ne2_forms_hbond = check_h_bond(
        p_ne2,
        &h_ne2_pred,
        cell_list,
        all_coords,
        processed,
        res_info,
    );

    // If only one forms an H-bond, choose it. Otherwise, HIE is the generic default base.
    if ne2_forms_hbond && !nd1_forms_hbond {
        "HIE"
    } else if nd1_forms_hbond && !ne2_forms_hbond {
        "HID"
    } else {
        "HIE" // Default common tautomer
    }
}

/// Predicted N-H hydrogen of a ring nitrogen bonded to `bonded_a` and `bonded_b`.
///
/// The H is placed `length` A out from the nitrogen along the outer bisector: the sum of
/// the two bond vectors points out of the ring for a planar ring atom. Only the direction
/// matters for the H-bond angle test, so `length` changes where the H sits, not whether
/// an acceptor is found.
fn predicted_hydrogen(
    nitrogen: &[f32; 3],
    bonded_a: &[f32; 3],
    bonded_b: &[f32; 3],
    length: f32,
) -> [f32; 3] {
    let vec_out = add_vec(&sub_vec(nitrogen, bonded_a), &sub_vec(nitrogen, bonded_b));
    add_vec(nitrogen, &scale_to(vec_out, length))
}

/// Checks if a predicted hydrogen forms a valid H-bond with nearby acceptors
fn check_h_bond(
    donor_pos: &[f32; 3],
    h_pred_pos: &[f32; 3],
    cell_list: &CellList,
    all_coords: &[[f32; 3]],
    processed: &ProcessedStructure,
    res_info: &crate::processing::residues::ResidueInfo,
) -> bool {
    let cutoff = HBOND_DONOR_ACCEPTOR_CUTOFF_A;
    let neighbors = cell_list.query_neighbors(donor_pos, all_coords, cutoff);

    for nb in neighbors {
        // Must be external to the residue
        if nb >= res_info.start_atom && nb < res_info.start_atom + res_info.num_atoms {
            continue;
        }

        let element = processed.raw_atoms.elements[nb].to_uppercase();
        if element == "O" || element == "N" {
            let acceptor_pos = &all_coords[nb];
            // Angle at the donor between (donor -> predicted H) and (donor -> acceptor),
            // accepted when below 50 degrees. OpenMM measures its 50 degree limit at the
            // hydrogen instead, so the two criteria are not the same test. Kept as is.

            let vec_dh = sub_vec(h_pred_pos, donor_pos);
            let vec_da = sub_vec(acceptor_pos, donor_pos);

            let dot = dot_product(&vec_dh, &vec_da);
            let mag_dh = (dot_product(&vec_dh, &vec_dh)).sqrt();
            let mag_da = (dot_product(&vec_da, &vec_da)).sqrt();

            if mag_dh > 0.0 && mag_da > 0.0 {
                let cos_theta = dot / (mag_dh * mag_da);
                let cos_theta = cos_theta.clamp(-1.0, 1.0);
                let angle_rad = cos_theta.acos();
                // 50 degrees in radians is ~0.872
                if angle_rad < 0.872 {
                    return true;
                }
            }
        }
    }

    false
}

#[inline]
fn distance(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn sub_vec(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add_vec(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn dot_product(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn scale_to(v: [f32; 3], target_mag: f32) -> [f32; 3] {
    let mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if mag > 0.0 {
        let scale = target_mag / mag;
        [v[0] * scale, v[1] * scale, v[2] * scale]
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::structure::{AtomRecord, RawAtomData};

    fn make_test_structure() -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(10);
        // ASP
        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "ASP".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        // LYS
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "CA".to_string(),
            alt_loc: ' ',
            res_name: "LYS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 2,
            i_code: ' ',
            x: 10.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "C".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        // CYS 1
        raw.add_atom(AtomRecord {
            serial: 3,
            atom_name: "SG".to_string(),
            alt_loc: ' ',
            res_name: "CYS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 3,
            i_code: ' ',
            x: 20.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "S".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        // CYS 2: SG at 2.05 A from CYS 1 SG (coordinates are Angstrom)
        raw.add_atom(AtomRecord {
            serial: 4,
            atom_name: "SG".to_string(),
            alt_loc: ' ',
            res_name: "CYS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 4,
            i_code: ' ',
            x: 22.05,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "S".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });

        ProcessedStructure::from_raw(raw).unwrap()
    }

    #[test]
    fn test_ph_effects() {
        let mut p = make_test_structure();
        // pH 2.0 -> ASP should be ASH, LYS should stay LYS
        determine_protonation_states(&mut p, 2.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "ASH");
        assert_eq!(p.residue_info[1].res_name, "LYS");

        let mut p2 = make_test_structure();
        // pH 7.0 -> ASP stays ASP, LYS stays LYS
        determine_protonation_states(&mut p2, 7.0).unwrap();
        assert_eq!(p2.residue_info[0].res_name, "ASP");
        assert_eq!(p2.residue_info[1].res_name, "LYS");

        let mut p3 = make_test_structure();
        // pH 12.0 -> ASP stays ASP, LYS becomes LYN
        determine_protonation_states(&mut p3, 12.0).unwrap();
        assert_eq!(p3.residue_info[0].res_name, "ASP");
        assert_eq!(p3.residue_info[1].res_name, "LYN");
    }

    #[test]
    fn test_disulfide() {
        let mut p = make_test_structure();
        // CYS at res 3 and 4 have SG 2.05 A apart. Should form CYX.
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[2].res_name, "CYX");
        assert_eq!(p.residue_info[3].res_name, "CYX");
    }

    #[test]
    fn test_his_preexisting_h() {
        // Test HID, HIE, HIP overrides based on existing H atoms
        let mut raw = RawAtomData::with_capacity(10);
        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "ND1".to_string(),
            alt_loc: ' ',
            res_name: "HIS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "N".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "HD1".to_string(),
            alt_loc: ' ',
            res_name: "HIS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 1.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "H".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        let mut p = ProcessedStructure::from_raw(raw).unwrap();
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HID");

        let mut raw = RawAtomData::with_capacity(10);
        raw.add_atom(AtomRecord {
            serial: 1,
            atom_name: "NE2".to_string(),
            alt_loc: ' ',
            res_name: "HIS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 0.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "N".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        raw.add_atom(AtomRecord {
            serial: 2,
            atom_name: "HE2".to_string(),
            alt_loc: ' ',
            res_name: "HIS".to_string(),
            chain_id: "A".to_string(),
            res_seq: 1,
            i_code: ' ',
            x: 0.0,
            y: 0.0,
            z: 1.0,
            occupancy: 1.0,
            temp_factor: 0.0,
            element: "H".to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        });
        let mut p = ProcessedStructure::from_raw(raw).unwrap();
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HIE");
    }
    /// Builds a residue atom at `pos` (Angstrom).
    fn rec(
        serial: i32,
        name: &str,
        res: &str,
        res_seq: i32,
        pos: [f32; 3],
        element: &str,
    ) -> AtomRecord {
        AtomRecord {
            serial,
            atom_name: name.to_string(),
            alt_loc: ' ',
            res_name: res.to_string(),
            chain_id: "A".to_string(),
            res_seq,
            i_code: ' ',
            x: pos[0],
            y: pos[1],
            z: pos[2],
            occupancy: 1.0,
            temp_factor: 0.0,
            element: element.to_string(),
            charge: None,
            radius: None,
            is_hetatm: false,
        }
    }

    /// Two CYS residues whose SG atoms are `sg_sg` Angstrom apart.
    /// Optionally adds an HG (1.34 A from SG) to the first residue.
    fn cys_pair(sg_sg: f32, hg_on_first: bool) -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(6);
        raw.add_atom(rec(1, "CB", "CYS", 1, [0.0, 0.0, 0.0], "C"));
        raw.add_atom(rec(2, "SG", "CYS", 1, [0.0, 2.0, 0.0], "S"));
        if hg_on_first {
            raw.add_atom(rec(3, "HG", "CYS", 1, [0.0, 3.34, 0.0], "H"));
        }
        raw.add_atom(rec(4, "CB", "CYS", 2, [sg_sg, 0.0, 0.0], "C"));
        raw.add_atom(rec(5, "SG", "CYS", 2, [sg_sg, 2.0, 0.0], "S"));
        ProcessedStructure::from_raw(raw).unwrap()
    }

    #[test]
    fn test_disulfide_at_physical_distance_makes_both_partners_cyx() {
        // 2.05 A is the SG-SG distance of a real disulfide.
        let mut p = cys_pair(2.05, false);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "CYX");
        assert_eq!(p.residue_info[1].res_name, "CYX");
    }

    #[test]
    fn test_cys_sg_pair_beyond_disulfide_cutoff_stays_cys() {
        // 3.5 A apart: too far for an SG-SG bond (cutoff 2.5 A).
        let mut p = cys_pair(3.5, false);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "CYS");
        assert_eq!(p.residue_info[1].res_name, "CYS");
    }

    #[test]
    fn test_cys_sg_near_methionine_sd_is_not_cyx() {
        // A sulfur within 2.05 A that is not an SG of a CYS/CYX must not count.
        let mut raw = RawAtomData::with_capacity(4);
        raw.add_atom(rec(1, "CB", "CYS", 1, [0.0, 0.0, 0.0], "C"));
        raw.add_atom(rec(2, "SG", "CYS", 1, [0.0, 2.0, 0.0], "S"));
        raw.add_atom(rec(3, "CG", "MET", 2, [2.05, 0.0, 0.0], "C"));
        raw.add_atom(rec(4, "SD", "MET", 2, [2.05, 2.0, 0.0], "S"));
        let mut p = ProcessedStructure::from_raw(raw).unwrap();
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "CYS");
    }

    #[test]
    fn test_disulfide_with_hg_on_one_partner_keeps_input_names() {
        // Explicit hydrogens in the input win: a bonded SG with a thiol H keeps
        // both names, and the contradiction is returned rather than raised.
        let mut p = cys_pair(2.05, true);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "CYS");
        assert_eq!(p.residue_info[1].res_name, "CYS");
    }

    #[test]
    fn test_disulfide_with_hg1_partner_keeps_input_names() {
        // CHARMM names the thiol hydrogen HG1.
        let mut p = cys_pair(2.05, true);
        for atom in &mut p.raw_atoms.atom_names {
            if atom == "HG" {
                *atom = "HG1".to_string();
            }
        }
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "CYS");
        assert_eq!(p.residue_info[1].res_name, "CYS");
    }

    #[test]
    fn test_three_sg_in_a_row_gives_one_pair_and_one_free_cys() {
        // SG at x = 0, 2.0, 4.0 (A). Pairs (0,1) and (1,2) are both 2.0 A; the
        // closest-first rule takes (0,1) by atom index and leaves residue 3 free.
        let mut raw = RawAtomData::with_capacity(9);
        for (k, x) in [0.0_f32, 2.0, 4.0].into_iter().enumerate() {
            let seq = k as i32 + 1;
            raw.add_atom(rec(seq * 2 - 1, "CB", "CYS", seq, [x, 0.0, 0.0], "C"));
            raw.add_atom(rec(seq * 2, "SG", "CYS", seq, [x, 2.0, 0.0], "S"));
        }
        let mut p = ProcessedStructure::from_raw(raw).unwrap();
        determine_protonation_states(&mut p, 7.0).unwrap();
        let names: Vec<&str> = p.residue_info.iter().map(|r| r.res_name.as_str()).collect();
        assert_eq!(names, ["CYX", "CYX", "CYS"]);
    }

    #[test]
    fn test_altloc_conformer_pairs_and_renames_both_residues() {
        // Residue 1 has two SG conformers. altA (listed first) is unbonded, altB
        // is 2.0 A from residue 2. The pair must be found through altB and both
        // residues renamed; the first-listed conformer must not decide alone.
        let mut raw = RawAtomData::with_capacity(5);
        let mut alt_a = rec(2, "SG", "CYS", 1, [0.0, 8.0, 0.0], "S");
        alt_a.alt_loc = 'A';
        let mut alt_b = rec(3, "SG", "CYS", 1, [0.0, 2.0, 0.0], "S");
        alt_b.alt_loc = 'B';
        raw.add_atom(rec(1, "CB", "CYS", 1, [0.0, 0.0, 0.0], "C"));
        raw.add_atom(alt_a);
        raw.add_atom(alt_b);
        raw.add_atom(rec(4, "CB", "CYS", 2, [2.0, 0.0, 0.0], "C"));
        raw.add_atom(rec(5, "SG", "CYS", 2, [0.0, 4.0, 0.0], "S"));
        let mut p = ProcessedStructure::from_raw(raw).unwrap();
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "CYX");
        assert_eq!(p.residue_info[1].res_name, "CYX");
    }

    /// Regular pentagon ring of a HIS side chain (Angstrom). Ring bonds are 1.37 A,
    /// so the circumradius is 1.166 A. Order: CG-ND1-CE1-NE2-CD2 (angles 90, 162, 234, 306, 18 deg).
    /// For a regular pentagon the outward bisector at each atom is radial, so a
    /// radial acceptor lies exactly along the predicted N-H.
    fn his_ring_with_acceptor(acceptor_dist: f32, acceptor_on_nd1: bool) -> ProcessedStructure {
        const R: f32 = 1.166;
        let on_ring = |deg: f32| {
            let t = deg.to_radians();
            [R * t.cos(), R * t.sin(), 0.0]
        };
        let ring = [
            ("CG", 90.0, "C"),
            ("ND1", 162.0, "N"),
            ("CE1", 234.0, "C"),
            ("NE2", 306.0, "N"),
            ("CD2", 18.0, "C"),
        ];
        let mut raw = RawAtomData::with_capacity(6);
        for (i, (name, deg, el)) in ring.iter().enumerate() {
            raw.add_atom(rec(i as i32 + 1, name, "HIS", 1, on_ring(*deg), el));
        }
        // Acceptor on the radial line through ND1 (162 deg) or NE2 (306 deg).
        let deg = if acceptor_on_nd1 {
            162.0_f32
        } else {
            306.0_f32
        };
        let t = deg.to_radians();
        let r = R + acceptor_dist;
        raw.add_atom(rec(10, "O", "HOH", 2, [r * t.cos(), r * t.sin(), 0.0], "O"));
        ProcessedStructure::from_raw(raw).unwrap()
    }

    #[test]
    fn test_his_h_bond_scoring_nd1_donor_at_physical_distance_gives_hid() {
        // O 2.9 A from ND1 along the predicted N-H: ND1 donates, so HID.
        let mut p = his_ring_with_acceptor(2.9, true);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HID");
    }

    #[test]
    fn test_his_h_bond_scoring_ne2_donor_at_physical_distance_is_detected() {
        // O 2.9 A from NE2 along its predicted N-H. The final name is HIE, which is
        // also the default, so assert on the detection itself.
        let p = his_ring_with_acceptor(2.9, false);
        assert!(donates(&p, "NE2", HBOND_NH_LENGTH_A));
        assert!(!donates(&p, "ND1", HBOND_NH_LENGTH_A));
    }

    #[test]
    fn test_his_h_bond_beyond_35_a_is_not_counted() {
        // O 4.0 A from ND1: outside the 3.5 A donor-acceptor cutoff, so no H-bond
        // and the default HIE stands.
        let mut p = his_ring_with_acceptor(4.0, true);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HIE");
    }

    /// Ring radius (A) of a regular pentagon with 1.37 A bonds.
    const RING_R_A: f32 = 1.166;

    fn ring_pos(deg: f32) -> [f32; 3] {
        let t = deg.to_radians();
        [RING_R_A * t.cos(), RING_R_A * t.sin(), 0.0]
    }

    /// Unit vector at `deg` (radial from the ring centre) and its +90 deg turn.
    fn radial(deg: f32) -> [f32; 3] {
        let t = deg.to_radians();
        [t.cos(), t.sin(), 0.0]
    }

    fn perpendicular(deg: f32) -> [f32; 3] {
        let t = deg.to_radians();
        [-t.sin(), t.cos(), 0.0]
    }

    fn offset(from: [f32; 3], dir: [f32; 3], d: f32) -> [f32; 3] {
        [
            from[0] + d * dir[0],
            from[1] + d * dir[1],
            from[2] + d * dir[2],
        ]
    }

    /// HIS ring (CG 90, ND1 162, CE1 234, NE2 306, CD2 18 deg) plus waters at `waters`.
    fn his_ring_with_waters(waters: &[[f32; 3]]) -> ProcessedStructure {
        let ring = [
            ("CG", 90.0, "C"),
            ("ND1", 162.0, "N"),
            ("CE1", 234.0, "C"),
            ("NE2", 306.0, "N"),
            ("CD2", 18.0, "C"),
        ];
        let mut raw = RawAtomData::with_capacity(5 + waters.len());
        for (i, (name, deg, el)) in ring.iter().enumerate() {
            raw.add_atom(rec(i as i32 + 1, name, "HIS", 1, ring_pos(*deg), el));
        }
        for (k, w) in waters.iter().enumerate() {
            raw.add_atom(rec(10 + k as i32, "O", "HOH", 2 + k as i32, *w, "O"));
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    /// Whether `check_h_bond` finds an acceptor for the predicted N-H of ring nitrogen
    /// `nitrogen` ("ND1" or "NE2"), with the hydrogen placed `length` A out.
    fn donates(p: &ProcessedStructure, nitrogen: &str, length: f32) -> bool {
        let all = p.extract_all_coords();
        let cell_list = CellList::new(&all, HBOND_DONOR_ACCEPTOR_CUTOFF_A);
        let index = |name: &str| {
            p.raw_atoms
                .atom_names
                .iter()
                .position(|a| a == name)
                .unwrap()
        };
        let (a, b) = match nitrogen {
            "ND1" => ("CG", "CE1"),
            "NE2" => ("CE1", "CD2"),
            other => panic!("not a histidine ring nitrogen: {other}"),
        };
        let n = index(nitrogen);
        let h = predicted_hydrogen(&all[n], &all[index(a)], &all[index(b)], length);
        check_h_bond(&all[n], &h, &cell_list, &all, p, &p.residue_info[0])
    }

    #[test]
    fn test_his_ne2_detected_while_nd1_neighbour_is_off_axis() {
        // Both nitrogens have a heavy neighbour within 3.5 A. ND1's neighbour lies 90
        // deg off its predicted N-H, so the angle test rejects it. NE2's lies on axis.
        let nd1_off_axis = offset(ring_pos(162.0), perpendicular(162.0), 2.9);
        let ne2_on_axis = offset(ring_pos(306.0), radial(306.0), 2.9);
        let p = his_ring_with_waters(&[nd1_off_axis, ne2_on_axis]);

        assert!(
            distance(&nd1_off_axis, &ring_pos(162.0)) <= HBOND_DONOR_ACCEPTOR_CUTOFF_A,
            "the ND1 neighbour must be in range for this test to mean anything"
        );
        assert!(!donates(&p, "ND1", HBOND_NH_LENGTH_A));
        assert!(donates(&p, "NE2", HBOND_NH_LENGTH_A));
    }

    #[test]
    fn test_his_both_nitrogens_donate_and_default_stays_hie() {
        let nd1_on_axis = offset(ring_pos(162.0), radial(162.0), 2.9);
        let ne2_on_axis = offset(ring_pos(306.0), radial(306.0), 2.9);
        let p = his_ring_with_waters(&[nd1_on_axis, ne2_on_axis]);
        assert!(donates(&p, "ND1", HBOND_NH_LENGTH_A));
        assert!(donates(&p, "NE2", HBOND_NH_LENGTH_A));
        let mut p = p;
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HIE");
    }

    #[test]
    fn test_his_detection_does_not_depend_on_nh_length() {
        // The angle is taken at the donor, so scaling the predicted N-H changes where the
        // H sits but not the outcome. Check both an on-axis and an off-axis case.
        let nd1_on_axis = offset(ring_pos(162.0), radial(162.0), 2.9);
        let nd1_off_axis = offset(ring_pos(162.0), perpendicular(162.0), 2.9);
        let on = his_ring_with_waters(&[nd1_on_axis]);
        let off = his_ring_with_waters(&[nd1_off_axis]);
        for length in [0.5_f32, HBOND_NH_LENGTH_A, 1.5] {
            assert!(donates(&on, "ND1", length), "on-axis at length {length}");
            assert!(!donates(&off, "ND1", length), "off-axis at length {length}");
        }
    }

    #[test]
    fn test_predicted_hydrogen_is_placed_one_angstrom_out() {
        let all = his_ring_with_waters(&[]).extract_all_coords();
        let h = predicted_hydrogen(&all[1], &all[0], &all[2], HBOND_NH_LENGTH_A);
        assert!((distance(&h, &all[1]) - HBOND_NH_LENGTH_A).abs() < 1e-4);
    }

    /// Two CYS residues with SG 2.05 A apart. An extra atom `h_name` (element `h_element`)
    /// sits `h_dist` A from the first SG, in residue 1. `alt_b_first` puts a conformer of
    /// residue 1 before its bonded one (used by the altloc tests).
    fn cys_pair_with_atom(h_name: &str, h_element: &str, h_dist: f32) -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(6);
        raw.add_atom(rec(1, "CB", "CYS", 1, [0.0, 0.0, 0.0], "C"));
        raw.add_atom(rec(2, "SG", "CYS", 1, [0.0, 2.0, 0.0], "S"));
        raw.add_atom(rec(
            3,
            h_name,
            "CYS",
            1,
            [0.0, 2.0 + h_dist, 0.0],
            h_element,
        ));
        raw.add_atom(rec(4, "CB", "CYS", 2, [2.05, 0.0, 0.0], "C"));
        raw.add_atom(rec(5, "SG", "CYS", 2, [2.05, 2.0, 0.0], "S"));
        ProcessedStructure::from_raw(raw).unwrap()
    }

    #[test]
    fn test_cyx_only_structure_is_checked_for_contradictions() {
        // Both residues already named CYX, one with an HG. Nothing else titratable is
        // present, so this must still be reported.
        let mut p = cys_pair(2.05, true);
        rename_residue(&mut p, 0, "CYX");
        rename_residue(&mut p, 1, "CYX");
        let found = determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(found.len(), 1, "a CYX-only contradiction must be reported");
    }

    #[test]
    fn test_deuterium_thiol_hydrogen_is_an_explicit_hydrogen() {
        for name in ["DG", "DG1"] {
            let mut p = cys_pair_with_atom(name, "D", 1.34);
            let found = determine_protonation_states(&mut p, 7.0).unwrap();
            assert_eq!(
                found.len(),
                1,
                "{name} on SG must count as a thiol hydrogen"
            );
            assert_eq!(p.residue_info[0].res_name, "CYS");
            assert_eq!(p.residue_info[1].res_name, "CYS");
        }
    }

    #[test]
    fn test_thiol_hydrogen_rule_is_by_distance_not_name() {
        // A hydrogen named HX within 1.6 A of SG counts (1.34 A here) ...
        let mut near = cys_pair_with_atom("HX", "H", 1.34);
        assert_eq!(
            determine_protonation_states(&mut near, 7.0).unwrap().len(),
            1
        );
        // ... and one at 1.8 A does not.
        let mut far = cys_pair_with_atom("HX", "H", 1.8);
        assert_eq!(
            determine_protonation_states(&mut far, 7.0).unwrap().len(),
            0
        );
        assert_eq!(far.residue_info[0].res_name, "CYX");
    }

    #[test]
    fn test_altloc_hydrogen_of_other_conformer_does_not_block_the_bond() {
        // Residue 1 has two SG conformers. altA is unbonded and carries an HG. altB is the
        // one 2.0 A from residue 2 and has no hydrogen. altA's HG must not block altB.
        let mut raw = RawAtomData::with_capacity(7);
        raw.add_atom(rec(1, "CB", "CYS", 1, [0.0, 0.0, 0.0], "C"));
        let mut sg_a = rec(2, "SG", "CYS", 1, [0.0, 8.0, 0.0], "S");
        sg_a.alt_loc = 'A';
        raw.add_atom(sg_a);
        let mut hg_a = rec(3, "HG", "CYS", 1, [0.0, 9.34, 0.0], "H");
        hg_a.alt_loc = 'A';
        raw.add_atom(hg_a);
        let mut sg_b = rec(4, "SG", "CYS", 1, [0.0, 2.0, 0.0], "S");
        sg_b.alt_loc = 'B';
        raw.add_atom(sg_b);
        raw.add_atom(rec(5, "CB", "CYS", 2, [2.0, 0.0, 0.0], "C"));
        raw.add_atom(rec(6, "SG", "CYS", 2, [0.0, 4.0, 0.0], "S"));
        let mut p = ProcessedStructure::from_raw(raw).unwrap();
        let found = determine_protonation_states(&mut p, 7.0).unwrap();
        assert!(
            found.is_empty(),
            "altA's HG must not contradict altB's bond: {found:?}"
        );
        assert_eq!(p.residue_info[0].res_name, "CYX");
        assert_eq!(p.residue_info[1].res_name, "CYX");
    }

    #[test]
    fn test_histidine_deuterium_names_count_as_present_hydrogens() {
        // DD1 / DE2 are the deuterium names of HD1 / HE2: they mark the protonated N.
        for (name, expected) in [("DD1", "HID"), ("DE2", "HIE")] {
            let mut raw = RawAtomData::with_capacity(2);
            let nitrogen = if name == "DD1" { "ND1" } else { "NE2" };
            raw.add_atom(rec(1, nitrogen, "HIS", 1, [0.0, 0.0, 0.0], "N"));
            raw.add_atom(rec(2, name, "HIS", 1, [0.0, 0.0, 1.0], "D"));
            let mut p = ProcessedStructure::from_raw(raw).unwrap();
            determine_protonation_states(&mut p, 7.0).unwrap();
            assert_eq!(
                p.residue_info[0].res_name, expected,
                "{name} must count as present"
            );
        }
    }
}
