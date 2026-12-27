use crate::processing::residues::ProcessedStructure;
use proxide_geometry::geometry::cell_list::CellList;

// Coordinates passed to this module by `extract_all_coords` are in Angstrom,
// so every distance constant below is in Angstrom.

/// SG-SG distance cutoff for a disulfide bond. A real bond is ~2.05 A.
/// Same value as the `threshold` in `crates/proxide_fixer/src/sanitizers/disulfide.rs`.
const DISULFIDE_SG_SG_CUTOFF_A: f32 = 2.5;

/// Donor-acceptor distance cutoff for a histidine N-H...O/N hydrogen bond.
const HBOND_DONOR_ACCEPTOR_CUTOFF_A: f32 = 3.5;

/// Length of the predicted N-H bond used to place the histidine hydrogen.
const HBOND_NH_LENGTH_A: f32 = 1.0;

/// True when atom `atom` belongs to a residue that has an atom named `name`.
fn atom_residue_has(processed: &ProcessedStructure, atom: usize, name: &str) -> bool {
    processed.residue_info.iter().any(|r| {
        let span = r.start_atom..(r.start_atom + r.num_atoms);
        span.contains(&atom)
            && span
                .clone()
                .any(|i| processed.raw_atoms.atom_names[i] == name)
    })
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
/// Follows OpenMM semantics for HIS, CYS, ASP, GLU, LYS rules.
pub fn determine_protonation_states(
    processed: &mut ProcessedStructure,
    ph: f32,
) -> Result<(), String> {
    // Check if we even need to bother with topology checks
    let has_titratable = processed
        .residue_info
        .iter()
        .any(|r| matches!(r.res_name.as_str(), "HIS" | "CYS" | "ASP" | "GLU" | "LYS"));

    if !has_titratable {
        return Ok(());
    }

    let all_coords = processed.extract_all_coords();
    // `query_neighbors` searches only the 27 cells around the query point, so the
    // cell size must be at least the largest query radius used below.
    let cell_size_a = DISULFIDE_SG_SG_CUTOFF_A.max(HBOND_DONOR_ACCEPTOR_CUTOFF_A);
    let cell_list = CellList::new(&all_coords, cell_size_a);

    let mut modifications = 0;

    // We can't mutate `processed.residue_info` while iterating over it safely if we also need to access `raw_atoms` and other things.
    // So we'll run a pass to gather updates.
    let mut updates = Vec::new();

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
            "CYS" => {
                // Check for disulfide bridge
                // Find SG atom
                let mut sg_idx = None;
                let span = res_info.start_atom..(res_info.start_atom + res_info.num_atoms);
                for (i, atom_name) in processed.raw_atoms.atom_names[span.clone()]
                    .iter()
                    .enumerate()
                {
                    if atom_name == "SG" {
                        sg_idx = Some(span.start + i);
                        break;
                    }
                }

                if let Some(sg) = sg_idx {
                    // Partner must be the SG of another CYS or CYX. Any other sulfur
                    // (e.g. MET SD) within the cutoff does not make a disulfide.
                    let partner_sg = cell_list
                        .query_neighbors(&all_coords[sg], &all_coords, DISULFIDE_SG_SG_CUTOFF_A)
                        .into_iter()
                        .find(|&nb| {
                            let outside = nb < res_info.start_atom
                                || nb >= res_info.start_atom + res_info.num_atoms;
                            outside
                                && processed.raw_atoms.atom_names[nb] == "SG"
                                && matches!(
                                    processed.raw_atoms.res_names[nb].as_str(),
                                    "CYS" | "CYX"
                                )
                        });

                    if let Some(nb) = partner_sg {
                        // A disulfide has no thiol hydrogen. An explicit HG on either
                        // partner contradicts the bond, so fail rather than guess.
                        if atom_residue_has(processed, sg, "HG")
                            || atom_residue_has(processed, nb, "HG")
                        {
                            return Err(format!(
                                "{} {} and the SG at atom {} form a disulfide ({:.2} A) but one residue has an HG atom; remove the HG or the S-S bond from the input",
                                res_info.res_name,
                                res_info.res_id,
                                nb,
                                distance(&all_coords[sg], &all_coords[nb]),
                            ));
                        }
                        updates.push((res_idx, "CYX"));
                    }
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

    for (res_idx, new_name) in updates {
        rename_residue(processed, res_idx, new_name);
        modifications += 1;
    }

    if modifications > 0 {
        log::debug!(
            "Normalized {} titratable residues based on pH {}",
            modifications,
            ph
        );
    }

    Ok(())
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
            "HD1" => hd1_exists = true,
            "HE2" => he2_exists = true,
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
    // Calculate predicted normal vectors representing the lone pairs.
    // We approximate the H position by bisecting the outer angle.
    // For ND1, bonded to CG and CE1.
    // Vector CG->ND1 + Vector CE1->ND1 is roughly pointing OUT of the ring.
    let vec_out_nd1 = add_vec(&sub_vec(p_nd1, p_cg), &sub_vec(p_nd1, p_ce1));
    let h_nd1_pred = add_vec(p_nd1, &scale_to(vec_out_nd1, HBOND_NH_LENGTH_A));

    // For NE2, bonded to CE1 and CD2.
    let vec_out_ne2 = add_vec(&sub_vec(p_ne2, p_ce1), &sub_vec(p_ne2, p_cd2));
    let h_ne2_pred = add_vec(p_ne2, &scale_to(vec_out_ne2, HBOND_NH_LENGTH_A));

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
            // Check Angle: angle between (Donor -> H) and (Donor -> Acceptor)
            // It should be small (OpenMM uses < 50 deg D-H-A, meaning H is between Donor and Acceptor)
            // Let's implement Donor-H-Acceptor angle > 130 deg (or < 50 deg for Donor-Acceptor to Donor-H)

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
    fn test_disulfide_with_hg_on_one_partner_is_an_error() {
        // A disulfide has no thiol hydrogen. The input contradicts itself, so the
        // call fails and nothing is renamed.
        let mut p = cys_pair(2.05, true);
        let err = determine_protonation_states(&mut p, 7.0).unwrap_err();
        assert!(err.contains("HG"), "error should name the hydrogen: {err}");
        assert_eq!(p.residue_info[0].res_name, "CYS");
        assert_eq!(p.residue_info[1].res_name, "CYS");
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
    fn test_his_h_bond_scoring_ne2_donor_at_physical_distance_gives_hie() {
        // O 2.9 A from NE2 along its predicted N-H: NE2 donates, so HIE.
        let mut p = his_ring_with_acceptor(2.9, false);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HIE");
    }

    #[test]
    fn test_his_h_bond_beyond_35_a_is_not_counted() {
        // O 4.0 A from ND1: outside the 3.5 A donor-acceptor cutoff, so no H-bond
        // and the default HIE stands.
        let mut p = his_ring_with_acceptor(4.0, true);
        determine_protonation_states(&mut p, 7.0).unwrap();
        assert_eq!(p.residue_info[0].res_name, "HIE");
    }
}
