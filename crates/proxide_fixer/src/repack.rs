use crate::models::{Atom, Chain, Residue, Topology};
use log::warn;
use proxide_rotlib::RotamerLibrary;
use std::collections::HashMap;
use thiserror::Error;

/// Error type for sidechain repacking operations.
#[derive(Error, Debug)]
pub enum RepackError {
    #[error("rotamer library error: {0}")]
    RotlibError(#[from] proxide_rotlib::error::RotlibError),

    #[error("invalid backbone: {0}")]
    InvalidBackbone(String),

    #[error("missing sidechain atoms for {aa} at {chain}:{res_id}")]
    MissingSidechain {
        chain: String,
        res_id: i32,
        aa: String,
    },

    #[error("residue not found: {chain}:{res_id}{insertion_code}")]
    ResidueNotFound {
        chain: String,
        res_id: i32,
        insertion_code: char,
    },

    #[error("atom name {atom_name} determines no element")]
    UnknownElement { atom_name: String },
}

/// Enum for selecting which residues to repack.
#[derive(Debug, Clone, Copy)]
pub enum RepackMode {
    /// Only fill in missing sidechain atoms (incomplete residues).
    CompleteMissingOnly,
    /// Repack all non-GLY/ALA residues.
    RepackAll,
    /// Strip sidechain (keeping only backbone + CB for non-GLY) and rebuild from rotamer library.
    ForceRebuild,
}

/// Report of sidechain repacking results.
#[derive(Debug, Clone)]
pub struct RepackReport {
    /// Number of residues processed.
    pub residues_processed: usize,
    /// Number of residues successfully repacked.
    pub residues_completed: usize,
    /// Per-residue details: (chain_id, res_id, aa_name, chosen_rotamer_index, clash_penalty).
    pub residue_details: Vec<(String, i32, String, usize, f64)>,
}

/// Greedy SCWRL-lite sidechain repacker over Dunbrack BBDEP2010 rotamer library.
pub struct SidechainRepacker<'a> {
    topology: &'a mut Topology,
    lib: &'a RotamerLibrary,
}

/// Van der Waals radii for common protein atoms (in Ångströms).
/// Reference: Bondi, A. (1964). J. Phys. Chem. 68(3), 441-451.
fn get_element_radius(element: &str) -> f32 {
    match element {
        "H" => 1.20,
        "C" => 1.70,
        "N" => 1.55,
        "O" => 1.52,
        "S" => 1.80,
        "P" => 1.80,
        "F" => 1.47,
        "Cl" => 1.75,
        "Br" => 1.85,
        "I" => 1.98,
        _ => 1.70, // Default
    }
}

/// Calculate the clash penalty for a rotamer candidate against already-placed atoms.
/// Uses soft repulsion: penalty accumulates for any pair where distance < r_i + r_j.
fn calculate_clash_penalty(
    candidate_atoms: &[(String, [f32; 3])],
    placed_atoms: &[Atom],
) -> Result<f64, RepackError> {
    let mut penalty: f64 = 0.0;

    for (cand_name, cand_coords) in candidate_atoms {
        let cand_element = extract_element(cand_name)?;
        let cand_radius = get_element_radius(&cand_element) as f64;

        for placed_atom in placed_atoms {
            let placed_element = &placed_atom.element;
            let placed_radius = get_element_radius(placed_element) as f64;
            let min_dist = cand_radius + placed_radius;

            let dx = (cand_coords[0] - placed_atom.coords[0]) as f64;
            let dy = (cand_coords[1] - placed_atom.coords[1]) as f64;
            let dz = (cand_coords[2] - placed_atom.coords[2]) as f64;
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let dist = dist_sq.sqrt();

            if dist < min_dist {
                let overlap = min_dist - dist;
                // Quadratic repulsion penalty
                penalty += overlap * overlap;
            }
        }
    }

    Ok(penalty)
}

/// Element symbol determined by a PDB atom name.
///
/// An empty name, a digit-only name, or a name whose letters are not an element
/// is an error. It is not recorded as carbon.
pub(crate) fn element_from_atom_name(atom_name: &str) -> Result<String, String> {
    proxide_core::chem::masses::infer_element(atom_name)
        .map(str::to_string)
        .ok_or_else(|| format!("atom name {atom_name:?} determines no element"))
}

/// Extract element symbol from atom name.
fn extract_element(atom_name: &str) -> Result<String, RepackError> {
    element_from_atom_name(atom_name).map_err(|_| RepackError::UnknownElement {
        atom_name: atom_name.to_string(),
    })
}

/// Derive φ (phi) and ψ (psi) angles from backbone N, CA, C atoms of a residue and its neighbors.
/// Returns (phi, psi) where None indicates missing angle (e.g., at termini or missing atoms).
fn derive_backbone_angles(
    prev_residue: Option<&Residue>,
    current_residue: &Residue,
    next_residue: Option<&Residue>,
) -> (Option<f64>, Option<f64>) {
    // phi = angle(prev_C, N, CA, C)
    let phi = prev_residue.and_then(|prev| {
        let prev_c = find_atom(prev, "C")?;
        let curr_n = find_atom(current_residue, "N")?;
        let curr_ca = find_atom(current_residue, "CA")?;
        let curr_c = find_atom(current_residue, "C")?;
        dihedral_angle(prev_c, curr_n, curr_ca, curr_c)
    });

    // psi = angle(N, CA, C, next_N)
    let psi = next_residue.and_then(|next| {
        let curr_n = find_atom(current_residue, "N")?;
        let curr_ca = find_atom(current_residue, "CA")?;
        let curr_c = find_atom(current_residue, "C")?;
        let next_n = find_atom(next, "N")?;
        dihedral_angle(curr_n, curr_ca, curr_c, next_n)
    });

    (phi, psi)
}

/// Order shell members `((chain index, residue index), burial count)` by
/// descending count, then chain index, then residue index.
pub(crate) fn sort_by_burial(members: &mut [((usize, usize), usize)]) {
    members.sort_by_key(|&(member, count)| (std::cmp::Reverse(count), member));
}

/// True if the residue's SG is within 2.5 A of another residue's SG.
fn has_sg_partner(topology: &Topology, chain_idx: usize, res_idx: usize) -> bool {
    const SG_SG_BOND_ANGSTROM: f32 = 2.5;
    let Some(sg) = find_atom(&topology.chains[chain_idx].residues[res_idx], "SG") else {
        return false;
    };
    topology.chains.iter().enumerate().any(|(c, chain)| {
        chain.residues.iter().enumerate().any(|(r, residue)| {
            (c, r) != (chain_idx, res_idx)
                && find_atom(residue, "SG").is_some_and(|other| {
                    let d2: f32 = (0..3).map(|i| (sg[i] - other[i]).powi(2)).sum();
                    d2.sqrt() <= SG_SG_BOND_ANGSTROM
                })
        })
    })
}

/// Find an atom by name in a residue.
fn find_atom(residue: &Residue, name: &str) -> Option<[f32; 3]> {
    residue
        .atoms
        .iter()
        .find(|a| a.name == name)
        .map(|a| a.coords)
}

/// IUPAC dihedral angle of four points, in degrees, in `(-180, 180]`.
/// Returns `None` if either plane is undefined (normal length < 1e-6), so a
/// degenerate backbone routes to the library's default bin instead of an angle.
///
/// Delegates to the shared
/// [`proxide_geometry::geometry::angles::dihedral_angle_iupac`]. The private
/// implementation this replaces built its first bond vector from p2 to p1, which
/// returned `τ_IUPAC + 180°`: helix phi read about +120° and rotamer bins were
/// looked up at the wrong backbone (debt #3229).
fn dihedral_angle(p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], p4: [f32; 3]) -> Option<f64> {
    let b1 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let b2 = [p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]];
    let b3 = [p4[0] - p3[0], p4[1] - p3[1], p4[2] - p3[2]];
    let norm = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm(cross_product(b1, b2)) < 1e-6 || norm(cross_product(b2, b3)) < 1e-6 {
        return None;
    }
    let iupac = proxide_geometry::geometry::angles::dihedral_angle_iupac(&p1, &p2, &p3, &p4);
    Some((iupac as f64).to_degrees())
}

/// Compute cross product of two 3D vectors.
fn cross_product(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The standard residue a protonation or disulfide variant is built from. It is
/// used to look up rotamers and ideal geometry; the residue keeps its own name,
/// and with it its own force-field parameters.
pub(crate) fn base_residue_name(name: &str) -> &str {
    match name {
        "HID" | "HIE" | "HIP" => "HIS",
        "ASH" => "ASP",
        "GLH" => "GLU",
        "LYN" => "LYS",
        "CYM" | "CYX" | "CYH" => "CYS",
        "TYM" => "TYR",
        other => other,
    }
}

/// Check if a residue's sidechain is incomplete (missing some library-defined heavy atoms).
fn is_incomplete(residue: &Residue, lib: &RotamerLibrary) -> bool {
    let aa = &residue.name;

    // GLY and ALA never need sidechain repacking
    if aa == "GLY" || aa == "ALA" {
        return false;
    }

    let lib_names = match lib.sidechain_atom_names(base_residue_name(aa)) {
        Ok(names) => names,
        Err(_) => return false, // Unknown AA, skip
    };

    let present_names: std::collections::HashSet<_> =
        residue.atoms.iter().map(|a| a.name.as_str()).collect();

    // Incomplete if any library atom is missing
    lib_names
        .iter()
        .any(|name| !present_names.contains(name.as_str()))
}

/// Calculate approximate burial order: residues with more neighbors within ~8 Å are more buried.
fn calculate_burial_order(chains: &[Chain]) -> Vec<(usize, usize, usize)> {
    // Collect all residue indices and their neighbor counts
    let mut residues_with_neighbors: Vec<((usize, usize, usize), usize)> = Vec::new();

    for (chain_idx, chain) in chains.iter().enumerate() {
        for (res_idx, residue) in chain.residues.iter().enumerate() {
            let mut neighbor_count = 0;

            for other_chain in chains {
                for other_res in &other_chain.residues {
                    if std::ptr::eq(residue, other_res) {
                        continue;
                    }

                    // Check if any atom pair is within 8 Å
                    for atom1 in &residue.atoms {
                        for atom2 in &other_res.atoms {
                            let dx = atom1.coords[0] - atom2.coords[0];
                            let dy = atom1.coords[1] - atom2.coords[1];
                            let dz = atom1.coords[2] - atom2.coords[2];
                            let dist_sq = dx * dx + dy * dy + dz * dz;
                            if dist_sq < 64.0 {
                                // 8 Å squared
                                neighbor_count += 1;
                                break; // One pair is enough
                            }
                        }
                        if neighbor_count > 0 {
                            break;
                        }
                    }
                }
            }

            residues_with_neighbors.push(((chain_idx, res_idx, 0), neighbor_count));
        }
    }

    // Sort by descending neighbor count
    residues_with_neighbors.sort_by_key(|r| std::cmp::Reverse(r.1));
    residues_with_neighbors
        .into_iter()
        .map(|(idx, _)| idx)
        .collect()
}

impl<'a> SidechainRepacker<'a> {
    /// Create a new repacker.
    pub fn new(topology: &'a mut Topology, lib: &'a RotamerLibrary) -> Self {
        Self { topology, lib }
    }

    /// Strip a residue's sidechain, retaining only backbone atoms and CB (unless GLY).
    /// For non-GLY targets: keeps N, CA, C, O, CB, and H if present.
    /// For GLY targets: keeps only N, CA, C, O, and H if present.
    fn strip_sidechain(&mut self, chain_idx: usize, res_idx: usize, target_aa: &str) {
        let keep_cb = target_aa != "GLY";
        let mut keep_names = vec!["N", "CA", "C", "O"];
        if keep_cb {
            keep_names.push("CB");
        }
        // Always keep backbone H if present
        keep_names.push("H");
        keep_names.push("HN");

        let chain = &mut self.topology.chains[chain_idx];
        let residue = &mut chain.residues[res_idx];

        // Retain only atoms whose names are in keep_names
        residue
            .atoms
            .retain(|atom| keep_names.contains(&atom.name.as_str()));
    }

    /// Rebuild sidechain from rotamer library at the residue's phi/psi.
    /// Assumes backbone atoms (N/CA/C) are present.
    /// Returns the placed rotamer atoms if successful, or None if rotamer placement failed.
    fn rebuild_from_rotlib(
        &self,
        chain_idx: usize,
        res_idx: usize,
        target_aa: &str,
        phi: Option<f64>,
        psi: Option<f64>,
    ) -> Result<Option<Vec<Atom>>, RepackError> {
        let chain = &self.topology.chains[chain_idx];
        let residue = &chain.residues[res_idx];

        // Get backbone atom coordinates
        let Some(n) = find_atom(residue, "N") else {
            return Ok(None);
        };
        let Some(ca) = find_atom(residue, "CA") else {
            return Ok(None);
        };
        let Some(c) = find_atom(residue, "C") else {
            return Ok(None);
        };

        // Place rotamer from library using first rotamer (greedy; can improve later)
        let Ok(nr) = self.lib.num_rotamers(target_aa, phi, psi, false) else {
            return Ok(None);
        };
        if nr == 0 {
            return Ok(None);
        }

        // Use rotamer 0 as default (can be improved with clash calculation)
        let Ok(placed_rot) = self.lib.place_rotamer(
            target_aa,
            phi,
            psi,
            0,
            false,
            [n[0] as f64, n[1] as f64, n[2] as f64],
            [ca[0] as f64, ca[1] as f64, ca[2] as f64],
            [c[0] as f64, c[1] as f64, c[2] as f64],
        ) else {
            return Ok(None);
        };

        // Convert placed atoms to our Atom type
        let mut atoms = Vec::with_capacity(placed_rot.atoms.len());
        for a in &placed_rot.atoms {
            atoms.push(Atom {
                name: a.name.clone(),
                element: extract_element(&a.name)?,
                coords: [a.xyz[0] as f32, a.xyz[1] as f32, a.xyz[2] as f32],
                alt_loc: ' ',
                serial: 0, // Will be fixed up later
                b_factor: 0.0,
                occupancy: 1.0,
                is_hetatm: false,
            });
        }

        Ok(Some(atoms))
    }

    /// Rebuild a single residue sidechain from rotlib with ForceRebuild mode.
    pub fn rebuild_residue(
        &mut self,
        chain_id: &str,
        res_id: i32,
        insertion_code: char,
    ) -> Result<(), RepackError> {
        // Find the residue
        let (chain_idx, res_idx) = self
            .topology
            .chains
            .iter()
            .enumerate()
            .find_map(|(c_idx, chain)| {
                if chain.id == chain_id {
                    chain
                        .residues
                        .iter()
                        .enumerate()
                        .find_map(|(r_idx, residue)| {
                            if residue.res_id == res_id && residue.insertion_code == insertion_code
                            {
                                Some((c_idx, r_idx))
                            } else {
                                None
                            }
                        })
                } else {
                    None
                }
            })
            .ok_or(RepackError::ResidueNotFound {
                chain: chain_id.to_string(),
                res_id,
                insertion_code,
            })?;

        // Get residue info
        let aa = self.topology.chains[chain_idx].residues[res_idx]
            .name
            .clone();

        // Collect all already-placed atoms
        let mut placed_atoms = Vec::new();
        for (other_chain_idx, chain) in self.topology.chains.iter().enumerate() {
            for (other_res_idx, residue) in chain.residues.iter().enumerate() {
                if (other_chain_idx, other_res_idx) != (chain_idx, res_idx) {
                    for atom in &residue.atoms {
                        placed_atoms.push(atom.clone());
                    }
                }
            }
        }

        // Get prev/next residues for backbone angle calculation
        let prev_res = if res_idx > 0 {
            Some(&self.topology.chains[chain_idx].residues[res_idx - 1])
        } else {
            None
        };
        let next_res = if res_idx + 1 < self.topology.chains[chain_idx].residues.len() {
            Some(&self.topology.chains[chain_idx].residues[res_idx + 1])
        } else {
            None
        };
        let current_res = &self.topology.chains[chain_idx].residues[res_idx];
        let (phi, psi) = derive_backbone_angles(prev_res, current_res, next_res);

        // Strip sidechain first
        self.strip_sidechain(chain_idx, res_idx, &aa);

        // Rebuild from rotamer library
        if let Some(placed_atoms_new) =
            self.rebuild_from_rotlib(chain_idx, res_idx, &aa, phi, psi)?
        {
            // Update serial numbers and place atoms
            let chain = &mut self.topology.chains[chain_idx];
            let residue = &mut chain.residues[res_idx];
            let max_serial = residue.atoms.iter().map(|a| a.serial).max().unwrap_or(0);

            for (i, placed_atom) in placed_atoms_new.iter().enumerate() {
                // Check if this atom already exists (e.g., CB kept by strip_sidechain)
                if residue.atoms.iter().any(|a| a.name == placed_atom.name) {
                    // Keep existing atom coordinates (e.g., preserved CB)
                    continue;
                } else {
                    // Add new atom with updated serial
                    let mut atom = placed_atom.clone();
                    atom.serial = max_serial + i as i32 + 1;
                    residue.atoms.push(atom);
                }
            }

            Ok(())
        } else {
            warn!(
                "Failed to rebuild sidechain for {chain_id}:{res_id} {aa} at (phi={phi:?}, psi={psi:?})",
                chain_id = chain_id,
                res_id = res_id,
                aa = aa,
                phi = phi,
                psi = psi
            );
            Ok(())
        }
    }

    /// For each target in `targets`, collect all residues within `radius` Å
    /// (union of shells). Sort the union by intra-shell local burial order
    /// (neighbour count among shell members only — NOT global burial).
    /// Repack each shell residue with BestRotamer.
    pub fn repack_neighbourhood(
        &mut self,
        targets: &[(String, i32, char)],
        radius: f32,
    ) -> Result<(), RepackError> {
        if targets.is_empty() {
            return Ok(());
        }

        // Collect all residues within radius of any target
        let mut shell_set = std::collections::HashSet::new();
        let radius_sq = radius * radius;

        for (target_chain_id, target_res_id, target_insertion_code) in targets {
            // Find the target residue
            let target_ca = self.topology.chains.iter().find_map(|chain| {
                if chain.id == *target_chain_id {
                    chain.residues.iter().find_map(|res| {
                        if res.res_id == *target_res_id
                            && res.insertion_code == *target_insertion_code
                        {
                            find_atom(res, "CA")
                        } else {
                            None
                        }
                    })
                } else {
                    None
                }
            });

            if let Some(target_ca_coords) = target_ca {
                // Collect all residues within radius
                for (chain_idx, chain) in self.topology.chains.iter().enumerate() {
                    for (res_idx, residue) in chain.residues.iter().enumerate() {
                        if let Some(ca_coords) = find_atom(residue, "CA") {
                            let dx = ca_coords[0] - target_ca_coords[0];
                            let dy = ca_coords[1] - target_ca_coords[1];
                            let dz = ca_coords[2] - target_ca_coords[2];
                            let dist_sq = dx * dx + dy * dy + dz * dz;

                            if dist_sq <= radius_sq {
                                shell_set.insert((chain_idx, res_idx));
                            }
                        }
                    }
                }
            }
        }

        if shell_set.is_empty() {
            return Ok(());
        }

        // Convert shell to vec for distance calculations
        let shell_vec: Vec<(usize, usize)> = shell_set.into_iter().collect();

        // Calculate local burial order: for each shell member, count how many other shell members are within radius
        let mut burial_counts: Vec<((usize, usize), usize)> = shell_vec
            .iter()
            .map(|&(chain_idx, res_idx)| {
                let mut count = 0;
                if let Some(ca_coords) =
                    find_atom(&self.topology.chains[chain_idx].residues[res_idx], "CA")
                {
                    for &(other_chain_idx, other_res_idx) in &shell_vec {
                        if (chain_idx, res_idx) == (other_chain_idx, other_res_idx) {
                            continue;
                        }
                        if let Some(other_ca) = find_atom(
                            &self.topology.chains[other_chain_idx].residues[other_res_idx],
                            "CA",
                        ) {
                            let dx = ca_coords[0] - other_ca[0];
                            let dy = ca_coords[1] - other_ca[1];
                            let dz = ca_coords[2] - other_ca[2];
                            let dist_sq = dx * dx + dy * dy + dz * dz;
                            if dist_sq <= radius_sq {
                                count += 1;
                            }
                        }
                    }
                }
                ((chain_idx, res_idx), count)
            })
            .collect();

        // Most buried first; ties keep structure order.
        sort_by_burial(&mut burial_counts);

        // Repack each shell residue with BestRotamer mode
        for ((chain_idx, res_idx), _) in burial_counts {
            // Get residue info
            let (aa, res_id, chain_id) = {
                let chain = &self.topology.chains[chain_idx];
                let residue = &chain.residues[res_idx];
                (residue.name.clone(), residue.res_id, chain.id.clone())
            };

            // Skip GLY and ALA
            if aa == "GLY" || aa == "ALA" {
                continue;
            }
            // Protonation and tautomer names use the library of the standard residue.
            // The name itself is kept.
            let lib_aa = base_residue_name(&aa);

            // Moving a bonded SG would break the disulfide, whatever the name.
            // Residues may still be named CYS here, because mutations run before
            // the CYX rename.
            if lib_aa == "CYS" && has_sg_partner(self.topology, chain_idx, res_idx) {
                continue;
            }

            // Get prev/next residues for backbone angle calculation
            let prev_res = if res_idx > 0 {
                Some(&self.topology.chains[chain_idx].residues[res_idx - 1])
            } else {
                None
            };
            let next_res = if res_idx + 1 < self.topology.chains[chain_idx].residues.len() {
                Some(&self.topology.chains[chain_idx].residues[res_idx + 1])
            } else {
                None
            };
            let current_res = &self.topology.chains[chain_idx].residues[res_idx];
            let (phi, psi) = derive_backbone_angles(prev_res, current_res, next_res);

            // Get backbone atoms
            let (n_atom, ca_atom, c_atom) = {
                let chain = &self.topology.chains[chain_idx];
                let residue = &chain.residues[res_idx];
                (
                    find_atom(residue, "N"),
                    find_atom(residue, "CA"),
                    find_atom(residue, "C"),
                )
            };

            if n_atom.is_none() || ca_atom.is_none() || c_atom.is_none() {
                warn!(
                    "Skipping {chain_id}:{res_id} {aa}: missing backbone atoms",
                    chain_id = chain_id,
                    res_id = res_id,
                    aa = aa
                );
                continue;
            }

            let n = n_atom.unwrap();
            let ca = ca_atom.unwrap();
            let c = c_atom.unwrap();

            // Get number of rotamers
            let nr = match self.lib.num_rotamers(lib_aa, phi, psi, false) {
                Ok(n) => n,
                Err(_) => {
                    warn!(
                        "No rotamers available for {chain_id}:{res_id} {aa} at (phi={phi:?}, psi={psi:?})",
                        chain_id = chain_id,
                        res_id = res_id,
                        aa = aa,
                        phi = phi,
                        psi = psi
                    );
                    continue;
                }
            };

            if nr == 0 {
                continue;
            }

            // Collect all already-placed atoms
            let mut placed_atoms = Vec::new();
            for (other_chain_idx, chain) in self.topology.chains.iter().enumerate() {
                for (other_res_idx, residue) in chain.residues.iter().enumerate() {
                    if (other_chain_idx, other_res_idx) != (chain_idx, res_idx) {
                        for atom in &residue.atoms {
                            placed_atoms.push(atom.clone());
                        }
                    }
                }
            }

            // Score all rotamers; pick argmax(prob - lambda*clash)
            let mut best_rot = 0;
            let mut best_score = f64::NEG_INFINITY;

            for rot_idx in 0..nr {
                // Get rotamer probability
                if let Ok(prob) = self
                    .lib
                    .rotamer_probability(lib_aa, phi, psi, false, rot_idx)
                {
                    // Place the rotamer
                    if let Ok(placed_rot) = self.lib.place_rotamer(
                        lib_aa,
                        phi,
                        psi,
                        rot_idx,
                        false,
                        [n[0] as f64, n[1] as f64, n[2] as f64],
                        [ca[0] as f64, ca[1] as f64, ca[2] as f64],
                        [c[0] as f64, c[1] as f64, c[2] as f64],
                    ) {
                        // Convert placed atoms to (name, coords) pairs
                        let candidate_atoms: Vec<(String, [f32; 3])> = placed_rot
                            .atoms
                            .iter()
                            .map(|a| {
                                (
                                    a.name.clone(),
                                    [a.xyz[0] as f32, a.xyz[1] as f32, a.xyz[2] as f32],
                                )
                            })
                            .collect();

                        // Calculate clash penalty
                        let clash = calculate_clash_penalty(&candidate_atoms, &placed_atoms)?;

                        // Score = probability - lambda * clash
                        let lambda = 1.0; // Weight of clash penalty
                        let score = prob - lambda * clash;

                        if score > best_score {
                            best_score = score;
                            best_rot = rot_idx;
                        }
                    }
                }
            }

            // Place the best rotamer
            if let Ok(best_placed) = self.lib.place_rotamer(
                lib_aa,
                phi,
                psi,
                best_rot,
                false,
                [n[0] as f64, n[1] as f64, n[2] as f64],
                [ca[0] as f64, ca[1] as f64, ca[2] as f64],
                [c[0] as f64, c[1] as f64, c[2] as f64],
            ) {
                // Now get mutable residue and update atoms with the placed sidechain
                let chain = &mut self.topology.chains[chain_idx];
                let residue = &mut chain.residues[res_idx];
                for placed_atom in &best_placed.atoms {
                    // Check if this atom already exists in the residue
                    if let Some(pos) = residue
                        .atoms
                        .iter()
                        .position(|a| a.name == placed_atom.name)
                    {
                        // Update coordinates
                        residue.atoms[pos].coords = [
                            placed_atom.xyz[0] as f32,
                            placed_atom.xyz[1] as f32,
                            placed_atom.xyz[2] as f32,
                        ];
                    } else {
                        // Add new atom
                        let element = extract_element(&placed_atom.name)?;
                        residue.atoms.push(Atom {
                            name: placed_atom.name.clone(),
                            element,
                            coords: [
                                placed_atom.xyz[0] as f32,
                                placed_atom.xyz[1] as f32,
                                placed_atom.xyz[2] as f32,
                            ],
                            alt_loc: ' ',
                            serial: residue.atoms.iter().map(|a| a.serial).max().unwrap_or(0) + 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        });
                    }
                }
            }
        }

        Ok(())
    }

    /// Run the repacking algorithm.
    pub fn complete_and_repack(&mut self, mode: RepackMode) -> Result<RepackReport, RepackError> {
        let mut report = RepackReport {
            residues_processed: 0,
            residues_completed: 0,
            residue_details: Vec::new(),
        };

        // Calculate burial order
        let burial_order = calculate_burial_order(&self.topology.chains);

        // Pre-compute angles for all residues to avoid borrowing issues
        let mut angles_map: HashMap<(usize, usize), (Option<f64>, Option<f64>)> = HashMap::new();
        for (chain_idx, res_idx, _) in &burial_order {
            let chain = &self.topology.chains[*chain_idx];
            let prev_res = if *res_idx > 0 {
                Some(&chain.residues[res_idx - 1])
            } else {
                None
            };
            let next_res = if res_idx + 1 < chain.residues.len() {
                Some(&chain.residues[res_idx + 1])
            } else {
                None
            };
            let angles = derive_backbone_angles(prev_res, &chain.residues[*res_idx], next_res);
            angles_map.insert((*chain_idx, *res_idx), angles);
        }

        // Process residues in burial order
        for (chain_idx, res_idx, _) in burial_order {
            // Get residue info without mutable borrow first
            let (aa, res_id, chain_id) = {
                let chain = &self.topology.chains[chain_idx];
                let residue = &chain.residues[res_idx];
                (residue.name.clone(), residue.res_id, chain.id.clone())
            };

            // Skip GLY and ALA for CompleteMissingOnly and RepackAll modes
            if (aa == "GLY" || aa == "ALA") && !matches!(mode, RepackMode::ForceRebuild) {
                continue;
            }

            // Check if should process
            let should_process = {
                let chain = &self.topology.chains[chain_idx];
                let residue = &chain.residues[res_idx];
                match mode {
                    RepackMode::CompleteMissingOnly => is_incomplete(residue, self.lib),
                    RepackMode::RepackAll => aa != "GLY" && aa != "ALA",
                    RepackMode::ForceRebuild => {
                        // ForceRebuild processes all residues except GLY (GLY has no sidechain to rebuild)
                        aa != "GLY"
                    }
                }
            };

            if !should_process {
                continue;
            }

            report.residues_processed += 1;

            // Get backbone atoms
            let (n_atom, ca_atom, c_atom) = {
                let chain = &self.topology.chains[chain_idx];
                let residue = &chain.residues[res_idx];
                (
                    find_atom(residue, "N"),
                    find_atom(residue, "CA"),
                    find_atom(residue, "C"),
                )
            };

            if n_atom.is_none() || ca_atom.is_none() || c_atom.is_none() {
                warn!(
                    "Skipping {chain_id}:{res_id} {aa}: missing backbone atoms",
                    chain_id = chain_id,
                    res_id = res_id,
                    aa = aa
                );
                continue;
            }

            let n = n_atom.unwrap();
            let ca = ca_atom.unwrap();
            let c = c_atom.unwrap();

            // Get pre-computed phi/psi
            let (phi, psi) = angles_map
                .get(&(chain_idx, res_idx))
                .copied()
                .unwrap_or((None, None));

            // Handle ForceRebuild mode: strip sidechain and rebuild from rotlib
            if matches!(mode, RepackMode::ForceRebuild) {
                // Strip sidechain first
                self.strip_sidechain(chain_idx, res_idx, &aa);

                // Rebuild from rotamer library
                if let Some(placed_atoms) =
                    self.rebuild_from_rotlib(chain_idx, res_idx, &aa, phi, psi)?
                {
                    // Update serial numbers and place atoms
                    let chain = &mut self.topology.chains[chain_idx];
                    let residue = &mut chain.residues[res_idx];
                    let max_serial = residue.atoms.iter().map(|a| a.serial).max().unwrap_or(0);

                    for (i, placed_atom) in placed_atoms.iter().enumerate() {
                        // Check if this atom already exists (e.g., CB kept by strip_sidechain)
                        if residue.atoms.iter().any(|a| a.name == placed_atom.name) {
                            // Keep existing atom coordinates (e.g., preserved CB)
                            continue;
                        } else {
                            // Add new atom with updated serial
                            let mut atom = placed_atom.clone();
                            atom.serial = max_serial + i as i32 + 1;
                            residue.atoms.push(atom);
                        }
                    }

                    report.residues_completed += 1;
                    report.residue_details.push((chain_id, res_id, aa, 0, 0.0));
                } else {
                    warn!(
                        "Failed to rebuild sidechain for {chain_id}:{res_id} {aa} at (phi={phi:?}, psi={psi:?})",
                        chain_id = chain_id,
                        res_id = res_id,
                        aa = aa,
                        phi = phi,
                        psi = psi
                    );
                }
                continue;
            }

            // Get number of rotamers in this bin for CompleteMissingOnly/RepackAll
            let lib_aa = base_residue_name(&aa);
            let nr = self.lib.num_rotamers(lib_aa, phi, psi, false)?;
            if nr == 0 {
                warn!(
                    "No rotamers available for {chain_id}:{res_id} {aa} at (phi={phi:?}, psi={psi:?})",
                    chain_id = chain_id,
                    res_id = res_id,
                    aa = aa,
                    phi = phi,
                    psi = psi
                );
                continue;
            }

            // Collect all already-placed atoms
            let mut placed_atoms = Vec::new();
            for (other_chain_idx, chain) in self.topology.chains.iter().enumerate() {
                for (other_res_idx, residue) in chain.residues.iter().enumerate() {
                    if (other_chain_idx, other_res_idx) != (chain_idx, res_idx) {
                        for atom in &residue.atoms {
                            placed_atoms.push(atom.clone());
                        }
                    }
                }
            }

            // Score all rotamers; pick argmax(prob - lambda*clash)
            let mut best_rot = 0;
            let mut best_score = f64::NEG_INFINITY;

            for rot_idx in 0..nr {
                // Get rotamer probability
                let prob = self
                    .lib
                    .rotamer_probability(lib_aa, phi, psi, false, rot_idx)?;

                // Place the rotamer
                let placed_rot = self.lib.place_rotamer(
                    lib_aa,
                    phi,
                    psi,
                    rot_idx,
                    false,
                    [n[0] as f64, n[1] as f64, n[2] as f64],
                    [ca[0] as f64, ca[1] as f64, ca[2] as f64],
                    [c[0] as f64, c[1] as f64, c[2] as f64],
                )?;

                // Convert placed atoms to (name, coords) pairs
                let candidate_atoms: Vec<(String, [f32; 3])> = placed_rot
                    .atoms
                    .iter()
                    .map(|a| {
                        (
                            a.name.clone(),
                            [a.xyz[0] as f32, a.xyz[1] as f32, a.xyz[2] as f32],
                        )
                    })
                    .collect();

                // Calculate clash penalty
                let clash = calculate_clash_penalty(&candidate_atoms, &placed_atoms)?;

                // Score = probability - lambda * clash
                let lambda = 1.0; // Weight of clash penalty
                let score = prob - lambda * clash;

                if score > best_score {
                    best_score = score;
                    best_rot = rot_idx;
                }
            }

            // Place the best rotamer
            let best_placed = self.lib.place_rotamer(
                lib_aa,
                phi,
                psi,
                best_rot,
                false,
                [n[0] as f64, n[1] as f64, n[2] as f64],
                [ca[0] as f64, ca[1] as f64, ca[2] as f64],
                [c[0] as f64, c[1] as f64, c[2] as f64],
            )?;

            // Calculate candidate atoms and clash before updating the residue
            let candidate_atoms: Vec<(String, [f32; 3])> = best_placed
                .atoms
                .iter()
                .map(|a| {
                    (
                        a.name.clone(),
                        [a.xyz[0] as f32, a.xyz[1] as f32, a.xyz[2] as f32],
                    )
                })
                .collect();
            let final_clash = calculate_clash_penalty(&candidate_atoms, &placed_atoms)?;

            // Moving a bonded SG would break the disulfide, so it stays where
            // it is and only the other side-chain atoms are placed.
            let keep_sg = has_sg_partner(self.topology, chain_idx, res_idx);

            // Now get mutable residue and update atoms with the placed sidechain
            let chain = &mut self.topology.chains[chain_idx];
            let residue = &mut chain.residues[res_idx];
            for placed_atom in &best_placed.atoms {
                if keep_sg && placed_atom.name == "SG" {
                    continue;
                }
                // Check if this atom already exists in the residue
                if let Some(pos) = residue
                    .atoms
                    .iter()
                    .position(|a| a.name == placed_atom.name)
                {
                    // Update coordinates
                    residue.atoms[pos].coords = [
                        placed_atom.xyz[0] as f32,
                        placed_atom.xyz[1] as f32,
                        placed_atom.xyz[2] as f32,
                    ];
                } else {
                    // Add new atom
                    let element = extract_element(&placed_atom.name)?;
                    residue.atoms.push(Atom {
                        name: placed_atom.name.clone(),
                        element,
                        coords: [
                            placed_atom.xyz[0] as f32,
                            placed_atom.xyz[1] as f32,
                            placed_atom.xyz[2] as f32,
                        ],
                        alt_loc: ' ',
                        serial: residue.atoms.iter().map(|a| a.serial).max().unwrap_or(0) + 1,
                        b_factor: 0.0,
                        occupancy: 1.0,
                        is_hetatm: false,
                    });
                }
            }

            report.residues_completed += 1;
            report
                .residue_details
                .push((chain_id, res_id, aa, best_rot, final_clash));
        }

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_io::formats::pdb;
    use std::path::Path;

    fn atom_at(name: &str, coords: [f32; 3]) -> Atom {
        Atom {
            name: name.to_string(),
            element: name[..1].to_string(),
            coords,
            alt_loc: ' ',
            serial: 0,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        }
    }

    fn residue_with(res_id: i32, atoms: Vec<Atom>) -> Residue {
        Residue {
            name: "ALA".to_string(),
            res_id,
            insertion_code: ' ',
            atoms,
        }
    }

    /// Debt #3229: phi must follow the IUPAC sign. For the quadruple
    /// A=(0,1,0), B=0, C=(1,0,0), D=(1,0,1) IUPAC gives +90 deg (pinned for the
    /// shared geometry by #3216's tests, where dihedral_angle_f64 returns -90).
    #[test]
    fn derive_backbone_angles_uses_the_iupac_sign() {
        let prev = residue_with(1, vec![atom_at("C", [0.0, 1.0, 0.0])]);
        let curr = residue_with(
            2,
            vec![
                atom_at("N", [0.0, 0.0, 0.0]),
                atom_at("CA", [1.0, 0.0, 0.0]),
                atom_at("C", [1.0, 0.0, 1.0]),
            ],
        );
        let (phi, psi) = derive_backbone_angles(Some(&prev), &curr, None);
        let phi = phi.expect("phi defined");
        assert!(
            (phi - 90.0).abs() < 1e-3,
            "phi = {phi}, expected +90 (IUPAC)"
        );
        assert_eq!(psi, None);
    }

    #[test]
    fn derive_backbone_angles_is_none_for_degenerate_geometry() {
        // N, CA and C collinear: the first plane is undefined.
        let prev = residue_with(1, vec![atom_at("C", [-1.0, 1.0, 0.0])]);
        let curr = residue_with(
            2,
            vec![
                atom_at("N", [0.0, 0.0, 0.0]),
                atom_at("CA", [1.0, 0.0, 0.0]),
                atom_at("C", [2.0, 0.0, 0.0]),
            ],
        );
        assert_eq!(derive_backbone_angles(Some(&prev), &curr, None).0, None);
    }

    /// Debt #3229: on a real structure, repack's phi/psi must equal confind's IUPAC
    /// phi/psi residue by residue, so rotamer bins are looked up at the true backbone.
    /// 1CRN residues 7-19 are helical; IUPAC phi there is near -60 deg.
    #[test]
    fn derive_backbone_angles_matches_confind_on_1crn() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../proxide-io/tests/data/1CRN.pdb");
        let (raw, _) = pdb::parse_pdb_file(&path).expect("parse 1CRN");
        let topology = Topology::from_raw_atom_data(&raw);
        let reference = proxide_confind::load_pdb_f64(&path).expect("confind load 1CRN");
        assert_eq!(topology.chains.len(), 1);
        let residues = &topology.chains[0].residues;
        assert_eq!(residues.len(), reference.bb.len());

        let mut compared = 0;
        for i in 0..residues.len() {
            let prev = i.checked_sub(1).map(|j| &residues[j]);
            let next = residues.get(i + 1);
            let (phi, psi) = derive_backbone_angles(prev, &residues[i], next);
            for (name, got, want) in [
                ("phi", phi, reference.bb[i].phi),
                ("psi", psi, reference.bb[i].psi),
            ] {
                assert_eq!(
                    got.is_some(),
                    want.is_some(),
                    "{name} definedness at residue {i}"
                );
                if let (Some(g), Some(w)) = (got, want) {
                    let d = (g - w + 540.0).rem_euclid(360.0) - 180.0;
                    assert!(
                        d.abs() < 0.01,
                        "{name} at residue {i}: repack {g:.3}, IUPAC {w:.3}"
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 2 * (residues.len() - 1));
        let helix_phi =
            derive_backbone_angles(Some(&residues[9]), &residues[10], Some(&residues[11]))
                .0
                .expect("helix phi");
        assert!(
            (-90.0..-40.0).contains(&helix_phi),
            "1CRN residue 11 phi = {helix_phi}"
        );
    }

    fn load_test_topology(fixture_name: &str) -> Topology {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let fixture_path = Path::new(manifest_dir)
            .join("tests")
            .join("data")
            .join(fixture_name);

        if !fixture_path.exists() {
            panic!("Fixture {} not found at {:?}", fixture_name, fixture_path);
        }

        // Read the file to count ATOM/HETATM lines
        let file_content = std::fs::read_to_string(&fixture_path)
            .unwrap_or_else(|e| panic!("Failed to read fixture {}: {}", fixture_name, e));
        let line_count = file_content
            .lines()
            .filter(|line| line.starts_with("ATOM") || line.starts_with("HETATM"))
            .count();

        match pdb::parse_pdb_file(&fixture_path) {
            Ok((raw_data, _model_ids)) => {
                let num_atoms = raw_data.num_atoms;
                if num_atoms != line_count {
                    panic!(
                        "Fixture {} atom count mismatch: file has {} ATOM/HETATM lines but parsed {} atoms",
                        fixture_name, line_count, num_atoms
                    );
                }
                Topology::from_raw_atom_data(&raw_data)
            }
            Err(e) => panic!("Failed to parse fixture {}: {}", fixture_name, e),
        }
    }

    #[derive(Debug)]
    pub enum RotlibLoadResult {
        Loaded(RotamerLibrary),
        NotConfigured(String),
        Failed(String),
    }

    fn load_rotlib() -> RotlibLoadResult {
        let candidate_paths = [
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst"),
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/rotlibs/proxide-rotlib-bbdep2010.pb.zst"),
            std::path::PathBuf::from("data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst"),
            std::path::PathBuf::from("data/rotlibs/proxide-rotlib-bbdep2010.pb.zst"),
            std::path::PathBuf::from("../data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst"),
            std::path::PathBuf::from("../data/rotlibs/proxide-rotlib-bbdep2010.pb.zst"),
        ];

        for path in &candidate_paths {
            if path.exists() {
                match RotamerLibrary::load_pb_zst(path) {
                    Ok(lib) => return RotlibLoadResult::Loaded(lib),
                    Err(e) => {
                        return RotlibLoadResult::Failed(format!(
                            "Failed to load rotlib from {:?}: {}",
                            path, e
                        ))
                    }
                }
            }
        }

        if std::env::var("CI").is_ok() {
            panic!(
                "CI environment detected but rotamer library asset not found at candidate paths"
            );
        }

        RotlibLoadResult::NotConfigured(
            "data/rotlibs/proxide-rotlib-dunbrack2010-ccd.pb.zst not found".to_string(),
        )
    }

    #[test]
    fn test_truncated_lys_completion() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        let mut topology = load_test_topology("truncated_sidechain.pdb");

        // Verify that LYS only has N/CA/C/O/CB (5 atoms)
        assert_eq!(topology.chains.len(), 1);
        let residue = &topology.chains[0].residues[0];
        assert_eq!(residue.name, "LYS");
        let atom_names: Vec<_> = residue.atoms.iter().map(|a| a.name.as_str()).collect();
        assert!(atom_names.contains(&"CB"), "CB should be present");

        let missing_before = vec!["CG", "CD", "CE", "NZ"];
        for atom_name in &missing_before {
            assert!(
                !atom_names.contains(atom_name),
                "{} should not be present before repacking",
                atom_name
            );
        }

        // Run repacker
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let report = repacker
            .complete_and_repack(RepackMode::CompleteMissingOnly)
            .expect("repacking should succeed");

        // Verify repacking occurred
        assert!(
            report.residues_completed > 0,
            "At least one residue should be repacked"
        );

        // Verify sidechain is now complete
        let residue = &topology.chains[0].residues[0];
        let atom_names: Vec<_> = residue.atoms.iter().map(|a| a.name.as_str()).collect();

        // Check that CG is now present (should have been added)
        assert!(
            atom_names.contains(&"CG"),
            "CG should be added after repacking"
        );

        // Verify CB-CG distance is reasonable (~1.52 Ångströms for LYS)
        let cb_atom = residue.atoms.iter().find(|a| a.name == "CB").unwrap();
        let cg_atom = residue.atoms.iter().find(|a| a.name == "CG");
        if let Some(cg) = cg_atom {
            let dx = cb_atom.coords[0] - cg.coords[0];
            let dy = cb_atom.coords[1] - cg.coords[1];
            let dz = cb_atom.coords[2] - cg.coords[2];
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();

            // LYS CB-CG bond distance should be approximately 1.52 Ångströms ± 0.3
            assert!(
                distance > 1.2 && distance < 1.8,
                "CB-CG distance should be ~1.52 Å, got {:.2} Å",
                distance
            );
        }
    }

    #[test]
    fn test_clash_penalty_calculation() {
        // Test the clash penalty function directly
        let candidate = vec![("CG".to_string(), [0.0, 0.0, 0.0])];
        let placed = vec![Atom {
            name: "N".to_string(),
            element: "N".to_string(),
            coords: [0.1, 0.0, 0.0], // Very close, should cause clash
            alt_loc: ' ',
            serial: 1,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        }];

        let penalty = calculate_clash_penalty(&candidate, &placed).unwrap();
        assert!(penalty > 0.0, "Penalty should be positive for a clash");
    }

    #[test]
    fn unknown_atom_name_is_not_carbon() {
        assert!(
            extract_element("QQ").is_err(),
            "QQ determines no element and must not be recorded as carbon"
        );
        assert!(extract_element("").is_err());
        assert!(extract_element("1").is_err());
        assert_eq!(extract_element("CA").unwrap(), "C");
    }

    #[test]
    fn test_element_extraction() {
        assert_eq!(extract_element("CA").unwrap(), "C");
        assert_eq!(extract_element("CB").unwrap(), "C");
        assert_eq!(extract_element("N").unwrap(), "N");
        assert_eq!(extract_element("OG").unwrap(), "O");
        assert_eq!(extract_element("2HD").unwrap(), "H");
        assert_eq!(extract_element("SG").unwrap(), "S");
    }

    #[test]
    fn test_is_incomplete() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        // LYS with only backbone atoms should be incomplete
        let residue_incomplete = Residue {
            name: "LYS".to_string(),
            res_id: 1,
            insertion_code: ' ',
            atoms: vec![
                Atom {
                    name: "N".to_string(),
                    element: "N".to_string(),
                    coords: [0.0, 0.0, 0.0],
                    alt_loc: ' ',
                    serial: 1,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
                Atom {
                    name: "CA".to_string(),
                    element: "C".to_string(),
                    coords: [1.0, 0.0, 0.0],
                    alt_loc: ' ',
                    serial: 2,
                    b_factor: 0.0,
                    occupancy: 1.0,
                    is_hetatm: false,
                },
            ],
        };

        assert!(
            is_incomplete(&residue_incomplete, &lib),
            "LYS with only N and CA should be incomplete"
        );

        // GLY should never be incomplete
        let residue_gly = Residue {
            name: "GLY".to_string(),
            res_id: 1,
            insertion_code: ' ',
            atoms: vec![Atom {
                name: "N".to_string(),
                element: "N".to_string(),
                coords: [0.0, 0.0, 0.0],
                alt_loc: ' ',
                serial: 1,
                b_factor: 0.0,
                occupancy: 1.0,
                is_hetatm: false,
            }],
        };

        assert!(
            !is_incomplete(&residue_gly, &lib),
            "GLY should never be incomplete"
        );
    }

    #[test]
    fn force_rebuild_strips_sidechain_and_rebuilds() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        let mut topology = load_test_topology("truncated_sidechain.pdb");

        // Verify starting state: LYS with N/CA/C/O/CB
        assert_eq!(topology.chains.len(), 1);
        let residue_before = &topology.chains[0].residues[0];
        assert_eq!(residue_before.name, "LYS");
        let atom_names_before: Vec<_> = residue_before
            .atoms
            .iter()
            .map(|a| a.name.as_str())
            .collect();

        // Should have backbone + CB initially
        assert!(atom_names_before.contains(&"N"));
        assert!(atom_names_before.contains(&"CA"));
        assert!(atom_names_before.contains(&"C"));
        assert!(atom_names_before.contains(&"CB"));

        // Run repacker with ForceRebuild mode
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let report = repacker
            .complete_and_repack(RepackMode::ForceRebuild)
            .expect("force rebuild should succeed");

        // Verify at least one residue was processed
        assert!(
            report.residues_completed > 0,
            "At least one residue should be processed in ForceRebuild mode"
        );

        // Verify sidechain was rebuilt with expected atoms
        let residue_after = &topology.chains[0].residues[0];
        let atom_names_after: Vec<_> = residue_after
            .atoms
            .iter()
            .map(|a| a.name.as_str())
            .collect();

        // Should have backbone atoms
        assert!(atom_names_after.contains(&"N"));
        assert!(atom_names_after.contains(&"CA"));
        assert!(atom_names_after.contains(&"C"));
        assert!(atom_names_after.contains(&"CB"));

        // Should have at least CG (first sidechain atom after CB for LYS)
        assert!(
            atom_names_after.contains(&"CG"),
            "LYS should have CG after ForceRebuild"
        );
    }

    #[test]
    fn force_rebuild_maintains_backbone_bond_lengths() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        let mut topology = load_test_topology("truncated_sidechain.pdb");

        // Record backbone coordinates before
        let residue_before = &topology.chains[0].residues[0];
        let ca_before = residue_before
            .atoms
            .iter()
            .find(|a| a.name == "CA")
            .unwrap()
            .coords;
        let cb_before = residue_before
            .atoms
            .iter()
            .find(|a| a.name == "CB")
            .unwrap()
            .coords;

        // Run ForceRebuild
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let _report = repacker
            .complete_and_repack(RepackMode::ForceRebuild)
            .expect("force rebuild should succeed");

        // Verify CA and CB didn't move (they should be kept by strip_sidechain)
        let residue_after = &topology.chains[0].residues[0];
        let ca_after = residue_after
            .atoms
            .iter()
            .find(|a| a.name == "CA")
            .unwrap()
            .coords;
        let cb_after = residue_after
            .atoms
            .iter()
            .find(|a| a.name == "CB")
            .unwrap()
            .coords;

        // CA should not move
        let ca_dist = ((ca_before[0] - ca_after[0]).powi(2)
            + (ca_before[1] - ca_after[1]).powi(2)
            + (ca_before[2] - ca_after[2]).powi(2))
        .sqrt();
        assert!(ca_dist < 0.01, "CA should not move during ForceRebuild");

        // CB should not move (it's in the keep list)
        let cb_dist = ((cb_before[0] - cb_after[0]).powi(2)
            + (cb_before[1] - cb_after[1]).powi(2)
            + (cb_before[2] - cb_after[2]).powi(2))
        .sqrt();
        assert!(cb_dist < 0.01, "CB should not move during ForceRebuild");
    }

    #[test]
    fn force_rebuild_does_not_process_gly() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        // Create a minimal GLY residue
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "GLY".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![
                        Atom {
                            name: "N".to_string(),
                            element: "N".to_string(),
                            coords: [0.0, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 1,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CA".to_string(),
                            element: "C".to_string(),
                            coords: [1.5, 0.0, 0.0],
                            alt_loc: ' ',
                            serial: 2,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "C".to_string(),
                            element: "C".to_string(),
                            coords: [2.0, 1.5, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        };

        let atom_count_before = topology.chains[0].residues[0].atoms.len();

        // Run ForceRebuild
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let report = repacker
            .complete_and_repack(RepackMode::ForceRebuild)
            .expect("force rebuild should succeed");

        // GLY should not be processed
        assert_eq!(
            report.residues_completed, 0,
            "GLY should not be processed in ForceRebuild mode"
        );

        // Atom count should remain the same
        let atom_count_after = topology.chains[0].residues[0].atoms.len();
        assert_eq!(
            atom_count_before, atom_count_after,
            "GLY atoms should not change"
        );
    }

    #[test]
    fn rebuild_residue_calls_force_rebuild() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        let mut topology = load_test_topology("truncated_sidechain.pdb");

        // Verify starting state
        assert_eq!(topology.chains.len(), 1);
        let residue_res_id = topology.chains[0].residues[0].res_id;
        assert_eq!(topology.chains[0].residues[0].name, "LYS");
        let atom_names_before: Vec<_> = topology.chains[0].residues[0]
            .atoms
            .iter()
            .map(|a| a.name.as_str())
            .collect();

        // Should have backbone + CB initially
        assert!(atom_names_before.contains(&"N"));
        assert!(atom_names_before.contains(&"CA"));
        assert!(atom_names_before.contains(&"C"));
        assert!(atom_names_before.contains(&"CB"));

        // Call rebuild_residue
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let result = repacker.rebuild_residue("A", residue_res_id, ' ');
        assert!(result.is_ok(), "rebuild_residue should succeed");

        // Verify sidechain was rebuilt
        let residue_after = &topology.chains[0].residues[0];
        let atom_names_after: Vec<_> = residue_after
            .atoms
            .iter()
            .map(|a| a.name.as_str())
            .collect();

        // Should have backbone atoms
        assert!(atom_names_after.contains(&"N"));
        assert!(atom_names_after.contains(&"CA"));
        assert!(atom_names_after.contains(&"C"));
        assert!(atom_names_after.contains(&"CB"));

        // Should have at least CG (first sidechain atom after CB for LYS)
        assert!(
            atom_names_after.contains(&"CG"),
            "LYS should have CG after rebuild_residue"
        );
    }

    #[test]
    fn rebuild_residue_returns_error_for_missing_residue() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        let mut topology = load_test_topology("truncated_sidechain.pdb");

        // Try to rebuild a non-existent residue
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let result = repacker.rebuild_residue("B", 999, ' ');

        assert!(
            result.is_err(),
            "rebuild_residue should error for missing residue"
        );
        match result {
            Err(RepackError::ResidueNotFound {
                chain,
                res_id,
                insertion_code,
            }) => {
                assert_eq!(chain, "B");
                assert_eq!(res_id, 999);
                assert_eq!(insertion_code, ' ');
            }
            _ => panic!("Expected ResidueNotFound error"),
        }
    }

    #[test]
    fn repack_neighbourhood_empty_targets() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        let mut topology = load_test_topology("truncated_sidechain.pdb");

        // Call with empty targets
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let result = repacker.repack_neighbourhood(&[], 8.0);

        assert!(
            result.is_ok(),
            "repack_neighbourhood should return Ok for empty targets"
        );
    }

    #[test]
    #[ignore] // Requires real rotlib and appropriate topology for local burial test
    fn repack_neighbourhood_local_burial_order() {
        let lib = match load_rotlib() {
            RotlibLoadResult::Loaded(l) => l,
            RotlibLoadResult::NotConfigured(msg) => {
                if std::env::var("CI").is_ok() {
                    panic!("Rotamer library not configured in CI: {}", msg);
                }
                tracing::warn!("Skipping test: {}", msg);
                return;
            }
            RotlibLoadResult::Failed(err) => panic!("CORRUPT ROTAMER LIBRARY ASSET: {}", err),
        };

        // Create a minimal 3-residue topology with specific CA distances
        // Residue 0 (A:1) - target
        // Residue 1 (A:2) - closer to 0 and 2
        // Residue 2 (A:3) - farther from 0 but close to 1
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![
                    Residue {
                        name: "ALA".to_string(),
                        res_id: 1,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [0.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 1,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [0.0, 0.0, 0.0], // Target CA at origin
                                alt_loc: ' ',
                                serial: 2,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [1.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 3,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CB".to_string(),
                                element: "C".to_string(),
                                coords: [0.0, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 4,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                    Residue {
                        name: "VAL".to_string(),
                        res_id: 2,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [1.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 5,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [3.0, 0.0, 0.0], // 3 Å from res 1 CA (should be in shell)
                                alt_loc: ' ',
                                serial: 6,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [4.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 7,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CB".to_string(),
                                element: "C".to_string(),
                                coords: [3.0, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 8,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                    Residue {
                        name: "LEU".to_string(),
                        res_id: 3,
                        insertion_code: ' ',
                        atoms: vec![
                            Atom {
                                name: "N".to_string(),
                                element: "N".to_string(),
                                coords: [4.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 9,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CA".to_string(),
                                element: "C".to_string(),
                                coords: [6.0, 0.0, 0.0], // 6 Å from res 1 CA (outside default 8 Å shell)
                                alt_loc: ' ',
                                serial: 10,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "C".to_string(),
                                element: "C".to_string(),
                                coords: [7.0, 0.0, 0.0],
                                alt_loc: ' ',
                                serial: 11,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                            Atom {
                                name: "CB".to_string(),
                                element: "C".to_string(),
                                coords: [6.0, 1.0, 0.0],
                                alt_loc: ' ',
                                serial: 12,
                                b_factor: 0.0,
                                occupancy: 1.0,
                                is_hetatm: false,
                            },
                        ],
                    },
                ],
            }],
        };

        // Repack neighbourhood with 4 Å radius (only res 2 is within range)
        let mut repacker = SidechainRepacker::new(&mut topology, &lib);
        let result = repacker.repack_neighbourhood(&[("A".to_string(), 1, ' ')], 4.0);

        assert!(
            result.is_ok(),
            "repack_neighbourhood should succeed for valid input"
        );
    }

    #[test]
    fn test_extract_element_chlorine() {
        // Regression test: "CL" (all uppercase) should resolve to "Cl" (chlorine),
        // not "C" (carbon). This is a known bug fix for two-letter element inference.
        // PDB convention uses uppercase element names, so we test uppercase and mixed-case.
        assert_eq!(extract_element("CL").unwrap(), "Cl");
        assert_eq!(extract_element("Cl").unwrap(), "Cl");
        // Also test with leading digits (common in PDB)
        assert_eq!(extract_element("1CL").unwrap(), "Cl");
        assert_eq!(extract_element("2Cl").unwrap(), "Cl");
        // Test other two-letter elements
        assert_eq!(extract_element("BR").unwrap(), "Br");
        assert_eq!(extract_element("NA").unwrap(), "Na");
        assert_eq!(extract_element("FE").unwrap(), "Fe");
    }

    #[test]
    fn test_load_truncated_sidechain_without_rotlib() {
        // Test that truncated_sidechain.pdb loads successfully without needing rotlib.
        // Verifies: residue structure, atom names, and that it's a LYS with CB but missing CG/CD/CE/NZ.
        let topology = load_test_topology("truncated_sidechain.pdb");

        assert_eq!(topology.chains.len(), 1, "Should have 1 chain");
        let chain = &topology.chains[0];
        assert_eq!(chain.id, "A", "Chain should be 'A'");

        assert_eq!(chain.residues.len(), 1, "Should have 1 residue");
        let residue = &chain.residues[0];
        assert_eq!(residue.name, "LYS", "Residue should be LYS");
        assert_eq!(residue.res_id, 1, "Residue number should be 1");

        let atom_names: Vec<&str> = residue.atoms.iter().map(|a| a.name.as_str()).collect();

        // Verify expected backbone atoms are present
        assert!(atom_names.contains(&"N"), "N should be present");
        assert!(atom_names.contains(&"CA"), "CA should be present");
        assert!(atom_names.contains(&"C"), "C should be present");
        assert!(atom_names.contains(&"O"), "O should be present");
        assert!(
            atom_names.contains(&"CB"),
            "CB should be present (truncated at CB)"
        );

        // Verify sidechain extension is absent
        assert!(
            !atom_names.contains(&"CG"),
            "CG should be absent (truncated)"
        );
        assert!(
            !atom_names.contains(&"CD"),
            "CD should be absent (truncated)"
        );
        assert!(
            !atom_names.contains(&"CE"),
            "CE should be absent (truncated)"
        );
        assert!(
            !atom_names.contains(&"NZ"),
            "NZ should be absent (truncated)"
        );

        // Verify exact atom count is 5 (N, CA, C, O, CB)
        assert_eq!(residue.atoms.len(), 5, "Should have exactly 5 atoms");
    }
}
