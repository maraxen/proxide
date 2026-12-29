use super::{chain_ends, has_backbone, AtomId};
use crate::models::{Atom, Residue, Topology};
use proxide_core::chem::masses::is_hydrogen;
use proxide_core::forcefield::ForceField;
use proxide_geometry::geometry::nerf::Nerf;
use proxide_physics::physics::md_params::terminal_template_name;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum HydrogenError {
    #[error("Missing backbone atom {0} in residue")]
    MissingBackboneAtom(String),
    #[error("Failed to place hydrogen: {0}")]
    PlacementFailed(String),
    #[error("General error: {0}")]
    General(String),
}

/// Report on hydrogens placed by HydrogenSanitizer
#[derive(Debug)]
pub struct HydrogenReport {
    /// Total number of hydrogen atoms placed
    pub placed: usize,
    /// Per-residue counts: (residue_name, residue_id, num_placed)
    pub per_residue: Vec<(String, i32, usize)>,
    /// Residue names that had no template in the force field
    pub missing_template: Vec<String>,
    /// The hydrogens added. Their coordinates are approximate.
    pub added: Vec<AtomId>,
    /// Template hydrogens that could not be placed
    pub unplaced: Vec<AtomId>,
}

/// HydrogenSanitizer places missing hydrogen atoms using force field templates.
///
/// For each residue, it:
/// 1. Retrieves the FF residue template
/// 2. Computes set difference: template H atoms NOT present = H to place
/// 3. For each missing H: finds parent heavy atom and classifies geometry
/// 4. Places via NeRF using CHARMM ideal bond lengths/angles
/// 5. Appends H atom with unique serial
///
/// Its coordinates are approximate and not usable for simulation (debt 4544). The Python
/// extension (`proxide_py`) does not depend on this crate, so Python cannot reach it.
pub struct HydrogenSanitizer<'a> {
    topology: &'a mut Topology,
    ff: &'a ForceField,
    terminal_templates: bool,
}

impl<'a> HydrogenSanitizer<'a> {
    pub fn new(topology: &'a mut Topology, ff: &'a ForceField) -> Self {
        Self {
            topology,
            ff,
            terminal_templates: true,
        }
    }

    /// Whether chain ends use the terminal template variants (default true).
    /// Match this to `ParamOptions::auto_terminal_caps`.
    pub fn with_terminal_templates(mut self, on: bool) -> Self {
        self.terminal_templates = on;
        self
    }

    /// Run hydrogen placement on all residues.
    /// Returns a report with placement counts and any missing templates.
    pub fn run(&mut self) -> Result<HydrogenReport, HydrogenError> {
        let mut placed_total = 0usize;
        let mut per_residue = Vec::new();
        let mut missing_template = Vec::new();

        let mut added = Vec::new();
        let mut unplaced = Vec::new();

        // Iterate over all residues
        for chain in &mut self.topology.chains {
            let ends = chain_ends(&chain.residues);
            for (res_idx, residue) in chain.residues.iter_mut().enumerate() {
                // Same template choice as the parameterizer: the terminal
                // variant at the ends of a chain's protein residues.
                let template_name = match ends {
                    Some((first, last)) if self.terminal_templates && has_backbone(residue) => {
                        terminal_template_name(
                            &residue.name,
                            res_idx == first,
                            res_idx == last,
                            self.ff,
                        )
                    }
                    _ => residue.name.clone(),
                };
                let Some(template) = self.ff.get_residue(&template_name) else {
                    missing_template.push(residue.name.clone());
                    continue;
                };

                let present: std::collections::HashSet<&str> =
                    residue.atoms.iter().map(|a| a.name.as_str()).collect();
                // An H1 stands in for the H of a template without H1.
                let h1_covers_h =
                    present.contains("H1") && !template.atoms.iter().any(|a| a.name == "H1");

                // Missing H grouped by parent so multiple H on one parent (e.g.
                // methyl CB) get distinct torsions and do not collapse. Template
                // order keeps the result the same from run to run.
                let mut groups: std::collections::BTreeMap<String, Vec<String>> =
                    std::collections::BTreeMap::new();
                let mut orphans = Vec::new();
                for h_name in template.atoms.iter().map(|a| &a.name) {
                    if !h_name.starts_with('H')
                        || present.contains(h_name.as_str())
                        || (h_name == "H" && h1_covers_h)
                    {
                        continue;
                    }
                    match Self::find_parent_atom(h_name, template) {
                        Some(parent) => groups.entry(parent).or_default().push(h_name.clone()),
                        None => orphans.push(h_name.clone()),
                    }
                }
                unplaced.extend(orphans.iter().map(|h| AtomId::new(&chain.id, residue, h)));

                let mut residue_placed = 0usize;
                for (parent_name, h_list) in groups {
                    let n = h_list.len();
                    for (idx, h_name) in h_list.iter().enumerate() {
                        let torsion = if n > 1 {
                            (idx as f32) * (360.0 / n as f32)
                        } else {
                            0.0f32
                        };
                        let id = AtomId::new(&chain.id, residue, h_name);
                        match Self::place_hydrogen_atom(residue, h_name, &parent_name, torsion) {
                            Ok(()) => {
                                residue_placed += 1;
                                added.push(id);
                            }
                            Err(e) => {
                                log::warn!("{id:?} not placed: {e}");
                                unplaced.push(id);
                            }
                        }
                    }
                }
                if residue_placed > 0 {
                    placed_total += residue_placed;
                    per_residue.push((residue.name.clone(), residue.res_id, residue_placed));
                }
            }
        }

        Ok(HydrogenReport {
            placed: placed_total,
            per_residue,
            missing_template,
            added,
            unplaced,
        })
    }

    /// Find the parent atom of a hydrogen in the residue template.
    /// Looks for bonds in the template to identify the heavy atom that this H is bonded to.
    fn find_parent_atom(
        h_name: &str,
        template: &proxide_core::forcefield::types::ResidueTemplate,
    ) -> Option<String> {
        // Search template bonds for one involving this hydrogen
        for (atom1, atom2) in &template.bonds {
            if atom1 == h_name {
                return Some(atom2.clone());
            }
            if atom2 == h_name {
                return Some(atom1.clone());
            }
        }
        None
    }

    /// Place a single hydrogen atom using Nerf geometry.
    /// Uses standard bond lengths: N-H ~1.01 Å, C-H ~1.09 Å
    /// Uses standard bond angles: ~109.5° for sp3, ~120° for sp2
    fn place_hydrogen_atom(
        residue: &mut Residue,
        h_name: &str,
        parent_name: &str,
        torsion: f32,
    ) -> Result<(), HydrogenError> {
        // Find the parent heavy atom
        let parent_atom = residue
            .atoms
            .iter()
            .find(|a| a.name == parent_name)
            .cloned()
            .ok_or_else(|| {
                HydrogenError::PlacementFailed(format!("Parent atom {} not found", parent_name))
            })?;

        // Determine bond length based on parent element
        let bond_length = match parent_atom.element.as_str() {
            "N" => 1.01, // N-H
            "C" => 1.09, // C-H
            "O" => 0.96, // O-H (for rare cases)
            "S" => 1.34, // S-H (for cysteine)
            _ => 1.09,   // Default to C-H
        };

        // Determine bond angle based on parent atom type (simplified)
        // Standard: sp3 carbon/nitrogen = 109.5°, sp2 = 120°, aromatic = 120°
        let bond_angle = 109.5; // Default tetrahedral for now

        // Find two other atoms to use as reference for Nerf
        let other_atoms: Vec<&Atom> = residue
            .atoms
            .iter()
            .filter(|a| a.name != parent_name && !is_hydrogen(&a.element))
            .take(2)
            .collect();

        if other_atoms.len() < 2 {
            // Not enough reference atoms for proper NeRF
            return Err(HydrogenError::PlacementFailed(
                "Insufficient reference atoms for Nerf placement".to_string(),
            ));
        }

        // Use Nerf to compute hydrogen position
        // NeRF needs three atoms [A, B, C] and places D bonded to C
        let prev_atoms = [
            other_atoms[0].coords,
            other_atoms[1].coords,
            parent_atom.coords,
        ];

        let h_coords = Nerf::place_atom(&prev_atoms, bond_length, bond_angle, torsion);
        if h_coords.iter().any(|c| !c.is_finite()) {
            return Err(HydrogenError::PlacementFailed(format!(
                "non-finite coordinates for {h_name}"
            )));
        }

        // Create new hydrogen atom
        let serial = residue.atoms.iter().map(|a| a.serial).max().unwrap_or(0) + 1;

        let h_atom = Atom {
            name: h_name.to_string(),
            element: "H".to_string(),
            coords: h_coords,
            alt_loc: ' ',
            serial,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        };

        residue.atoms.push(h_atom);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Chain;
    use proxide_core::forcefield::types::{ForceField, ResidueAtom, ResidueTemplate};

    fn create_test_forcefield() -> ForceField {
        let mut ff = ForceField::new("test".to_string());

        // Create a simple ALA template with H atoms
        let ala_template = ResidueTemplate {
            name: "ALA".to_string(),
            atoms: vec![
                ResidueAtom {
                    name: "N".to_string(),
                    atom_type: "N".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "CA".to_string(),
                    atom_type: "CA".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "C".to_string(),
                    atom_type: "C".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "O".to_string(),
                    atom_type: "O".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "CB".to_string(),
                    atom_type: "CB".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "H".to_string(),
                    atom_type: "H".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "HA".to_string(),
                    atom_type: "HA".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "HB1".to_string(),
                    atom_type: "HB".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "HB2".to_string(),
                    atom_type: "HB".to_string(),
                    charge: None,
                },
                ResidueAtom {
                    name: "HB3".to_string(),
                    atom_type: "HB".to_string(),
                    charge: None,
                },
            ],
            bonds: vec![
                ("N".to_string(), "H".to_string()),
                ("CA".to_string(), "HA".to_string()),
                ("CB".to_string(), "HB1".to_string()),
                ("CB".to_string(), "HB2".to_string()),
                ("CB".to_string(), "HB3".to_string()),
            ],
            external_bonds: vec![],
            override_level: None,
        };

        ff.residue_templates.push(ala_template);
        ff.build_indices();
        ff
    }

    #[test]
    fn test_hydrogen_sanitizer_new() {
        let mut topology = Topology { chains: vec![] };
        let ff = create_test_forcefield();
        let _sanitizer = HydrogenSanitizer::new(&mut topology, &ff);
        // Sanitizer created successfully
    }

    #[test]
    fn test_hydrogen_report_structure() {
        let report = HydrogenReport {
            placed: 0,
            per_residue: vec![],
            missing_template: vec![],
            added: vec![],
            unplaced: vec![],
        };
        assert_eq!(report.placed, 0);
        assert!(report.per_residue.is_empty());
        assert!(report.missing_template.is_empty());
    }

    #[test]
    fn test_no_hydrogens_in_residue() {
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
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
                            coords: [2.0, 1.4, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            element: "O".to_string(),
                            coords: [1.2, 2.3, 0.0],
                            alt_loc: ' ',
                            serial: 4,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CB".to_string(),
                            element: "C".to_string(),
                            coords: [2.0, -0.8, -1.2],
                            alt_loc: ' ',
                            serial: 5,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        };

        let ff = create_test_forcefield();
        let mut sanitizer = HydrogenSanitizer::new(&mut topology, &ff);

        let report = sanitizer.run().expect("run() should succeed");

        // Should detect that H atoms are missing
        assert!(report.placed > 0, "Should have placed hydrogen atoms");
        assert!(
            !report.per_residue.is_empty(),
            "Should have per-residue records"
        );
    }

    #[test]
    fn test_missing_template_residue() {
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "UNK".to_string(), // Unknown residue
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![],
                }],
            }],
        };

        let ff = create_test_forcefield();
        let mut sanitizer = HydrogenSanitizer::new(&mut topology, &ff);

        let report = sanitizer.run().expect("run() should succeed");

        // Should record missing template
        assert!(report.missing_template.contains(&"UNK".to_string()));
    }

    #[test]
    fn test_hydrogen_atoms_added_to_residue() {
        let mut topology = Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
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
                            coords: [2.0, 1.4, 0.0],
                            alt_loc: ' ',
                            serial: 3,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            element: "O".to_string(),
                            coords: [1.2, 2.3, 0.0],
                            alt_loc: ' ',
                            serial: 4,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CB".to_string(),
                            element: "C".to_string(),
                            coords: [2.0, -0.8, -1.2],
                            alt_loc: ' ',
                            serial: 5,
                            b_factor: 0.0,
                            occupancy: 1.0,
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        };

        let ff = create_test_forcefield();
        let num_atoms_before = topology.chains[0].residues[0].atoms.len();

        let mut sanitizer = HydrogenSanitizer::new(&mut topology, &ff);
        let _report = sanitizer.run().expect("run() should succeed");

        let num_atoms_after = topology.chains[0].residues[0].atoms.len();

        // Should have added atoms
        assert!(
            num_atoms_after > num_atoms_before,
            "Should have added hydrogen atoms"
        );

        // The residue should have hydrogen atoms
        let residue = &topology.chains[0].residues[0];
        let h_atoms: Vec<_> = residue
            .atoms
            .iter()
            .filter(|a| is_hydrogen(&a.element))
            .collect();
        assert!(
            !h_atoms.is_empty(),
            "Should have hydrogen atoms after sanitization"
        );

        // Verify serials are unique
        let mut serials = h_atoms.iter().map(|a| a.serial).collect::<Vec<_>>();
        serials.sort();
        for i in 1..serials.len() {
            assert_ne!(serials[i - 1], serials[i], "Serials should be unique");
        }

        // Coordinates must be distinct (catches multi-H collapse on a shared parent)
        for i in 0..h_atoms.len() {
            for j in (i + 1)..h_atoms.len() {
                let a = h_atoms[i].coords;
                let b = h_atoms[j].coords;
                let d2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
                assert!(
                    d2 > 1e-6,
                    "H atoms {} and {} collapsed to identical coordinates",
                    h_atoms[i].name,
                    h_atoms[j].name
                );
            }
        }
    }

    #[test]
    fn test_deuterated_hydrogen_recognized_as_present() {
        let mut topology = Topology {
            chains: vec![crate::models::Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "ALA".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms: vec![
                        Atom {
                            name: "N".to_string(),
                            serial: 1,
                            coords: [0.0, 0.0, 0.0],
                            element: "N".to_string(),
                            occupancy: 1.0,
                            b_factor: 0.0,
                            alt_loc: ' ',
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CA".to_string(),
                            serial: 2,
                            coords: [1.45, 0.0, 0.0],
                            element: "C".to_string(),
                            occupancy: 1.0,
                            b_factor: 0.0,
                            alt_loc: ' ',
                            is_hetatm: false,
                        },
                        Atom {
                            name: "C".to_string(),
                            serial: 3,
                            coords: [2.0, 1.4, 0.0],
                            element: "C".to_string(),
                            occupancy: 1.0,
                            b_factor: 0.0,
                            alt_loc: ' ',
                            is_hetatm: false,
                        },
                        Atom {
                            name: "O".to_string(),
                            serial: 4,
                            coords: [1.3, 2.4, 0.0],
                            element: "O".to_string(),
                            occupancy: 1.0,
                            b_factor: 0.0,
                            alt_loc: ' ',
                            is_hetatm: false,
                        },
                        Atom {
                            name: "CB".to_string(),
                            serial: 5,
                            coords: [2.0, -0.5, 1.3],
                            element: "C".to_string(),
                            occupancy: 1.0,
                            b_factor: 0.0,
                            alt_loc: ' ',
                            is_hetatm: false,
                        },
                        Atom {
                            name: "H".to_string(),
                            serial: 6,
                            coords: [-0.5, -0.8, 0.0],
                            element: "D".to_string(),
                            occupancy: 1.0,
                            b_factor: 0.0,
                            alt_loc: ' ',
                            is_hetatm: false,
                        },
                    ],
                }],
            }],
        };

        let ff = create_test_forcefield();
        let mut sanitizer = HydrogenSanitizer::new(&mut topology, &ff);
        let report = sanitizer.run().expect("run() should succeed");
        assert_eq!(
            report.placed, 4,
            "Only missing HA/HB1/HB2/HB3 should be placed, not existing D-element H"
        );
        let h_count = topology.chains[0].residues[0]
            .atoms
            .iter()
            .filter(|a| a.name == "H")
            .count();
        assert_eq!(h_count, 1, "Existing D-element H must not be duplicated");
    }

    fn heavy(name: &str, element: &str, coords: [f32; 3]) -> Atom {
        Atom {
            name: name.to_string(),
            element: element.to_string(),
            coords,
            alt_loc: ' ',
            serial: 1,
            b_factor: 0.0,
            occupancy: 1.0,
            is_hetatm: false,
        }
    }

    fn one_residue(atoms: Vec<Atom>) -> Topology {
        Topology {
            chains: vec![Chain {
                id: "A".to_string(),
                residues: vec![Residue {
                    name: "ALA".to_string(),
                    res_id: 1,
                    insertion_code: ' ',
                    atoms,
                }],
            }],
        }
    }

    fn backbone() -> Vec<Atom> {
        vec![
            heavy("N", "N", [0.0, 0.0, 0.0]),
            heavy("CA", "C", [1.5, 0.0, 0.0]),
            heavy("C", "C", [2.0, 1.4, 0.0]),
            heavy("O", "O", [1.2, 2.3, 0.0]),
            heavy("CB", "C", [2.0, -0.8, -1.2]),
        ]
    }

    #[test]
    fn sp_fr6_no_h_beside_h1_to_h3() {
        let mut ff = create_test_forcefield();
        let mut n_term = ff.residue_templates[0].clone();
        n_term.name = "NALA".to_string();
        n_term.atoms.retain(|a| a.name != "H");
        n_term.bonds.retain(|(_, b)| b != "H");
        for name in ["H1", "H2", "H3"] {
            n_term.atoms.push(ResidueAtom {
                name: name.to_string(),
                atom_type: "H".to_string(),
                charge: None,
            });
            n_term.bonds.push(("N".to_string(), name.to_string()));
        }
        ff.residue_templates.push(n_term);
        ff.build_indices();

        let mut atoms = backbone();
        for name in ["H1", "H2", "H3"] {
            atoms.push(heavy(name, "H", [-0.5, 0.5, 0.5]));
        }
        let mut topology = one_residue(atoms);
        let report = HydrogenSanitizer::new(&mut topology, &ff).run().unwrap();
        assert!(report.added.iter().all(|a| a.atom != "H"));
        assert!(report.added.iter().any(|a| a.atom == "HA"));
    }

    #[test]
    fn sp_fr6_unplaced_hydrogen_is_recorded() {
        let ff = create_test_forcefield();
        // No CB, so HB1 to HB3 have no parent to sit on.
        let mut atoms = backbone();
        atoms.retain(|a| a.name != "CB");
        let mut topology = one_residue(atoms);
        let report = HydrogenSanitizer::new(&mut topology, &ff).run().unwrap();
        let unplaced: Vec<&str> = report.unplaced.iter().map(|a| a.atom.as_str()).collect();
        assert_eq!(unplaced, ["HB1", "HB2", "HB3"]);
    }

    #[test]
    fn sp_fr6_placed_atoms_are_listed_as_approximate() {
        let ff = create_test_forcefield();
        let mut topology = one_residue(backbone());
        let h = HydrogenSanitizer::new(&mut topology, &ff).run().unwrap();
        assert_eq!(h.added.len(), h.placed);
        let caps = crate::sanitizers::capping::CappingSanitizer::new(&mut topology)
            .run()
            .unwrap();
        let caps: Vec<&str> = caps.iter().map(|a| a.atom.as_str()).collect();
        assert_eq!(caps, ["H1", "H2", "H3", "OXT"]);
    }
}
