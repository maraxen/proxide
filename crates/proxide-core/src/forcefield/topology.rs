//! Molecular topology generation
//!
//! Generates bonds, angles, and dihedrals from atom coordinates and connectivity.
//! Used for MD simulation setup.

#![allow(dead_code)]

use std::collections::{BTreeSet, HashMap, HashSet};

/// Bond between two atoms
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
}

impl Bond {
    pub fn new(i: usize, j: usize) -> Self {
        // Canonical order
        if i < j {
            Self { i, j }
        } else {
            Self { i: j, j: i }
        }
    }
}

/// Angle between three atoms (i-j-k, with j as the central atom)
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Angle {
    pub i: usize,
    pub j: usize, // Central atom
    pub k: usize,
}

impl Angle {
    pub fn new(i: usize, j: usize, k: usize) -> Self {
        // Canonical order: i < k
        if i < k {
            Self { i, j, k }
        } else {
            Self { i: k, j, k: i }
        }
    }
}

/// Dihedral/torsion between four atoms (i-j-k-l)
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Dihedral {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub l: usize,
    pub is_improper: bool,
}

impl Dihedral {
    pub fn new_proper(i: usize, j: usize, k: usize, l: usize) -> Self {
        // Canonical order: middle bond j-k should have j < k for proper torsions
        if j < k {
            Self {
                i,
                j,
                k,
                l,
                is_improper: false,
            }
        } else {
            Self {
                i: l,
                j: k,
                k: j,
                l: i,
                is_improper: false,
            }
        }
    }

    pub fn new_improper(central: usize, a: usize, b: usize, c: usize) -> Self {
        // Improper: central atom is j, others sorted
        let mut others = [a, b, c];
        others.sort();
        Self {
            i: others[0],
            j: central,
            k: others[1],
            l: others[2],
            is_improper: true,
        }
    }
}

/// Complete molecular topology
#[derive(Debug, Clone)]
pub struct Topology {
    pub bonds: Vec<Bond>,
    pub angles: Vec<Angle>,
    pub proper_dihedrals: Vec<Dihedral>,
    pub improper_dihedrals: Vec<Dihedral>,
    /// Maps atom index to list of bonded neighbors
    pub adjacency: HashMap<usize, Vec<usize>>,
}

impl Topology {
    /// Build topology from existing bonds and elements
    pub fn new(bonds: Vec<Bond>, elements: &[String]) -> Self {
        // Build adjacency list
        let mut adjacency: HashMap<usize, Vec<usize>> = HashMap::new();
        for bond in &bonds {
            adjacency.entry(bond.i).or_default().push(bond.j);
            adjacency.entry(bond.j).or_default().push(bond.i);
        }

        // Generate angles (i-j-k where i-j and j-k are bonds)
        let angles = Self::generate_angles(&adjacency);

        // Generate proper dihedrals (i-j-k-l where i-j, j-k, k-l are bonds)
        let proper_dihedrals = Self::generate_proper_dihedrals(&adjacency);

        // Generate improper dihedrals (for planar groups like sp2 carbons)
        let improper_dihedrals = Self::generate_improper_dihedrals(&adjacency, elements);

        Self {
            bonds,
            angles,
            proper_dihedrals,
            improper_dihedrals,
            adjacency,
        }
    }

    /// Identify aromatic atoms based on connectivity (heuristic)
    pub fn compute_aromaticity(&self, elements: &[String]) -> Vec<bool> {
        let mut is_aromatic = vec![false; elements.len()];

        for (i, element) in elements.iter().enumerate() {
            let neighbors = self.adjacency.get(&i).map(|v| v.len()).unwrap_or(0);

            // Heuristic: sp2 hybridized atoms (C, N) in 5 or 6 membered rings
            let possible_aromatic = match element.to_uppercase().as_str() {
                "C" => neighbors == 3,
                "N" => neighbors == 2 || neighbors == 3,
                _ => false,
            };

            if possible_aromatic && self.is_in_ring(i, 6) {
                is_aromatic[i] = true;
            }
        }
        is_aromatic
    }

    /// Check if an atom is part of a ring of size <= max_size
    pub fn is_in_ring(&self, atom_idx: usize, max_size: usize) -> bool {
        let mut visited = HashSet::new();
        visited.insert(atom_idx);

        if let Some(neighbors) = self.adjacency.get(&atom_idx) {
            for &next in neighbors {
                visited.insert(next);
                // Start DFS from neighbor, looking for path back to atom_idx
                if self.dfs_ring_search(atom_idx, next, atom_idx, 1, max_size, &mut visited) {
                    return true;
                }
                visited.remove(&next);
            }
        }
        false
    }

    /// Generate all unique angles from adjacency list.
    ///
    /// Output is sorted by `(i, j, k)`. The adjacency map iterates in hash
    /// order, so the sort (via `BTreeSet`) is what makes the order stable.
    pub fn generate_angles(adjacency: &HashMap<usize, Vec<usize>>) -> Vec<Angle> {
        let mut angles = BTreeSet::new();

        // For each central atom j
        for (&j, neighbors) in adjacency {
            if neighbors.len() < 2 {
                continue;
            }

            // For each pair of neighbors (i, k)
            for (idx, &i) in neighbors.iter().enumerate() {
                for &k in neighbors.iter().skip(idx + 1) {
                    angles.insert(Angle::new(i, j, k));
                }
            }
        }

        angles.into_iter().collect()
    }

    /// Generate all unique proper dihedrals from adjacency list.
    ///
    /// Output is sorted by `(i, j, k, l)`; see [`Topology::generate_angles`].
    pub fn generate_proper_dihedrals(adjacency: &HashMap<usize, Vec<usize>>) -> Vec<Dihedral> {
        let mut dihedrals = BTreeSet::new();

        // For each central bond j-k
        for (&j, j_neighbors) in adjacency {
            for &k in j_neighbors {
                if j >= k {
                    continue; // Avoid duplicates
                }

                let k_neighbors = adjacency.get(&k).cloned().unwrap_or_default();

                // For each i bonded to j (and not k)
                for &i in j_neighbors {
                    if i == k {
                        continue;
                    }

                    // For each l bonded to k (and not j, not i)
                    for &l in &k_neighbors {
                        if l == j || l == i {
                            continue;
                        }

                        dihedrals.insert(Dihedral::new_proper(i, j, k, l));
                    }
                }
            }
        }

        dihedrals.into_iter().collect()
    }

    /// Generate improper dihedrals for planar groups (sp2 centers).
    ///
    /// Output is sorted by `(i, j, k, l)`; the centre loop runs over a
    /// `HashMap`, so the sort is what fixes the order.
    pub fn generate_improper_dihedrals(
        adjacency: &HashMap<usize, Vec<usize>>,
        elements: &[String],
    ) -> Vec<Dihedral> {
        let mut impropers = Vec::new();

        // Impropers are typically on sp2 carbons (3 neighbors) and amide nitrogens
        for (&center, neighbors) in adjacency {
            if neighbors.len() != 3 {
                continue;
            }

            // Check if likely sp2 (C with 3 bonds, or N with 3 bonds)
            let elem = elements.get(center).map(|s| s.as_str()).unwrap_or("");
            if elem == "C" || elem == "N" {
                impropers.push(Dihedral::new_improper(
                    center,
                    neighbors[0],
                    neighbors[1],
                    neighbors[2],
                ));
            }
        }

        impropers.sort_unstable();
        impropers
    }

    fn dfs_ring_search(
        &self,
        target: usize,
        current: usize,
        prev: usize,
        depth: usize,
        max_size: usize,
        visited: &mut HashSet<usize>,
    ) -> bool {
        if depth >= max_size {
            return false;
        }

        if let Some(neighbors) = self.adjacency.get(&current) {
            for &next in neighbors {
                if next == prev {
                    continue;
                }
                if next == target {
                    return depth >= 2;
                }

                if !visited.contains(&next) {
                    visited.insert(next);
                    if self.dfs_ring_search(target, next, current, depth + 1, max_size, visited) {
                        return true;
                    }
                    visited.remove(&next);
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bond_canonical() {
        let b1 = Bond::new(5, 3);
        let b2 = Bond::new(3, 5);
        assert_eq!(b1, b2);
        assert_eq!(b1.i, 3);
        assert_eq!(b1.j, 5);
    }

    #[test]
    fn test_angle_canonical() {
        let a1 = Angle::new(5, 2, 3);
        let a2 = Angle::new(3, 2, 5);
        assert_eq!(a1, a2);
    }

    #[test]
    fn test_methane_topology() {
        // Methane: C at origin, 4 H around it
        let elements = vec![
            "C".to_string(),
            "H".to_string(),
            "H".to_string(),
            "H".to_string(),
            "H".to_string(),
        ];

        // 4 C-H bonds
        let bonds = vec![
            Bond::new(0, 1),
            Bond::new(0, 2),
            Bond::new(0, 3),
            Bond::new(0, 4),
        ];

        let topo = Topology::new(bonds, &elements);

        // 4 C-H bonds
        assert_eq!(topo.bonds.len(), 4);

        // 6 angles (H-C-H, choose 2 from 4 hydrogens = 6)
        assert_eq!(topo.angles.len(), 6);

        // No proper dihedrals (need 4-atom chain)
        assert_eq!(topo.proper_dihedrals.len(), 0);
    }

    #[test]
    fn test_ethane_topology() {
        // Simplified ethane: C-C with 3 H each
        let elements = vec![
            "C".to_string(),
            "C".to_string(),
            "H".to_string(),
            "H".to_string(),
            "H".to_string(),
            "H".to_string(),
        ];

        // Bonds: C1-C2, C1-H1, C1-H2, C2-H3, C2-H4
        let bonds = vec![
            Bond::new(0, 1),
            Bond::new(0, 2),
            Bond::new(0, 3),
            Bond::new(1, 4),
            Bond::new(1, 5),
        ];

        let topo = Topology::new(bonds, &elements);

        // Should have 5 bonds
        assert_eq!(topo.bonds.len(), 5);

        // Should have angles (H1-C1-C2, H2-C1-C2, H1-C1-H2, H3-C2-C1, H4-C2-C1, H3-C2-H4)
        assert_eq!(topo.angles.len(), 6);

        // Should have proper dihedrals (H1-C1-C2-H3, H1-C1-C2-H4, H2-C1-C2-H3, H2-C1-C2-H4)
        assert_eq!(topo.proper_dihedrals.len(), 4);
    }

    /// Benzene ring (0..6) with a hydrogen on each carbon (6..12) and an
    /// ethyl-like tail on carbon 0 (12 - 13 - 14): rings, sp2 centres,
    /// branching and a chain, so every term family is non-empty.
    fn ring_fixture() -> (Vec<Bond>, Vec<String>) {
        let mut bonds: Vec<Bond> = (0..6).map(|c| Bond::new(c, (c + 1) % 6)).collect();
        bonds.extend((0..6).map(|c| Bond::new(c, c + 6)));
        bonds.push(Bond::new(0, 12));
        bonds.push(Bond::new(12, 13));
        bonds.push(Bond::new(13, 14));
        let mut elements: Vec<String> = vec!["C".to_string(); 6];
        elements.extend(vec!["H".to_string(); 6]);
        elements.extend(["C", "C", "H"].iter().map(|s| s.to_string()));
        (bonds, elements)
    }

    /// Regression for debt 4512: the generated term lists must not depend on
    /// the hash seed of the `HashMap`/`HashSet` they were collected through.
    /// Each `Topology::new` call gets fresh std hash seeds, so repeating the
    /// build in one process exposes any hash-order dependence.
    #[test]
    fn test_term_order_is_stable_across_builds() {
        let (bonds, elements) = ring_fixture();
        let reference = Topology::new(bonds.clone(), &elements);
        assert!(!reference.angles.is_empty());
        assert!(!reference.proper_dihedrals.is_empty());
        assert!(!reference.improper_dihedrals.is_empty());

        for _ in 0..16 {
            let topo = Topology::new(bonds.clone(), &elements);
            assert_eq!(topo.angles, reference.angles, "angle order changed");
            assert_eq!(
                topo.proper_dihedrals, reference.proper_dihedrals,
                "proper dihedral order changed"
            );
            assert_eq!(
                topo.improper_dihedrals, reference.improper_dihedrals,
                "improper dihedral order changed"
            );
        }
    }

    /// The generators sort their output by atom indices, so the order is
    /// defined by the atoms and not by how the adjacency map happens to iterate.
    #[test]
    fn test_generated_terms_are_sorted_by_atom_indices() {
        let (bonds, elements) = ring_fixture();
        let topo = Topology::new(bonds, &elements);

        let angle_keys: Vec<(usize, usize, usize)> =
            topo.angles.iter().map(|a| (a.i, a.j, a.k)).collect();
        assert!(
            angle_keys.windows(2).all(|w| w[0] < w[1]),
            "angles unsorted"
        );

        let proper_keys: Vec<(usize, usize, usize, usize)> = topo
            .proper_dihedrals
            .iter()
            .map(|d| (d.i, d.j, d.k, d.l))
            .collect();
        assert!(
            proper_keys.windows(2).all(|w| w[0] < w[1]),
            "proper dihedrals unsorted"
        );

        let improper_keys: Vec<(usize, usize, usize, usize)> = topo
            .improper_dihedrals
            .iter()
            .map(|d| (d.i, d.j, d.k, d.l))
            .collect();
        assert!(
            improper_keys.windows(2).all(|w| w[0] < w[1]),
            "improper dihedrals unsorted"
        );
    }
}
