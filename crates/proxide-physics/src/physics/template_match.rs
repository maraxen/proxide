//! Residue-to-template matching, as OpenMM does it.
//!
//! A residue atom takes the template atom it maps to in a graph match: same element, same
//! number of bonds, same external-bond count, and the same bonds between matched atoms. The
//! name of the atom does not decide this. Interchangeable atoms (the two ARG NH2 hydrogens,
//! ring atoms, methyls) then get the template index OpenMM gives them, whatever order the
//! file lists them in. The template index feeds the improper ordering, so this matters.
//!
//! The port follows `matchResidueToTemplate` and `_findAtomMatches` in OpenMM 8.6.1
//! (`openmm/app/internal/compiled.pyx`). The first complete match in OpenMM's search order
//! is the one kept, so the search order, the candidate order and the bond order below copy
//! OpenMM's. Template bonds keep their XML insertion order, which is what OpenMM stores.
//!
//! Scope: only the template index is taken from the match. Atom types, charges and every
//! other parameter stay name-based, as before.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use proxide_core::forcefield::{ForceField, ResidueTemplate, Topology};
use proxide_core::processing::residues::{ProcessedStructure, ResidueInfo};

/// Bound on candidate checks per residue match. OpenMM's search has no bound. A residue that
/// needs more checks than this is reported like one that does not match.
pub const MAX_SEARCH_STEPS: usize = 100_000;

/// One graph to match: a residue, or a template. Elements are upper case. `bonds[i]` holds
/// the neighbours of atom `i` in OpenMM's order (ascending for a residue, XML insertion order
/// for a template). `external[i]` counts the bonds of atom `i` that leave the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    pub elements: Vec<String>,
    pub bonds: Vec<Vec<usize>>,
    pub external: Vec<usize>,
}

/// Why a residue did not match a template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateMatchError {
    /// The residue's elements, bond counts or external bonds do not fit the template.
    NoMatch,
    /// The search needed more than [`MAX_SEARCH_STEPS`] checks.
    StepLimit,
    /// The template names an atom that is missing, or has an atom type with no element.
    InvalidTemplate(String),
}

/// A residue matched to a template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidueMatch {
    /// For each residue atom, in residue order: its template atom index. `None` for an atom
    /// the match leaves out. That happens only with `heavy_only`, for hydrogens.
    pub indices: Vec<Option<usize>>,
    /// True when the template has hydrogens that the residue lacks. Then only the heavy atoms
    /// were matched, and the hydrogens that are present keep their name-based index.
    pub heavy_only: bool,
}

/// Build the graph of one residue, from the whole-system adjacency. Solvent is left out, since
/// bond inference can bond a water oxygen to a protein atom. Neighbours outside the residue
/// count as external bonds.
pub fn residue_graph(
    processed: &ProcessedStructure,
    topology: &Topology,
    res: &ResidueInfo,
    is_solvent: &[bool],
) -> Graph {
    let n = res.num_atoms;
    let range = res.start_atom..res.start_atom + n;
    let mut bonds = vec![Vec::new(); n];
    let mut external = vec![0usize; n];
    let mut elements = Vec::with_capacity(n);
    for (k, global) in range.clone().enumerate() {
        elements.push(processed.raw_atoms.elements[global].to_ascii_uppercase());
        let mut neighbours: Vec<usize> = topology
            .adjacency
            .get(&global)
            .map(|v| v.iter().copied().filter(|&x| !is_solvent[x]).collect())
            .unwrap_or_default();
        neighbours.sort_unstable();
        neighbours.dedup();
        for x in neighbours {
            if range.contains(&x) {
                bonds[k].push(x - res.start_atom);
            } else {
                external[k] += 1;
            }
        }
    }
    Graph {
        elements,
        bonds,
        external,
    }
}

/// Build the graph of a template. Bonds are added in XML order, to both atoms, as OpenMM's
/// `addBond` does. Each atom's element comes from its atom type.
pub fn template_graph(
    template: &ResidueTemplate,
    ff: &ForceField,
) -> Result<Graph, TemplateMatchError> {
    let n = template.atoms.len();
    let index: HashMap<&str, usize> = template
        .atoms
        .iter()
        .enumerate()
        .map(|(j, a)| (a.name.as_str(), j))
        .collect();
    let mut elements = Vec::with_capacity(n);
    for atom in &template.atoms {
        let Some(at) = ff.get_atom_type(&atom.atom_type) else {
            return Err(TemplateMatchError::InvalidTemplate(format!(
                "{}:{} has unknown atom type {}",
                template.name, atom.name, atom.atom_type
            )));
        };
        elements.push(at.element.to_ascii_uppercase());
    }
    let lookup = |name: &str| {
        index.get(name).copied().ok_or_else(|| {
            TemplateMatchError::InvalidTemplate(format!("{} has no atom {}", template.name, name))
        })
    };
    let mut bonds = vec![Vec::new(); n];
    for (a, b) in &template.bonds {
        let (ia, ib) = (lookup(a)?, lookup(b)?);
        bonds[ia].push(ib);
        bonds[ib].push(ia);
    }
    let mut external = vec![0usize; n];
    for name in &template.external_bonds {
        external[lookup(name)?] += 1;
    }
    Ok(Graph {
        elements,
        bonds,
        external,
    })
}

/// The subgraph without hydrogens, and the original index of each kept atom.
fn heavy_subgraph(g: &Graph) -> (Graph, Vec<usize>) {
    let keep: Vec<usize> = (0..g.elements.len())
        .filter(|&i| g.elements[i] != "H")
        .collect();
    let mut pos = vec![usize::MAX; g.elements.len()];
    for (s, &o) in keep.iter().enumerate() {
        pos[o] = s;
    }
    let bonds = keep
        .iter()
        .map(|&o| {
            g.bonds[o]
                .iter()
                .filter(|&&b| pos[b] != usize::MAX)
                .map(|&b| pos[b])
                .collect()
        })
        .collect();
    let sub = Graph {
        elements: keep.iter().map(|&o| g.elements[o].clone()).collect(),
        bonds,
        external: keep.iter().map(|&o| g.external[o]).collect(),
    };
    (sub, keep)
}

fn hydrogen_count(g: &Graph) -> usize {
    g.elements.iter().filter(|e| *e == "H").count()
}

/// Match two graphs. Returns, for each residue atom, the template atom index. `ignore_external`
/// drops the external-bond counts from the comparison, as OpenMM's `ignoreExternalBonds` does.
fn match_graphs(
    residue: &Graph,
    template: &Graph,
    ignore_external: bool,
    max_steps: usize,
) -> Result<Vec<usize>, TemplateMatchError> {
    let n = residue.elements.len();
    if n != template.elements.len() {
        return Err(TemplateMatchError::NoMatch);
    }
    let ext_r = |i: usize| {
        if ignore_external {
            0
        } else {
            residue.external[i]
        }
    };
    let ext_t = |j: usize| {
        if ignore_external {
            0
        } else {
            template.external[j]
        }
    };

    // Same multiset of (element, bond count, external bonds) on both sides.
    let mut type_count: HashMap<(&str, usize, usize), i64> = HashMap::new();
    for i in 0..n {
        *type_count
            .entry((
                residue.elements[i].as_str(),
                residue.bonds[i].len(),
                ext_r(i),
            ))
            .or_insert(0) += 1;
    }
    for j in 0..n {
        *type_count
            .entry((
                template.elements[j].as_str(),
                template.bonds[j].len(),
                ext_t(j),
            ))
            .or_insert(0) -= 1;
    }
    if type_count.values().any(|&c| c != 0) {
        return Err(TemplateMatchError::NoMatch);
    }

    // Candidate template atoms for each residue atom, in template order.
    let candidates: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| {
                    template.elements[j] == residue.elements[i]
                        && template.bonds[j].len() == residue.bonds[i].len()
                        && ext_t(j) == ext_r(i)
                })
                .collect()
        })
        .collect();

    // Search order: the atom with the fewest candidates first (lowest index on a tie). After
    // that, the bonded atom with the fewest candidates, by (count, index).
    let mut to_order = vec![true; n];
    let mut remaining = n;
    let mut in_heap = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    while remaining > 0 {
        let next = if let Some(Reverse((_, i))) = heap.pop() {
            in_heap[i] = false;
            i
        } else {
            (0..n)
                .filter(|&i| to_order[i])
                .min_by_key(|&i| (candidates[i].len(), i))
                .expect("remaining > 0")
        };
        order.push(next);
        to_order[next] = false;
        remaining -= 1;
        for &i in &residue.bonds[next] {
            if to_order[i] && !in_heap[i] {
                in_heap[i] = true;
                heap.push(Reverse((candidates[i].len(), i)));
            }
        }
    }
    let mut inverse = vec![0usize; n];
    for (k, &i) in order.iter().enumerate() {
        inverse[i] = k;
    }
    let bonds_in_order: Vec<Vec<usize>> = order
        .iter()
        .map(|&i| residue.bonds[i].iter().map(|&b| inverse[b]).collect())
        .collect();
    let member: Vec<Vec<bool>> = order
        .iter()
        .map(|&i| {
            let mut m = vec![false; n];
            for &j in &candidates[i] {
                m[j] = true;
            }
            m
        })
        .collect();
    let cands_in_order: Vec<Vec<usize>> = order.iter().map(|&i| candidates[i].clone()).collect();

    let mut search = Search {
        tbonds: &template.bonds,
        bonds: &bonds_in_order,
        cands: &cands_in_order,
        member: &member,
        matches: vec![0; n],
        has_match: vec![false; n],
        steps: 0,
        max_steps,
    };
    match search.dfs(0) {
        Ok(true) => Ok((0..n).map(|i| search.matches[inverse[i]]).collect()),
        Ok(false) => Err(TemplateMatchError::NoMatch),
        Err(()) => Err(TemplateMatchError::StepLimit),
    }
}

/// Depth-first search over the residue atoms in search order. Mirrors `_findAtomMatches`.
struct Search<'a> {
    tbonds: &'a [Vec<usize>],
    bonds: &'a [Vec<usize>],
    cands: &'a [Vec<usize>],
    member: &'a [Vec<bool>],
    matches: Vec<usize>,
    has_match: Vec<bool>,
    steps: usize,
    max_steps: usize,
}

impl Search<'_> {
    /// `Err(())` when the step bound is hit.
    fn dfs(&mut self, pos: usize) -> Result<bool, ()> {
        let n = self.bonds.len();
        if pos == n {
            return Ok(true);
        }
        // Candidates: the template neighbours of the first already-matched bonded atom,
        // otherwise the candidate list of this atom. Both are taken from the template, so the
        // copies of the references below do not borrow `self`.
        let tbonds: &[Vec<usize>] = self.tbonds;
        let cands: &[Vec<usize>] = self.cands;
        let list: &[usize] = self.bonds[pos]
            .iter()
            .find(|&&b| b < pos)
            .map_or(&cands[pos], |&b| &tbonds[self.matches[b]]);
        for &i in list {
            self.steps += 1;
            if self.steps > self.max_steps {
                return Err(());
            }
            if self.has_match[i] || !self.member[pos][i] {
                continue;
            }
            let consistent = self.bonds[pos]
                .iter()
                .all(|&b| b > pos || tbonds[i].contains(&self.matches[b]));
            if !consistent {
                continue;
            }
            self.matches[pos] = i;
            self.has_match[i] = true;
            if self.dfs(pos + 1)? {
                return Ok(true);
            }
            self.has_match[i] = false;
        }
        Ok(false)
    }
}

/// Match a residue to its template the way OpenMM does, and return the template index of
/// each residue atom.
///
/// The full residue is matched first, with external bonds counted. If that fails, it is matched
/// again with the external-bond counts ignored. If the template has hydrogens that the residue
/// lacks, the heavy atoms are matched on their own, with and without external bonds. Any
/// failure, or a search over [`MAX_SEARCH_STEPS`], is an error. The caller then reports the
/// residue.
pub fn match_residue(
    processed: &ProcessedStructure,
    topology: &Topology,
    res: &ResidueInfo,
    template: &ResidueTemplate,
    ff: &ForceField,
    is_solvent: &[bool],
) -> Result<ResidueMatch, TemplateMatchError> {
    let residue = residue_graph(processed, topology, res, is_solvent);
    let tpl = template_graph(template, ff)?;
    let full = |ignore: bool| -> Result<Vec<Option<usize>>, TemplateMatchError> {
        match_graphs(&residue, &tpl, ignore, MAX_SEARCH_STEPS)
            .map(|m| m.into_iter().map(Some).collect())
    };
    let mut last_err = match full(false) {
        Ok(indices) => {
            return Ok(ResidueMatch {
                indices,
                heavy_only: false,
            })
        }
        Err(e) => e,
    };
    if let Ok(indices) = full(true) {
        return Ok(ResidueMatch {
            indices,
            heavy_only: false,
        });
    }
    if hydrogen_count(&residue) < hydrogen_count(&tpl) {
        let (res_heavy, res_keep) = heavy_subgraph(&residue);
        let (tpl_heavy, tpl_keep) = heavy_subgraph(&tpl);
        for ignore in [false, true] {
            match match_graphs(&res_heavy, &tpl_heavy, ignore, MAX_SEARCH_STEPS) {
                Ok(m) => {
                    let mut indices = vec![None; residue.elements.len()];
                    for (s, &o) in res_keep.iter().enumerate() {
                        indices[o] = Some(tpl_keep[m[s]]);
                    }
                    return Ok(ResidueMatch {
                        indices,
                        heavy_only: true,
                    });
                }
                Err(e) => last_err = e,
            }
        }
    }
    Err(last_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(elements: &[&str], edges: &[(usize, usize)], external: &[usize]) -> Graph {
        let mut bonds = vec![Vec::new(); elements.len()];
        for &(a, b) in edges {
            bonds[a].push(b);
            bonds[b].push(a);
        }
        Graph {
            elements: elements.iter().map(|e| e.to_string()).collect(),
            bonds,
            external: external.to_vec(),
        }
    }

    /// A check that the returned mapping is an isomorphism on the matched bonds.
    fn assert_isomorphism(res: &Graph, tpl: &Graph, m: &[usize]) {
        for i in 0..m.len() {
            assert_eq!(res.elements[i], tpl.elements[m[i]]);
            for &b in &res.bonds[i] {
                assert!(tpl.bonds[m[i]].contains(&m[b]), "bond {i}-{b} not kept");
            }
        }
        let mut seen = m.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), m.len(), "mapping is not one-to-one");
    }

    #[test]
    fn identity_order_maps_to_identity() {
        // C0-C1, C1-C2 chain with the same listing order
        let res = graph(&["C", "C", "C"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        let tpl = graph(&["C", "C", "C"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        let m = match_graphs(&res, &tpl, false, 1000).unwrap();
        assert_eq!(m, vec![0, 1, 2]);
    }

    #[test]
    fn interchangeable_atoms_follow_the_graph_not_the_listing() {
        // A central C bonded to two H and one C. Residue lists the two H in reverse order.
        // Template: H0, H1 on the centre (index 3), C2 on the centre.
        let tpl = graph(
            &["H", "H", "C", "C"],
            &[(0, 3), (1, 3), (2, 3)],
            &[0, 0, 0, 0],
        );
        let res = graph(
            &["C", "H", "H", "C"],
            &[(0, 1), (0, 2), (0, 3)],
            &[0, 0, 0, 0],
        );
        let m = match_graphs(&res, &tpl, false, 1000).unwrap();
        assert_isomorphism(&res, &tpl, &m);
    }

    #[test]
    fn element_mismatch_is_no_match() {
        let res = graph(&["C", "O"], &[(0, 1)], &[0, 0]);
        let tpl = graph(&["C", "N"], &[(0, 1)], &[0, 0]);
        assert_eq!(
            match_graphs(&res, &tpl, false, 1000),
            Err(TemplateMatchError::NoMatch)
        );
    }

    #[test]
    fn extra_bond_in_residue_is_no_match() {
        // Residue has a ring bond (0-2) that the template chain lacks.
        let res = graph(&["C", "C", "C"], &[(0, 1), (1, 2), (0, 2)], &[0, 0, 0]);
        let tpl = graph(&["C", "C", "C"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        assert_eq!(
            match_graphs(&res, &tpl, false, 1000),
            Err(TemplateMatchError::NoMatch)
        );
    }

    #[test]
    fn external_bond_counts_are_compared_unless_ignored() {
        let res = graph(&["C", "C"], &[(0, 1)], &[1, 0]);
        let tpl = graph(&["C", "C"], &[(0, 1)], &[0, 0]);
        assert_eq!(
            match_graphs(&res, &tpl, false, 1000),
            Err(TemplateMatchError::NoMatch)
        );
        assert!(match_graphs(&res, &tpl, true, 1000).is_ok());
    }

    #[test]
    fn step_bound_is_reported_as_step_limit() {
        // Many interchangeable carbons with no bonds: every permutation is a candidate.
        let n = 8;
        let elements = vec!["C"; n];
        let res = graph(&elements, &[], &vec![0; n]);
        let tpl = graph(&elements, &[], &vec![0; n]);
        assert_eq!(
            match_graphs(&res, &tpl, false, 5),
            Err(TemplateMatchError::StepLimit)
        );
    }

    #[test]
    fn heavy_subgraph_drops_hydrogens_and_their_bonds() {
        let g = graph(
            &["C", "H", "C", "O"],
            &[(0, 1), (0, 2), (2, 3)],
            &[0, 0, 0, 0],
        );
        let (sub, keep) = heavy_subgraph(&g);
        assert_eq!(keep, vec![0, 2, 3]);
        assert_eq!(sub.elements, vec!["C", "C", "O"]);
        assert_eq!(sub.bonds, vec![vec![1], vec![0, 2], vec![1]]);
    }
}
