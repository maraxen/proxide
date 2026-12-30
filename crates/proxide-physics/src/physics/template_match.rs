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
//! Where this differs from OpenMM, the residue is reported rather than matched silently:
//! - a residue with a retry that ignores external bonds is matched only when it has no more
//!   external bonds than its template on any atom (a chain gap or an open end); such a match
//!   is reported with its reason, and its graph index is kept;
//! - a residue with fewer hydrogens than its template is matched on its heavy atoms, and each
//!   present hydrogen must have exactly one bond, to a heavy atom with a free template hydrogen
//!   slot, and to the heavy atom its template hydrogen of the same name is bonded to;
//! - the search is bounded by [`MAX_SEARCH_STEPS`].
//!
//! Scope: only the template index is taken from the match. Atom types, charges and every
//! other parameter stay name-based, as before.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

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
    /// Atom names, for the hydrogen checks and the reasons. An empty name means unnamed: such an
    /// atom takes no part in name comparisons.
    pub names: Vec<String>,
    pub bonds: Vec<Vec<usize>>,
    pub external: Vec<usize>,
}

/// Why a residue did not match a template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateMatchError {
    /// The residue's elements, bond counts, external bonds or bond graph do not fit the template.
    /// The detail says which.
    NoMatch(String),
    /// The search needed more than [`MAX_SEARCH_STEPS`] checks.
    StepLimit,
    /// A present hydrogen does not have exactly one bond, to the heavy atom its template gives it
    /// by name, with a free template hydrogen slot. Only checked on the heavy-atom-only path.
    HydrogenBonds(String),
    /// The template is faulty: a bond or external bond names an atom it does not have, or an
    /// atom has an unknown type. This is a force-field error, not a residue mismatch.
    InvalidTemplate(String),
    /// A template atom has a type with no element, such as a virtual site (the M atom of a
    /// four-point water). The residue is reported and keeps its name-based indices. Not an error.
    NoElement(String),
}

impl TemplateMatchError {
    /// The reason recorded for a residue that is reported instead of matched.
    pub fn reason(&self) -> String {
        match self {
            Self::NoMatch(detail) => format!("no graph match: {detail}"),
            Self::StepLimit => format!("search exceeded {MAX_SEARCH_STEPS} steps"),
            Self::HydrogenBonds(detail) => format!("hydrogen bonds: {detail}"),
            Self::InvalidTemplate(detail) => format!("invalid template: {detail}"),
            Self::NoElement(detail) => format!("template atom without an element: {detail}"),
        }
    }
}

impl fmt::Display for TemplateMatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason())
    }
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
    /// True when the match ignored external bonds: the residue has fewer of them than its
    /// template on some atoms (a chain gap or an open end), and no atom has more.
    pub external_ignored: bool,
}

/// The graph of a residue, from atom elements and the whole-system adjacency. `start` and `n`
/// give the residue's atom range. Neighbours in `is_solvent` are dropped, since bond inference
/// can bond a water oxygen to a protein atom. Neighbours outside the range count as external.
pub fn graph_from_adjacency(
    elements: &[String],
    names: &[String],
    adjacency: &HashMap<usize, Vec<usize>>,
    start: usize,
    n: usize,
    is_solvent: &[bool],
) -> Graph {
    let range = start..start + n;
    let mut bonds = vec![Vec::new(); n];
    let mut external = vec![0usize; n];
    let mut out_elements = Vec::with_capacity(n);
    let mut out_names = Vec::with_capacity(n);
    for (k, global) in range.clone().enumerate() {
        out_elements.push(elements[global].to_ascii_uppercase());
        out_names.push(names[global].clone());
        let mut neighbours: Vec<usize> = adjacency
            .get(&global)
            .map(|v| v.iter().copied().filter(|&x| !is_solvent[x]).collect())
            .unwrap_or_default();
        neighbours.sort_unstable();
        neighbours.dedup();
        for x in neighbours {
            if range.contains(&x) {
                bonds[k].push(x - start);
            } else {
                external[k] += 1;
            }
        }
    }
    Graph {
        elements: out_elements,
        names: out_names,
        bonds,
        external,
    }
}

/// Build the graph of one residue from the parsed structure and its topology.
pub fn residue_graph(
    processed: &ProcessedStructure,
    topology: &Topology,
    res: &ResidueInfo,
    is_solvent: &[bool],
) -> Graph {
    graph_from_adjacency(
        &processed.raw_atoms.elements,
        &processed.raw_atoms.atom_names,
        &topology.adjacency,
        res.start_atom,
        res.num_atoms,
        is_solvent,
    )
}

/// Build a template graph from its atoms (name, element), bonds and external-bond atom names.
/// Bonds are added in XML order, to both atoms, as OpenMM's `addBond` does.
pub fn template_graph_from(
    template_name: &str,
    atoms: &[(&str, &str)],
    bonds: &[(&str, &str)],
    external_bonds: &[&str],
) -> Result<Graph, TemplateMatchError> {
    let n = atoms.len();
    let index: HashMap<&str, usize> = atoms
        .iter()
        .enumerate()
        .map(|(j, (name, _))| (*name, j))
        .collect();
    let lookup = |name: &str| {
        index.get(name).copied().ok_or_else(|| {
            TemplateMatchError::InvalidTemplate(format!("{template_name} has no atom {name}"))
        })
    };
    let mut graph_bonds = vec![Vec::new(); n];
    for (a, b) in bonds {
        let (ia, ib) = (lookup(a)?, lookup(b)?);
        graph_bonds[ia].push(ib);
        graph_bonds[ib].push(ia);
    }
    let mut external = vec![0usize; n];
    for name in external_bonds {
        external[lookup(name)?] += 1;
    }
    let mut elements = Vec::with_capacity(n);
    for (name, element) in atoms {
        if element.is_empty() {
            return Err(TemplateMatchError::NoElement(format!(
                "{template_name}:{name}"
            )));
        }
        elements.push(element.to_ascii_uppercase());
    }
    Ok(Graph {
        elements,
        names: atoms.iter().map(|(name, _)| name.to_string()).collect(),
        bonds: graph_bonds,
        external,
    })
}

/// Build the graph of a template from the force field, which gives each atom type's element.
pub fn template_graph(
    template: &ResidueTemplate,
    ff: &ForceField,
) -> Result<Graph, TemplateMatchError> {
    let mut atoms: Vec<(&str, String)> = Vec::with_capacity(template.atoms.len());
    for atom in &template.atoms {
        let element = match ff.get_atom_type(&atom.atom_type) {
            Some(at) => at.element.clone(),
            None => {
                return Err(TemplateMatchError::InvalidTemplate(format!(
                    "{}:{} has unknown atom type {}",
                    template.name, atom.name, atom.atom_type
                )))
            }
        };
        atoms.push((atom.name.as_str(), element));
    }
    let atom_refs: Vec<(&str, &str)> = atoms.iter().map(|(n, e)| (*n, e.as_str())).collect();
    let bonds: Vec<(&str, &str)> = template
        .bonds
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let external: Vec<&str> = template.external_bonds.iter().map(String::as_str).collect();
    template_graph_from(&template.name, &atom_refs, &bonds, &external)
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
        names: keep.iter().map(|&o| g.names[o].clone()).collect(),
        bonds,
        external: keep.iter().map(|&o| g.external[o]).collect(),
    };
    (sub, keep)
}

fn hydrogen_count(g: &Graph) -> usize {
    g.elements.iter().filter(|e| *e == "H").count()
}

/// Element multiset of a graph.
fn element_counts(g: &Graph) -> HashMap<&str, i64> {
    let mut c: HashMap<&str, i64> = HashMap::new();
    for e in &g.elements {
        *c.entry(e.as_str()).or_insert(0) += 1;
    }
    c
}

/// Multiset of (element, bond count) over the atoms of a graph.
fn bond_pairs(g: &Graph) -> HashMap<(&str, usize), i64> {
    let mut c: HashMap<(&str, usize), i64> = HashMap::new();
    for i in 0..g.elements.len() {
        *c.entry((g.elements[i].as_str(), g.bonds[i].len()))
            .or_insert(0) += 1;
    }
    c
}

/// The reason two graphs of equal size differ in their counts. Called only when they differ.
fn count_mismatch(residue: &Graph, template: &Graph) -> TemplateMatchError {
    if element_counts(residue) != element_counts(template) {
        return TemplateMatchError::NoMatch("element counts differ from the template".into());
    }
    if bond_pairs(residue) != bond_pairs(template) {
        let half = |g: &Graph| g.bonds.iter().map(Vec::len).sum::<usize>() / 2;
        return TemplateMatchError::NoMatch(format!(
            "an atom has a different number of bonds than its template atom \
             (residue has {} bonds, template has {})",
            half(residue),
            half(template)
        ));
    }
    TemplateMatchError::NoMatch(
        "an atom has a different number of external bonds than its template atom".into(),
    )
}

/// Rank each key among the distinct keys (sorted), so equal keys get equal labels.
fn relabel<K: Ord + Clone>(keys: &[K]) -> Vec<usize> {
    let mut sorted = keys.to_vec();
    sorted.sort();
    sorted.dedup();
    keys.iter()
        .map(|k| {
            sorted
                .binary_search(k)
                .expect("every key is in the sorted list")
        })
        .collect()
}

/// Number of distinct colours.
fn colour_count(colour: &[usize]) -> usize {
    let mut c = colour.to_vec();
    c.sort_unstable();
    c.dedup();
    c.len()
}

/// Colour refinement over the whole template graph. The start colour is the element and the
/// external-bond count. Each round, an atom's colour becomes its colour with the sorted colours of
/// its neighbours, until the number of colours stops growing. Atoms with equal final colour are
/// interchangeable in the template, so a hydrogen moved between them is not a different template.
pub fn symmetry_classes(g: &Graph) -> Vec<usize> {
    let n = g.elements.len();
    let start: Vec<(String, usize)> = (0..n)
        .map(|i| (g.elements[i].clone(), g.external[i]))
        .collect();
    let mut colour = relabel(&start);
    let mut count = colour_count(&colour);
    loop {
        let keys: Vec<(usize, Vec<usize>)> = (0..n)
            .map(|i| {
                let mut neighbours: Vec<usize> = g.bonds[i].iter().map(|&j| colour[j]).collect();
                neighbours.sort_unstable();
                (colour[i], neighbours)
            })
            .collect();
        let next = relabel(&keys);
        let next_count = colour_count(&next);
        if next_count == count {
            return colour;
        }
        colour = next;
        count = next_count;
    }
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
        return Err(TemplateMatchError::NoMatch(format!(
            "{} residue atoms, {} template atoms",
            n,
            template.elements.len()
        )));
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
        return Err(count_mismatch(residue, template));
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
        Ok(false) => Err(TemplateMatchError::NoMatch(
            "no assignment keeps every bond between matched atoms".into(),
        )),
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

/// True when every matched residue atom has no more external bonds than its template atom. A
/// retry that ignores external bonds is allowed only then: a residue with extra external bonds
/// is not a chain gap, and OpenMM would not match it.
fn external_retry_allowed(residue: &Graph, template: &Graph, indices: &[usize]) -> bool {
    indices
        .iter()
        .enumerate()
        .all(|(i, &j)| residue.external[i] <= template.external[j])
}

/// Match a residue graph to a template graph: the strict match first, then, if that fails, a
/// match that ignores external bonds (allowed only as `external_retry_allowed` says).
fn match_full(residue: &Graph, tpl: &Graph) -> Result<(Vec<usize>, bool), TemplateMatchError> {
    if let Ok(m) = match_graphs(residue, tpl, false, MAX_SEARCH_STEPS) {
        return Ok((m, false));
    }
    // Ignoring external bonds only relaxes the comparison. If the retry fails too, the fault is
    // not an external bond, and its reason is the one to report.
    match match_graphs(residue, tpl, true, MAX_SEARCH_STEPS) {
        Ok(m) if external_retry_allowed(residue, tpl, &m) => Ok((m, true)),
        Ok(_) => Err(TemplateMatchError::NoMatch(
            "an atom has more external bonds than its template atom".into(),
        )),
        Err(e) => Err(e),
    }
}

/// A name for messages. Unnamed atoms (tests) are shown by index.
fn label(g: &Graph, i: usize) -> String {
    if g.names[i].is_empty() {
        format!("atom {i}")
    } else {
        g.names[i].clone()
    }
}

/// The template parent of the template hydrogen with this name, if the template has one.
fn template_parent_of_hydrogen(tpl: &Graph, name: &str) -> Option<usize> {
    if name.is_empty() {
        return None;
    }
    let j = (0..tpl.names.len()).find(|&j| tpl.names[j] == name && tpl.elements[j] == "H")?;
    tpl.bonds[j].first().copied()
}

/// Check the hydrogens of a heavy-atom-only match. Each present hydrogen must have exactly one
/// bond, to a heavy atom, and that atom must have a template hydrogen it can take.
///
/// A hydrogen whose name is a template hydrogen's name must be bonded to the heavy atom that the
/// template bonds that hydrogen to. The two heavy atoms are compared by name, so interchangeable
/// atoms (methyls, ring atoms, the ARG NH1/NH2 pair) are not reported when the graph has
/// matched them the other way round. A hydrogen whose name the template does not have is not a
/// failure. `indices` gives the template index of every heavy residue atom.
fn check_hydrogen_bonds(
    residue: &Graph,
    tpl: &Graph,
    indices: &[Option<usize>],
) -> Result<(), TemplateMatchError> {
    let mut classes: Option<Vec<usize>> = None;
    // Free template hydrogen slots on each template heavy atom.
    let mut free = vec![0usize; tpl.elements.len()];
    for (t, element) in tpl.elements.iter().enumerate() {
        if element == "H" {
            for &p in &tpl.bonds[t] {
                free[p] += 1;
            }
        }
    }
    for (h, element) in residue.elements.iter().enumerate() {
        if element != "H" {
            continue;
        }
        let hname = label(residue, h);
        let bonds = &residue.bonds[h];
        if bonds.len() != 1 || residue.external[h] != 0 {
            return Err(TemplateMatchError::HydrogenBonds(format!(
                "hydrogen {hname} has {} bonds and {} external bonds, expected one bond",
                bonds.len(),
                residue.external[h]
            )));
        }
        let parent = bonds[0];
        let pname = label(residue, parent);
        if residue.elements[parent] == "H" {
            return Err(TemplateMatchError::HydrogenBonds(format!(
                "hydrogen {hname} is bonded to hydrogen {pname}"
            )));
        }
        let Some(t) = indices[parent] else {
            return Err(TemplateMatchError::HydrogenBonds(format!(
                "hydrogen {hname} is bonded to {pname}, which has no template atom"
            )));
        };
        if let Some(tp) = template_parent_of_hydrogen(tpl, &residue.names[h]) {
            let parent_name = &residue.names[parent];
            let parent_named_in_template =
                !parent_name.is_empty() && tpl.names.iter().any(|n| n == parent_name);
            let mismatch = if parent_named_in_template {
                tpl.names[tp] != *parent_name
            } else {
                tp != t
            };
            // Only when the names disagree: the template's own symmetry decides whether the
            // hydrogen may sit on the matched atom instead of its named parent.
            if mismatch {
                let classes = classes.get_or_insert_with(|| symmetry_classes(tpl));
                if classes[tp] != classes[t] {
                    return Err(TemplateMatchError::HydrogenBonds(format!(
                        "hydrogen {hname} is bonded to {pname}, but its template bonds it to {}",
                        label(tpl, tp)
                    )));
                }
            }
        }
        if free[t] == 0 {
            return Err(TemplateMatchError::HydrogenBonds(format!(
                "hydrogen {hname} is bonded to {pname}, whose template atom has no free hydrogen"
            )));
        }
        free[t] -= 1;
    }
    Ok(())
}

/// Match a residue to its template the way OpenMM does, and return the template index of
/// each residue atom.
///
/// The full residue is matched first; if that fails, with external bonds ignored where the
/// residue has no more external bonds than its template. If the template has hydrogens that the
/// residue lacks, the heavy atoms are matched on their own and the hydrogens that are present
/// are checked. Errors are returned with their reason, so the caller can report it.
pub fn match_residue(
    processed: &ProcessedStructure,
    topology: &Topology,
    res: &ResidueInfo,
    template: &ResidueTemplate,
    ff: &ForceField,
    is_solvent: &[bool],
    cache: &mut TemplateGraphCache,
) -> Result<ResidueMatch, TemplateMatchError> {
    let residue = residue_graph(processed, topology, res, is_solvent);
    let tpl = cache
        .entry(template.name.clone())
        .or_insert_with(|| template_graph(template, ff));
    match &*tpl {
        Ok(g) => match_with_retries(&residue, g),
        Err(e) => Err(e.clone()),
    }
}

/// Template graphs by template name, built once for all the residues of a structure.
pub type TemplateGraphCache = HashMap<String, Result<Graph, TemplateMatchError>>;

/// True when the residue has fewer external bonds than its template on some atom, matched by
/// name: a chain gap or an open end.
fn chain_gap(residue: &Graph, tpl: &Graph) -> bool {
    residue.names.iter().enumerate().any(|(i, name)| {
        !name.is_empty()
            && tpl
                .names
                .iter()
                .position(|t| t == name)
                .is_some_and(|j| residue.external[i] < tpl.external[j])
    })
}

/// Add the chain gap to a reason that is a match failure, so that both faults are reported.
fn with_chain_gap(err: TemplateMatchError, gap: bool) -> TemplateMatchError {
    const NOTE: &str = "external bonds fewer than template (chain gap or open end)";
    if !gap {
        return err;
    }
    match err {
        TemplateMatchError::NoMatch(d) => TemplateMatchError::NoMatch(format!("{d}; also {NOTE}")),
        TemplateMatchError::HydrogenBonds(d) => {
            TemplateMatchError::HydrogenBonds(format!("{d}; also {NOTE}"))
        }
        other => other,
    }
}

/// The matching policy of [`match_residue`], on graphs. A residue with fewer hydrogens than its
/// template is matched on its heavy atoms only, and its own error is the reason. A residue with
/// as many hydrogens is matched in full.
pub fn match_with_retries(
    residue: &Graph,
    tpl: &Graph,
) -> Result<ResidueMatch, TemplateMatchError> {
    let gap = chain_gap(residue, tpl);
    let result = if hydrogen_count(residue) < hydrogen_count(tpl) {
        match_heavy_only(residue, tpl)
    } else {
        match_full(residue, tpl).map(|(m, external_ignored)| ResidueMatch {
            indices: m.into_iter().map(Some).collect(),
            heavy_only: false,
            external_ignored,
        })
    };
    result.map_err(|e| with_chain_gap(e, gap))
}

/// The heavy-atom-only match, with the hydrogens that are present checked.
fn match_heavy_only(residue: &Graph, tpl: &Graph) -> Result<ResidueMatch, TemplateMatchError> {
    let (res_heavy, res_keep) = heavy_subgraph(residue);
    let (tpl_heavy, tpl_keep) = heavy_subgraph(tpl);
    if res_heavy.elements.len() != tpl_heavy.elements.len() {
        return Err(TemplateMatchError::NoMatch(format!(
            "heavy atoms: {} residue atoms, {} template atoms",
            res_heavy.elements.len(),
            tpl_heavy.elements.len()
        )));
    }
    let (m, external_ignored) = match_full(&res_heavy, &tpl_heavy)?;
    let mut indices = vec![None; residue.elements.len()];
    for (s, &o) in res_keep.iter().enumerate() {
        indices[o] = Some(tpl_keep[m[s]]);
    }
    check_hydrogen_bonds(residue, tpl, &indices)?;
    Ok(ResidueMatch {
        indices,
        heavy_only: true,
        external_ignored,
    })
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
            names: vec![String::new(); elements.len()],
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
    fn template_bond_order_decides_which_interchangeable_atom_gets_which_index() {
        // Template C0-C1-C2 with the centre C1. Its bonds are listed as (1,2) then (0,1), so the
        // centre's neighbours are stored as [2, 0]. The residue ends 0 and 2 are interchangeable;
        // OpenMM takes the first template neighbour that fits, so residue 0 gets template 2.
        let tpl = graph(&["C", "C", "C"], &[(1, 2), (0, 1)], &[0, 0, 0]);
        let res = graph(&["C", "C", "C"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        assert_eq!(
            match_graphs(&res, &tpl, false, 1000).unwrap(),
            vec![2, 1, 0]
        );
    }

    #[test]
    fn search_root_is_the_atom_with_fewest_candidates() {
        // Residue atom 2 is the centre (one candidate); atoms 0 and 1 are ends (two candidates).
        // The search starts at atom 2, so the ends follow its template neighbours [0, 2].
        let tpl = graph(&["C", "C", "C"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        let res = graph(&["C", "C", "C"], &[(0, 2), (1, 2)], &[0, 0, 0]);
        assert_eq!(
            match_graphs(&res, &tpl, false, 1000).unwrap(),
            vec![0, 2, 1]
        );
    }

    #[test]
    fn element_mismatch_is_no_match() {
        let res = graph(&["C", "O"], &[(0, 1)], &[0, 0]);
        let tpl = graph(&["C", "N"], &[(0, 1)], &[0, 0]);
        assert!(matches!(
            match_graphs(&res, &tpl, false, 1000),
            Err(TemplateMatchError::NoMatch(_))
        ));
    }

    #[test]
    fn extra_bond_in_residue_is_no_match() {
        // Residue has a ring bond (0-2) that the template chain lacks.
        let res = graph(&["C", "C", "C"], &[(0, 1), (1, 2), (0, 2)], &[0, 0, 0]);
        let tpl = graph(&["C", "C", "C"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        assert!(matches!(
            match_graphs(&res, &tpl, false, 1000),
            Err(TemplateMatchError::NoMatch(_))
        ));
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
    fn external_bonds_fewer_than_template_are_matched_and_flagged() {
        // A chain gap: the residue lost the external bond its template atom 0 expects.
        let res = graph(&["C", "C"], &[(0, 1)], &[0, 0]);
        let tpl = graph(&["C", "C"], &[(0, 1)], &[1, 0]);
        let m = match_with_retries(&res, &tpl).unwrap();
        assert!(m.external_ignored);
        assert!(!m.heavy_only);
        assert_eq!(m.indices, vec![Some(0), Some(1)]);
    }

    #[test]
    fn external_bonds_more_than_template_are_not_matched() {
        // The residue has an external bond on atom 0 that its template atom does not have. Ignoring
        // external bonds would match, but OpenMM would refuse this residue, so it must not match.
        let res = graph(&["C", "C"], &[(0, 1)], &[1, 0]);
        let tpl = graph(&["C", "C"], &[(0, 1)], &[0, 0]);
        let err = match_with_retries(&res, &tpl).unwrap_err();
        assert!(matches!(err, TemplateMatchError::NoMatch(ref d) if d.contains("external")));
    }

    #[test]
    fn exact_external_bonds_match_without_the_retry() {
        let res = graph(&["C", "C"], &[(0, 1)], &[1, 0]);
        let tpl = graph(&["C", "C"], &[(0, 1)], &[1, 0]);
        let m = match_with_retries(&res, &tpl).unwrap();
        assert!(!m.external_ignored);
    }

    #[test]
    fn heavy_only_match_with_one_bond_per_hydrogen_is_accepted() {
        // Template: C0-C1, H2 on C0, H3 on C1. The residue lacks H3.
        let tpl = graph(
            &["C", "C", "H", "H"],
            &[(0, 1), (0, 2), (1, 3)],
            &[0, 0, 0, 0],
        );
        let res = graph(&["C", "C", "H"], &[(0, 1), (0, 2)], &[0, 0, 0]);
        let m = match_with_retries(&res, &tpl).unwrap();
        assert!(m.heavy_only);
        // Heavy atoms are matched; the hydrogen keeps its name-based index (None here).
        assert_eq!(m.indices, vec![Some(0), Some(1), None]);
    }

    #[test]
    fn heavy_only_hydrogen_with_a_second_bond_is_reported() {
        // The LEU43 case: the present hydrogen is bonded to both heavy atoms, not only its parent.
        let tpl = graph(
            &["C", "C", "H", "H"],
            &[(0, 1), (0, 2), (1, 3)],
            &[0, 0, 0, 0],
        );
        let res = graph(&["C", "C", "H"], &[(0, 1), (0, 2), (1, 2)], &[0, 0, 0]);
        let err = match_with_retries(&res, &tpl).unwrap_err();
        assert!(
            matches!(err, TemplateMatchError::HydrogenBonds(ref d) if d.contains("hydrogen atom 2"))
        );
    }

    #[test]
    fn heavy_only_hydrogen_on_an_atom_without_a_free_slot_is_reported() {
        // The template has both hydrogens on atom 0. The residue has one, on atom 1, which has no
        // free template hydrogen slot.
        let tpl = graph(
            &["C", "C", "H", "H"],
            &[(0, 1), (0, 2), (0, 3)],
            &[0, 0, 0, 0],
        );
        let res = graph(&["C", "C", "H"], &[(0, 1), (1, 2)], &[0, 0, 0]);
        let err = match_with_retries(&res, &tpl).unwrap_err();
        assert!(
            matches!(err, TemplateMatchError::HydrogenBonds(ref d) if d.contains("free hydrogen"))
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

    fn elements(names: &[&str]) -> Vec<String> {
        names.iter().map(|e| e.to_string()).collect()
    }

    #[test]
    fn graph_counts_bonds_that_leave_the_residue_as_external() {
        // Residue atoms 0 and 1 (C, C) bonded to each other; atom 1 also bonded to atom 2,
        // which is outside the residue.
        let el = elements(&["C", "C", "N"]);
        let adj: HashMap<usize, Vec<usize>> =
            HashMap::from([(0, vec![1]), (1, vec![0, 2]), (2, vec![1])]);
        let nm = vec![String::new(); 3];
        let g = graph_from_adjacency(&el, &nm, &adj, 0, 2, &[false, false, false]);
        assert_eq!(g.bonds, vec![vec![1], vec![0]]);
        assert_eq!(g.external, vec![0, 1]);
    }

    #[test]
    fn graph_drops_solvent_neighbours_entirely() {
        // Atom 1 is bonded to a water oxygen (atom 2, solvent). That bond is neither internal
        // nor external: the solvent is left out of the residue graph.
        let el = elements(&["C", "C", "O"]);
        let adj: HashMap<usize, Vec<usize>> =
            HashMap::from([(0, vec![1]), (1, vec![0, 2]), (2, vec![1])]);
        let nm = vec![String::new(); 3];
        let g = graph_from_adjacency(&el, &nm, &adj, 0, 2, &[false, false, true]);
        assert_eq!(g.bonds, vec![vec![1], vec![0]]);
        assert_eq!(g.external, vec![0, 0]);
    }

    #[test]
    fn template_names_an_atom_that_is_missing() {
        let err = template_graph_from("XXX", &[("C1", "C"), ("C2", "C")], &[("C1", "C3")], &[])
            .unwrap_err();
        assert!(
            matches!(err, TemplateMatchError::InvalidTemplate(ref d) if d.contains("XXX") && d.contains("C3"))
        );
    }

    #[test]
    fn template_atom_without_an_element_is_reported_with_its_name() {
        // A virtual site, as the M atom of a four-point water: not an error, the residue is listed.
        let err = template_graph_from("HOH", &[("O", "O"), ("M", "")], &[], &[]).unwrap_err();
        assert!(matches!(err, TemplateMatchError::NoElement(ref d) if d == "HOH:M"));
        assert_eq!(err.reason(), "template atom without an element: HOH:M");
    }

    #[test]
    fn template_bond_to_an_absent_atom_is_invalid_even_with_a_virtual_site() {
        let err =
            template_graph_from("HOH", &[("O", "O"), ("M", "")], &[("O", "HX")], &[]).unwrap_err();
        assert!(matches!(err, TemplateMatchError::InvalidTemplate(ref d) if d.contains("HX")));
    }

    /// A graph with atom names. The names decide the hydrogen checks.
    fn named(
        elements: &[&str],
        names: &[&str],
        edges: &[(usize, usize)],
        external: &[usize],
    ) -> Graph {
        let mut g = graph(elements, edges, external);
        g.names = names.iter().map(|n| n.to_string()).collect();
        g
    }

    #[test]
    fn hydrogen_bonded_to_a_differently_named_heavy_atom_is_reported() {
        // Template: CA (0) bonded to CB (1); CB bonded to CG (2) and HB2 (3); CG bonded to HG (4).
        // CA makes CB and CG different in the template. The residue has HB2 on CG, where HG
        // would be, and no HG. CG has a free template hydrogen slot, so a count of slots alone
        // accepts it. The name says that HB2 belongs to CB, and CB and CG are not interchangeable.
        let tpl = named(
            &["C", "C", "C", "H", "H"],
            &["CA", "CB", "CG", "HB2", "HG"],
            &[(0, 1), (1, 2), (1, 3), (2, 4)],
            &[0, 0, 0, 0, 0],
        );
        let res = named(
            &["C", "C", "C", "H"],
            &["CA", "CB", "CG", "HB2"],
            &[(0, 1), (1, 2), (2, 3)],
            &[0, 0, 0, 0],
        );
        match match_with_retries(&res, &tpl) {
            Err(TemplateMatchError::HydrogenBonds(d)) => {
                assert!(
                    d.contains("HB2") && d.contains("CG") && d.contains("CB"),
                    "{d}"
                );
            }
            other => panic!("expected a hydrogen-bond error, got {other:?}"),
        }
    }

    #[test]
    fn methyl_carbons_matched_the_other_way_round_are_not_reported() {
        // Template: CG (0) bonded to CD1 (1) and CD2 (2); CD1 carries HD11 (3), CD2 carries HD21 (4).
        // The residue lists CD2 before CD1 and has only HD21, on CD2. If the graph puts residue
        // CD2 on template CD1, the hydrogen still belongs to its own carbon by name.
        let tpl = named(
            &["C", "C", "C", "H", "H"],
            &["CG", "CD1", "CD2", "HD11", "HD21"],
            &[(0, 1), (0, 2), (1, 3), (2, 4)],
            &[0, 0, 0, 0, 0],
        );
        let res = named(
            &["C", "C", "C", "H"],
            &["CG", "CD2", "CD1", "HD21"],
            &[(0, 1), (0, 2), (1, 3)],
            &[0, 0, 0, 0],
        );
        let m = match_with_retries(&res, &tpl).expect("swapped methyls are not an error");
        assert!(m.heavy_only);
        assert_eq!(
            m.indices[1],
            Some(1),
            "the swap must happen for this test to bite"
        );
    }

    #[test]
    fn heavy_only_failure_reports_heavy_atom_counts() {
        // Template: A0-B1 with HA on A and HB on B. The residue has one heavy atom and no hydrogen.
        let tpl = named(
            &["C", "C", "H", "H"],
            &["A", "B", "HA", "HB"],
            &[(0, 1), (0, 2), (1, 3)],
            &[0, 0, 0, 0],
        );
        let res = named(&["C"], &["A"], &[], &[0]);
        let err = match_with_retries(&res, &tpl).unwrap_err();
        assert_eq!(
            err.reason(),
            "no graph match: heavy atoms: 1 residue atoms, 2 template atoms"
        );
    }

    #[test]
    fn heavy_only_failure_reports_the_external_bond_when_that_is_the_fault() {
        // Template: C0 with H1 and no external bond. The residue's C0 has one external bond and no
        // hydrogen, so the external bond is the fault, and the hydrogens are not.
        let tpl = named(&["C", "H"], &["C", "H"], &[(0, 1)], &[0, 0]);
        let res = named(&["C"], &["C"], &[], &[1]);
        let err = match_with_retries(&res, &tpl).unwrap_err();
        assert!(
            err.reason().contains("more external bonds"),
            "{}",
            err.reason()
        );
    }

    #[test]
    fn extra_heavy_bond_reports_a_bond_count() {
        let tpl = named(
            &["C", "C", "C"],
            &["A", "B", "C"],
            &[(0, 1), (1, 2)],
            &[0, 0, 0],
        );
        let res = named(
            &["C", "C", "C"],
            &["A", "B", "C"],
            &[(0, 1), (1, 2), (0, 2)],
            &[0, 0, 0],
        );
        let err = match_with_retries(&res, &tpl).unwrap_err();
        assert!(err.reason().contains("number of bonds"), "{}", err.reason());
    }

    #[test]
    fn chain_gap_with_a_second_fault_reports_both() {
        // Template: A (0) has one external bond, and is bonded to B (1). The residue's A has none
        // (a gap), and the residue has an extra atom N that the template lacks.
        let tpl = named(&["C", "C"], &["A", "B"], &[(0, 1)], &[1, 0]);
        let res = named(
            &["C", "C", "N"],
            &["A", "B", "X"],
            &[(0, 1), (1, 2)],
            &[0, 0, 0],
        );
        let err = match_with_retries(&res, &tpl).unwrap_err();
        let reason = err.reason();
        assert!(reason.contains("3 residue atoms"), "{reason}");
        assert!(reason.contains("chain gap or open end"), "{reason}");
    }

    #[test]
    fn symmetry_classes_group_atoms_that_the_template_cannot_tell_apart() {
        // CA (0) bonded to CB (1), CG1 (2) and CG2 (3): the three branches are equal, CA is not.
        let tpl = named(
            &["C", "C", "C", "C"],
            &["CA", "CB", "CG1", "CG2"],
            &[(0, 1), (0, 2), (0, 3)],
            &[0, 0, 0, 0],
        );
        let c = symmetry_classes(&tpl);
        assert_eq!(c[1], c[2]);
        assert_eq!(c[2], c[3]);
        assert_ne!(c[0], c[1]);
    }

    #[test]
    fn hydrogen_on_the_interchangeable_partner_atom_is_not_reported() {
        // Template: HG11 on CG1 and HG21 on CG2, where CG1 and CG2 are equal branches of CA. The
        // residue has the two hydrogens crossed: HG11 on CG2 and HG21 on CG1. The template cannot
        // tell the branches apart, so no hydrogen is named as misbonded.
        let tpl = named(
            &["C", "C", "C", "H", "H"],
            &["CA", "CG1", "CG2", "HG11", "HG21"],
            &[(0, 1), (0, 2), (1, 3), (2, 4)],
            &[0, 0, 0, 0, 0],
        );
        let res = named(
            &["C", "C", "C", "H", "H"],
            &["CA", "CG1", "CG2", "HG11", "HG21"],
            &[(0, 1), (0, 2), (2, 3), (1, 4)],
            &[0, 0, 0, 0, 0],
        );
        let indices = [Some(0), Some(1), Some(2), None, None];
        assert!(check_hydrogen_bonds(&res, &tpl, &indices).is_ok());
    }
}
