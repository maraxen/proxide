//! Improper torsion assignment, ported from OpenMM's `PeriodicTorsionGenerator`
//! (`openmm/app/forcefield.py`: `createForce`, `_matchImproper`).
//!
//! Three things must agree with OpenMM for the same force-field file, and each is easy to
//! get wrong:
//!
//! 1. **Candidates.** Every atom with more than two bonded neighbours, of any element, is a
//!    centre. Its candidate quads are all 3-combinations of its neighbours in ascending
//!    index order, written `(centre, a, b, c)` with `a < b < c`.
//! 2. **Rule choice.** Rules are scanned in file order. A wildcard rule (one with an empty
//!    slot) is taken only when nothing has matched yet. A specific rule overrides an earlier
//!    match, so the last specific rule that matches wins. OpenMM's `break` only leaves the
//!    permutation loop.
//! 3. **Outer-atom order.** The three outer atoms are tried in `itertools.permutations`
//!    order and the first fit is used. The `ordering` rule then writes the quad as
//!    `(a, b, centre, c)`, so the centre is at index 2 and not index 1.
//!
//! OpenMM also caches each result by the ordered atom-type signature of the candidate
//! (`impr_cache`), and reuses the cached *positions* for later candidates with the same
//! signature. That changes the output on real proteins, so it is reproduced here.

use std::collections::HashMap;

use proxide_core::chem::masses::get_mass;
use proxide_core::forcefield::{ImproperOrdering, ImproperTorsionParam};

/// Per-atom facts the matcher reads. Atoms that have no type cannot be matched.
#[derive(Debug, Clone, Copy)]
pub struct ImproperAtom<'a> {
    /// Force-field atom type (`""` when the atom was not typed)
    pub atom_type: &'a str,
    /// Atom class (`""` when the atom was not typed)
    pub class: &'a str,
    /// Element symbol as stored in the structure, e.g. `"C"`, `"CL"` or `"Cl"`
    pub element: &'a str,
    /// Residue index in sequence order (OpenMM `residue.index`). `None` for an atom that
    /// belongs to no residue.
    pub residue: Option<usize>,
    /// Index of the atom within its residue template (OpenMM `atomTemplateIndexes`).
    /// `None` when the atom has no residue template.
    ///
    /// Proxide takes this index from the atom's *name* in the template. OpenMM instead maps
    /// the atoms to template positions by its own residue matcher, so for `amber` ordering
    /// the two can disagree when a file lists interchangeable atoms in an order other than
    /// the template's (ARG NH2 hydrogens, PHE and TYR ring atoms, LEU and VAL methyls,
    /// methylene hydrogens). Then the written order of some impropers differs and their
    /// energies and forces differ slightly. Files in template order match. Documented in the
    /// CHANGELOG and the user docs (`docs/source/improper_torsions.rst`); see
    /// `test_arg_hydrogen_file_order_changes_proxide_impropers_through_the_cache`.
    pub template_index: Option<usize>,
}

/// Errors raised while assigning impropers. These stop parameterization instead of
/// substituting a value.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ImproperError {
    /// The element has no tabulated mass, which the `default` ordering needs
    #[error("improper ordering needs the atomic mass of element '{0}', which is not tabulated")]
    UnknownElementMass(String),
    /// The `amber` ordering needs the residue and the template-atom index of each outer atom
    #[error(
        "improper ordering 'amber' needs the residue and residue-template index of atom {0}, \
         which has neither"
    )]
    MissingResidueOrTemplate(usize),
}

/// One improper quad that OpenMM would add, with the rule it came from.
#[derive(Debug, Clone, Copy)]
pub struct ImproperAssignment<'a> {
    /// Quad in OpenMM's written order: `(a, b, centre, c)` for both orderings
    pub quad: [usize; 4],
    /// The matched force-field rule; its `terms` are the torsion terms to add
    pub rule: &'a ImproperTorsionParam,
}

/// Permutations of positions `1..=3` in `itertools.permutations` order.
const PERMS: [[usize; 3]; 6] = [
    [1, 2, 3],
    [1, 3, 2],
    [2, 1, 3],
    [2, 3, 1],
    [3, 1, 2],
    [3, 2, 1],
];

/// Result of matching one candidate. Positions index the candidate `(centre, a, b, c)`.
#[derive(Clone, Copy)]
struct Matched<'a> {
    positions: [usize; 4],
    rule: &'a ImproperTorsionParam,
}

/// OpenMM's `matches` for one slot: an empty slot is a wildcard, otherwise the slot names
/// the atom's class or its type.
///
/// Every slot accepts either a class or a type. OpenMM does the same. A file that separates
/// the two (`class` differs from `type`) is not affected today: the shipped files set them
/// equal, or leave the class empty. Only a file that depends on a class-only or type-only
/// match would need a per-slot rule.
fn slot_matches(def: &str, atom: &ImproperAtom<'_>) -> bool {
    def.is_empty() || def == atom.class || def == atom.atom_type
}

/// OpenMM treats a rule as wildcard when any slot is the `""` atom class.
fn has_wildcard(rule: &ImproperTorsionParam) -> bool {
    rule.class1.is_empty()
        || rule.class2.is_empty()
        || rule.class3.is_empty()
        || rule.class4.is_empty()
}

/// Element symbol in the form `get_mass` expects: `"CL"` becomes `"Cl"`.
fn canonical_symbol(element: &str) -> String {
    let mut chars = element.trim().chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            first.to_ascii_uppercase().to_string() + &chars.as_str().to_ascii_lowercase()
        }
    }
}

fn same_element(a: &str, b: &str) -> bool {
    canonical_symbol(a) == canonical_symbol(b)
}

fn element_mass(element: &str) -> Result<f32, ImproperError> {
    let symbol = canonical_symbol(element);
    get_mass(&symbol).ok_or(ImproperError::UnknownElementMass(symbol))
}

/// `(residue, template index)` sort key of an atom, as OpenMM compares it
fn amber_key(atom: &ImproperAtom<'_>, index: usize) -> Result<(usize, usize), ImproperError> {
    match (atom.residue, atom.template_index) {
        (Some(r), Some(t)) => Ok((r, t)),
        _ => Err(ImproperError::MissingResidueOrTemplate(index)),
    }
}

/// Write the outer atoms of a matched permutation in OpenMM's order.
///
/// `slots` are the candidate positions of the atoms in the rule's slots 2, 3 and 4. The
/// result is positions `(p_a, p_b, 0, p_c)`, where position 0 is the centre.
fn order_quad(
    ordering: ImproperOrdering,
    cand: &[usize; 4],
    atoms: &[ImproperAtom<'_>],
    slots: [usize; 3],
    wildcard: bool,
) -> Result<[usize; 4], ImproperError> {
    let [p2, p3, p4] = slots;
    match ordering {
        ImproperOrdering::Default => {
            // OpenMM: "Workaround to be more consistent with AMBER". Same-element pairs
            // sort by atom index, then a non-carbon leading atom is swapped with carbon or
            // with a heavier element.
            let (mut q2, mut q3) = (p2, p3);
            let a1 = cand[q2];
            let a2 = cand[q3];
            let e1 = atoms[a1].element;
            let e2 = atoms[a2].element;
            let carbon = |e: &str| canonical_symbol(e) == "C";
            // The `else if` in OpenMM is evaluated only when the first test fails. Both
            // tests swap, so one `||` expresses the same rule.
            let swap = (same_element(e1, e2) && a1 > a2)
                || (!carbon(e1) && (carbon(e2) || element_mass(e1)? < element_mass(e2)?));
            if swap {
                std::mem::swap(&mut q2, &mut q3);
            }
            Ok([q2, q3, 0, p4])
        }
        ImproperOrdering::Amber => {
            // OpenMM's `ordering == 'amber'` branch. Residue and template indices break
            // ties. The type comparisons use the atoms of the permutation before any swap,
            // and the element comparisons do too, as in OpenMM. The index comparisons read
            // the atoms as they are after each swap.
            let (mut q2, mut q3, mut q4) = (p2, p3, p4);
            let t2 = atoms[cand[p2]].atom_type;
            let t3 = atoms[cand[p3]].atom_type;
            let t4 = atoms[cand[p4]].atom_type;
            let e2 = atoms[cand[p2]].element;
            let e3 = atoms[cand[p3]].element;
            let e4 = atoms[cand[p4]].element;
            // OpenMM reads all three keys before it compares any of them. Only the three
            // slot positions are ever compared, so only they are filled.
            let mut keys = [(0usize, 0usize); 4];
            for pos in [p2, p3, p4] {
                keys[pos] = amber_key(&atoms[cand[pos]], cand[pos])?;
            }
            let key = |pos: usize| keys[pos];
            let before = |x: usize, y: usize| key(x) > key(y);

            if !wildcard {
                if t2 == t4 && before(q2, q4) {
                    std::mem::swap(&mut q2, &mut q4);
                }
                if t3 == t4 && before(q3, q4) {
                    std::mem::swap(&mut q3, &mut q4);
                }
                if t2 == t3 && before(q2, q3) {
                    std::mem::swap(&mut q2, &mut q3);
                }
            } else {
                if same_element(e2, e4) && before(q2, q4) {
                    std::mem::swap(&mut q2, &mut q4);
                }
                if same_element(e3, e4) && before(q3, q4) {
                    std::mem::swap(&mut q3, &mut q4);
                }
                // OpenMM's last wildcard swap has no element check
                if before(q2, q3) {
                    std::mem::swap(&mut q2, &mut q3);
                }
            }
            Ok([q2, q3, 0, q4])
        }
    }
}

/// Match one candidate `(centre, a, b, c)`, without the cache. This is OpenMM's
/// `_matchImproper` over the rules in file order.
fn match_candidate<'a>(
    cand: &[usize; 4],
    atoms: &[ImproperAtom<'_>],
    rules: &'a [ImproperTorsionParam],
) -> Result<Option<Matched<'a>>, ImproperError> {
    let centre = &atoms[cand[0]];
    let mut best: Option<Matched<'a>> = None;

    for rule in rules {
        let wildcard = has_wildcard(rule);
        if best.is_some() && wildcard {
            // Prefer specific definitions over ones with wildcards
            continue;
        }
        if !slot_matches(&rule.class1, centre) {
            continue;
        }
        for perm in PERMS {
            let [s2, s3, s4] = perm;
            let fits = slot_matches(&rule.class2, &atoms[cand[s2]])
                && slot_matches(&rule.class3, &atoms[cand[s3]])
                && slot_matches(&rule.class4, &atoms[cand[s4]]);
            if fits {
                let positions = order_quad(rule.ordering, cand, atoms, perm, wildcard)?;
                best = Some(Matched { positions, rule });
                break;
            }
        }
    }
    Ok(best)
}

/// All improper assignments that OpenMM would create for this topology.
///
/// `adjacency` gives each atom's bonded neighbours in any order; it is sorted here, as
/// OpenMM sorts `bondedToAtom`. Output is in candidate order: centres ascending, then
/// neighbour combinations. A candidate that contains an untyped atom is skipped, because
/// the force field cannot match it. Such atoms are already reported as unparameterized.
pub fn assign_impropers<'a>(
    adjacency: &HashMap<usize, Vec<usize>>,
    atoms: &[ImproperAtom<'_>],
    rules: &'a [ImproperTorsionParam],
) -> Result<Vec<ImproperAssignment<'a>>, ImproperError> {
    let mut out = Vec::new();
    if rules.is_empty() {
        return Ok(out);
    }

    // impr_cache: ordered type signature -> positions and rule, or None for no match
    let mut cache: HashMap<[&str; 4], Option<Matched<'a>>> = HashMap::new();

    for centre in 0..atoms.len() {
        let Some(neighbours) = adjacency.get(&centre) else {
            continue;
        };
        let mut nb = neighbours.clone();
        nb.sort_unstable();
        nb.dedup();
        if nb.len() < 3 {
            continue;
        }
        for x in 0..nb.len() {
            for y in (x + 1)..nb.len() {
                for z in (y + 1)..nb.len() {
                    let cand = [centre, nb[x], nb[y], nb[z]];
                    if cand.iter().any(|&i| atoms[i].atom_type.is_empty()) {
                        continue;
                    }
                    let sig = [
                        atoms[cand[0]].atom_type,
                        atoms[cand[1]].atom_type,
                        atoms[cand[2]].atom_type,
                        atoms[cand[3]].atom_type,
                    ];
                    let matched = match cache.get(&sig) {
                        Some(hit) => *hit,
                        None => {
                            let m = match_candidate(&cand, atoms, rules)?;
                            cache.insert(sig, m);
                            m
                        }
                    };
                    if let Some(m) = matched {
                        let quad = [
                            cand[m.positions[0]],
                            cand[m.positions[1]],
                            cand[m.positions[2]],
                            cand[m.positions[3]],
                        ];
                        out.push(ImproperAssignment { quad, rule: m.rule });
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    //! Hand-built atoms and rules, so each test isolates one branch of the matcher.
    //! Expected quads are worked out from the OpenMM rules in the module docs, and each
    //! test names the mutant of `order_quad`/`assign_impropers` it is meant to catch.
    use super::*;
    use proxide_core::forcefield::TorsionTerm;

    fn atom<'a>(
        atom_type: &'a str,
        element: &'a str,
        residue: usize,
        template: usize,
    ) -> ImproperAtom<'a> {
        ImproperAtom {
            atom_type,
            class: atom_type,
            element,
            residue: Some(residue),
            template_index: Some(template),
        }
    }

    fn rule(classes: [&str; 4], ordering: ImproperOrdering) -> ImproperTorsionParam {
        ImproperTorsionParam {
            class1: classes[0].to_string(),
            class2: classes[1].to_string(),
            class3: classes[2].to_string(),
            class4: classes[3].to_string(),
            terms: vec![TorsionTerm {
                periodicity: 2,
                phase: std::f32::consts::PI,
                k: 1.0,
            }],
            ordering,
        }
    }

    /// Symmetric adjacency from a list of bonds.
    fn adjacency(bonds: &[(usize, usize)]) -> HashMap<usize, Vec<usize>> {
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(i, j) in bonds {
            adj.entry(i).or_default().push(j);
            adj.entry(j).or_default().push(i);
        }
        adj
    }

    fn quads(assigned: &[ImproperAssignment<'_>]) -> Vec<[usize; 4]> {
        assigned.iter().map(|a| a.quad).collect()
    }

    #[test]
    fn amber_wildcard_last_swap_has_no_element_check() {
        // Catches: an element check added to the last wildcard swap. Slot 2 is O and slot 3
        // is CA, with different elements, and the key of O is higher, so OpenMM swaps them.
        let atoms = [
            atom("CT", "C", 0, 0), // 0: CA
            atom("C", "C", 0, 1),  // 1: centre
            atom("O", "O", 0, 2),  // 2: O
            atom("N", "N", 0, 3),  // 3: N
        ];
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3)]);
        let rules = [rule(["C", "", "CT", "N"], ImproperOrdering::Amber)];
        let out = assign_impropers(&adj, &atoms, &rules).unwrap();
        assert_eq!(quads(&out), vec![[0, 2, 1, 3]]);
    }

    #[test]
    fn amber_specific_slots_swap_equal_types_by_template_index() {
        // Catches: the non-wildcard amber swaps removed. Slots 2 and 4 are both CT, and the
        // CT in slot 2 has the higher template index, so OpenMM swaps them.
        let atoms = [
            atom("CT", "C", 0, 4), // 0: CA, template 4
            atom("C", "C", 0, 1),  // 1: centre
            atom("N", "N", 0, 3),  // 2: N
            atom("CT", "C", 0, 0), // 3: CB, template 0
        ];
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3)]);
        let rules = [rule(["C", "CT", "N", "CT"], ImproperOrdering::Amber)];
        let out = assign_impropers(&adj, &atoms, &rules).unwrap();
        assert_eq!(quads(&out), vec![[3, 2, 1, 0]]);
    }

    #[test]
    fn amber_wildcard_element_check_on_slot_2_and_4() {
        // Catches: the element check dropped from the amber wildcard swap. Slots 2 (N) and 4
        // (O) have different elements, so the swap must not happen, but slot 2 has the higher
        // key and the unconditional last swap still runs.
        let atoms = [
            atom("CT", "C", 0, 0), // 0: CA
            atom("C", "C", 0, 1),  // 1: centre
            atom("O", "O", 0, 2),  // 2: O
            atom("N", "N", 0, 3),  // 3: N
        ];
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3)]);
        let rules = [rule(["C", "", "CT", "O"], ImproperOrdering::Amber)];
        // Slot order: N (slot 2), CA (slot 3), O (slot 4).
        let out = assign_impropers(&adj, &atoms, &rules).unwrap();
        assert_eq!(quads(&out), vec![[0, 3, 1, 2]]);
    }

    #[test]
    fn default_ordering_mass_rule_swaps_a_lighter_non_carbon_leader() {
        // Catches: the default-ordering mass rule removed. N (14.007) leads O (15.9994), and
        // neither is carbon, so only the mass test swaps them.
        let atoms = [
            atom("CT", "C", 0, 0), // 0: CA
            atom("C", "C", 0, 1),  // 1: centre
            atom("O", "O", 0, 2),  // 2: O
            atom("N", "N", 0, 3),  // 3: N
        ];
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3)]);
        let rules = [rule(["C", "N", "O", "CT"], ImproperOrdering::Default)];
        let out = assign_impropers(&adj, &atoms, &rules).unwrap();
        assert_eq!(quads(&out), vec![[2, 3, 1, 0]]);
    }

    #[test]
    fn type_signature_cache_reuses_positions_across_centres() {
        // Two centres with the same ordered type signature (C, CT, N, CT). The first has its
        // CT atoms in template order 4, 0, so amber swaps slots 2 and 4. The second has them
        // in order 0, 4, which would not swap. OpenMM's `impr_cache` keys on types only, so
        // the second centre reuses the first one's positions. Catches: a cache that is keyed
        // by more than the types, or removed.
        let atoms = [
            atom("CT", "C", 0, 4), // 0
            atom("C", "C", 0, 1),  // 1: centre A
            atom("N", "N", 0, 3),  // 2
            atom("CT", "C", 0, 0), // 3
            atom("C", "C", 1, 1),  // 4: centre B
            atom("CT", "C", 1, 0), // 5
            atom("N", "N", 1, 3),  // 6
            atom("CT", "C", 1, 4), // 7
        ];
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3), (4, 5), (4, 6), (4, 7)]);
        let rules = [rule(["C", "CT", "N", "CT"], ImproperOrdering::Amber)];

        let both = assign_impropers(&adj, &atoms, &rules).unwrap();
        assert_eq!(quads(&both), vec![[3, 2, 1, 0], [7, 6, 4, 5]]);

        // Without the earlier centre, B has no cache hit and its own key order decides.
        let adj_b = adjacency(&[(4, 5), (4, 6), (4, 7)]);
        let alone = assign_impropers(&adj_b, &atoms, &rules).unwrap();
        assert_eq!(quads(&alone), vec![[5, 6, 4, 7]]);
    }

    #[test]
    fn untemplated_outer_atom_is_an_error_under_amber() {
        let mut atoms = [
            atom("CT", "C", 0, 0),
            atom("C", "C", 0, 1),
            atom("O", "O", 0, 2),
            atom("N", "N", 0, 3),
        ];
        atoms[2].template_index = None;
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3)]);
        let rules = [rule(["C", "", "CT", "N"], ImproperOrdering::Amber)];
        let err = assign_impropers(&adj, &atoms, &rules).unwrap_err();
        assert!(matches!(err, ImproperError::MissingResidueOrTemplate(2)));
    }

    #[test]
    fn untyped_candidate_atoms_are_skipped_not_matched() {
        // An atom with no type is never a candidate member, so no quad can use it.
        let mut atoms = [
            atom("CT", "C", 0, 0),
            atom("C", "C", 0, 1),
            atom("O", "O", 0, 2),
            atom("N", "N", 0, 3),
        ];
        atoms[3].atom_type = "";
        atoms[3].class = "";
        let adj = adjacency(&[(1, 0), (1, 2), (1, 3)]);
        let rules = [rule(["C", "", "", ""], ImproperOrdering::Default)];
        let out = assign_impropers(&adj, &atoms, &rules).unwrap();
        assert!(out.is_empty());
    }
}
