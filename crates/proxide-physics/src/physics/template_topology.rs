//! Bonds from residue templates (debt 4681, FR-6a).
//!
//! `parameterize_structure` takes its bonds, angles, dihedrals and 1-4 pairs from a `Topology`.
//! Built from distances alone, that topology adds false bonds on strained structures and loses
//! real ones. The rules here:
//!
//! - A residue fits its template when its distance bonds form the template's graph and each named
//!   atom is at the place of an equivalent template atom. It keeps its distance bonds. They are
//!   the template's bonds, also when equivalent atoms have crossed names (CD1 and CD2 of a PHE).
//! - Any other residue gets the template's bonds, by atom name, and is returned with the reason. OpenMM takes the bonds of every residue by name. An
//!   atom whose name the template does not have keeps its distance bonds inside the residue.
//! - Consecutive residues of a chain, both with a template, are linked when their C and N (or
//!   O3' and P) are close enough. A chain gap stays open. `parameterize_structure` reports it.
//! - Disulfides follow OpenMM's `Topology.createDisulfideBonds`.
//! - No other bond is made between two residues with templates. Two heavy atoms of such residues
//!   within bonding distance (a crosslink, a cyclic peptide or a clash) are returned as a reason.
//! - A residue without a template, a ligand, an ion, and any pair with one of them on one side,
//!   get distance bonds, as before. Solvent is bonded only inside its own molecule.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use proxide_core::chem::masses::is_hydrogen;
use proxide_core::forcefield::{Bond, ForceField, Topology};
use proxide_core::processing::ProcessedStructure;
use proxide_geometry::geometry::cell_list::find_neighbors_within_cutoff_fast;
use proxide_geometry::geometry::distances::euclidean_distance_squared;
use proxide_geometry::geometry::topology::get_covalent_radius;

use super::md_params::{
    choose_residue_template, match_template_names, parameterize_structure, MDParameters, NameMatch,
    ParamError, ParamOptions,
};
use super::template_match::{
    graph_from_adjacency, match_with_retries, symmetry_classes, template_graph, Graph,
    TemplateMatchError,
};

/// Tolerance of the distance rule, the factor `generate_topology` has always used (1.3).
pub const DISTANCE_BOND_TOLERANCE: f32 = 1.3;

/// Search radius for distance candidates, as in `infer_bonds`.
const DISTANCE_CANDIDATE_CUTOFF: f32 = 4.0;

/// Shortest squared distance the distance rule accepts (0.4 Å), as in `infer_bonds`.
const DISTANCE_MIN_SQUARED: f32 = 0.16;

/// Largest C to N distance of two consecutive residues, in Å. Gemmi's
/// `in_peptide_bond_distance` in `include/gemmi/polyheur.hpp`: 1.341 * 1.5.
pub const PEPTIDE_C_N_MAX_ANGSTROM: f32 = 1.341 * 1.5;

/// Largest O3' to P distance of two consecutive residues, in Å. Gemmi's
/// `in_nucleotide_bond_distance` in `include/gemmi/polyheur.hpp`: 1.6 * 1.5.
pub const NUCLEOTIDE_O3P_MAX_ANGSTROM: f32 = 1.6 * 1.5;

/// Largest SG to SG distance of a disulfide, in Å. OpenMM's `createDisulfideBonds` uses 0.3 nm.
pub const DISULFIDE_SG_SG_MAX_ANGSTROM: f32 = 3.0;

/// Ends the reason of a residue whose bonds were taken by atom name.
const BY_NAME: &str = "; bonds taken from the template by atom name";

/// The bonds of `processed` as `[i, j]` pairs with `i < j`, in the order `infer_bonds` gives its
/// pairs: by `i`, then in the neighbour order of the cell list. The AC-2 baseline compares this
/// order bit for bit.
///
/// The second value lists (residue index, reason) for each residue whose bonds were taken by atom
/// name, and for each residue with an unbonded contact to another residue.
pub fn template_bonds(
    processed: &ProcessedStructure,
    ff: &ForceField,
    options: &ParamOptions,
) -> (Vec<[usize; 2]>, Vec<(usize, String)>) {
    let raw = &processed.raw_atoms;
    let n = raw.num_atoms;
    let coords: Vec<[f32; 3]> = raw.coords.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let residues = &processed.residue_info;

    // The residue of each atom, and the template each residue uses.
    let mut residue_of: Vec<Option<usize>> = vec![None; n];
    for (r, info) in residues.iter().enumerate() {
        residue_of[info.start_atom..info.start_atom + info.num_atoms].fill(Some(r));
    }
    // Water of the file's own water template is not a residue: it is a solvent molecule below.
    // A structure whose water template is refused gets that refusal from `parameterize_structure`,
    // which runs after this function, so an error here reads as "no water template".
    let own_water = super::water_template::water_template(processed, ff)
        .map(|t| t.is_some())
        .unwrap_or(false);
    let templates: Vec<Option<&proxide_core::forcefield::ResidueTemplate>> = (0..residues.len())
        .map(|r| {
            if super::water_template::is_own_water_residue(&residues[r], own_water) {
                None
            } else {
                choose_residue_template(processed, r, ff, options.auto_terminal_caps).template
            }
        })
        .collect();

    // The template atom each atom has by name, as parameterize_structure assigns it.
    let mut named: Vec<Option<usize>> = vec![None; n];
    for (info, template) in residues.iter().zip(&templates) {
        let Some(template) = template else { continue };
        let atoms = info.start_atom..info.start_atom + info.num_atoms;
        let matches = match_template_names(&raw.atom_names[atoms.clone()], template);
        for (a, found) in atoms.zip(matches) {
            if let NameMatch::Template(t) = found {
                named[a] = Some(t);
            }
        }
    }

    // Each solvent molecule is one group. Its atoms are bonded only inside it.
    let mut solvent_group: Vec<Option<usize>> = vec![None; n];
    for (m, molecule) in super::water_template::water_molecules(processed, own_water)
        .iter()
        .enumerate()
    {
        for &a in molecule {
            solvent_group[a] = Some(m);
        }
    }

    // A massless site is any solvent atom that is neither O nor H (a template site with no mass,
    // which a structure writes with no element or with one of its own). It is never bonded:
    // it sits at a place, not on an atom. The fit in `water_template` counts it the same way.
    let massless = |i: usize| {
        let element = raw.elements[i].trim();
        !(element.eq_ignore_ascii_case("O") || is_hydrogen(element))
    };

    // May a pair of atoms be bonded by distance?
    let distance_allowed = |i: usize, j: usize| -> bool {
        match (solvent_group[i], solvent_group[j]) {
            (Some(a), Some(b)) => return a == b && !massless(i) && !massless(j),
            (None, None) => {}
            _ => return false,
        }
        match (residue_of[i], residue_of[j]) {
            (Some(ri), Some(rj)) => ri == rj || templates[ri].is_none() || templates[rj].is_none(),
            // A ligand, an ion or another free atom is on one side.
            _ => true,
        }
    };

    let mut bonds: BTreeSet<(usize, usize)> = BTreeSet::new();

    // 1. Distance bonds, where the rule allows. Other heavy-atom pairs of two residues within
    // the same distance are kept as contacts, to be reported if they are not bonded in the end.
    let mut contacts: Vec<(usize, usize)> = Vec::new();
    let neighbours = find_neighbors_within_cutoff_fast(&coords, DISTANCE_CANDIDATE_CUTOFF);
    for (i, list) in neighbours.iter().enumerate() {
        for &j in list {
            if i >= j {
                continue;
            }
            let threshold = (get_covalent_radius(&raw.elements[i])
                + get_covalent_radius(&raw.elements[j]))
                * DISTANCE_BOND_TOLERANCE;
            let d2 = euclidean_distance_squared(&coords[i], &coords[j]);
            if d2 <= threshold * threshold && d2 > DISTANCE_MIN_SQUARED {
                if distance_allowed(i, j) {
                    bonds.insert((i, j));
                } else if residue_of[i].is_some()
                    && residue_of[j].is_some()
                    && !is_hydrogen(&raw.elements[i])
                    && !is_hydrogen(&raw.elements[j])
                {
                    contacts.push((i, j));
                }
            }
        }
    }

    // 2. Links between consecutive residues of one chain, both with a template.
    for (r, pair) in residues.windows(2).enumerate() {
        let (before, after) = (&pair[0], &pair[1]);
        if before.chain_id != after.chain_id || templates[r].is_none() || templates[r + 1].is_none()
        {
            continue;
        }
        for (name_before, name_after, max) in [
            ("C", "N", PEPTIDE_C_N_MAX_ANGSTROM),
            ("O3'", "P", NUCLEOTIDE_O3P_MAX_ANGSTROM),
        ] {
            let i = find_atom(processed, before.start_atom, before.num_atoms, name_before);
            let j = find_atom(processed, after.start_atom, after.num_atoms, name_after);
            if let (Some(i), Some(j)) = (i, j) {
                if euclidean_distance_squared(&coords[i], &coords[j]) < max * max {
                    bonds.insert((i, j));
                }
            }
        }
    }

    // 3. Disulfides, as OpenMM's `Topology.createDisulfideBonds`. The residue must be named CYS,
    // or CYX, which protonation renames a disulfide cysteine to (`determine_protonation_states`).
    // It needs an SG and no HG. Each SG takes at most one bond.
    let mut sulfur: Vec<usize> = Vec::new();
    for info in residues {
        if !matches!(info.res_name.as_str(), "CYS" | "CYX") {
            continue;
        }
        let atoms = info.start_atom..info.start_atom + info.num_atoms;
        let has_hg = atoms.clone().any(|a| raw.atom_names[a] == "HG");
        if has_hg {
            continue;
        }
        if let Some(sg) = atoms.clone().find(|&a| raw.atom_names[a] == "SG") {
            sulfur.push(sg);
        }
    }
    let mut bonded_sulfur: HashSet<usize> = HashSet::new();
    for (i, &sg1) in sulfur.iter().enumerate() {
        let mut candidate_distance = DISULFIDE_SG_SG_MAX_ANGSTROM;
        let mut candidate = None;
        for &sg2 in &sulfur[..i] {
            let d = euclidean_distance_squared(&coords[sg1], &coords[sg2]).sqrt();
            if d < candidate_distance && !bonded_sulfur.contains(&sg2) {
                candidate_distance = d;
                candidate = Some(sg2);
            }
        }
        if let Some(sg2) = candidate {
            bonds.insert((sg2.min(sg1), sg2.max(sg1)));
            bonded_sulfur.insert(sg1);
            bonded_sulfur.insert(sg2);
        }
    }

    // 4. Compare each residue with its template. Where the graphs differ, replace the distance
    // bonds between atoms the template names with the template's bonds.
    let mut adjacency: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(i, j) in &bonds {
        adjacency.entry(i).or_default().push(j);
        adjacency.entry(j).or_default().push(i);
    }
    let is_solvent: Vec<bool> = solvent_group.iter().map(Option::is_some).collect();
    // Each template's graph and the symmetry classes of its atoms, built once per template.
    let mut template_graphs: HashMap<&str, Result<(Graph, Vec<usize>), TemplateMatchError>> =
        HashMap::new();
    let mut reasons: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (r, info) in residues.iter().enumerate() {
        let Some(template) = templates[r] else {
            continue;
        };
        let residue_graph = graph_from_adjacency(
            &raw.elements,
            &raw.atom_names,
            &adjacency,
            info.start_atom,
            info.num_atoms,
            &is_solvent,
        );
        let fault = match template_graphs
            .entry(template.name.as_str())
            .or_insert_with(|| {
                template_graph(template, ff).map(|graph| {
                    let classes = symmetry_classes(&graph);
                    (graph, classes)
                })
            }) {
            Err(error) => Some(error.reason()),
            Ok((graph, classes)) => match match_with_retries(&residue_graph, graph) {
                Err(error) => Some(error.reason()),
                Ok(m) => m.indices.iter().enumerate().find_map(|(k, place)| {
                    let (place, name) = ((*place)?, named[info.start_atom + k]?);
                    (classes[place] != classes[name]).then(|| {
                        format!(
                            "atom {} is at the place of template atom {}",
                            raw.atom_names[info.start_atom + k],
                            template.atoms[place].name
                        )
                    })
                }),
            },
        };
        let Some(fault) = fault else {
            continue;
        };
        reasons
            .entry(r)
            .or_default()
            .push(format!("{fault}{BY_NAME}"));

        let atoms = info.start_atom..info.start_atom + info.num_atoms;
        for i in atoms.clone().filter(|&i| named[i].is_some()) {
            for &j in adjacency.get(&i).into_iter().flatten() {
                if i < j && atoms.contains(&j) && named[j].is_some() {
                    bonds.remove(&(i, j));
                }
            }
        }
        let index_of: HashMap<&str, usize> = atoms
            .filter_map(|a| Some((template.atoms[named[a]?].name.as_str(), a)))
            .collect();
        for (name_a, name_b) in &template.bonds {
            if let (Some(&i), Some(&j)) =
                (index_of.get(name_a.as_str()), index_of.get(name_b.as_str()))
            {
                if i != j {
                    bonds.insert((i.min(j), i.max(j)));
                }
            }
        }
    }

    // 5. Report contacts between residues that no rule bonded.
    let label = |a: usize| {
        let info = &residues[residue_of[a].expect("contacts are between residue atoms")];
        format!(
            "{} {}{}{} {}",
            info.chain_id,
            info.res_name,
            info.res_id,
            info.insertion_code.to_string().trim(),
            raw.atom_names[a]
        )
    };
    for (i, j) in contacts {
        if bonds.contains(&(i, j)) {
            continue;
        }
        for (own, other) in [(i, j), (j, i)] {
            if let Some(r) = residue_of[own] {
                reasons.entry(r).or_default().push(format!(
                    "{} is within bonding distance of {} and is not bonded to it",
                    raw.atom_names[own],
                    label(other)
                ));
            }
        }
    }
    let reasons = reasons
        .into_iter()
        .map(|(r, list)| (r, list.join("; ")))
        .collect();

    // Emit the pairs in the order `infer_bonds` does: by the first atom, then by the cell list's
    // neighbour order. A pair the cell list did not return comes last, in sorted order.
    let mut ordered: Vec<[usize; 2]> = Vec::with_capacity(bonds.len());
    let mut emitted: HashSet<(usize, usize)> = HashSet::with_capacity(bonds.len());
    for (i, list) in neighbours.iter().enumerate() {
        for &j in list {
            if i < j && bonds.contains(&(i, j)) && emitted.insert((i, j)) {
                ordered.push([i, j]);
            }
        }
    }
    for &(i, j) in &bonds {
        if !emitted.contains(&(i, j)) {
            ordered.push([i, j]);
        }
    }
    (ordered, reasons)
}

/// Parameterize `processed` with the bonds of [`template_bonds`] and the angles, dihedrals and
/// impropers that follow from them.
///
/// The residues that [`template_bonds`] gives a reason for are added to
/// `unmatched_template_residues`. Where [`parameterize_structure`] lists the residue as well, its
/// reason stands if it is the same fault, without the note that the bonds came by atom name. Both
/// are kept if they differ.
pub fn parameterize_with_template_bonds(
    processed: &ProcessedStructure,
    ff: &ForceField,
    options: &ParamOptions,
) -> Result<MDParameters, ParamError> {
    let (pairs, reasons) = template_bonds(processed, ff, options);
    let bonds: Vec<Bond> = pairs.iter().map(|&[i, j]| Bond::new(i, j)).collect();
    let topology = Topology::new(bonds, &processed.raw_atoms.elements);
    let mut params = parameterize_structure(processed, &topology, ff, options)?;

    let mut listed: BTreeMap<usize, String> =
        std::mem::take(&mut params.unmatched_template_residues)
            .into_iter()
            .map(|(r, _, reason)| (r, reason))
            .collect();
    for (r, reason) in reasons {
        let entry = listed.entry(r).or_default();
        if reason.strip_suffix(BY_NAME) == Some(entry.as_str()) {
            continue;
        }
        if entry.is_empty() || reason.contains(entry.as_str()) {
            *entry = reason;
        } else {
            *entry = format!("{entry}; {reason}");
        }
    }
    params.unmatched_template_residues = listed
        .into_iter()
        .map(|(r, reason)| (r, processed.residue_info[r].res_name.clone(), reason))
        .collect();
    Ok(params)
}

/// The first atom named `name` among `count` atoms from `start`.
fn find_atom(
    processed: &ProcessedStructure,
    start: usize,
    count: usize,
    name: &str,
) -> Option<usize> {
    (start..start + count).find(|&a| processed.raw_atoms.atom_names[a] == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxide_core::forcefield::{
        AtomType, HarmonicBondParam, KeyKind, NonbondedParam, ResidueAtom, ResidueTemplate,
    };
    use proxide_core::structure::{AtomRecord, RawAtomData};

    fn atom(name: &str, res_name: &str, chain: &str, res_seq: i32, at: [f32; 3]) -> AtomRecord {
        AtomRecord {
            atom_name: name.to_string(),
            res_name: res_name.to_string(),
            chain_id: chain.to_string(),
            res_seq,
            x: at[0],
            y: at[1],
            z: at[2],
            element: name.chars().take(1).collect(),
            ..AtomRecord::default()
        }
    }

    fn structure_of(atoms: Vec<AtomRecord>) -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for a in atoms {
            raw.add_atom(a);
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    /// A template of `atoms` (name, type), with `bonds` and the `external` atom names.
    fn template(
        name: &str,
        atoms: &[(&str, &str)],
        bonds: &[(&str, &str)],
        external: &[&str],
    ) -> ResidueTemplate {
        ResidueTemplate {
            name: name.to_string(),
            atoms: atoms
                .iter()
                .map(|&(n, t)| ResidueAtom {
                    name: n.to_string(),
                    atom_type: t.to_string(),
                    charge: Some(0.25),
                })
                .collect(),
            bonds: bonds
                .iter()
                .map(|&(a, b)| (a.to_string(), b.to_string()))
                .collect(),
            external_bonds: external.iter().map(|s| s.to_string()).collect(),
            override_level: None,
        }
    }

    /// A force field with the atom types N, C, S, O, P and H, and the templates given.
    fn ff_with(templates: Vec<ResidueTemplate>) -> ForceField {
        let mut ff = ForceField::new("test".to_string());
        for (name, element) in [
            ("N", "N"),
            ("C", "C"),
            ("S", "S"),
            ("O", "O"),
            ("P", "P"),
            ("H", "H"),
        ] {
            ff.atom_types.push(AtomType {
                name: name.to_string(),
                class: name.to_string(),
                element: element.to_string(),
                mass: 12.0,
                charge: None,
            });
            ff.nonbonded_params.push(NonbondedParam {
                atom_type: name.to_string(),
                by_class: false,
                charge: None,
                sigma: 0.3,
                epsilon: 0.5,
            });
        }
        ff.residue_templates = templates;
        ff.build_indices();
        ff
    }

    /// The template XXX of the chain tests: N, CA, C, bonded N-CA and CA-C, linked at N and C.
    fn xxx() -> ResidueTemplate {
        template(
            "XXX",
            &[("N", "N"), ("CA", "C"), ("C", "C")],
            &[("N", "CA"), ("CA", "C")],
            &["N", "C"],
        )
    }

    /// A residue XXX of chain A, numbered `seq`, with its N, CA and C at height `y` along the x axis.
    fn xxx_residue(seq: i32, y: f32) -> Vec<AtomRecord> {
        vec![
            atom("N", "XXX", "A", seq, [0.0, y, 0.0]),
            atom("CA", "XXX", "A", seq, [1.46, y, 0.0]),
            atom("C", "XXX", "A", seq, [2.0, y + 1.4, 0.0]),
        ]
    }

    fn has_bond(bonds: &[[usize; 2]], i: usize, j: usize) -> bool {
        let pair = [i.min(j), i.max(j)];
        bonds.contains(&pair)
    }

    fn touches_between(
        bonds: &[[usize; 2]],
        a: std::ops::Range<usize>,
        b: std::ops::Range<usize>,
    ) -> bool {
        bonds
            .iter()
            .any(|&[i, j]| (a.contains(&i) && b.contains(&j)) || (a.contains(&j) && b.contains(&i)))
    }

    #[test]
    fn chain_gap_gets_no_link_and_both_residues_are_reported() {
        // C of residue 0 and N of residue 1 are 6 Å apart: a gap.
        let mut atoms = xxx_residue(1, 0.0);
        atoms.extend(xxx_residue(2, 0.0).into_iter().map(|mut a| {
            a.x += 8.0;
            a
        }));
        let processed = structure_of(atoms);
        let ff = ff_with(vec![xxx()]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            !has_bond(&bonds, 2, 3),
            "C of residue 0 and N of residue 1 must not be linked"
        );
        assert!(
            has_bond(&bonds, 0, 1) && has_bond(&bonds, 1, 2),
            "template bonds are kept"
        );

        let params =
            parameterize_with_template_bonds(&processed, &ff, &ParamOptions::default()).unwrap();
        let reported: Vec<usize> = params
            .unmatched_template_residues
            .iter()
            .map(|r| r.0)
            .collect();
        assert_eq!(
            reported,
            vec![0, 1],
            "both residues on either side of the gap are reported"
        );
    }

    #[test]
    fn consecutive_residues_are_linked_when_c_and_n_are_close() {
        // C of residue 0 at (2.0, 1.4, 0); N of residue 1 at (3.3, 1.4, 0): 1.3 Å.
        let mut atoms = xxx_residue(1, 0.0);
        atoms.extend(xxx_residue(2, 0.0).into_iter().map(|mut a| {
            a.x += 3.3;
            a.y += 1.4;
            a
        }));
        let processed = structure_of(atoms);
        let ff = ff_with(vec![xxx()]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            has_bond(&bonds, 2, 3),
            "C-N of consecutive residues at 1.3 Å is a link"
        );
    }

    #[test]
    fn two_close_atoms_of_non_neighbouring_residues_get_no_bond() {
        // Residue 0 and residue 2 have CA atoms 1.0 Å apart; residue 1 lies between them.
        let mut residue_2 = xxx_residue(3, 0.0);
        for a in &mut residue_2 {
            a.z = 1.0;
        }
        let mut atoms = xxx_residue(1, 0.0);
        atoms.extend(xxx_residue(2, 20.0));
        atoms.extend(residue_2);
        let processed = structure_of(atoms);
        let ff = ff_with(vec![xxx()]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            !touches_between(&bonds, 0..3, 6..9),
            "atoms of residues 0 and 2 must not be bonded by distance"
        );
    }

    #[test]
    fn solvent_close_to_protein_gets_no_bond() {
        // Protein residue XXX at the origin; a water O 1.5 Å from its CA.
        let mut atoms = xxx_residue(1, 0.0);
        // Solvent is read from HETATM records.
        for (name, at) in [
            ("O", [2.96, 0.0, 0.0]),
            ("H1", [3.9, 0.0, 0.0]),
            ("H2", [2.6, 0.9, 0.0]),
        ] {
            atoms.push(AtomRecord {
                is_hetatm: true,
                ..atom(name, "HOH", "A", 50, at)
            });
        }
        let processed = structure_of(atoms);
        assert_eq!(processed.solvent_atoms, vec![3, 4, 5], "HOH is solvent");
        let ff = ff_with(vec![xxx()]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            !touches_between(&bonds, 0..3, 3..6),
            "solvent must not bond to protein"
        );
        assert!(
            has_bond(&bonds, 3, 4),
            "water O-H is bonded inside its molecule"
        );
    }

    #[test]
    fn unknown_atom_name_in_a_known_residue_keeps_a_distance_bond() {
        // HX is not in XXX; it sits 1.09 Å from CA.
        let mut atoms = xxx_residue(1, 0.0);
        atoms.push(atom("HX", "XXX", "A", 1, [1.46, 1.09, 0.0]));
        let processed = structure_of(atoms);
        let ff = ff_with(vec![xxx()]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(has_bond(&bonds, 1, 3), "HX keeps its distance bond to CA");
    }

    #[test]
    fn residue_without_template_keeps_its_distance_bonds() {
        // YYY has no template in the force field; P-Q at 1.5 Å.
        let atoms = vec![
            atom("P", "YYY", "A", 1, [10.0, 0.0, 0.0]),
            atom("Q", "YYY", "A", 1, [11.5, 0.0, 0.0]),
        ];
        let processed = structure_of(atoms);
        let ff = ff_with(vec![xxx()]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            has_bond(&bonds, 0, 1),
            "a residue without a template uses distances"
        );
    }

    #[test]
    fn disulfide_is_found_and_a_third_sg_near_it_is_not_bonded() {
        let cys = template(
            "CYS",
            &[("N", "N"), ("CA", "C"), ("CB", "C"), ("SG", "S")],
            &[("N", "CA"), ("CA", "CB"), ("CB", "SG")],
            &[],
        );
        // Each residue: N, CA, CB, SG (indices 4r..4r+4). SG of residue 0 at the origin,
        // residue 1's SG 2.05 Å away, residue 2's SG 2.5 Å from residue 0's (and 3.2 from 1's).
        let sg_at = [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0], [0.0, 2.5, 0.0]];
        let mut atoms = Vec::new();
        for (r, sg) in sg_at.iter().enumerate() {
            let seq = r as i32 + 1;
            atoms.push(atom("N", "CYS", "A", seq, [sg[0], sg[1] + 3.0, 0.0]));
            atoms.push(atom("CA", "CYS", "A", seq, [sg[0], sg[1] + 2.0, 0.0]));
            atoms.push(atom("CB", "CYS", "A", seq, [sg[0], sg[1] + 1.0, 0.0]));
            atoms.push(atom("SG", "CYS", "A", seq, *sg));
        }
        let processed = structure_of(atoms);
        let ff = ff_with(vec![cys]);
        let (bonds, _) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            has_bond(&bonds, 3, 7),
            "SG of residues 0 and 1 form a disulfide"
        );
        assert!(
            !has_bond(&bonds, 3, 11),
            "one disulfide per SG: residue 2 is not bonded to 0"
        );
        assert!(
            !has_bond(&bonds, 7, 11),
            "one disulfide per SG: residue 2 is not bonded to 1"
        );
    }

    #[test]
    fn misplaced_atom_gets_its_template_bond_and_the_residue_is_listed() {
        // C sits 1.2 Å from N and 2.7 Å from CA: distances give N-C, the template gives CA-C.
        let mut atoms = xxx_residue(1, 0.0);
        (atoms[2].x, atoms[2].y) = (-1.2, 0.0);
        let processed = structure_of(atoms);
        let ff = ff_with(vec![xxx()]);
        let (bonds, by_name) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert_eq!(bonds.len(), 2, "{bonds:?}");
        assert!(
            has_bond(&bonds, 0, 1) && has_bond(&bonds, 1, 2),
            "{bonds:?}"
        );
        assert_eq!(by_name.len(), 1);

        let params =
            parameterize_with_template_bonds(&processed, &ff, &ParamOptions::default()).unwrap();
        let [(index, name, reason)] = &params.unmatched_template_residues[..] else {
            panic!("{:?}", params.unmatched_template_residues);
        };
        assert_eq!((*index, name.as_str()), (0, "XXX"));
        assert!(
            reason.ends_with("bonds taken from the template by atom name"),
            "{reason}"
        );
    }

    #[test]
    fn crossed_names_of_equivalent_atoms_keep_the_real_bonds() {
        // CA with two equivalent arms, C1-S1 and C2-S2. The names S1 and S2 are crossed, so the
        // bonds by name would be 4 Å long.
        let arms = template(
            "ARM",
            &[
                ("CA", "C"),
                ("C1", "C"),
                ("C2", "C"),
                ("S1", "S"),
                ("S2", "S"),
            ],
            &[("CA", "C1"), ("CA", "C2"), ("C1", "S1"), ("C2", "S2")],
            &[],
        );
        let processed = structure_of(vec![
            atom("CA", "ARM", "A", 1, [0.0, 0.0, 0.0]),
            atom("C1", "ARM", "A", 1, [1.5, 0.0, 0.0]),
            atom("C2", "ARM", "A", 1, [-1.5, 0.0, 0.0]),
            atom("S2", "ARM", "A", 1, [3.3, 0.0, 0.0]),
            atom("S1", "ARM", "A", 1, [-3.3, 0.0, 0.0]),
        ]);
        let ff = ff_with(vec![arms]);
        let (bonds, by_name) = template_bonds(&processed, &ff, &ParamOptions::default());
        assert!(
            has_bond(&bonds, 1, 3) && has_bond(&bonds, 2, 4),
            "{bonds:?}"
        );
        assert_eq!(bonds.len(), 4, "{bonds:?}");
        assert!(by_name.is_empty(), "{by_name:?}");
    }

    /// The bonds and the reasons for `atoms` with `templates`.
    fn run(
        atoms: Vec<AtomRecord>,
        templates: Vec<ResidueTemplate>,
    ) -> (Vec<[usize; 2]>, Vec<(usize, String)>) {
        template_bonds(
            &structure_of(atoms),
            &ff_with(templates),
            &ParamOptions::default(),
        )
    }

    /// Two residues XXX, the N of the second at `distance` from the C of the first.
    fn linked_pair(distance: f32, second_chain: &str) -> Vec<AtomRecord> {
        let mut atoms = xxx_residue(1, 0.0);
        atoms.extend(xxx_residue(2, 0.0).into_iter().map(|mut a| {
            a.x += 2.0 + distance;
            a.y += 1.4;
            a.chain_id = second_chain.to_string();
            a
        }));
        atoms
    }

    #[test]
    fn peptide_link_limit_is_gemmis_and_holds_only_inside_a_chain() {
        for (distance, chain, linked) in [(2.00, "A", true), (2.02, "A", false), (1.33, "B", false)]
        {
            let (bonds, _) = run(linked_pair(distance, chain), vec![xxx()]);
            assert_eq!(
                has_bond(&bonds, 2, 3),
                linked,
                "{distance} Å, chain {chain}"
            );
        }
    }

    #[test]
    fn nucleotide_link_limit_is_gemmis() {
        let nuc = || {
            template(
                "NUC",
                &[("P", "P"), ("O3'", "O")],
                &[("P", "O3'")],
                &["P", "O3'"],
            )
        };
        for (distance, linked) in [(2.39, true), (2.41, false)] {
            let atoms = vec![
                atom("P", "NUC", "A", 1, [0.0, 0.0, 0.0]),
                atom("O3'", "NUC", "A", 1, [1.6, 0.0, 0.0]),
                atom("P", "NUC", "A", 2, [1.6 + distance, 0.0, 0.0]),
                atom("O3'", "NUC", "A", 2, [3.2 + distance, 0.0, 0.0]),
            ];
            let (bonds, _) = run(atoms, vec![nuc()]);
            assert_eq!(has_bond(&bonds, 1, 2), linked, "{distance} Å");
        }
    }

    #[test]
    fn disulfide_needs_cysteines_without_hg_under_three_angstrom() {
        let thiol = |name: &str, hg: bool| {
            let (mut atoms, mut bonds) = (vec![("CB", "C"), ("SG", "S")], vec![("CB", "SG")]);
            if hg {
                atoms.push(("HG", "H"));
                bonds.push(("SG", "HG"));
            }
            template(name, &atoms, &bonds, &[])
        };
        for (name, hg, distance, bonded) in [
            ("CYS", false, 2.95, true),
            ("CYX", false, 2.95, true),
            ("CYS", false, 3.05, false),
            ("CYS", true, 2.05, false),
            ("MCY", false, 2.05, false),
        ] {
            let mut atoms = Vec::new();
            for (seq, x, out) in [(1, 0.0, -1.0), (9, distance, 1.0)] {
                atoms.push(atom("CB", name, "A", seq, [x + 1.8 * out, 0.0, 0.0]));
                atoms.push(atom("SG", name, "A", seq, [x, 0.0, 0.0]));
                if hg {
                    atoms.push(atom("HG", name, "A", seq, [x, 1.3 * out, 0.0]));
                }
            }
            let second_sg = if hg { 4 } else { 3 };
            let (bonds, reasons) = run(atoms, vec![thiol(name, hg)]);
            assert_eq!(
                has_bond(&bonds, 1, second_sg),
                bonded,
                "{name}, HG {hg}, {distance} Å"
            );
            // Two sulfurs this close with no bond between them are reported.
            let contact = !bonded && distance < 2.7;
            let reported = reasons
                .iter()
                .filter(|(_, reason)| reason.contains("SG is within bonding distance"))
                .count();
            assert_eq!(reported, if contact { 2 } else { 0 }, "{reasons:?}");
        }
    }

    #[test]
    fn unlinked_crosslink_is_reported_on_both_residues() {
        // C of residue 3 is 1.33 Å from N of residue 1, as in a cyclic peptide.
        let mut last = xxx_residue(3, 0.0);
        last[2] = atom("C", "XXX", "A", 3, [-1.33, 0.0, 0.0]);
        last[1] = atom("CA", "XXX", "A", 3, [-2.8, 0.0, 0.0]);
        last[0] = atom("N", "XXX", "A", 3, [-4.2, 0.0, 0.0]);
        let mut atoms = xxx_residue(1, 0.0);
        atoms.extend(xxx_residue(2, 20.0));
        atoms.extend(last);
        let (bonds, reasons) = run(atoms, vec![xxx()]);
        assert!(!has_bond(&bonds, 0, 8), "{bonds:?}");
        assert_eq!(
            reasons,
            vec![
                (
                    0,
                    "N is within bonding distance of A XXX3 C and is not bonded to it".to_string()
                ),
                (
                    2,
                    "C is within bonding distance of A XXX1 N and is not bonded to it".to_string()
                ),
            ]
        );
    }

    #[test]
    fn stretched_bond_of_h_named_h1_in_the_template_is_kept() {
        // The file names H, the template H1, as at an N-terminus. N-H is stretched to 1.4 Å.
        for (in_file, in_template) in [("H", "H1"), ("H1", "H")] {
            let amine = template(
                "AMN",
                &[("N", "N"), ("CA", "C"), (in_template, "H")],
                &[("N", "CA"), ("N", in_template)],
                &[],
            );
            let (bonds, reasons) = run(
                vec![
                    atom("N", "AMN", "A", 1, [0.0, 0.0, 0.0]),
                    atom("CA", "AMN", "A", 1, [1.46, 0.0, 0.0]),
                    atom(in_file, "AMN", "A", 1, [-1.4, 0.0, 0.0]),
                ],
                vec![amine],
            );
            assert!(has_bond(&bonds, 0, 2), "{in_file}: {bonds:?}");
            assert_eq!(reasons.len(), 1, "{reasons:?}");
        }
    }

    #[test]
    fn crossed_names_of_different_atoms_give_the_bonds_by_name_and_are_listed() {
        // N-C1-C2-C3 in the template. C1 and C2 are crossed: the distance graph still fits.
        let chain = template(
            "CHN",
            &[("N", "N"), ("C1", "C"), ("C2", "C"), ("C3", "C")],
            &[("N", "C1"), ("C1", "C2"), ("C2", "C3")],
            &[],
        );
        let (bonds, reasons) = run(
            vec![
                atom("N", "CHN", "A", 1, [0.0, 0.0, 0.0]),
                atom("C2", "CHN", "A", 1, [1.5, 0.0, 0.0]),
                atom("C1", "CHN", "A", 1, [3.0, 0.0, 0.0]),
                atom("C3", "CHN", "A", 1, [4.5, 0.0, 0.0]),
            ],
            vec![chain],
        );
        assert_eq!(bonds.len(), 3, "{bonds:?}");
        assert!(
            has_bond(&bonds, 0, 2) && has_bond(&bonds, 1, 3),
            "{bonds:?}"
        );
        assert_eq!(
            reasons,
            vec![(
                0,
                format!("atom C2 is at the place of template atom C1{BY_NAME}")
            )]
        );
    }

    #[test]
    fn a_chain_gap_and_a_misplaced_atom_are_both_reported() {
        // Residue 1 has its C on the far side of N, and residue 2 is 20 Å away.
        let mut atoms = xxx_residue(1, 0.0);
        (atoms[2].x, atoms[2].y) = (-1.2, 0.0);
        atoms.extend(xxx_residue(2, 20.0));
        let params = parameterize_with_template_bonds(
            &structure_of(atoms),
            &ff_with(vec![xxx()]),
            &ParamOptions::default(),
        )
        .unwrap();
        let [(0, _, first), (1, _, second)] = &params.unmatched_template_residues[..] else {
            panic!("{:?}", params.unmatched_template_residues);
        };
        assert!(
            first.contains("chain gap") && first.ends_with(BY_NAME),
            "{first}"
        );
        assert_eq!(second, "external bonds ignored: chain gap or open end");
    }

    #[test]
    fn no_link_is_made_to_a_residue_without_a_template() {
        // C to N is 1.95 Å: under the link limit, over the distance limit of 1.91 Å.
        let mut atoms = linked_pair(1.95, "A");
        assert!(has_bond(&run(atoms.clone(), vec![xxx()]).0, 2, 3));
        for a in &mut atoms[3..] {
            a.res_name = "ZZZ".to_string();
        }
        assert!(!has_bond(&run(atoms, vec![xxx()]).0, 2, 3));
    }

    /// Water molecules with O at each position, as HETATM records.
    fn waters(at: &[[f32; 3]]) -> Vec<AtomRecord> {
        let mut atoms = Vec::new();
        for (w, o) in at.iter().enumerate() {
            for (name, d) in [
                ("O", [0.0, 0.0]),
                ("H1", [0.96, 0.0]),
                ("H2", [-0.24, 0.93]),
            ] {
                atoms.push(AtomRecord {
                    is_hetatm: true,
                    ..atom(
                        name,
                        "HOH",
                        "W",
                        w as i32 + 1,
                        [o[0] + d[0], o[1] + d[1], o[2]],
                    )
                });
            }
        }
        atoms
    }

    #[test]
    fn two_water_molecules_are_not_bonded_to_each_other() {
        let (bonds, _) = run(waters(&[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]), vec![xxx()]);
        assert!(!touches_between(&bonds, 0..3, 3..6), "{bonds:?}");
        assert_eq!(bonds.len(), 4, "{bonds:?}");
    }

    #[test]
    fn strict_mode_lists_water_bonds_and_angles_but_does_not_refuse_them() {
        let processed = structure_of(waters(&[[0.0, 0.0, 0.0]]));
        let params =
            parameterize_with_template_bonds(&processed, &ff_with(vec![]), &options(true)).unwrap();
        assert_eq!(params.missing_bond_params.len(), 2);
        assert_eq!(params.missing_angle_params.len(), 1);
    }

    fn options(strict: bool) -> ParamOptions {
        ParamOptions {
            strict,
            ..ParamOptions::default()
        }
    }

    #[test]
    fn strict_mode_refuses_a_bond_without_a_parameter_and_lists_it_otherwise() {
        let processed = structure_of(xxx_residue(1, 0.0));
        let ff = ff_with(vec![xxx()]);

        let lax = parameterize_with_template_bonds(&processed, &ff, &options(false)).unwrap();
        assert_eq!(lax.missing_bond_params.len(), 2, "both bonds are listed");

        match parameterize_with_template_bonds(&processed, &ff, &options(true)) {
            Err(ParamError::MissingBondParams(n)) => assert_eq!(n, 2),
            other => panic!("expected MissingBondParams, got {other:?}"),
        }
    }

    #[test]
    fn strict_mode_refuses_an_angle_without_a_parameter_and_lists_it_otherwise() {
        let processed = structure_of(xxx_residue(1, 0.0));
        let mut ff = ff_with(vec![xxx()]);
        for (c1, c2) in [("N", "C"), ("C", "C")] {
            ff.harmonic_bonds.push(HarmonicBondParam {
                class1: c1.to_string(),
                class2: c2.to_string(),
                kind1: KeyKind::Type,
                kind2: KeyKind::Type,
                k: 1000.0,
                length: 0.15,
            });
        }
        ff.build_indices();

        let lax = parameterize_with_template_bonds(&processed, &ff, &options(false)).unwrap();
        assert!(
            lax.missing_bond_params.is_empty(),
            "every bond has a parameter"
        );
        assert_eq!(lax.missing_angle_params.len(), 1, "the one angle is listed");

        match parameterize_with_template_bonds(&processed, &ff, &options(true)) {
            Err(ParamError::MissingAngleParams(n)) => assert_eq!(n, 1),
            other => panic!("expected MissingAngleParams, got {other:?}"),
        }
    }
}
