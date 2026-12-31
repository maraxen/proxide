//! Water from the force-field file (FR-8 to FR-10).
//!
//! A file whose residues include a water template (one O, two H and otherwise only massless
//! sites, found by composition and not by name) gives its own charges, Lennard-Jones values,
//! types and classes to every water of the structure. Without such a template the built-in
//! models of [`crate::physics::water`] apply to HETATM water, as before.

use std::collections::HashMap;

use proxide_core::chem::masses::is_hydrogen;
use proxide_core::forcefield::{ForceField, ResidueTemplate};
use proxide_core::processing::residues::{ResidueInfo, SOLVENT_RESIDUE_NAMES};
use proxide_core::processing::ProcessedStructure;

use super::md_params::ParamError;
use super::template_match::{template_graph, TemplateMatchError};

/// What a site of a water template is: the oxygen, a hydrogen, or a massless site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiteRole {
    Oxygen,
    Hydrogen,
    Massless,
}

/// One site of a water template, with the values the template gives it.
#[derive(Debug, Clone)]
pub struct WaterSite {
    /// Index of the site in `template.atoms`.
    pub template_index: usize,
    pub atom_type: String,
    pub charge: Option<f32>,
    pub role: SiteRole,
}

/// The shape of a residue template with respect to water.
enum Shape {
    /// Not a water, and not one proxide can tell apart from one: no error is raised for it.
    NotWater,
    /// One O, two H and only massless sites.
    Water(Vec<WaterSite>),
    /// One O, two H and a site that has mass; carries the name of that site.
    MassSite(String),
    /// A water with a site proxide cannot identify: its atom type is not in the file, or it has
    /// mass and no element. Carries the site name and its atom type.
    Undetermined { site: String, atom_type: String },
}

/// Is `name` a residue name that counts as water (every name of `SOLVENT_RESIDUE_NAMES`)?
pub fn is_water_name(name: &str) -> bool {
    SOLVENT_RESIDUE_NAMES.contains(&name)
}

/// Does the structure have water, as HETATM solvent or as an ATOM-record residue named like water?
pub fn structure_has_water(processed: &ProcessedStructure) -> bool {
    !processed.solvent_atoms.is_empty()
        || processed
            .residue_info
            .iter()
            .any(|r| is_water_name(&r.res_name))
}

/// Is this ATOM-record residue water that the water template parameterizes (so that the
/// residue-template loop leaves it alone)?
pub fn is_own_water_residue(info: &ResidueInfo, own_water: bool) -> bool {
    own_water && is_water_name(&info.res_name)
}

/// How one site of a template is classified for the water shape.
enum Kind {
    Oxygen,
    Hydrogen,
    Massless,
    /// Known element other than O or H, with mass: a massful site.
    Massful(String),
    /// Atom type missing from the file, or mass with no element: proxide cannot identify it.
    Undetermined(String),
}

fn shape(template: &ResidueTemplate, ff: &ForceField) -> Shape {
    let mut kinds: Vec<(&str, Kind)> = Vec::with_capacity(template.atoms.len());
    let mut n_oxygen = 0usize;
    let mut n_hydrogen = 0usize;
    let mut missing_type = false;
    for atom in &template.atoms {
        let kind = match ff.get_atom_type(&atom.atom_type) {
            None => {
                missing_type = true;
                Kind::Undetermined(atom.atom_type.clone())
            }
            Some(at) => {
                let element = at.element.trim().to_uppercase();
                if element.is_empty() && at.mass > 0.0 {
                    Kind::Undetermined(atom.atom_type.clone())
                } else if element == "O" {
                    n_oxygen += 1;
                    Kind::Oxygen
                } else if is_hydrogen(&element) {
                    n_hydrogen += 1;
                    Kind::Hydrogen
                } else if at.mass > 0.0 {
                    Kind::Massful(atom.name.clone())
                } else {
                    Kind::Massless
                }
            }
        };
        kinds.push((atom.name.as_str(), kind));
    }
    let undetermined = kinds.iter().find_map(|(name, kind)| match kind {
        Kind::Undetermined(atom_type) => Some(((*name).to_string(), atom_type.clone())),
        _ => None,
    });
    let determined_water = n_oxygen == 1 && n_hydrogen == 2;
    match undetermined {
        // Oxygen and both hydrogens are known: the template is a water by composition. Its
        // other sites are massless, or massful (an element-less massful site included).
        Some(_) if determined_water && !missing_type => massful_shape(template, &kinds),
        None => {
            if determined_water {
                massful_shape(template, &kinds)
            } else {
                Shape::NotWater
            }
        }
        // A site that cannot be identified: the template could be a water if the rest fits one.
        Some((site, atom_type)) => {
            let known_massful = kinds
                .iter()
                .any(|(_, kind)| matches!(kind, Kind::Massful(_)));
            // With no known O or H, only the name can say that it is a water.
            let resembles_water = n_oxygen + n_hydrogen > 0 || is_water_name(&template.name);
            if resembles_water
                && template.atoms.len() >= 3
                && n_oxygen <= 1
                && n_hydrogen <= 2
                && !known_massful
            {
                Shape::Undetermined { site, atom_type }
            } else {
                Shape::NotWater
            }
        }
    }
}

/// The water or massful shape of a template with one O and two known H.
fn massful_shape(template: &ResidueTemplate, kinds: &[(&str, Kind)]) -> Shape {
    let massful = kinds.iter().find_map(|(_, kind)| match kind {
        Kind::Massful(name) => Some(name.clone()),
        _ => None,
    });
    if let Some(name) = massful {
        return Shape::MassSite(name);
    }
    // An element-less massful site (for example swm4ndp's OD) is a massful site, not a water site.
    if let Some((name, _)) = kinds.iter().find_map(|(name, kind)| match kind {
        Kind::Undetermined(atom_type) => Some(((*name).to_string(), atom_type.clone())),
        _ => None,
    }) {
        return Shape::MassSite(name);
    }
    let sites = template
        .atoms
        .iter()
        .enumerate()
        .map(|(template_index, atom)| WaterSite {
            template_index,
            atom_type: atom.atom_type.clone(),
            charge: atom.charge,
            role: match kinds[template_index].1 {
                Kind::Oxygen => SiteRole::Oxygen,
                Kind::Hydrogen => SiteRole::Hydrogen,
                _ => SiteRole::Massless,
            },
        })
        .collect();
    Shape::Water(sites)
}

/// The sites of `template` when it is a water template, else an empty list.
pub fn water_sites(template: &ResidueTemplate, ff: &ForceField) -> Vec<WaterSite> {
    match shape(template, ff) {
        Shape::Water(sites) => sites,
        Shape::NotWater | Shape::MassSite(_) | Shape::Undetermined { .. } => Vec::new(),
    }
}

/// The atoms of a template by element, for the message about one that is not a water.
fn composition(template: &ResidueTemplate, ff: &ForceField) -> String {
    let (mut n_oxygen, mut n_hydrogen) = (0usize, 0usize);
    for atom in &template.atoms {
        if let Some(at) = ff.get_atom_type(&atom.atom_type) {
            let element = at.element.trim();
            if element.eq_ignore_ascii_case("O") {
                n_oxygen += 1;
            } else if is_hydrogen(element) {
                n_hydrogen += 1;
            }
        }
    }
    let other = template.atoms.len() - n_oxygen - n_hydrogen;
    format!("{n_oxygen} O, {n_hydrogen} H and {other} other atoms")
}

/// What a water template gives each site, for comparing two templates: name, type, charge.
fn signature(template: &ResidueTemplate) -> Vec<(&str, &str, Option<f32>)> {
    let mut sig: Vec<(&str, &str, Option<f32>)> = template
        .atoms
        .iter()
        .map(|a| (a.name.as_str(), a.atom_type.as_str(), a.charge))
        .collect();
    sig.sort_by(|x, y| x.0.cmp(y.0));
    sig
}

/// The water template of `ff` for a structure, or None when the structure has no water or the
/// file has none (FR-8).
///
/// Only when the structure has water: a template with a massful extra site is refused, and two
/// water templates that differ (in the name, type or charge of a site) are refused. Two that
/// are the same in every site are not a conflict; the first in file order is used.
pub fn water_template<'a>(
    processed: &ProcessedStructure,
    ff: &'a ForceField,
) -> Result<Option<&'a ResidueTemplate>, ParamError> {
    if !structure_has_water(processed) {
        return Ok(None);
    }
    let mut found: Vec<&'a ResidueTemplate> = Vec::new();
    // A template of another name that could be a water. It matters only without a correct one.
    let mut undetermined: Option<ParamError> = None;
    for template in &ff.residue_templates {
        match shape(template, ff) {
            // The file means to define water here, so the built-in model must not replace it.
            Shape::NotWater if is_water_name(&template.name) => {
                return Err(ParamError::WaterTemplateMalformed {
                    force_field: ff.name.clone(),
                    template: template.name.clone(),
                    composition: composition(template, ff),
                })
            }
            Shape::NotWater => {}
            Shape::Undetermined { site, atom_type } => {
                let error = ParamError::WaterTemplateUndetermined {
                    force_field: ff.name.clone(),
                    template: template.name.clone(),
                    site,
                    atom_type,
                };
                if is_water_name(&template.name) {
                    return Err(error);
                }
                undetermined.get_or_insert(error);
            }
            Shape::MassSite(site) => {
                return Err(ParamError::WaterTemplateMassSite {
                    force_field: ff.name.clone(),
                    template: template.name.clone(),
                    site,
                })
            }
            Shape::Water(_) => found.push(template),
        }
    }
    let Some(&first) = found.first() else {
        return undetermined.map_or(Ok(None), Err);
    };
    for &other in &found[1..] {
        if signature(other) != signature(first) {
            return Err(ParamError::WaterTemplateAmbiguous {
                force_field: ff.name.clone(),
                first: first.name.clone(),
                second: other.name.clone(),
            });
        }
    }
    // A bond to an atom the template lacks is an error, as for any residue template. A massless
    // site has no element, which is allowed here, so only the bond check is applied.
    if let Err(TemplateMatchError::InvalidTemplate(detail)) = template_graph(first, ff) {
        return Err(ParamError::InvalidTemplateMatch {
            template: first.name.clone(),
            detail,
        });
    }
    Ok(Some(first))
}

/// Why a water does not fit its template, for the residue report of an ATOM-record water.
pub fn misfit_reason(
    template: &ResidueTemplate,
    oxygen_sites: &[&WaterSite],
    hydrogen_sites: &[&WaterSite],
    massless_sites: &[&WaterSite],
    found: (usize, usize, usize),
    other: &[(String, String)],
) -> String {
    let (n_o, n_h, n_m) = found;
    let mut parts = Vec::new();
    for (name, element) in other {
        parts.push(format!(
            "atom {name} has element {element}, which is not a site of template {}",
            template.name
        ));
    }
    if n_o != oxygen_sites.len() || n_h != hydrogen_sites.len() {
        parts.push(format!(
            "the water has {n_o} O and {n_h} H, and the template {} has {} O and {} H",
            template.name,
            oxygen_sites.len(),
            hydrogen_sites.len()
        ));
    }
    for site in massless_sites.iter().skip(n_m) {
        parts.push(format!(
            "{}:{} without an element has no atom in this water",
            template.name, template.atoms[site.template_index].name
        ));
    }
    if n_m > massless_sites.len() {
        parts.push(format!(
            "the water has {n_m} atom(s) with no element for {} massless site(s) of {}",
            massless_sites.len(),
            template.name
        ));
    }
    format!("water does not fit its template: {}", parts.join("; "))
}

/// The water molecules of the structure, as atom indices in file order.
///
/// HETATM solvent is grouped by chain, residue number and insertion code. ATOM-record water is
/// one molecule per residue, and it is listed only when `own_water` is set (the file has a
/// water template); otherwise it stays with the residue templates, as before.
pub fn water_molecules(processed: &ProcessedStructure, own_water: bool) -> Vec<Vec<usize>> {
    let raw = &processed.raw_atoms;
    let mut index = HashMap::new();
    let mut molecules: Vec<Vec<usize>> = Vec::new();
    for &a in &processed.solvent_atoms {
        let key = (
            raw.chain_ids[a].as_str(),
            raw.res_ids[a],
            raw.insertion_codes[a],
        );
        let m = *index.entry(key).or_insert_with(|| {
            molecules.push(Vec::new());
            molecules.len() - 1
        });
        molecules[m].push(a);
    }
    if own_water {
        for info in &processed.residue_info {
            if is_own_water_residue(info, true) {
                molecules.push((info.start_atom..info.start_atom + info.num_atoms).collect());
            }
        }
    }
    molecules
}

#[cfg(test)]
mod tests {
    use super::{shape, water_sites, Shape, SiteRole};
    use crate::physics::md_params::{parameterize_structure, ParamError, ParamOptions};
    use crate::physics::template_topology::{parameterize_with_template_bonds, template_bonds};
    use proxide_core::forcefield::{
        AtomType, Bond, ForceField, NonbondedParam, ResidueAtom, ResidueTemplate, Topology,
    };
    use proxide_core::processing::ProcessedStructure;
    use proxide_core::structure::{AtomRecord, RawAtomData};

    /// One site of a water template: name, element ("" for a massless site), mass, charge.
    #[derive(Clone, Copy)]
    struct Site {
        name: &'static str,
        element: &'static str,
        mass: f32,
        charge: f32,
    }

    const O: Site = Site {
        name: "O",
        element: "O",
        mass: 15.999,
        charge: -0.8,
    };
    const H1: Site = Site {
        name: "H1",
        element: "H",
        mass: 1.008,
        charge: 0.4,
    };
    const H2: Site = Site {
        name: "H2",
        element: "H",
        mass: 1.008,
        charge: 0.4,
    };
    const M: Site = Site {
        name: "M",
        element: "",
        mass: 0.0,
        charge: -0.2,
    };

    /// Sigma and epsilon of each element in the test force field, in nm and kJ/mol. They are
    /// not the built-in TIP3P values, so a test that gets those has used the built-in model.
    const O_SIGMA: f32 = 0.3;
    const O_EPS: f32 = 0.6;
    const H_SIGMA: f32 = 0.1;
    const M_SIGMA: f32 = 0.2;

    /// A force field with one water template per entry of `templates` (name and sites). The
    /// atom type of a site is its name in every template, so templates that differ only in
    /// their charges share their types.
    fn water_ff(templates: &[(&str, &[Site])]) -> ForceField {
        let mut ff = ForceField::new("test-water-ff".to_string());
        for (_, sites) in templates {
            for s in sites.iter() {
                if ff.atom_types.iter().any(|t| t.name == s.name) {
                    continue;
                }
                ff.atom_types.push(AtomType {
                    name: s.name.to_string(),
                    class: s.name.to_string(),
                    element: s.element.to_string(),
                    mass: s.mass,
                    charge: None,
                });
                let (sigma, epsilon) = match s.element {
                    "O" => (O_SIGMA, O_EPS),
                    "H" => (H_SIGMA, 0.0),
                    _ => (M_SIGMA, 0.0),
                };
                ff.nonbonded_params.push(NonbondedParam {
                    atom_type: s.name.to_string(),
                    by_class: false,
                    charge: None,
                    sigma,
                    epsilon,
                });
            }
        }
        for (template, sites) in templates {
            ff.residue_templates.push(ResidueTemplate {
                name: template.to_string(),
                atoms: sites
                    .iter()
                    .map(|s| ResidueAtom {
                        name: s.name.to_string(),
                        atom_type: s.name.to_string(),
                        charge: Some(s.charge),
                    })
                    .collect(),
                bonds: vec![],
                external_bonds: vec![],
                override_level: None,
            });
        }
        ff.build_indices();
        ff
    }

    fn atom(name: &str, element: &str, res: &str, res_seq: i32, at: [f32; 3]) -> AtomRecord {
        AtomRecord {
            atom_name: name.to_string(),
            res_name: res.to_string(),
            chain_id: "W".to_string(),
            res_seq,
            x: at[0],
            y: at[1],
            z: at[2],
            element: element.to_string(),
            ..AtomRecord::default()
        }
    }

    /// One water of residue name `res` at `origin`, with the given sites, as HETATM or ATOM.
    /// A massless site sits 0.9 Å from O: inside the distance rule's bonding range, so a bond to
    /// it can only come from the rule itself.
    fn water(
        sites: &[Site],
        res: &str,
        res_seq: i32,
        origin: [f32; 3],
        hetatm: bool,
    ) -> Vec<AtomRecord> {
        let geometry = [
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.2397, 0.9266, 0.0],
            [0.0, 0.9, 0.0],
            [0.0, 0.0, 0.9],
        ];
        sites
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let g = geometry[i];
                AtomRecord {
                    is_hetatm: hetatm,
                    ..atom(
                        s.name,
                        s.element,
                        res,
                        res_seq,
                        [origin[0] + g[0], origin[1] + g[1], origin[2] + g[2]],
                    )
                }
            })
            .collect()
    }

    fn structure_of(atoms: Vec<AtomRecord>) -> ProcessedStructure {
        let mut raw = RawAtomData::with_capacity(atoms.len());
        for a in atoms {
            raw.add_atom(a);
        }
        ProcessedStructure::from_raw(raw).unwrap()
    }

    fn opts(water_model: Option<&str>, strict: bool) -> ParamOptions {
        ParamOptions {
            water_model: water_model.map(str::to_string),
            strict,
            ..ParamOptions::default()
        }
    }

    const THREE: &[Site] = &[O, H1, H2];
    const FOUR: &[Site] = &[O, H1, H2, M];

    // ---- FR-8: the file's template gives the water ----

    #[test]
    fn file_template_replaces_the_builtin_water_for_hetatm_water() {
        // The built-in TIP3P has O charge -0.834. The file says -0.8, so the file must win.
        let ff = water_ff(&[("HOH", THREE)]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();

        assert_eq!(params.charges[0], -0.8, "O charge comes from the file");
        assert_eq!(params.charges[1], 0.4);
        // The file's values are already in nm and kJ/mol: no conversion may be applied to them.
        assert_eq!(params.sigmas[0], O_SIGMA, "O sigma in nm, unconverted");
        assert_eq!(
            params.epsilons[0], O_EPS,
            "O epsilon in kJ/mol, unconverted"
        );
        assert!(params.unparameterized_atoms.is_empty());
    }

    #[test]
    fn water_template_is_found_by_composition_for_every_solvent_name() {
        // The template is called TIP5X; the names are the ones in SOLVENT_RESIDUE_NAMES.
        let ff = water_ff(&[("TIP5X", THREE)]);
        for res in ["HOH", "WAT", "TIP3", "SOL", "DOD", "D2O", "HDO"] {
            let processed = structure_of(water(THREE, res, 1, [0.0; 3], true));
            let params =
                parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
            assert_eq!(params.charges[0], -0.8, "residue {res}");
            assert!(params.unparameterized_atoms.is_empty(), "residue {res}");
        }
    }

    #[test]
    fn atom_record_water_with_a_water_template_takes_the_template_values() {
        let ff = water_ff(&[("HOH", THREE)]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], false));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        assert_eq!(params.charges[0], -0.8);
        assert_eq!(params.sigmas[0], O_SIGMA);
    }

    #[test]
    fn hetatm_and_atom_record_waters_in_one_structure_both_take_the_template() {
        let ff = water_ff(&[("HOH", THREE)]);
        let mut atoms = water(THREE, "HOH", 1, [0.0; 3], true);
        atoms.extend(water(THREE, "HOH", 2, [10.0, 0.0, 0.0], false));
        let processed = structure_of(atoms);
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        for o in [0, 3] {
            assert_eq!(params.charges[o], -0.8, "O at {o}");
        }
        assert!(params.unparameterized_atoms.is_empty());
    }

    #[test]
    fn atom_record_water_without_a_water_template_is_unparameterized_as_before() {
        // Nothing changes for ATOM-record water when the file has no water template:
        // the built-in model applies to HETATM water only, as before this change.
        let ff = water_ff(&[]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], false));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        assert_eq!(params.unparameterized_atoms, vec![0, 1, 2]);
    }

    // ---- FR-9: refusals that name the options or the templates ----

    #[test]
    fn water_model_set_with_a_file_water_template_is_refused_when_water_is_present() {
        let ff = water_ff(&[("HOH", THREE)]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let err = parameterize_structure(
            &processed,
            &template_bonds_topology(&processed, &ff),
            &ff,
            &opts(Some("TIP3P"), false),
        )
        .expect_err("water_model and a file template must not both apply");
        let msg = err.to_string();
        assert!(
            matches!(err, ParamError::WaterModelWithTemplate { .. }),
            "{msg}"
        );
        assert!(msg.contains("water_model"), "{msg}");
        assert!(msg.contains("HOH"), "names the template: {msg}");
        assert!(msg.contains("test-water-ff"), "names the file: {msg}");
        assert!(msg.contains("remove"), "says to remove one: {msg}");
    }

    #[test]
    fn water_model_set_is_not_refused_when_the_structure_has_no_water() {
        let ff = water_ff(&[("HOH", THREE)]);
        let processed = structure_of(vec![atom("CA", "C", "ALA", 1, [0.0; 3])]);
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(Some("TIP3P"), false));
        assert!(params.is_ok(), "{:?}", params.err());
    }

    #[test]
    fn unknown_water_model_is_refused_when_the_structure_has_water() {
        let ff = water_ff(&[]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let err = parameterize_with_template_bonds(&processed, &ff, &opts(Some("XYZ"), false))
            .expect_err("an unknown name must raise, not only log a warning");
        assert!(
            matches!(err, ParamError::UnknownWaterModel(ref n) if n == "XYZ"),
            "{err}"
        );
        assert!(err.to_string().contains("XYZ"), "{err}");
    }

    #[test]
    fn unknown_water_model_is_not_refused_without_water() {
        let ff = water_ff(&[]);
        let processed = structure_of(vec![atom("CA", "C", "ALA", 1, [0.0; 3])]);
        assert!(
            parameterize_with_template_bonds(&processed, &ff, &opts(Some("XYZ"), false)).is_ok()
        );
    }

    #[test]
    fn two_different_water_templates_are_refused_when_the_structure_has_water() {
        // Same sites, but the O charge differs: the two templates parameterize water differently.
        let ff = water_ff(&[
            ("HOH", THREE),
            ("WAT", &[Site { charge: -0.7, ..O }, H1, H2]),
        ]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let err = parameterize_with_template_bonds(&processed, &ff, &opts(None, false))
            .expect_err("two different water templates must raise");
        let msg = err.to_string();
        assert!(
            matches!(err, ParamError::WaterTemplateAmbiguous { .. }),
            "{msg}"
        );
        assert!(
            msg.contains("HOH") && msg.contains("WAT"),
            "names both: {msg}"
        );
        assert!(msg.contains("test-water-ff"), "names the file: {msg}");
    }

    #[test]
    fn two_identical_water_templates_are_not_an_error() {
        let ff = water_ff(&[("HOH", THREE), ("TIP3", THREE)]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        assert_eq!(params.charges[0], -0.8);
    }

    #[test]
    fn two_different_water_templates_are_not_an_error_without_water() {
        let ff = water_ff(&[
            ("HOH", THREE),
            ("WAT", &[Site { charge: -0.7, ..O }, H1, H2]),
        ]);
        let processed = structure_of(vec![atom("CA", "C", "ALA", 1, [0.0; 3])]);
        assert!(parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).is_ok());
    }

    #[test]
    fn a_template_with_a_massful_extra_site_is_refused_when_the_structure_has_water() {
        // swm4ndp-like: O, H, H and a site that has mass ("OD"). Its sites cannot all be placed.
        // swm4ndp's OD: no element, and a mass of 0.4 (the file's own value).
        let od = Site {
            name: "OD",
            element: "",
            mass: 0.4,
            charge: 0.0,
        };
        let ff = water_ff(&[("HOH", &[O, H1, H2, od])]);
        let processed = structure_of(water(FOUR, "HOH", 1, [0.0; 3], true));
        let err = parameterize_with_template_bonds(&processed, &ff, &opts(None, false))
            .expect_err("a massful extra site must raise");
        let msg = err.to_string();
        assert!(
            matches!(err, ParamError::WaterTemplateMassSite { .. }),
            "{msg}"
        );
        assert!(msg.contains("OD") && msg.contains("HOH"), "{msg}");
    }

    #[test]
    fn a_template_with_a_massful_extra_site_is_fine_without_water() {
        // swm4ndp's OD: no element, and a mass of 0.4 (the file's own value).
        let od = Site {
            name: "OD",
            element: "",
            mass: 0.4,
            charge: 0.0,
        };
        let ff = water_ff(&[("HOH", &[O, H1, H2, od])]);
        let processed = structure_of(vec![atom("CA", "C", "ALA", 1, [0.0; 3])]);
        assert!(parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).is_ok());
    }

    // ---- FR-10: a water that does not fit is listed, never given another model ----

    #[test]
    fn three_atoms_against_a_four_site_template_are_unparameterized_and_strict_refuses() {
        let ff = water_ff(&[("TIP4", FOUR)]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        assert_eq!(
            params.unparameterized_atoms,
            vec![0, 1, 2],
            "all three are listed"
        );

        let err = parameterize_with_template_bonds(&processed, &ff, &opts(None, true))
            .expect_err("strict mode refuses a water that does not fit");
        assert!(matches!(err, ParamError::UnparameterizedAtoms(3)), "{err}");
    }

    #[test]
    fn a_complete_four_site_water_gets_the_template_values_on_every_site() {
        let ff = water_ff(&[("TIP4", FOUR)]);
        let processed = structure_of(water(FOUR, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        assert_eq!(params.charges, vec![-0.8, 0.4, 0.4, -0.2]);
        assert_eq!(
            params.sigmas[3], M_SIGMA,
            "the massless site takes its template sigma"
        );
        assert!(params.unparameterized_atoms.is_empty());
    }

    #[test]
    fn a_site_with_an_element_other_than_none_or_ep_is_not_a_massless_site() {
        // "LP" is an element label that is neither absent nor EP: the atom is a real atom of an
        // unknown kind, and the water does not fit. Nothing is given to it.
        let ff = water_ff(&[("TIP4", FOUR)]);
        let mut atoms = water(FOUR, "HOH", 1, [0.0; 3], true);
        atoms[3].element = "LP".to_string();
        let processed = structure_of(atoms);
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        assert_eq!(params.unparameterized_atoms, vec![0, 1, 2, 3]);
    }

    // ---- FR-8 and FR-10: bonds to massless sites ----

    #[test]
    fn a_massless_site_gets_no_bond_even_inside_the_distance_rule() {
        let ff = water_ff(&[("TIP4", FOUR)]);
        let processed = structure_of(water(FOUR, "HOH", 1, [0.0; 3], true));
        let (pairs, _) = template_bonds(&processed, &ff, &opts(None, false));
        assert!(
            pairs.iter().all(|p| !p.contains(&3)),
            "the massless site (atom 3) has no bond: {pairs:?}"
        );
        assert!(
            pairs.contains(&[0, 1]) && pairs.contains(&[0, 2]),
            "O-H bonds stay: {pairs:?}"
        );
    }

    #[test]
    fn a_massless_site_of_one_water_gets_no_bond_to_another_water() {
        let ff = water_ff(&[("TIP4", FOUR)]);
        let mut atoms = water(FOUR, "HOH", 1, [0.0; 3], true);
        atoms.extend(water(FOUR, "HOH", 2, [0.0, 0.0, 2.5], true));
        let processed = structure_of(atoms);
        let (pairs, _) = template_bonds(&processed, &ff, &opts(None, false));
        assert!(pairs.iter().all(|p| !(p[0] < 4 && p[1] >= 4)), "{pairs:?}");
    }

    // ---- a site that has an element is never a massless site ----

    /// A sodium written into a water: its name and element are both NA.
    fn sodium(res: &str, res_seq: i32, hetatm: bool) -> AtomRecord {
        AtomRecord {
            is_hetatm: hetatm,
            ..atom("NA", "NA", res, res_seq, [0.0, 0.5, 0.0])
        }
    }

    #[test]
    fn sodium_in_a_water_through_the_template_is_listed_not_parameterized() {
        let ff = water_ff(&[("TIP4", FOUR)]);
        let mut atoms = water(THREE, "HOH", 1, [0.0; 3], true);
        atoms.push(sodium("HOH", 1, true));
        let processed = structure_of(atoms);
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        assert_eq!(
            params.unparameterized_atoms,
            vec![0, 1, 2, 3],
            "the whole water is listed; the sodium takes no massless-site values"
        );
    }

    #[test]
    fn sodium_in_a_water_through_the_builtin_model_is_listed_not_parameterized() {
        let ff = water_ff(&[]);
        let mut atoms = water(THREE, "HOH", 1, [0.0; 3], true);
        atoms.push(sodium("HOH", 1, true));
        let processed = structure_of(atoms);
        let params =
            parameterize_with_template_bonds(&processed, &ff, &opts(Some("TIP4PEW"), false))
                .unwrap();
        assert_eq!(
            params.unparameterized_atoms,
            vec![0, 1, 2, 3],
            "TIP4PEW's virtual site is not given to a sodium"
        );
    }

    #[test]
    fn extra_point_element_is_a_massless_site() {
        // parm7 writes an extra point as the element EP.
        let ff = water_ff(&[("TIP4", FOUR)]);
        let mut atoms = water(FOUR, "HOH", 1, [0.0; 3], true);
        atoms[3].element = "EP".to_string();
        let processed = structure_of(atoms);
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        assert_eq!(params.charges[3], -0.2);
        assert!(params.unparameterized_atoms.is_empty());
    }

    #[test]
    fn atom_record_sodium_reason_names_the_atom_and_its_element() {
        let ff = water_ff(&[("TIP4", FOUR)]);
        let mut atoms = water(THREE, "HOH", 1, [0.0; 3], false);
        atoms.push(sodium("HOH", 1, false));
        let processed = structure_of(atoms);
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        let reasons: Vec<&str> = params
            .unmatched_template_residues
            .iter()
            .map(|(_, _, r)| r.as_str())
            .collect();
        assert!(
            reasons
                .iter()
                .any(|r| r.contains("atom NA") && r.contains("element NA")),
            "{reasons:?}"
        );
    }

    /// OpenMM 8.4 reference for the complete water of each larger loadable water file (four or
    /// five sites). Generated by `scripts/validation/water_openmm_table.py`; do not edit by hand.
    /// Each row: file (under `src/proxide/assets`), template, then per site its name, charge in e,
    /// sigma in nm and epsilon in kJ/mol.
    #[allow(clippy::excessive_precision, clippy::type_complexity)]
    const LARGER_WATER_OPENMM: &[(&str, &str, &[(&str, f32, f32, f32)])] = &[
        (
            "openmm_bundled/amber14/opc.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3166552081964338, 0.8903586015920001),
                ("H1", 0.679142, 0.08908987181403394, 0.0),
                ("H2", 0.679142, 0.08908987181403394, 0.0),
                ("M", -1.358284, 0.08908987181403394, 0.0),
            ],
        ),
        (
            "openmm_bundled/amber14/tip4pew.xml",
            "HOH",
            &[
                ("O", 0.0, 0.316435, 0.680946),
                ("H1", 0.52422, 1.0, 0.0),
                ("H2", 0.52422, 1.0, 0.0),
                ("M", -1.04844, 1.0, 0.0),
            ],
        ),
        (
            "openmm_bundled/amber14/tip4pfb.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3165552430462, 0.7492790213533),
                ("H1", 0.5258681106763, 1.0, 0.0),
                ("H2", 0.5258681106763, 1.0, 0.0),
                ("M", -1.0517362213526, 1.0, 0.0),
            ],
        ),
        (
            "openmm_bundled/amber19/opc.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3166552081964338, 0.8903586015920001),
                ("H1", 0.679142, 0.08908987181403394, 0.0),
                ("H2", 0.679142, 0.08908987181403394, 0.0),
                ("M", -1.358284, 0.08908987181403394, 0.0),
            ],
        ),
        (
            "openmm_bundled/amber19/tip4pew.xml",
            "HOH",
            &[
                ("O", 0.0, 0.316435, 0.680946),
                ("H1", 0.52422, 1.0, 0.0),
                ("H2", 0.52422, 1.0, 0.0),
                ("M", -1.04844, 1.0, 0.0),
            ],
        ),
        (
            "openmm_bundled/amber19/tip4pfb.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3165552430462, 0.7492790213533),
                ("H1", 0.5258681106763, 1.0, 0.0),
                ("H2", 0.5258681106763, 1.0, 0.0),
                ("M", -1.0517362213526, 1.0, 0.0),
            ],
        ),
        (
            "openmm_bundled/opc.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3166552081964338, 0.8903586015920001),
                ("H1", 0.679142, 0.08908987181403394, 0.0),
                ("H2", 0.679142, 0.08908987181403394, 0.0),
                ("M", -1.358284, 0.08908987181403394, 0.0),
            ],
        ),
        (
            "openmm_bundled/tip4pew.xml",
            "HOH",
            &[
                ("O", 0.0, 0.316435, 0.680946),
                ("H1", 0.52422, 1.0, 0.0),
                ("H2", 0.52422, 1.0, 0.0),
                ("M", -1.04844, 1.0, 0.0),
            ],
        ),
        (
            "openmm_bundled/tip4pfb.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3165552430462, 0.7492790213533),
                ("H1", 0.5258681106763, 1.0, 0.0),
                ("H2", 0.5258681106763, 1.0, 0.0),
                ("M", -1.0517362213526, 1.0, 0.0),
            ],
        ),
        (
            "openmm_bundled/tip5p.xml",
            "HOH",
            &[
                ("O", 0.0, 0.312, 0.66944),
                ("H1", 0.241, 1.0, 0.0),
                ("H2", 0.241, 1.0, 0.0),
                ("M1", -0.241, 1.0, 0.0),
                ("M2", -0.241, 1.0, 0.0),
            ],
        ),
        (
            "water/tip4pew_standard.xml",
            "HOH",
            &[
                ("O", 0.0, 0.316435, 0.680946),
                ("H1", 0.52422, 1.0, 0.0),
                ("H2", 0.52422, 1.0, 0.0),
                ("M", -1.04844, 1.0, 0.0),
            ],
        ),
        (
            "water/tip4pfb_standard.xml",
            "HOH",
            &[
                ("O", 0.0, 0.3165552430462, 0.7492790213533),
                ("H1", 0.5258681106763, 1.0, 0.0),
                ("H2", 0.5258681106763, 1.0, 0.0),
                ("M", -1.0517362213526, 1.0, 0.0),
            ],
        ),
    ];

    fn shipped_ff(rel: &str) -> ForceField {
        let path = format!(
            "{}/../../src/proxide/assets/{rel}",
            env!("CARGO_MANIFEST_DIR")
        );
        proxide_core::forcefield::parse_forcefield_xml(&path).unwrap()
    }

    fn assets_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/proxide/assets")
    }

    fn xml_files_under(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                xml_files_under(&path, out);
            } else if path.extension().is_some_and(|x| x == "xml") {
                out.push(path);
            }
        }
    }

    /// Every loadable file under the assets whose water template has four or more sites, as
    /// (path relative to the assets, template name).
    fn larger_water_templates() -> Vec<(String, String)> {
        let root = assets_dir();
        let mut files = Vec::new();
        xml_files_under(&root, &mut files);
        files.sort();
        let mut found = Vec::new();
        for file in files {
            let Ok(ff) = proxide_core::forcefield::parse_forcefield_xml(file.to_str().unwrap())
            else {
                continue;
            };
            let rel = file
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            for template in &ff.residue_templates {
                if water_sites(template, &ff).len() >= 4 {
                    found.push((rel.clone(), template.name.clone()));
                }
            }
        }
        found
    }

    /// No loadable file under the assets has a template that proxide cannot identify as a water
    /// site: the undetermined-site refusal changes nothing for a shipped file.
    #[test]
    fn no_shipped_water_template_has_an_undetermined_site() {
        let root = assets_dir();
        let mut files = Vec::new();
        xml_files_under(&root, &mut files);
        for file in files {
            let Ok(ff) = proxide_core::forcefield::parse_forcefield_xml(file.to_str().unwrap())
            else {
                continue;
            };
            for template in &ff.residue_templates {
                assert!(
                    !matches!(shape(template, &ff), Shape::Undetermined { .. }),
                    "{}: template {} has an undetermined site",
                    file.display(),
                    template.name
                );
            }
        }
    }

    /// Fails when a larger water file is in the assets without a row, when a row names a file or
    /// template that is not one, or when a row's sites or values differ from OpenMM's.
    #[test]
    fn larger_water_files_match_openmm() {
        let found = larger_water_templates();
        let rows: Vec<(String, String)> = LARGER_WATER_OPENMM
            .iter()
            .map(|(f, t, _)| (f.to_string(), t.to_string()))
            .collect();
        assert_eq!(
            found, rows,
            "the larger water files in the assets (left) must be the rows of the OpenMM table \
             (right), generated by scripts/validation/water_openmm_table.py"
        );
        assert_eq!(
            rows.len(),
            12,
            "AC-4 covers all 12 larger loadable water files"
        );

        for (rel, template, expected) in LARGER_WATER_OPENMM {
            let ff = shipped_ff(rel);
            let sites = water_sites(
                ff.residue_templates
                    .iter()
                    .find(|t| t.name == *template)
                    .unwrap(),
                &ff,
            );
            assert_eq!(sites.len(), expected.len(), "{rel}: site count");
            let atoms: Vec<AtomRecord> = sites
                .iter()
                .enumerate()
                .map(|(i, site)| {
                    let element = match site.role {
                        SiteRole::Oxygen => "O",
                        SiteRole::Hydrogen => "H",
                        SiteRole::Massless => "",
                    };
                    // Sites 10 Å apart: no distance bonds, so only the template's own bonds apply.
                    AtomRecord {
                        is_hetatm: true,
                        ..atom(
                            expected[i].0,
                            element,
                            template,
                            1,
                            [10.0 * i as f32, 0.0, 0.0],
                        )
                    }
                })
                .collect();
            let processed = structure_of(atoms);
            let params =
                parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
            for (i, (name, charge, sigma, epsilon)) in expected.iter().enumerate() {
                let site_name = &ff
                    .residue_templates
                    .iter()
                    .find(|t| t.name == *template)
                    .unwrap()
                    .atoms[sites[i].template_index]
                    .name;
                assert_eq!(site_name, name, "{rel}: site {i} name");
                assert_close(params.charges[i], *charge, &format!("{rel} {name} charge"));
                assert_close(params.sigmas[i], *sigma, &format!("{rel} {name} sigma"));
                assert_close(
                    params.epsilons[i],
                    *epsilon,
                    &format!("{rel} {name} epsilon"),
                );
            }
        }
    }

    fn assert_close(got: f32, want: f32, what: &str) {
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{what}: got {got}, OpenMM {want}"
        );
    }

    // ---- helpers ----

    /// The topology `parameterize_structure` takes, from the template bonds.
    fn template_bonds_topology(processed: &ProcessedStructure, ff: &ForceField) -> Topology {
        let (pairs, _) = template_bonds(processed, ff, &opts(None, false));
        let bonds = pairs.iter().map(|&[i, j]| Bond::new(i, j)).collect();
        Topology::new(bonds, &processed.raw_atoms.elements)
    }

    // ---- a water template with a site that proxide cannot identify ----

    fn with_site_type(
        mut ff: ForceField,
        template: &str,
        site: &str,
        atom_type: &str,
    ) -> ForceField {
        let t = ff
            .residue_templates
            .iter_mut()
            .find(|t| t.name == template)
            .unwrap();
        t.atoms
            .iter_mut()
            .find(|a| a.name == site)
            .unwrap()
            .atom_type = atom_type.to_string();
        ff
    }

    #[test]
    fn a_water_template_with_an_unknown_site_type_is_an_error_when_the_structure_has_water() {
        // The file's HOH template has H1 typed "NOSUCH", which the file does not define. It is a
        // water in every other respect, so it must not fall back to the built-in TIP3P.
        let ff = with_site_type(water_ff(&[("HOH", THREE)]), "HOH", "H1", "NOSUCH");
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        for strict in [false, true] {
            let err = parameterize_with_template_bonds(&processed, &ff, &opts(None, strict))
                .expect_err("an unidentified site of a water template must be refused");
            let msg = err.to_string();
            assert!(msg.contains("HOH"), "{msg}");
            assert!(msg.contains("H1"), "{msg}");
            assert!(msg.contains("NOSUCH"), "{msg}");
        }
    }

    #[test]
    fn a_water_template_with_an_unknown_site_type_is_ignored_without_water() {
        let ff = with_site_type(water_ff(&[("HOH", THREE)]), "HOH", "H1", "NOSUCH");
        let protein = structure_of(vec![atom("CA", "C", "ALA", 1, [0.0; 3])]);
        assert!(parameterize_with_template_bonds(&protein, &ff, &opts(None, false)).is_ok());
    }

    #[test]
    fn a_water_template_with_an_element_less_massful_site_type_is_an_error_with_water() {
        // The H1 type has mass but no element, so proxide cannot say whether it is a hydrogen.
        let mut ff = water_ff(&[("HOH", THREE)]);
        let at = ff.atom_types.iter_mut().find(|t| t.name == "H1").unwrap();
        at.element = String::new();
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let err = parameterize_with_template_bonds(&processed, &ff, &opts(None, false))
            .expect_err("an element-less massful site of a water template must be refused");
        assert!(err.to_string().contains("H1"), "{err}");
    }

    // ---- a template named like water that is not a water ----

    #[test]
    fn a_template_named_like_water_that_is_not_one_is_refused_when_the_structure_has_water() {
        // H2 is missing; H1 is typed as the oxygen; H1 is there twice.
        let without_h2 = water_ff(&[("HOH", &[O, H1])]);
        let two_oxygens = with_site_type(water_ff(&[("HOH", THREE)]), "HOH", "H1", "O");
        let three_hydrogens = water_ff(&[("HOH", &[O, H1, H1, H2])]);
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let protein = structure_of(vec![atom("CA", "C", "ALA", 1, [0.0; 3])]);
        for (ff, count) in [
            (without_h2, "1 O, 1 H"),
            (two_oxygens, "2 O, 1 H"),
            (three_hydrogens, "1 O, 3 H"),
        ] {
            for strict in [false, true] {
                let err = parameterize_with_template_bonds(&processed, &ff, &opts(None, strict))
                    .expect_err("the water must not take the built-in model");
                let msg = err.to_string();
                assert!(msg.contains("HOH") && msg.contains(count), "{msg}");
                assert!(msg.contains("test-water-ff"), "{msg}");
            }
            assert!(parameterize_with_template_bonds(&protein, &ff, &opts(None, false)).is_ok());
        }
    }

    #[test]
    fn a_faulty_template_of_another_molecule_does_not_stop_a_correct_water() {
        let ff = with_site_type(
            water_ff(&[("HOH", THREE), ("LIG", THREE)]),
            "LIG",
            "H1",
            "NOSUCH",
        );
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        assert_eq!(params.atom_types, vec!["O", "H1", "H2"]);
    }

    #[test]
    fn a_molecule_of_unknown_atoms_is_not_called_a_water() {
        let mut ff = water_ff(&[("LIG", THREE)]);
        for site in ["O", "H1", "H2"] {
            ff = with_site_type(ff, "LIG", site, "NOSUCH");
        }
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).unwrap();
        assert_eq!(params.atom_types[0], "TIP3P-O");
    }

    #[test]
    fn a_water_site_missing_only_its_charge_keeps_its_type_and_lennard_jones() {
        let mut ff = water_ff(&[("HOH", THREE)]);
        ff.residue_templates[0].atoms[0].charge = None;
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        assert_eq!(params.missing_charge_atoms, vec![0]);
        assert_eq!(params.atom_types[0], "O");
        assert_eq!(params.sigmas[0], O_SIGMA);
        assert_eq!(params.epsilons[0], O_EPS);
        assert!(parameterize_with_template_bonds(&processed, &ff, &opts(None, true)).is_err());
    }

    // ---- a site whose Lennard-Jones values are missing keeps its charge and type ----

    #[test]
    fn a_water_site_missing_only_its_lennard_jones_keeps_its_charge_and_type() {
        let mut ff = water_ff(&[("HOH", THREE)]);
        ff.nonbonded_params.retain(|p| p.atom_type != "H1");
        ff.build_indices();
        let processed = structure_of(water(THREE, "HOH", 1, [0.0; 3], true));
        let params = parameterize_with_template_bonds(&processed, &ff, &opts(None, false)).unwrap();
        assert_eq!(params.charges[1], 0.4, "the file's H charge is kept");
        assert_eq!(params.atom_types[1], "H1", "the file's type is kept");
        assert!(params.missing_nonbonded_atoms.contains(&1));
    }
}
