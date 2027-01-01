//! Force field data types for molecular dynamics.
//!
//! This module contains all the data structures used to represent
//! force field parameters parsed from OpenMM-style XML files.
//!
//! Note: Some fields are parsed but not yet fully utilized in Python API.

#![allow(dead_code)]

use std::collections::HashMap;

/// Atom type definition from the force field
#[derive(Debug, Clone)]
pub struct AtomType {
    /// Unique name of the atom type (e.g., "protein-C", "gaff-ca")
    pub name: String,
    /// Atom class for parameter lookup (e.g., "protein-C")
    pub class: String,
    /// Element symbol (e.g., "C", "N", "O")
    pub element: String,
    /// Atomic mass in atomic mass units (Da)
    pub mass: f32,
    /// Partial charge (optional, often defined in residue templates instead)
    pub charge: Option<f32>,
}

/// Atom within a residue template
#[derive(Debug, Clone)]
pub struct ResidueAtom {
    /// Atom name within the residue (e.g., "CA", "N", "O")
    pub name: String,
    /// Atom type for parameter lookup
    pub atom_type: String,
    /// Partial charge in elementary charge units (optional)
    pub charge: Option<f32>,
}

/// Residue template defining the topology of a residue
#[derive(Debug, Clone)]
pub struct ResidueTemplate {
    /// Residue name (3-letter code, e.g., "ALA", "GLY")
    pub name: String,
    /// Atoms in the residue
    pub atoms: Vec<ResidueAtom>,
    /// Internal bonds as (atom_name1, atom_name2) pairs
    pub bonds: Vec<(String, String)>,
    /// External bond connection points
    pub external_bonds: Vec<String>,
    /// Override priority (for N/C-terminal variants)
    pub override_level: Option<u32>,
}

/// What a bonded or nonbonded entry names for an atom: its type (`type1="protein-C"`) or its
/// class (`class1="C"`). OpenMM matches a type against the atom's type and a class against its
/// class; an entry gives one or the other for each atom, never both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    Type,
    Class,
}

impl KeyKind {
    /// The attribute spelling of this kind, for messages: `"type"` or `"class"`.
    pub fn attribute(self) -> &'static str {
        match self {
            KeyKind::Type => "type",
            KeyKind::Class => "class",
        }
    }

    /// True when `name` names this atom: its type for a type entry, its class for a class entry.
    pub fn names(self, name: &str, atom_type: &str, atom_class: &str) -> bool {
        match self {
            KeyKind::Type => name == atom_type,
            KeyKind::Class => name == atom_class,
        }
    }
}

/// Harmonic bond parameters: V(r) = k/2 * (r - r0)^2
#[derive(Debug, Clone)]
pub struct HarmonicBondParam {
    /// Atom type or class 1, as named by `kind1`
    pub class1: String,
    /// Atom type or class 2, as named by `kind2`
    pub class2: String,
    /// Whether `class1` names a type or a class
    pub kind1: KeyKind,
    /// Whether `class2` names a type or a class
    pub kind2: KeyKind,
    /// Force constant in kJ/mol/nm^2
    pub k: f32,
    /// Equilibrium bond length in nm
    pub length: f32,
}

/// Harmonic angle parameters: V(θ) = k/2 * (θ - θ0)^2
#[derive(Debug, Clone)]
pub struct HarmonicAngleParam {
    /// Atom type or class 1, as named by `kind1`
    pub class1: String,
    /// Atom type or class 2 (central atom), as named by `kind2`
    pub class2: String,
    /// Atom type or class 3, as named by `kind3`
    pub class3: String,
    /// Whether `class1` names a type or a class
    pub kind1: KeyKind,
    /// Whether `class2` names a type or a class
    pub kind2: KeyKind,
    /// Whether `class3` names a type or a class
    pub kind3: KeyKind,
    /// Force constant in kJ/mol/rad^2
    pub k: f32,
    /// Equilibrium angle in radians
    pub angle: f32,
}

/// Periodic torsion (dihedral) term
#[derive(Debug, Clone)]
pub struct TorsionTerm {
    /// Periodicity (1, 2, 3, ...)
    pub periodicity: u32,
    /// Phase offset in radians
    pub phase: f32,
    /// Force constant in kJ/mol
    pub k: f32,
}

/// Proper torsion parameters for dihedrals
#[derive(Debug, Clone)]
pub struct ProperTorsionParam {
    /// Atom type/class 1
    pub class1: String,
    /// Atom type/class 2
    pub class2: String,
    /// Atom type/class 3
    pub class3: String,
    /// Atom type/class 4
    pub class4: String,
    /// Torsion terms (can have multiple periodicities)
    pub terms: Vec<TorsionTerm>,
}

/// How the three outer atoms of an improper quad are ordered once a rule matches.
///
/// Mirrors the `ordering` attribute of OpenMM's `<PeriodicTorsionForce>`. Absent means
/// [`ImproperOrdering::Default`]. Other OpenMM values (`charmm`, `smirnoff`) are not
/// implemented and are rejected at parse time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImproperOrdering {
    /// OpenMM `default`: element and mass rules pick the order of the two leading atoms.
    #[default]
    Default,
    /// OpenMM `amber`: residue and template-atom indices pick the order.
    Amber,
}

/// Improper torsion parameters (for planarity)
#[derive(Debug, Clone)]
pub struct ImproperTorsionParam {
    /// Atom type/class 1: the central atom. OpenMM's `_matchImproper` matches this slot
    /// against the centre of each candidate quad.
    pub class1: String,
    /// Atom type/class 2 (first outer atom slot; `""` is a wildcard)
    pub class2: String,
    /// Atom type/class 3 (second outer atom slot)
    pub class3: String,
    /// Atom type/class 4 (third outer atom slot)
    pub class4: String,
    /// Torsion terms
    pub terms: Vec<TorsionTerm>,
    /// Outer-atom ordering from the enclosing `<PeriodicTorsionForce>` element
    pub ordering: ImproperOrdering,
}

/// Nonbonded (Lennard-Jones) parameters per atom type
#[derive(Debug, Clone)]
pub struct NonbondedParam {
    /// The type name, or the class name when `by_class` is set (OpenMM's `<Atom type=..>` or
    /// `<Atom class=..>`)
    pub atom_type: String,
    /// True when the entry names a class: it applies to every type of that class
    pub by_class: bool,
    /// Charge in elementary charge units, absent when the entry gives none.
    ///
    /// Rule (OpenMM's `registerAtom`/`getAtomParameters`): the last entry for a name decides, and
    /// its charge is used when it has one, else the residue template's. An entry without a charge
    /// is valid in a section with `<UseAttributeFromResidue name="charge"/>`, also after a charged
    /// section. In a section without it, the parser refuses the entry when any entry in the file
    /// gives a charge (OpenMM refuses it always); when none does, the template is the only source,
    /// and the parser accepts the file. That last case is a known difference: OpenMM refuses it.
    pub charge: Option<f32>,
    /// LJ sigma parameter in nm
    pub sigma: f32,
    /// LJ epsilon parameter in kJ/mol
    pub epsilon: f32,
}

/// Nonbonded 1-4 exception parameters (overrides scaling)
#[derive(Debug, Clone)]
pub struct NonbondedException {
    /// Atom type 1
    pub type1: String,
    /// Atom type 2
    pub type2: String,
    /// Charge product in elementary charge units squared
    pub charge_prod: f32,
    /// LJ sigma in nm
    pub sigma: f32,
    /// LJ epsilon in kJ/mol
    pub epsilon: f32,
}

/// GBSA-OBC implicit solvent parameters
#[derive(Debug, Clone)]
pub struct GBSAOBCParam {
    /// Atom type this applies to
    pub atom_type: String,
    /// Partial charge the entry gives, in elementary charge units. None when the entry has no
    /// `charge` attribute: nothing to compare, and the file loads as before (FR-11).
    pub charge: Option<f32>,
    /// Atomic radius in nm
    pub radius: f32,
    /// Scaling factor
    pub scale: f32,
}

/// CMAP torsion correction data
#[derive(Debug, Clone)]
pub struct CMAPData {
    /// Map index to energy grid
    pub maps: Vec<CMAPGrid>,
    /// Torsion definitions (which atom types use which map)
    pub torsions: Vec<CMAPTorsion>,
}

/// CMAP energy grid (typically 24x24)
#[derive(Debug, Clone)]
pub struct CMAPGrid {
    /// Grid size (e.g., 24)
    pub size: usize,
    /// Energy values in kJ/mol, row-major order
    pub energies: Vec<f32>,
}

/// CMAP torsion assignment
#[derive(Debug, Clone)]
pub struct CMAPTorsion {
    /// Five atom types defining the two overlapping dihedrals
    pub class1: String,
    pub type2: String,
    pub type3: String,
    pub type4: String,
    pub class5: String,
    /// Index into CMAPData.maps
    pub map_index: usize,
}

/// Complete parsed force field
#[derive(Debug, Clone)]
pub struct ForceField {
    /// Force field name/identifier
    pub name: String,

    /// Atom type definitions
    pub atom_types: Vec<AtomType>,

    /// Residue templates
    pub residue_templates: Vec<ResidueTemplate>,

    /// Harmonic bond parameters (class1-class2 → param)
    pub harmonic_bonds: Vec<HarmonicBondParam>,

    /// Harmonic angle parameters
    pub harmonic_angles: Vec<HarmonicAngleParam>,

    /// Proper torsion parameters
    pub proper_torsions: Vec<ProperTorsionParam>,

    /// Improper torsion parameters
    pub improper_torsions: Vec<ImproperTorsionParam>,

    /// Nonbonded parameters (indexed by atom type)
    pub nonbonded_params: Vec<NonbondedParam>,

    /// GBSA-OBC implicit solvent parameters
    pub gbsa_obc_params: Vec<GBSAOBCParam>,

    /// Nonbonded exceptions (1-4 overrides)
    pub exceptions: Vec<NonbondedException>,

    /// Global 1-4 scaling factors
    pub lj14scale: f32,
    pub coulomb14scale: f32,

    /// CMAP correction data (optional)
    pub cmap_data: Option<CMAPData>,

    // === Lookup tables for fast access ===
    /// Atom type name → index
    pub atom_type_map: HashMap<String, usize>,

    /// Residue name → template index
    pub residue_map: HashMap<String, usize>,
    /// Direct children of the root that were skipped and allowed by
    /// [`ParseOptions::allow_unread_elements`], as `root/element` paths. `None` when the
    /// force field was not read from a file, so the list is unknown. A read file gives a list,
    /// empty when nothing was skipped.
    pub unread_elements: Option<Vec<String>>,
}

impl ForceField {
    /// Create an empty force field
    pub fn new(name: String) -> Self {
        Self {
            name,
            atom_types: Vec::new(),
            residue_templates: Vec::new(),
            harmonic_bonds: Vec::new(),
            harmonic_angles: Vec::new(),
            proper_torsions: Vec::new(),
            improper_torsions: Vec::new(),
            nonbonded_params: Vec::new(),
            gbsa_obc_params: Vec::new(),
            exceptions: Vec::new(),
            lj14scale: 0.5,           // Default AMBER
            coulomb14scale: 0.833333, // Default AMBER
            cmap_data: None,
            atom_type_map: HashMap::new(),
            residue_map: HashMap::new(),
            unread_elements: None,
        }
    }

    /// Give each residue-template atom the charge OpenMM gives it.
    ///
    /// OpenMM's `NonbondedGenerator` (openmm/app/forcefield.py, `_AtomTypeParameters.registerAtom`)
    /// writes every `<NonbondedForce><Atom>` entry into `paramsForType[t]` for each type `t` it
    /// names, in document order, so the last matching entry wins whether it names a type or a
    /// class. `getAtomParameters` then takes that entry's charge, and falls back to the residue
    /// template's charge only when the entry has none. A template atom keeps its own charge when
    /// no entry gives one, and is `None` when neither place does.
    ///
    /// The parser refuses, before this runs, an uncharged entry in a section without
    /// `UseAttributeFromResidue` when the file gives a charge elsewhere. An all-uncharged file
    /// without `UseAttributeFromResidue` is accepted here, taking the template's charges; OpenMM
    /// refuses that file, a known difference.
    pub fn resolve_nonbonded_charges(&mut self) {
        let ForceField {
            atom_types,
            nonbonded_params,
            residue_templates,
            ..
        } = self;
        let classes: HashMap<&str, &str> = atom_types
            .iter()
            .map(|t| (t.name.as_str(), t.class.as_str()))
            .collect();
        // (document index, charge) of the last entry for each name, charged or not. OpenMM keeps
        // the last entry and reads its charge if it has one; an entry without one leaves the
        // template's charge in place (`getAtomParameters`), so it is not skipped here.
        let mut by_type: HashMap<&str, (usize, Option<f32>)> = HashMap::new();
        let mut by_class: HashMap<&str, (usize, Option<f32>)> = HashMap::new();
        for (index, entry) in nonbonded_params.iter().enumerate() {
            let table = if entry.by_class {
                &mut by_class
            } else {
                &mut by_type
            };
            table.insert(entry.atom_type.as_str(), (index, entry.charge));
        }
        for template in residue_templates.iter_mut() {
            for atom in template.atoms.iter_mut() {
                // A type missing from AtomTypes is its own class, as in md_params
                let class = classes
                    .get(atom.atom_type.as_str())
                    .copied()
                    .unwrap_or(atom.atom_type.as_str());
                let winner = match (by_type.get(atom.atom_type.as_str()), by_class.get(class)) {
                    (Some(t), Some(c)) => Some(if t.0 > c.0 { t } else { c }),
                    (Some(t), None) => Some(t),
                    (None, Some(c)) => Some(c),
                    (None, None) => None,
                };
                // The winning entry's charge, or the template's when the winner has none
                if let Some(&(_, Some(charge))) = winner {
                    atom.charge = Some(charge);
                }
            }
        }
    }

    /// The Lennard-Jones entry for an atom with this type and class: a type entry matches the
    /// type, a class entry the class, and the last such entry in document order decides, as for
    /// charges (`resolve_nonbonded_charges`). None when no entry names the atom.
    ///
    /// This is the one resolution; `md_params` and the Python loader both read it.
    pub fn resolve_nonbonded_lj(
        &self,
        atom_type: &str,
        atom_class: &str,
    ) -> Option<&NonbondedParam> {
        self.nonbonded_params.iter().rev().find(|entry| {
            let kind = if entry.by_class {
                KeyKind::Class
            } else {
                KeyKind::Type
            };
            kind.names(&entry.atom_type, atom_type, atom_class)
        })
    }

    /// Build lookup indices after parsing
    pub fn build_indices(&mut self) {
        self.atom_type_map = self
            .atom_types
            .iter()
            .enumerate()
            .map(|(i, at)| (at.name.clone(), i))
            .collect();

        self.residue_map = self
            .residue_templates
            .iter()
            .enumerate()
            .map(|(i, rt)| (rt.name.clone(), i))
            .collect();
    }

    /// Get residue template by name
    pub fn get_residue(&self, name: &str) -> Option<&ResidueTemplate> {
        self.residue_map
            .get(name)
            .map(|&i| &self.residue_templates[i])
    }

    /// True if the force field defines a residue template with this name.
    pub fn has_residue(&self, name: &str) -> bool {
        self.get_residue(name).is_some()
    }

    /// Get atom type by name
    pub fn get_atom_type(&self, name: &str) -> Option<&AtomType> {
        self.atom_type_map.get(name).map(|&i| &self.atom_types[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forcefield_new() {
        let ff = ForceField::new("test".to_string());
        assert_eq!(ff.name, "test");
        assert!(ff.atom_types.is_empty());
    }

    #[test]
    fn test_build_indices() {
        let mut ff = ForceField::new("test".to_string());
        ff.atom_types.push(AtomType {
            name: "C".to_string(),
            class: "C".to_string(),
            element: "C".to_string(),
            mass: 12.01,
            charge: None,
        });
        ff.residue_templates.push(ResidueTemplate {
            name: "ALA".to_string(),
            atoms: Vec::new(),
            bonds: Vec::new(),
            external_bonds: Vec::new(),
            override_level: None,
        });

        ff.build_indices();

        assert_eq!(ff.atom_type_map.get("C"), Some(&0));
        assert_eq!(ff.residue_map.get("ALA"), Some(&0));
    }

    #[test]
    fn has_residue_matches_get_residue() {
        let mut ff = ForceField::new("test".to_string());
        ff.residue_templates.push(ResidueTemplate {
            name: "ALA".to_string(),
            atoms: Vec::new(),
            bonds: Vec::new(),
            external_bonds: Vec::new(),
            override_level: None,
        });
        ff.build_indices();
        assert!(ff.has_residue("ALA") && !ff.has_residue("GLY"));
    }
}
