//! XML parser for OpenMM-style force field files.
//!
//! Parses force field XML files (e.g., protein.ff19SB.xml) into
//! the ForceField data structure.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use thiserror::Error;

use super::types::*;

/// Errors that can occur during force field parsing
#[derive(Error, Debug)]
pub enum ParseError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("XML parsing error: {0}")]
    Xml(#[from] quick_xml::Error),

    #[error("Missing required attribute: {0}")]
    MissingAttribute(String),

    #[error("Invalid attribute value: {0}")]
    InvalidValue(String),

    #[error("UTF-8 decode error: {0}")]
    Utf8(#[from] std::str::Utf8Error),

    #[error("Feature not implemented: {0}")]
    NotImplemented(String),

    #[error(
        "<PeriodicTorsionForce ordering=\"{0}\"> is not supported: only \"default\" (or no \
         attribute) and \"amber\" are implemented"
    )]
    UnsupportedImproperOrdering(String),

    #[error(
        "<Include> is not supported in {file}: the force field includes [{}], which would not be \
         loaded",
        .targets.join(", ")
    )]
    UnsupportedInclude { file: String, targets: Vec<String> },

    #[error("Force field '{0}' is empty: no supported parameters or templates were parsed")]
    EmptyForceField(String),

    #[error(
        "<LennardJonesForce> is not supported in {file}: proxide does not read it, so the force \
         field would load without its Lennard-Jones parameters"
    )]
    UnsupportedLennardJonesForce { file: String },

    /// The file has no harmonic bond and no harmonic angle, so there is no bonded geometry to
    /// read. A file of templates alone is not a geometry source.
    #[error("{file} has no bonds and no angles: there is no bonded geometry to read")]
    NoBondedGeometry { file: String },
}

/// Parse a force field XML file
pub fn parse_forcefield_xml(path: &str) -> Result<ForceField, ParseError> {
    let file_path = Path::new(path);
    let file = File::open(file_path)?;
    let reader = BufReader::new(file);

    let name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    parse_xml_reader_in(reader, name, path)
}

/// Parse from any reader
///
/// `<Include>` is not resolved: it returns [`ParseError::UnsupportedInclude`]
/// naming every included file. `<LennardJonesForce>` is not read: it returns
/// [`ParseError::UnsupportedLennardJonesForce`]. A document that yields no
/// parameters or templates returns [`ParseError::EmptyForceField`].
pub fn parse_xml_reader<R: std::io::BufRead>(
    reader: R,
    name: String,
) -> Result<ForceField, ParseError> {
    let file = name.clone();
    parse_xml_reader_in(reader, name, &file)
}

/// [`parse_xml_reader`] for a document read from `file`, which the errors name.
fn parse_xml_reader_in<R: std::io::BufRead>(
    reader: R,
    name: String,
    file: &str,
) -> Result<ForceField, ParseError> {
    let (document, has_lennard_jones_force) = read_document(reader, file)?;
    if has_lennard_jones_force {
        return Err(ParseError::UnsupportedLennardJonesForce {
            file: file.to_string(),
        });
    }
    parse_sections(&document, name, file)
}

/// The bonded geometry of a force field. It exposes residue names, the atom
/// class of each residue atom, and harmonic bond and angle parameters. It gives
/// no access to charges or to nonbonded or torsion parameters, and cannot be
/// turned into a [`ForceField`].
pub struct BondedGeometry(ForceField);

impl BondedGeometry {
    /// Whether a residue template of this name exists
    pub fn has_residue(&self, name: &str) -> bool {
        self.0.get_residue(name).is_some()
    }

    /// Atom class of the named atom in the named residue template
    pub fn atom_class(&self, residue: &str, atom: &str) -> Option<&str> {
        let residue = self.0.get_residue(residue)?;
        let atom = residue.atoms.iter().find(|a| a.name == atom)?;
        self.0
            .get_atom_type(&atom.atom_type)
            .map(|t| t.class.as_str())
    }

    /// Harmonic bond parameters
    pub fn harmonic_bonds(&self) -> &[HarmonicBondParam] {
        &self.0.harmonic_bonds
    }

    /// Harmonic angle parameters
    pub fn harmonic_angles(&self) -> &[HarmonicAngleParam] {
        &self.0.harmonic_angles
    }
}

/// Read only the bonded geometry from a force field XML file.
///
/// For callers that need ideal bond lengths and angles and nothing else. It
/// accepts files with `<LennardJonesForce>`, which [`parse_forcefield_xml`]
/// rejects. `<Include>` is still an error.
pub fn parse_bonded_geometry_only_xml(path: &str) -> Result<BondedGeometry, ParseError> {
    let file_path = Path::new(path);
    let reader = BufReader::new(File::open(file_path)?);
    let name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    parse_bonded_geometry_in(reader, name, path)
}

/// [`parse_bonded_geometry_only_xml`] for any reader
pub fn parse_bonded_geometry_only_reader<R: std::io::BufRead>(
    reader: R,
    name: String,
) -> Result<BondedGeometry, ParseError> {
    let file = name.clone();
    parse_bonded_geometry_in(reader, name, &file)
}

/// [`parse_bonded_geometry_only_reader`] for a document read from `file`, which the errors name.
/// A document with neither harmonic bonds nor harmonic angles is an error: it has no geometry.
fn parse_bonded_geometry_in<R: std::io::BufRead>(
    reader: R,
    name: String,
    file: &str,
) -> Result<BondedGeometry, ParseError> {
    let (document, _) = read_document(reader, file)?;
    let ff = parse_sections(&document, name, file)?;
    if ff.harmonic_bonds.is_empty() && ff.harmonic_angles.is_empty() {
        return Err(ParseError::NoBondedGeometry {
            file: file.to_string(),
        });
    }
    Ok(BondedGeometry(ff))
}

/// Parse the supported sections of a document already checked by [`read_document`]
fn parse_sections(document: &[u8], name: String, file: &str) -> Result<ForceField, ParseError> {
    let mut xml_reader = Reader::from_reader(document);
    xml_reader.trim_text(true);

    let mut ff = ForceField::new(name);
    let mut buf = Vec::new();

    loop {
        match xml_reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => match e.name().as_ref() {
                b"AtomTypes" => parse_atom_types(&mut xml_reader, &mut ff)?,
                b"Residues" => parse_residues(&mut xml_reader, &mut ff)?,
                b"HarmonicBondForce" => parse_harmonic_bonds(&mut xml_reader, &mut ff)?,
                b"HarmonicAngleForce" => parse_harmonic_angles(&mut xml_reader, &mut ff)?,
                b"PeriodicTorsionForce" => {
                    let ordering = improper_ordering_attr(e)?;
                    parse_periodic_torsions(&mut xml_reader, &mut ff, ordering)?
                }
                b"NonbondedForce" => parse_nonbonded(&mut xml_reader, &mut ff, e)?,
                b"GBSAOBCForce" => parse_gbsa_obc(&mut xml_reader, &mut ff)?,
                b"CMAPTorsionForce" => parse_cmap(&mut xml_reader, &mut ff)?,
                b"AmoebaMultipoleForce" | b"MultipoleForce" => {
                    return Err(ParseError::NotImplemented(
                        "MultipoleForce (AMOEBA) is not yet supported".to_string(),
                    ));
                }
                b"AmoebaVdwForce" => {
                    return Err(ParseError::NotImplemented(
                        "AmoebaVdwForce is not yet supported".to_string(),
                    ));
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    if is_empty(&ff) {
        return Err(ParseError::EmptyForceField(file.to_string()));
    }

    ff.build_indices();
    Ok(ff)
}

/// Buffer a document and check every element, at any depth, because the section
/// parsers skip elements they do not know.
///
/// Errors on `<Include>`. Returns the bytes and whether `<LennardJonesForce>`
/// occurs, which each entry point handles itself.
fn read_document<R: std::io::BufRead>(
    mut reader: R,
    file: &str,
) -> Result<(Vec<u8>, bool), ParseError> {
    let mut document = Vec::new();
    reader.read_to_end(&mut document)?;

    let mut xml_reader = Reader::from_reader(document.as_slice());
    let mut buf = Vec::new();
    let mut includes = Vec::new();
    let mut has_lennard_jones_force = false;

    loop {
        match xml_reader.read_event_into(&mut buf)? {
            Event::Start(ref e) | Event::Empty(ref e) => match e.name().as_ref() {
                b"Include" => includes.push(get_attr(e, b"file")?),
                b"LennardJonesForce" => has_lennard_jones_force = true,
                // Checked here as well as in the section parser: a self-closing
                // `<PeriodicTorsionForce ordering="..."/>` never reaches that parser.
                b"PeriodicTorsionForce" => {
                    improper_ordering_attr(e)?;
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }

    if !includes.is_empty() {
        return Err(ParseError::UnsupportedInclude {
            file: file.to_string(),
            targets: includes,
        });
    }
    Ok((document, has_lennard_jones_force))
}

/// True when no parameter or template collection received any entry
fn is_empty(ff: &ForceField) -> bool {
    ff.atom_types.is_empty()
        && ff.residue_templates.is_empty()
        && ff.harmonic_bonds.is_empty()
        && ff.harmonic_angles.is_empty()
        && ff.proper_torsions.is_empty()
        && ff.improper_torsions.is_empty()
        && ff.nonbonded_params.is_empty()
        && ff.gbsa_obc_params.is_empty()
        && ff.exceptions.is_empty()
        && ff.cmap_data.is_none()
}

/// Helper to get a required attribute as string
fn get_attr(e: &BytesStart, name: &[u8]) -> Result<String, ParseError> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == name {
            return Ok(String::from_utf8_lossy(&attr.value).to_string());
        }
    }
    Err(ParseError::MissingAttribute(
        String::from_utf8_lossy(name).to_string(),
    ))
}

/// Helper to get an optional attribute as string
fn get_attr_opt(e: &BytesStart, name: &[u8]) -> Option<String> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == name {
            return Some(String::from_utf8_lossy(&attr.value).to_string());
        }
    }
    None
}

/// Helper to get one of two attributes (e.g. "class1" or "type1")
fn get_attr_either(e: &BytesStart, name1: &[u8], name2: &[u8]) -> Result<String, ParseError> {
    get_attr_opt(e, name1)
        .or_else(|| get_attr_opt(e, name2))
        .ok_or_else(|| {
            ParseError::MissingAttribute(format!(
                "{} or {}",
                String::from_utf8_lossy(name1),
                String::from_utf8_lossy(name2)
            ))
        })
}

/// Helper to parse f32 attribute
fn get_attr_f32(e: &BytesStart, name: &[u8]) -> Result<f32, ParseError> {
    let val = get_attr(e, name)?;
    val.parse::<f32>()
        .map_err(|_| ParseError::InvalidValue(format!("Cannot parse '{}' as f32", val)))
}

/// Helper to parse optional f32 attribute
fn get_attr_f32_opt(e: &BytesStart, name: &[u8]) -> Option<f32> {
    get_attr_opt(e, name).and_then(|v| v.parse().ok())
}

/// Helper to parse u32 attribute
fn get_attr_u32(e: &BytesStart, name: &[u8]) -> Result<u32, ParseError> {
    let val = get_attr(e, name)?;
    val.parse::<u32>()
        .map_err(|_| ParseError::InvalidValue(format!("Cannot parse '{}' as u32", val)))
}

/// Parse <AtomTypes> section
fn parse_atom_types<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Type" => {
                let atom_type = AtomType {
                    name: get_attr(e, b"name")?,
                    class: get_attr_either(e, b"class", b"type")
                        .unwrap_or_else(|_| get_attr(e, b"name").unwrap_or_default()),
                    element: get_attr_opt(e, b"element").unwrap_or_default(),
                    mass: get_attr_f32(e, b"mass")?,
                    charge: get_attr_f32_opt(e, b"charge"),
                };
                ff.atom_types.push(atom_type);
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"AtomTypes" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse <Residues> section
fn parse_residues<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Residue" => {
                let template = parse_single_residue(reader, e)?;
                ff.residue_templates.push(template);
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"Residues" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse a single <Residue> element
fn parse_single_residue<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    start: &BytesStart,
) -> Result<ResidueTemplate, ParseError> {
    let name = get_attr(start, b"name")?;
    let override_level = get_attr_opt(start, b"override").and_then(|v| v.parse().ok());

    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    let mut external_bonds = Vec::new();

    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) => match e.name().as_ref() {
                b"Atom" => {
                    let atom_name = get_attr(e, b"name")?;
                    let atom_type = get_attr(e, b"type")?;
                    // L2: an empty type is not a type. Impropers would skip the atom without a
                    // word, so refuse it here, where the residue and atom are still known.
                    if atom_type.is_empty() {
                        return Err(ParseError::InvalidValue(format!(
                            "residue '{name}' atom '{atom_name}' has an empty type"
                        )));
                    }
                    atoms.push(ResidueAtom {
                        name: atom_name,
                        atom_type,
                        charge: get_attr_f32_opt(e, b"charge"),
                    });
                }
                b"Bond" => {
                    // Try "atomName1"/"atomName2" first
                    let n1 = get_attr_opt(e, b"atomName1");
                    let n2 = get_attr_opt(e, b"atomName2");

                    if let (Some(n1), Some(n2)) = (n1, n2) {
                        bonds.push((n1, n2));
                    } else {
                        // Try "from"/"to" (indices or names)
                        let from = get_attr(e, b"from")?;
                        let to = get_attr(e, b"to")?;

                        // Try to parse as indices
                        let name1 = if let Ok(idx) = from.parse::<usize>() {
                            atoms.get(idx).map(|a| a.name.clone()).ok_or_else(|| {
                                ParseError::InvalidValue(format!(
                                    "Bond index {} out of bounds",
                                    idx
                                ))
                            })?
                        } else {
                            from
                        };

                        let name2 = if let Ok(idx) = to.parse::<usize>() {
                            atoms.get(idx).map(|a| a.name.clone()).ok_or_else(|| {
                                ParseError::InvalidValue(format!(
                                    "Bond index {} out of bounds",
                                    idx
                                ))
                            })?
                        } else {
                            to
                        };

                        bonds.push((name1, name2));
                    }
                }
                b"ExternalBond" => {
                    // Try "atomName" first
                    if let Some(name) = get_attr_opt(e, b"atomName") {
                        external_bonds.push(name);
                    } else {
                        // Try "from" (index or name)
                        let from = get_attr(e, b"from")?;

                        // Try to parse as index
                        let name = if let Ok(idx) = from.parse::<usize>() {
                            atoms.get(idx).map(|a| a.name.clone()).ok_or_else(|| {
                                ParseError::InvalidValue(format!(
                                    "ExternalBond index {} out of bounds",
                                    idx
                                ))
                            })?
                        } else {
                            from
                        };

                        external_bonds.push(name);
                    }
                }
                _ => {}
            },
            Ok(Event::End(ref e)) if e.name().as_ref() == b"Residue" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(ResidueTemplate {
        name,
        atoms,
        bonds,
        external_bonds,
        override_level,
    })
}

/// Parse <HarmonicBondForce> section
fn parse_harmonic_bonds<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Bond" => {
                ff.harmonic_bonds.push(HarmonicBondParam {
                    class1: get_attr_either(e, b"class1", b"type1")?,
                    class2: get_attr_either(e, b"class2", b"type2")?,
                    k: get_attr_f32(e, b"k")?,
                    length: get_attr_f32(e, b"length")?,
                });
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"HarmonicBondForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse <HarmonicAngleForce> section
fn parse_harmonic_angles<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Angle" => {
                ff.harmonic_angles.push(HarmonicAngleParam {
                    class1: get_attr_either(e, b"class1", b"type1")?,
                    class2: get_attr_either(e, b"class2", b"type2")?,
                    class3: get_attr_either(e, b"class3", b"type3")?,
                    k: get_attr_f32(e, b"k")?,
                    angle: get_attr_f32(e, b"angle")?,
                });
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"HarmonicAngleForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Read the `ordering` attribute of a `<PeriodicTorsionForce>` start tag.
///
/// OpenMM applies this attribute to every `<Improper>` in the element. Any value other than
/// `default` or `amber` is an error that names the value; it is never read as a default.
fn improper_ordering_attr(e: &BytesStart) -> Result<ImproperOrdering, ParseError> {
    match get_attr_opt(e, b"ordering").as_deref() {
        None | Some("default") => Ok(ImproperOrdering::Default),
        Some("amber") => Ok(ImproperOrdering::Amber),
        Some(other) => Err(ParseError::UnsupportedImproperOrdering(other.to_string())),
    }
}

/// Parse <PeriodicTorsionForce> section
fn parse_periodic_torsions<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    improper_ordering: ImproperOrdering,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) => match e.name().as_ref() {
                b"Proper" => {
                    let torsion = parse_torsion_element(e)?;
                    ff.proper_torsions.push(ProperTorsionParam {
                        class1: torsion.0,
                        class2: torsion.1,
                        class3: torsion.2,
                        class4: torsion.3,
                        terms: torsion.4,
                    });
                }
                b"Improper" => {
                    let torsion = parse_torsion_element(e)?;
                    ff.improper_torsions.push(ImproperTorsionParam {
                        class1: torsion.0,
                        class2: torsion.1,
                        class3: torsion.2,
                        class4: torsion.3,
                        terms: torsion.4,
                        ordering: improper_ordering,
                    });
                }
                _ => {}
            },
            Ok(Event::End(ref e)) if e.name().as_ref() == b"PeriodicTorsionForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse a torsion element with potentially multiple periodicities
fn parse_torsion_element(
    e: &BytesStart,
) -> Result<(String, String, String, String, Vec<TorsionTerm>), ParseError> {
    let class1 = get_attr_opt(e, b"class1")
        .or(get_attr_opt(e, b"type1"))
        .unwrap_or_default();
    let class2 = get_attr_opt(e, b"class2")
        .or(get_attr_opt(e, b"type2"))
        .unwrap_or_default();
    let class3 = get_attr_opt(e, b"class3")
        .or(get_attr_opt(e, b"type3"))
        .unwrap_or_default();
    let class4 = get_attr_opt(e, b"class4")
        .or(get_attr_opt(e, b"type4"))
        .unwrap_or_default();

    let mut terms = Vec::new();

    // Check for single term (periodicity, phase, k)
    if let (Some(periodicity), Some(phase), Some(k)) = (
        get_attr_f32_opt(e, b"periodicity"),
        get_attr_f32_opt(e, b"phase"),
        get_attr_f32_opt(e, b"k"),
    ) {
        terms.push(TorsionTerm {
            periodicity: periodicity as u32,
            phase,
            k,
        });
    }

    // Check for multiple terms (periodicity1, phase1, k1, etc.)
    for i in 1..=6 {
        let per_key = format!("periodicity{}", i);
        let phase_key = format!("phase{}", i);
        let k_key = format!("k{}", i);

        if let (Some(periodicity), Some(phase), Some(k)) = (
            get_attr_f32_opt(e, per_key.as_bytes()),
            get_attr_f32_opt(e, phase_key.as_bytes()),
            get_attr_f32_opt(e, k_key.as_bytes()),
        ) {
            terms.push(TorsionTerm {
                periodicity: periodicity as u32,
                phase,
                k,
            });
        }
    }

    Ok((class1, class2, class3, class4, terms))
}

/// Parse <NonbondedForce> section
///
/// Note: In some force fields (like ff19SB), atoms use "class" instead of "type",
/// and charges are defined per-residue rather than per-atom-type.
fn parse_nonbonded<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
    e: &BytesStart,
) -> Result<(), ParseError> {
    ff.lj14scale = get_attr_f32_opt(e, b"lj14scale").unwrap_or(0.5);
    ff.coulomb14scale = get_attr_f32_opt(e, b"coulomb14scale").unwrap_or(0.833333);

    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Atom" => {
                // Try "type" first, fall back to "class"
                let atom_type = get_attr_opt(e, b"type")
                    .or_else(|| get_attr_opt(e, b"class"))
                    .ok_or_else(|| ParseError::MissingAttribute("type or class".to_string()))?;

                // Charge is optional (may be defined per-residue)
                let charge = get_attr_f32_opt(e, b"charge").unwrap_or(0.0);

                ff.nonbonded_params.push(NonbondedParam {
                    atom_type,
                    charge,
                    sigma: get_attr_f32(e, b"sigma")?,
                    epsilon: get_attr_f32(e, b"epsilon")?,
                });
            }
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Exception" => {
                ff.exceptions.push(NonbondedException {
                    type1: get_attr(e, b"type1")?,
                    type2: get_attr(e, b"type2")?,
                    charge_prod: get_attr_f32(e, b"chargeProd")?,
                    sigma: get_attr_f32(e, b"sigma")?,
                    epsilon: get_attr_f32(e, b"epsilon")?,
                });
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"NonbondedForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse <GBSAOBCForce> section for implicit solvent
fn parse_gbsa_obc<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Atom" => {
                ff.gbsa_obc_params.push(GBSAOBCParam {
                    atom_type: get_attr(e, b"type")?,
                    radius: get_attr_f32(e, b"radius")?,
                    scale: get_attr_f32(e, b"scale")?,
                });
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"GBSAOBCForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    Ok(())
}

/// Parse <CMAPTorsionForce> section
fn parse_cmap<R: std::io::BufRead>(
    reader: &mut Reader<R>,
    ff: &mut ForceField,
) -> Result<(), ParseError> {
    let mut buf = Vec::new();
    let mut maps = Vec::new();
    let mut torsions = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) if e.name().as_ref() == b"Map" => {
                // Read the grid data as text content
                let grid = parse_cmap_grid(reader)?;
                maps.push(grid);
            }
            Ok(Event::Empty(ref e)) if e.name().as_ref() == b"Torsion" => {
                torsions.push(CMAPTorsion {
                    class1: get_attr_either(e, b"class1", b"type1")?,
                    type2: get_attr_either(e, b"class2", b"type2")?,
                    type3: get_attr_either(e, b"class3", b"type3")?,
                    type4: get_attr_either(e, b"class4", b"type4")?,
                    class5: get_attr_either(e, b"class5", b"type5")?,
                    map_index: get_attr_u32(e, b"map")? as usize,
                });
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"CMAPTorsionForce" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    if !maps.is_empty() {
        ff.cmap_data = Some(CMAPData { maps, torsions });
    }

    Ok(())
}

/// Parse CMAP grid content
fn parse_cmap_grid<R: std::io::BufRead>(reader: &mut Reader<R>) -> Result<CMAPGrid, ParseError> {
    let mut buf = Vec::new();
    let mut text_content = String::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Text(e)) => {
                text_content.push_str(&e.unescape().unwrap_or_default());
            }
            Ok(Event::End(ref e)) if e.name().as_ref() == b"Map" => break,
            Ok(Event::Eof) => break,
            Err(e) => return Err(ParseError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    // Parse space-separated floats
    let energies: Vec<f32> = text_content
        .split_whitespace()
        .filter_map(|s| s.parse().ok())
        .collect();

    // Determine grid size (typically 24x24 = 576)
    let size = (energies.len() as f64).sqrt() as usize;

    Ok(CMAPGrid { size, energies })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_atom_types_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <AtomTypes>
            <Type class="protein-C" element="C" mass="12.01" name="protein-C" />
            <Type class="protein-N" element="N" mass="14.01" name="protein-N" />
          </AtomTypes>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.atom_types.len(), 2);
        assert_eq!(ff.atom_types[0].name, "protein-C");
        assert_eq!(ff.atom_types[0].mass, 12.01);
        assert_eq!(ff.atom_types[1].element, "N");
    }

    #[test]
    fn test_parse_residue_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <Residues>
            <Residue name="ALA">
              <Atom charge="-0.4157" name="N" type="protein-N" />
              <Atom charge="0.2719" name="H" type="protein-H" />
              <Bond atomName1="N" atomName2="H" />
              <ExternalBond atomName="N" />
            </Residue>
          </Residues>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.residue_templates.len(), 1);
        assert_eq!(ff.residue_templates[0].name, "ALA");
        assert_eq!(ff.residue_templates[0].atoms.len(), 2);
        assert_eq!(ff.residue_templates[0].bonds.len(), 1);
        assert_eq!(ff.residue_templates[0].external_bonds.len(), 1);
    }

    #[test]
    fn test_parse_harmonic_bond_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicBondForce>
            <Bond class1="protein-C" class2="protein-N" k="410031.0" length="0.1335" />
          </HarmonicBondForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.harmonic_bonds.len(), 1);
        assert_eq!(ff.harmonic_bonds[0].k, 410031.0);
        assert_eq!(ff.harmonic_bonds[0].length, 0.1335);
    }

    #[test]
    fn test_parse_periodic_torsion_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <PeriodicTorsionForce>
            <Proper class1="C" class2="CA" class3="CA" class4="C" periodicity1="3" phase1="0" k1="1.0" />
            <Improper class1="N" class2="C" class3="CA" class4="O" periodicity1="2" phase1="3.1415927" k1="2.5" />
          </PeriodicTorsionForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.proper_torsions.len(), 1);
        assert_eq!(ff.proper_torsions[0].terms[0].periodicity, 3);
        assert_eq!(ff.proper_torsions[0].terms[0].k, 1.0);

        assert_eq!(ff.improper_torsions.len(), 1);
        assert!((ff.improper_torsions[0].terms[0].phase - std::f32::consts::PI).abs() < 0.01);
    }

    #[test]
    fn test_parse_nonbonded_exceptions_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <NonbondedForce lj14scale="0.5" coulomb14scale="0.833333">
            <Atom type="C" sigma="0.3" epsilon="0.1" />
            <Exception type1="C" type2="N" chargeProd="0.5" sigma="0.2" epsilon="0.05" />
          </NonbondedForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.nonbonded_params.len(), 1);
        assert_eq!(ff.nonbonded_params[0].sigma, 0.3);

        assert_eq!(ff.exceptions.len(), 1);
        assert_eq!(ff.exceptions[0].type1, "C");
        assert_eq!(ff.exceptions[0].charge_prod, 0.5);
    }

    #[test]
    fn test_parse_malformed_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicBondForce>
            <Bond class1="A" k="not_a_float" length="0.1" />
          </HarmonicBondForce>
        </ForceField>"#;

        let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
        assert!(res.is_err());
    }

    #[test]
    fn test_parse_harmonic_angle_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <HarmonicAngleForce>
            <Angle angle="1.902" class1="C" class2="N" class3="H" k="418.4" />
          </HarmonicAngleForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.harmonic_angles.len(), 1);
        assert_eq!(ff.harmonic_angles[0].angle, 1.902);
        assert_eq!(ff.harmonic_angles[0].k, 418.4);
        assert_eq!(ff.harmonic_angles[0].class1, "C");
    }

    #[test]
    fn test_parse_gbsa_obc_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <GBSAOBCForce>
            <Atom radius="0.15" scale="0.8" type="C" />
          </GBSAOBCForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert_eq!(ff.gbsa_obc_params.len(), 1);
        assert_eq!(ff.gbsa_obc_params[0].radius, 0.15);
        assert_eq!(ff.gbsa_obc_params[0].scale, 0.8);
    }

    #[test]
    fn test_parse_cmap_xml() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <CMAPTorsionForce>
            <Map>
              0.1 0.2
              0.3 0.4
            </Map>
            <Torsion class1="N" class2="CA" class3="C" class4="N" class5="CA" map="0" />
          </CMAPTorsionForce>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        assert!(ff.cmap_data.is_some());
        let cmap = ff.cmap_data.as_ref().unwrap();
        assert_eq!(cmap.maps.len(), 1);
        assert_eq!(cmap.maps[0].size, 2); // sqrt(4)
        assert_eq!(cmap.maps[0].energies, vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(cmap.torsions.len(), 1);
        assert_eq!(cmap.torsions[0].map_index, 0);
    }

    #[test]
    fn test_parse_residue_bond_indices() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <Residues>
            <Residue name="TEST">
              <Atom name="N" type="NT" />
              <Atom name="CA" type="CT" />
              <Bond from="0" to="1" />
              <ExternalBond from="0" />
            </Residue>
          </Residues>
        </ForceField>"#;

        let ff = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap();

        let res = &ff.residue_templates[0];
        assert_eq!(res.bonds[0], ("N".to_string(), "CA".to_string()));
        assert_eq!(res.external_bonds[0], "N".to_string());
    }

    #[test]
    fn test_parse_missing_attribute() {
        let xml = r#"<?xml version="1.0"?>
        <ForceField>
          <AtomTypes>
            <Type name="missing_mass" element="C" />
          </AtomTypes>
        </ForceField>"#;

        let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
        assert!(res.is_err());
        match res.unwrap_err() {
            ParseError::MissingAttribute(attr) => assert_eq!(attr, "mass"),
            _ => panic!("Expected MissingAttribute error"),
        }
    }

    fn include_targets(xml: &str) -> Vec<String> {
        match parse_xml_reader(xml.as_bytes(), "test".to_string()) {
            Err(ParseError::UnsupportedInclude { targets, .. }) => targets,
            other => panic!("expected UnsupportedInclude, got {other:?}"),
        }
    }

    #[test]
    fn test_include_errors_and_names_every_file() {
        let xml = r#"<ForceField>
          <Include file="a.xml"/>
          <Include file="sub/b.xml"></Include>
        </ForceField>"#;
        assert_eq!(include_targets(xml), ["a.xml", "sub/b.xml"]);
        let message = parse_xml_reader(xml.as_bytes(), "test".to_string())
            .unwrap_err()
            .to_string();
        assert!(message.contains("a.xml") && message.contains("sub/b.xml"));
    }

    #[test]
    fn test_include_errors_even_with_local_parameters() {
        let xml = r#"<ForceField>
          <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
          <Include file="more.xml"/>
        </ForceField>"#;
        assert_eq!(include_targets(xml), ["more.xml"]);
    }

    #[test]
    fn test_include_without_file_attribute_errors() {
        let res = parse_xml_reader(
            r#"<ForceField><Include/></ForceField>"#.as_bytes(),
            "test".to_string(),
        );
        assert!(
            matches!(res, Err(ParseError::MissingAttribute(_))),
            "{res:?}"
        );
    }

    #[test]
    fn test_empty_force_field_errors() {
        for xml in [
            "",
            "<ForceField/>",
            "<ForceField><Script>x</Script></ForceField>",
        ] {
            let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
            assert!(
                matches!(res, Err(ParseError::EmptyForceField(_))),
                "{xml:?}: {res:?}"
            );
        }
    }

    #[test]
    fn test_include_nested_in_a_section_errors() {
        let ty = r#"<Type name="C" class="C" element="C" mass="12.01"/>"#;
        for xml in [
            format!(
                r#"<ForceField><AtomTypes>{ty}<Include file="x.xml"/></AtomTypes></ForceField>"#
            ),
            r#"<ForceField><Residues><Residue name="A"><Include file="x.xml"/></Residue></Residues></ForceField>"#.to_string(),
            r#"<ForceField><HarmonicBondForce><Include file="x.xml"></Include></HarmonicBondForce></ForceField>"#.to_string(),
        ] {
            assert_eq!(include_targets(&xml), ["x.xml"], "{xml}");
        }
    }

    const WITH_LJ: &str = r#"<ForceField>
      <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
      <Residues><Residue name="A"><Atom name="C1" type="C"/></Residue></Residues>
      <HarmonicBondForce><Bond class1="C" class2="C" length="0.15" k="1.0"/></HarmonicBondForce>
      <LennardJonesForce lj14scale="1.0"><Atom class="C" sigma="0.3" epsilon="0.4"/></LennardJonesForce>
    </ForceField>"#;

    #[test]
    fn test_lennard_jones_force_errors_at_any_depth() {
        let nested = r#"<ForceField><AtomTypes><LennardJonesForce/></AtomTypes></ForceField>"#;
        for xml in [WITH_LJ, nested] {
            let err = parse_xml_reader(xml.as_bytes(), "test".to_string()).unwrap_err();
            assert!(
                matches!(err, ParseError::UnsupportedLennardJonesForce { .. }),
                "{err:?}"
            );
            assert!(err.to_string().contains("LennardJonesForce"), "{err}");
        }
    }

    #[test]
    fn test_bonded_geometry_only_reads_a_lennard_jones_file() {
        let geometry = parse_bonded_geometry_only_reader(WITH_LJ.as_bytes(), "test".to_string())
            .expect("geometry load");
        assert_eq!(geometry.harmonic_bonds().len(), 1);
        assert!(geometry.harmonic_angles().is_empty());
        assert!(geometry.has_residue("A"));
        assert!(!geometry.has_residue("B"));
        assert_eq!(geometry.atom_class("A", "C1"), Some("C"));
        assert_eq!(geometry.atom_class("A", "missing"), None);
    }

    #[test]
    fn test_bonded_geometry_only_still_rejects_include() {
        let res = parse_bonded_geometry_only_reader(
            r#"<ForceField><Include file="x.xml"/></ForceField>"#.as_bytes(),
            "test".to_string(),
        );
        assert!(matches!(res, Err(ParseError::UnsupportedInclude { .. })));
    }

    /// A temporary file that is removed when the test ends, even if an assertion panics.
    struct TempXml(std::path::PathBuf);

    impl TempXml {
        fn new(stem: &str, contents: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("sp236_parser_{stem}_{}.xml", std::process::id()));
            std::fs::write(&path, contents).expect("write temp force field");
            TempXml(path)
        }

        fn path_str(&self) -> &str {
            self.0.to_str().expect("UTF-8 temp path")
        }
    }

    impl Drop for TempXml {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn sp236_parser_geometry_only_raises_without_bonds_and_angles() {
        // Template-only file: atom types and residues, no HarmonicBondForce or angles.
        let xml = r#"<ForceField>
          <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
          <Residues><Residue name="A"><Atom name="C1" type="C"/></Residue></Residues>
        </ForceField>"#;
        let file = TempXml::new("geometry_empty", xml);
        let res = parse_bonded_geometry_only_xml(file.path_str());
        assert!(
            res.is_err(),
            "a file with no bonds and no angles must raise"
        );
        let message = res.err().expect("error").to_string();
        assert!(message.contains(file.path_str()), "{message}");
    }

    #[test]
    fn sp236_parser_lennard_jones_error_names_the_file() {
        let file = TempXml::new("lennard_jones", WITH_LJ);
        let message = parse_forcefield_xml(file.path_str())
            .expect_err("LennardJonesForce must raise")
            .to_string();
        assert!(message.contains(file.path_str()), "{message}");
    }

    #[test]
    fn sp236_parser_empty_force_field_names_the_path() {
        let xml = r#"<ForceField><AtomTypes></AtomTypes></ForceField>"#;
        let file = TempXml::new("empty", xml);
        let message = parse_forcefield_xml(file.path_str())
            .expect_err("an empty document must raise")
            .to_string();
        assert!(message.contains(file.path_str()), "{message}");
    }

    #[test]
    fn sp236_parser_include_error_names_the_file() {
        let xml = r#"<ForceField><Include file="other.xml"/></ForceField>"#;
        let file = TempXml::new("include", xml);
        let message = parse_forcefield_xml(file.path_str())
            .expect_err("Include must raise")
            .to_string();
        assert!(message.contains(file.path_str()), "{message}");
        assert!(message.contains("other.xml"), "{message}");
    }

    #[test]
    fn sp236_parser_geometry_only_include_error_names_the_file() {
        // An Include must stop the geometry-only reader too, before it can report that the
        // file has no bonded geometry.
        let xml = r#"<ForceField><Include file="other.xml"/></ForceField>"#;
        let file = TempXml::new("geometry_include", xml);
        match parse_bonded_geometry_only_xml(file.path_str()) {
            Err(ParseError::UnsupportedInclude {
                file: named,
                targets,
            }) => {
                assert_eq!(named, file.path_str());
                assert_eq!(targets, vec!["other.xml".to_string()]);
            }
            Err(other) => panic!("expected UnsupportedInclude, got {other}"),
            Ok(_) => panic!("an Include must raise"),
        }
    }

    #[test]
    fn residue_atom_with_empty_type_is_a_parse_error() {
        let xml = r#"<ForceField><Residues><Residue name="XXX">
            <Atom name="CA" type=""/>
        </Residue></Residues></ForceField>"#;
        let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
        match res {
            Err(ParseError::InvalidValue(msg)) => {
                assert!(msg.contains("XXX") && msg.contains("CA"), "message: {msg}")
            }
            other => panic!("expected InvalidValue, got {other:?}"),
        }
    }

    #[test]
    fn unknown_improper_ordering_is_an_error_on_a_self_closing_element() {
        // L3: `<PeriodicTorsionForce/>` has no end tag, so it never reached the section parser.
        let xml = r#"<ForceField><PeriodicTorsionForce ordering="charmm"/></ForceField>"#;
        let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
        match res {
            Err(ParseError::UnsupportedImproperOrdering(v)) => assert_eq!(v, "charmm"),
            other => panic!("expected UnsupportedImproperOrdering, got {other:?}"),
        }
    }

    #[test]
    fn unknown_improper_ordering_is_an_error_on_an_open_element() {
        let xml = r#"<ForceField><PeriodicTorsionForce ordering="charmm"></PeriodicTorsionForce></ForceField>"#;
        let res = parse_xml_reader(xml.as_bytes(), "test".to_string());
        assert!(matches!(
            res,
            Err(ParseError::UnsupportedImproperOrdering(ref v)) if v == "charmm"
        ));
    }
}
