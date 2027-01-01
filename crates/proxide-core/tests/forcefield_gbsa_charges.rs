//! FR-11: a `<GBSAOBCForce><Atom charge=...>` that disagrees with the force field's own charge
//! for its atom type is refused at load. The message names the type and the file. A file with
//! nothing to compare with loads as before.

use proxide_core::forcefield::{parse_xml_reader, ForceField, ParseError};

/// One `C` type, a NonbondedForce entry and a GBSA entry whose charges the caller chooses.
/// `nonbonded_charge` is the NonbondedForce charge; `gbsa_charge` is the GBSA charge attribute.
fn doc(nonbonded_charge: &str, gbsa_charge: &str) -> String {
    format!(
        r#"<ForceField>
 <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
 <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
  <Atom type="C" charge="{nonbonded_charge}" sigma="0.3" epsilon="0.4"/>
 </NonbondedForce>
 <GBSAOBCForce>
  <Atom type="C" charge="{gbsa_charge}" radius="0.15" scale="0.8"/>
 </GBSAOBCForce>
</ForceField>"#
    )
}

fn load(xml: &str) -> Result<ForceField, ParseError> {
    parse_xml_reader(xml.as_bytes(), "test_ff".to_string())
}

fn message(err: &ParseError) -> String {
    err.to_string()
}

#[test]
fn gbsa_charge_that_differs_from_nonbonded_is_refused_and_named() {
    let err = load(&doc("0.0", "0.2")).expect_err("a conflicting GBSA charge must be refused");
    let text = message(&err);
    assert!(text.contains("GBSAOBCForce"), "{text}");
    assert!(text.contains("type C"), "{text}");
    assert!(text.contains("test_ff"), "{text}");
}

#[test]
fn gbsa_charge_that_differs_from_a_template_atom_is_refused_and_named() {
    // No charge in NonbondedForce, so the residue template's 0.5 is the NonbondedForce charge.
    let xml = r#"<ForceField>
 <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
 <Residues><Residue name="XXX"><Atom name="C1" type="C" charge="0.5"/></Residue></Residues>
 <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
  <Atom type="C" sigma="0.3" epsilon="0.4"/>
 </NonbondedForce>
 <GBSAOBCForce>
  <Atom type="C" charge="0.3" radius="0.15" scale="0.8"/>
 </GBSAOBCForce>
</ForceField>"#;
    let err = load(xml).expect_err("a GBSA charge that differs from the template must be refused");
    let text = message(&err);
    assert!(text.contains("type C"), "{text}");
    assert!(text.contains("test_ff"), "{text}");
}

#[test]
fn equal_charge_written_differently_loads() {
    // "0.50" and "0.5" are the same number
    load(&doc("0.50", "0.5")).expect("equal charges load whatever their spelling");
}

#[test]
fn gbsa_entry_without_a_charge_attribute_loads_as_before() {
    let xml = r#"<ForceField>
 <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
 <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
  <Atom type="C" charge="0.0" sigma="0.3" epsilon="0.4"/>
 </NonbondedForce>
 <GBSAOBCForce>
  <Atom type="C" radius="0.15" scale="0.8"/>
 </GBSAOBCForce>
</ForceField>"#;
    let ff = load(xml).expect("a GBSA entry without a charge has nothing to compare");
    assert_eq!(ff.gbsa_obc_params[0].charge, None);
}

#[test]
fn gbsa_charge_is_read_as_a_number() {
    let ff = load(&doc("0.0", "0.0")).expect("equal charges load");
    assert_eq!(ff.gbsa_obc_params[0].charge, Some(0.0));
}

#[test]
fn gbsa_file_without_anything_to_compare_loads() {
    // The shape of the four shipped implicit files: GBSA entries only, numeric types.
    let xml = r#"<ForceField>
 <GBSAOBCForce>
  <Atom type="0" charge="-0.4157" radius="0.1706" scale="0.79"/>
  <Atom type="1" charge="0.2719" radius="0.115" scale="0.85"/>
 </GBSAOBCForce>
</ForceField>"#;
    let ff = load(xml).expect("a file with nothing to compare with loads");
    assert_eq!(ff.gbsa_obc_params.len(), 2);
}
