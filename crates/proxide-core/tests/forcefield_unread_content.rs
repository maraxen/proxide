//! A force field file must not lose content silently. Each test feeds the parser an
//! inline document and checks that unread or unparsable content is refused, named, and
//! (where the option allows it) listed in the loaded force field.

use proxide_core::forcefield::{
    parse_xml_reader, parse_xml_reader_with, ForceField, ParseError, ParseOptions,
};

const BASE_START: &str = r#"<ForceField>
 <AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
 <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
  <Atom type="C" charge="0.0" sigma="0.3" epsilon="0.4"/>
 </NonbondedForce>
"#;

fn doc(body: &str) -> String {
    format!("{BASE_START}{body}\n</ForceField>\n")
}

fn load(xml: &str, allow: bool) -> Result<ForceField, ParseError> {
    let options = ParseOptions {
        allow_unread_elements: allow,
    };
    parse_xml_reader_with(xml.as_bytes(), "test_ff".to_string(), options)
}

fn message(err: &ParseError) -> String {
    err.to_string()
}

#[test]
fn unread_direct_child_is_refused_and_named() {
    let xml = doc("<CustomBondForce energy=\"x\"></CustomBondForce>");
    let err = load(&xml, false).expect_err("an unread child must be refused");
    let text = message(&err);
    assert!(text.contains("CustomBondForce"), "{text}");
    assert!(text.contains("test_ff"), "{text}");
    assert!(text.contains("allow_unread_elements"), "{text}");
}

#[test]
fn unread_direct_child_is_listed_with_the_option() {
    let xml = doc("<CustomBondForce energy=\"x\"></CustomBondForce>");
    let ff = load(&xml, true).expect("the option lifts the unread refusal");
    assert_eq!(
        ff.unread_elements.as_deref(),
        Some(&["ForceField/CustomBondForce".to_string()][..])
    );
}

#[test]
fn info_is_allowed_and_nothing_is_listed_when_nothing_is_skipped() {
    let xml = doc("<Info><Source>x</Source></Info>");
    let ff = load(&xml, false).expect("Info is metadata, not content");
    assert_eq!(ff.unread_elements.as_deref(), Some(&[][..]));
}

#[test]
fn missing_coulomb_scale_is_refused_even_with_the_option() {
    let xml = BASE_START
        .replace(" coulomb14scale=\"0.833333\"", "")
        .replace("</NonbondedForce>", "</NonbondedForce>\n</ForceField>");
    for allow in [false, true] {
        let err = load(&xml, allow).expect_err("a missing scale must be refused");
        let text = message(&err);
        assert!(text.contains("coulomb14scale"), "{text}");
        assert!(text.contains("test_ff"), "{text}");
    }
}

#[test]
fn closing_tag_atom_is_read_not_skipped() {
    let xml = doc(
        "<Residues><Residue name=\"XXX\"><Atom name=\"C1\" type=\"C\" charge=\"0.5\"></Atom>\
         </Residue></Residues>",
    );
    let ff = load(&xml, false).expect("the template is read");
    let residue = ff.get_residue("XXX").expect("residue XXX");
    assert_eq!(residue.atoms.len(), 1);
    assert_eq!(residue.atoms[0].charge, Some(0.5));
}

#[test]
fn unparsable_charge_is_refused_naming_file_element_and_attribute() {
    let xml = doc("<Residues><Residue name=\"XXX\"><Atom name=\"C1\" type=\"C\" charge=\"abc\"/></Residue></Residues>");
    let err = load(&xml, true).expect_err("an unparsable number must be refused");
    let text = message(&err);
    assert!(text.contains("test_ff"), "{text}");
    assert!(text.contains("Atom"), "{text}");
    assert!(text.contains("charge"), "{text}");
    assert!(text.contains("abc"), "{text}");
}

#[test]
fn non_finite_sigma_is_refused() {
    let xml = BASE_START.replace("sigma=\"0.3\"", "sigma=\"nan\"") + "</ForceField>\n";
    let err = load(&xml, false).expect_err("NaN must be refused");
    assert!(message(&err).contains("sigma"), "{}", message(&err));
}

#[test]
fn periodicity_seven_is_refused_not_dropped() {
    let xml = doc(
        "<PeriodicTorsionForce><Proper class1=\"C\" class2=\"C\" class3=\"C\" class4=\"C\" \
         periodicity7=\"2\" phase7=\"0\" k7=\"1\"/></PeriodicTorsionForce>",
    );
    let err = load(&xml, false).expect_err("periodicity7 must not be dropped");
    assert!(message(&err).contains("periodicity7"), "{}", message(&err));
}

#[test]
fn lennard_jones_and_include_stay_refused_with_the_option() {
    let lj = doc("<LennardJonesForce></LennardJonesForce>");
    assert!(load(&lj, true).is_err());
    let include = doc("<Include file=\"other.xml\"/>");
    let err = load(&include, true).expect_err("Include is not resolved");
    assert!(message(&err).contains("other.xml"), "{}", message(&err));
}

#[test]
fn script_is_refused_and_its_effect_is_named_for_glycam_text() {
    let xml = doc("<Script>\n# Some 1-4 interactions should be unscaled.\n</Script>");
    let err = load(&xml, false).expect_err("a script must be refused");
    let text = message(&err);
    assert!(text.contains("Script"), "{text}");
    assert!(text.contains("1-4"), "{text}");
    assert!(text.contains("allow_unread_elements"), "{text}");
    assert!(text.contains("wrong 1-4"), "{text}");
}

#[test]
fn script_is_listed_with_the_option() {
    let xml = doc("<Script>import openmm</Script>");
    let ff = load(&xml, true).expect("the option lets a script through");
    assert_eq!(
        ff.unread_elements.as_deref(),
        Some(&["ForceField/Script".to_string()][..])
    );
}

#[test]
fn every_problem_in_a_file_is_named() {
    let xml = doc("<Include file=\"a.xml\"/><Patches></Patches><CustomBondForce/>")
        .replace(" coulomb14scale=\"0.833333\"", "");
    let err = load(&xml, true).expect_err("several problems");
    let text = message(&err);
    for needle in ["a.xml", "Patches", "CustomBondForce", "coulomb14scale"] {
        assert!(text.contains(needle), "missing {needle} in: {text}");
    }
}

#[test]
fn bare_parse_xml_reader_keeps_default_refusal() {
    let xml = doc("<Patches></Patches>");
    assert!(parse_xml_reader(xml.as_bytes(), "x".to_string()).is_err());
}
