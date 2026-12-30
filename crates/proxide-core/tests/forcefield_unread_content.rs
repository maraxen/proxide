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
    // The NonbondedForce takes the charge from the residue, so the template's 0.5 is the charge
    // the atom gets. A value other than 0.0 shows the template was read, not defaulted.
    let base = BASE_START.replace(
        "<Atom type=\"C\" charge=\"0.0\" sigma=\"0.3\" epsilon=\"0.4\"/>",
        "<UseAttributeFromResidue name=\"charge\"/>\n  <Atom type=\"C\" sigma=\"0.3\" epsilon=\"0.4\"/>",
    );
    assert!(
        base.contains("UseAttributeFromResidue"),
        "BASE_START changed"
    );
    let xml = format!(
        "{base}<Residues><Residue name=\"XXX\"><Atom name=\"C1\" type=\"C\" charge=\"0.5\"></Atom>\
         </Residue></Residues>\n</ForceField>\n"
    );
    let ff = load(&xml, false).expect("the template is read");
    let residue = ff.get_residue("XXX").expect("residue XXX");
    assert_eq!(residue.atoms.len(), 1);
    assert_eq!(residue.atoms[0].name, "C1");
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

/// A file with the base section and a body: `ForceField` with the given children
fn root(body: &str) -> String {
    format!("<ForceField>{body}</ForceField>")
}

const CMAP_HEAD: &str = r#"<CMAPTorsionForce>"#;

#[test]
fn unquoted_attribute_is_an_error_naming_the_file_and_attribute() {
    let xml = doc(
        r#"<Residues><Residue name="ALA"><Atom name="CA" type="C" charge=-0.4/></Residue></Residues>"#,
    );
    let text = message(&load(&xml, false).expect_err("an unquoted attribute must be refused"));
    assert!(text.contains("test_ff"), "{text}");
    assert!(text.contains("charge"), "{text}");
}

#[test]
fn duplicated_attribute_is_an_error() {
    let xml = root(
        r#"<AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
           <HarmonicBondForce><Bond class1="C" class2="C" k="1" k="2" length="0.1"/></HarmonicBondForce>"#,
    );
    let text = message(&load(&xml, true).expect_err("a duplicated attribute must be refused"));
    assert!(
        text.contains("<Bond> k") && text.contains("given twice"),
        "{text}"
    );
}

#[test]
fn cmap_comment_between_numbers_does_not_merge_them() {
    let xml = root(&format!(
        "{CMAP_HEAD}<Map>1 2<!-- split -->3 4</Map></CMAPTorsionForce>"
    ));
    let ff = load(&xml, false).expect("a valid 2x2 grid loads");
    let grid = &ff.cmap_data.expect("grid").maps[0];
    assert_eq!(grid.energies, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn cmap_grid_in_cdata_is_read() {
    let xml = root(&format!(
        "{CMAP_HEAD}<Map><![CDATA[1 2 3 4]]></Map></CMAPTorsionForce>"
    ));
    let ff = load(&xml, false).expect("a CDATA grid loads");
    assert_eq!(
        ff.cmap_data.expect("grid").maps[0].energies,
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn empty_cmap_grid_is_refused() {
    let xml = root(&format!("{CMAP_HEAD}<Map></Map></CMAPTorsionForce>"));
    let text = message(&load(&xml, false).expect_err("an empty grid must be refused"));
    assert!(text.contains("empty"), "{text}");
}

#[test]
fn truncated_file_is_refused() {
    let xml = "<ForceField><AtomTypes><Type name=\"C\" class=\"C\" element=\"C\" mass=\"12.01\"/></AtomTypes>";
    let text = message(&load(xml, false).expect_err("a truncated file must be refused"));
    assert!(text.contains("ends before its root"), "{text}");
}

#[test]
fn content_after_the_root_is_refused() {
    let xml = format!("{}<DrudeForce/>", doc(""));
    let text = message(&load(&xml, true).expect_err("content after the root must be refused"));
    assert!(
        text.contains("DrudeForce") && text.contains("follows the root"),
        "{text}"
    );
}

#[test]
fn unexpected_root_element_is_refused() {
    let xml = "<Foo><AtomTypes><Type name=\"C\" class=\"C\" element=\"C\" mass=\"12.01\"/></AtomTypes></Foo>";
    let text = message(&load(xml, false).expect_err("an unknown root must be refused"));
    assert!(
        text.contains("<Foo>") && text.contains("ForceField"),
        "{text}"
    );
}

#[test]
fn nonbonded_sections_with_different_scales_are_refused() {
    let second = r#"<NonbondedForce lj14scale="1.0" coulomb14scale="1.0"><Atom type="C" charge="0.0" sigma="0.3" epsilon="0.4"/></NonbondedForce>"#;
    let text = message(&load(&doc(second), true).expect_err("conflicting scales must be refused"));
    assert!(text.contains("different 1-4 scale"), "{text}");
}

#[test]
fn nonbonded_sections_with_equal_scales_load() {
    let second = r#"<NonbondedForce lj14scale="0.5" coulomb14scale="0.833333"><Atom type="C" charge="0.0" sigma="0.3" epsilon="0.4"/></NonbondedForce>"#;
    load(&doc(second), false).expect("equal scales load");
}

#[test]
fn unknown_child_of_a_read_section_is_refused_and_listed_with_the_option() {
    let body = r#"<NonbondedForce lj14scale="0.5" coulomb14scale="0.833333"><Atom type="C" charge="0.0" sigma="0.3" epsilon="0.4"/><Foo/></NonbondedForce>"#;
    let xml = root(&format!(
        "<AtomTypes><Type name=\"C\" class=\"C\" element=\"C\" mass=\"12.01\"/></AtomTypes>{body}"
    ));
    let text = message(&load(&xml, false).expect_err("an unknown child must be refused"));
    assert!(text.contains("NonbondedForce/Foo"), "{text}");
    let ff = load(&xml, true).expect("the option lifts it");
    assert_eq!(
        ff.unread_elements.as_deref(),
        Some(&["ForceField/NonbondedForce/Foo".to_string()][..])
    );
}

#[test]
fn unknown_child_of_a_residue_is_refused_but_a_harmless_one_is_not() {
    let residue = |child: &str| {
        doc(&format!(
            r#"<Residues><Residue name="ALA"><Atom name="CA" type="C" charge="0.0"/>{child}</Residue></Residues>"#
        ))
    };
    let text = message(&load(&residue("<Foo/>"), false).expect_err("refused"));
    assert!(text.contains("Residues/Residue/Foo"), "{text}");
    load(&residue("<VirtualSite type=\"x\"/>"), false).expect("VirtualSite is harmless");
}

#[test]
fn every_problem_of_a_file_is_reported_in_document_order() {
    let xml = root(
        r#"<AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
           <InitializationScript>x</InitializationScript>
           <HarmonicBondForce><Bond class1="C" class2="C" k="abc" length="0.1"/></HarmonicBondForce>
           <Include/>
           <PeriodicTorsionForce ordering="bogus"></PeriodicTorsionForce>
           <DrudeForce/>"#,
    );
    let text = message(&load(&xml, true).expect_err("refused"));
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("missing {needle}: {text}"))
    };
    assert!(at("<InitializationScript>") < at("<Bond> k"), "{text}");
    assert!(at("<Bond> k") < at("<Include> file"), "{text}");
    assert!(
        at("<Include> file") < at("<PeriodicTorsionForce> ordering"),
        "{text}"
    );
    assert!(
        at("<PeriodicTorsionForce> ordering") < at("DrudeForce"),
        "{text}"
    );
}

#[test]
fn opt_in_advice_is_absent_when_the_option_would_not_load_the_file() {
    let xml = doc(
        r#"<LennardJonesForce lj14scale="1.0"><Atom class="C" sigma="0.3" epsilon="0.4"/></LennardJonesForce><DrudeForce/>"#,
    );
    let text = message(&load(&xml, true).expect_err("LJ is not lifted by the option"));
    assert!(!text.contains("allow_unread_elements"), "{text}");
}

#[test]
fn script_in_cdata_names_the_1_4_effect() {
    let xml = doc(
        "<Script><![CDATA[ forcefield.setScaling('1-4 interactions should be unscaled') ]]></Script>",
    );
    let text = message(&load(&xml, false).expect_err("a script is refused"));
    assert!(text.contains("changes the 1-4 scaling"), "{text}");
    assert!(text.contains("wrong 1-4 terms"), "{text}");
}

#[test]
fn partial_torsion_term_is_refused() {
    let xml = root(
        r#"<AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
           <PeriodicTorsionForce><Proper class1="C" class2="C" class3="C" class4="C" periodicity1="3" phase1="0"/></PeriodicTorsionForce>"#,
    );
    let text = message(&load(&xml, true).expect_err("a partial term must be refused"));
    assert!(text.contains("incomplete"), "{text}");
}

#[test]
fn fractional_periodicity_is_refused() {
    let xml = root(
        r#"<AtomTypes><Type name="C" class="C" element="C" mass="12.01"/></AtomTypes>
           <PeriodicTorsionForce><Proper class1="C" class2="C" class3="C" class4="C" periodicity1="2.5" phase1="0" k1="1"/></PeriodicTorsionForce>"#,
    );
    let text = message(&load(&xml, true).expect_err("refused"));
    assert!(text.contains("2.5"), "{text}");
}

#[test]
fn non_integer_residue_override_is_refused() {
    let xml = doc(
        r#"<Residues><Residue name="ALA" override="x"><Atom name="CA" type="C" charge="0.0"/></Residue></Residues>"#,
    );
    let text = message(&load(&xml, false).expect_err("refused"));
    assert!(text.contains("override"), "{text}");
}

#[test]
fn non_square_cmap_grid_is_refused() {
    let xml = root(&format!("{CMAP_HEAD}<Map>1 2 3</Map></CMAPTorsionForce>"));
    let text = message(&load(&xml, true).expect_err("refused"));
    assert!(text.contains("not square"), "{text}");
}

#[test]
fn multipole_and_vdw_amoeba_forces_are_refused_as_not_implemented() {
    for element in ["MultipoleForce", "AmoebaVdwForce", "AmoebaMultipoleForce"] {
        let xml = doc(&format!("<{element}/>"));
        let text = message(&load(&xml, true).expect_err("refused"));
        assert!(
            text.contains(element) && text.contains("not implemented"),
            "{text}"
        );
    }
}

#[test]
fn geometry_reader_error_never_advises_the_option() {
    // The bonded-geometry reader has no allow_unread_elements option: a refusal from it must
    // not tell the caller to set one.
    let xml = "<ForceField><HarmonicBondForce><Bond class1=\"C\" class2=\"C\" length=\"x\" k=\"1\"/></HarmonicBondForce></ForceField>";
    let err = proxide_core::forcefield::parse_bonded_geometry_only_reader(
        xml.as_bytes(),
        "geometry_ff".to_string(),
    )
    .err()
    .expect("a non-numeric bond length must be refused");
    let text = message(&err);
    assert!(text.contains("geometry_ff"), "{text}");
    assert!(!text.contains("allow_unread_elements"), "{text}");
}

#[test]
fn equals_sign_inside_a_quoted_value_is_not_an_attribute() {
    // Valid XML: an '=' inside a value, in either quote style, must not be read as a name.
    let xml = doc("<Info note=\"set a = 1 then a = 2\" other='b = c'/>");
    load(&xml, true).expect("valid attributes must load");
    let xml = doc("<CustomNonbondedForce energy=\"a*b; a = 1; b = a\" bondCutoff=\"3\"/>");
    let err = load(&xml, false).expect_err("unread content is refused without the option");
    let text = message(&err);
    assert!(!text.contains("given twice"), "{text}");
    assert!(text.contains("CustomNonbondedForce"), "{text}");
}

#[test]
fn real_duplicate_attribute_is_named_after_a_value_with_an_equals_sign() {
    let xml = doc(
        "<HarmonicBondForce><Bond class1=\"C\" note=\"x = y\" class2=\"C\" k=\"1\" k=\"2\" length=\"1\"/></HarmonicBondForce>",
    );
    let err = load(&xml, false).expect_err("a duplicate attribute must be refused");
    let text = message(&err);
    assert!(text.contains("given twice"), "{text}");
    assert!(text.contains(" k:") || text.contains(" k "), "{text}");
}

#[test]
fn real_unquoted_attribute_after_a_value_with_an_equals_sign_is_named() {
    let xml = doc(
        "<HarmonicBondForce><Bond class1=\"C\" note=\"x = y\" class2=C k=\"1\" length=\"1\"/></HarmonicBondForce>",
    );
    let err = load(&xml, false).expect_err("an unquoted value must be refused");
    let text = message(&err);
    assert!(text.contains("class2"), "{text}");
    assert!(!text.contains("note"), "{text}");
}

#[test]
fn two_bad_attributes_on_one_bond_are_both_named() {
    let xml = doc(
        "<HarmonicBondForce><Bond class1=\"C\" class2=\"C\" k=\"abc\" length=\"nan\"/></HarmonicBondForce>",
    );
    let err = load(&xml, false).expect_err("bad numbers must be refused");
    let text = message(&err);
    assert!(text.contains(" k") && text.contains("length"), "{text}");
}

#[test]
fn two_bad_attributes_on_one_nonbonded_atom_are_both_named() {
    let xml = "<ForceField><AtomTypes><Type name=\"C\" class=\"C\" element=\"C\" mass=\"12.01\"/></AtomTypes>\n <NonbondedForce coulomb14scale=\"0.833333\" lj14scale=\"0.5\">\n  <Atom type=\"C\" charge=\"0.0\" sigma=\"q\" epsilon=\"r\"/>\n </NonbondedForce></ForceField>\n";
    let err = load(xml, false).expect_err("bad numbers must be refused");
    let text = message(&err);
    assert!(text.contains("sigma"), "{text}");
    assert!(text.contains("epsilon"), "{text}");
}

#[test]
fn gbsa_charge_from_residue_loads_as_on_main() {
    // proxide takes the GBSA charge from the residue templates, which is what this says
    let xml = doc("<GBSAOBCForce solventDielectric=\"78.5\" soluteDielectric=\"1\"><UseAttributeFromResidue name=\"charge\"/></GBSAOBCForce>");
    load(&xml, false).expect("UseAttributeFromResidue name=charge is read as the residue charge");
}

#[test]
fn gbsa_attribute_other_than_charge_is_refused() {
    let xml = doc("<GBSAOBCForce solventDielectric=\"78.5\" soluteDielectric=\"1\"><UseAttributeFromResidue name=\"radius\"/></GBSAOBCForce>");
    let err =
        load(&xml, false).expect_err("a radius taken from the residue is not what proxide does");
    let text = message(&err);
    assert!(
        text.contains("GBSAOBCForce/UseAttributeFromResidue"),
        "{text}"
    );
    assert!(text.contains("allow_unread_elements"), "{text}");
}

#[test]
fn nonbonded_attribute_other_than_charge_is_refused() {
    let xml = doc("").replace(
        "</NonbondedForce>",
        "<UseAttributeFromResidue name=\"sigma\"/></NonbondedForce>",
    );
    let err =
        load(&xml, false).expect_err("a sigma taken from the residue is not what proxide does");
    let text = message(&err);
    assert!(
        text.contains("NonbondedForce/UseAttributeFromResidue"),
        "{text}"
    );
}
