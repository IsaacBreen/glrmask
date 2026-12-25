//! Schemas whose masks were once wrong. Each text goes in byte by byte, in every mode.
use glrmask::test_modes::MaskMode;
use glrmask::{Grammar, Vocab};

fn check(schema: &str, right: &[&str], wrong: &[&str]) {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte])).collect::<Vec<_>>()).unwrap();
    for mode in MaskMode::ALL {
        let constraint = Grammar::from_json_schema(schema).unwrap()
            .compile_with_build_options(&vocab, mode.build_options()).unwrap();
        let accepts = |text: &str| {
            let mut state = constraint.start();
            for byte in text.bytes() {
                let allowed = state.mask()[usize::from(byte) / 32] >> (byte % 32) & 1 == 1;
                assert_eq!(state.commit_token(u32::from(byte)).unwrap(), allowed, "{schema} {text}: mask and commit differ");
                if !allowed { return false; }
            }
            state.is_accepting()
        };
        for text in right { assert!(accepts(text), "{schema} refuses {text}"); }
        for text in wrong { assert!(!accepts(text), "{schema} accepts {text}"); }
    }
}

fn pattern(pattern: &str, right: &[&str], wrong: &[&str]) {
    check(&serde_json::json!({"type": "string", "pattern": pattern}).to_string(), right, wrong);
}

#[test]
fn a_class_without_characters_matches_nothing() {
    pattern(r"^(a|[^\s\S])$", &[r#""a""#], &[r#"""""#, r#""x""#, r#""é""#]);
    pattern(r"(a|[^\s\S])b$", &[r#""ab""#, r#""xab""#], &[r#"""b""#, r#""xb""#]);
}

#[test]
fn anchors_inside_a_pattern_hold() {
    pattern("a$b", &[], &[r#""ab""#, r#""a$b""#]);
    pattern("a^b|c", &[r#""c""#, r#""xc""#], &[r#""ab""#]);
    pattern("x(^a)|y", &[r#""y""#], &[r#""xa""#]);
    pattern("(^a|b)$", &[r#""a""#, r#""b""#, r#""xb""#], &[r#""xa""#, r#""bx""#]);
    pattern("(a$|b)c", &[r#""bc""#, r#""xbcx""#], &[r#""ac""#]);
    pattern("a($|x)", &[r#""a""#, r#""ba""#, r#""axb""#], &[r#""ab""#]);
    pattern("^(a|b$)", &[r#""a""#, r#""ax""#, r#""b""#], &[r#""bx""#, r#""xa""#]);
    pattern("(^|,)a(,|$)", &[r#""a""#, r#""b,a""#, r#""a,b""#], &[r#""ba""#, r#""ab""#]);
}

#[test]
fn an_excluded_zero_below_one_is_refused() {
    check(r#"{"type":"number","exclusiveMinimum":0,"maximum":0.5}"#, &["0.5", "0.05", "0.1"], &["0", "0.0", "0.6", "-0"]);
    check(r#"{"type":"number","minimum":-0.5,"exclusiveMaximum":0}"#, &["-0.5", "-0.05"], &["0", "-0", "-0.0", "-0.6"]);
    check(r#"{"type":"number","minimum":-0.5,"maximum":0.5}"#, &["0", "-0", "0.5", "-0.5"], &["0.6", "-0.6"]);
    check(r#"{"type":"number","exclusiveMinimum":3,"maximum":3.5}"#, &["3.5", "3.1"], &["3", "3.0"]);
}

#[test]
fn negative_multiples_are_allowed() {
    check(r#"{"type":"number","multipleOf":0.01}"#, &["0.01", "-0.01", "-3", "-99.9"], &["-0.001", "-"]);
    check(r#"{"type":"number","multipleOf":1.0}"#, &["3", "-3"], &["-3.5"]);
    check(r#"{"type":"number","multipleOf":10}"#, &["20", "-20"], &["-21"]);
    check(r#"{"type":"number","minimum":0,"multipleOf":0.5}"#, &["1.5"], &["-1.5"]);
    check(r#"{"type":"integer","minimum":-2032,"maximum":2031,"multipleOf":16}"#, &["16", "-16", "-2032"], &["-15", "-2048", "2032"]);
}

#[test]
fn numbers_with_fewer_decimals_than_the_limit_are_allowed() {
    check(r#"{"type":"number","maximum":1.25,"multipleOf":0.1}"#, &["1.1", "1.2", "-7"], &["1.3"]);
    check(r#"{"type":"number","minimum":1.1,"maximum":1.15}"#, &["1.1", "1.15", "1.12"], &["1.2", "1", "1.16"]);
    check(r#"{"type":"number","maximum":89.999}"#, &["89.9", "89.99", "89"], &["90", "89.9991"]);
}

#[test]
fn limits_without_a_type_allow_other_types() {
    check(r#"{"minimum":2}"#, &["2", r#""a""#, "null"], &["1"]);
    check(r#"{"multipleOf":0.5}"#, &["0.5", "[]"], &["0.3"]);
    let required = r#"{"properties":{"a":{},"b":{}},"anyOf":[{"required":["a"]},{"required":["b"]}]"#;
    check(&format!("{required}}}"), &[r#"{"a": 1}"#, "1"], &["{}"]);
    check(&format!(r#"{required},"type":"object"}}"#), &[r#"{"a": 1}"#], &["{}", "1"]);
}

#[test]
fn a_negated_class_leaves_out_exactly_what_it_names() {
    pattern("^[^é]$", &[r#""a""#, r#""è""#, r#""中""#], &[r#""é""#]);
    pattern(r"^\W$", &[r#""-""#, r#""é""#], &[r#""a""#, r#""_""#]);
    pattern(r"^[\W0]$", &[r#""-""#, r#""é""#, r#""0""#], &[r#""a""#, r#""1""#]);
    pattern(r"^[^\W0]$", &[r#""a""#, r#""1""#], &[r#""0""#, r#""é""#]);
    pattern(r"[^\s,]$", &[r#""a""#, r#"",é""#], &[r#""a,""#, r#""a ""#]);
    pattern(r"^[^\s,]", &[r#""a,""#], &[r#"",a""#]);
    pattern("[^0-9.]$", &[r#""a""#], &[r#""a.""#, r#""a1""#]);
    pattern(r"[\s,]$", &[r#""a,""#, r#""a ""#], &[r#""a""#]);
}

#[test]
fn a_class_has_no_set_operators() {
    pattern("^[a-c&&b-d]$", &[r#""a""#, r#""&""#, r#""d""#], &[r#""e""#]);
    pattern("^[a&&b]$", &[r#""a""#, r#""&""#], &[r#"""""#, r#""x""#]);
    pattern("^[[:alpha:]]$", &[r#""a]""#, r#""[]""#], &[r#""x""#, r#""a""#]);
    pattern("^[a-c--0]$", &[r#""a""#, r#"".""#, r#""0""#], &[r#""1""#]);
    pattern(r"^[\w-.]$", &[r#""a""#, r#""-""#, r#"".""#], &[r#"",""#]);
    pattern(r"^[a\x7f]$", &[r#""a""#, r#""\u007f""#], &[r#""b""#]);
}

#[test]
fn declared_properties_come_before_those_of_a_single_branch() {
    let schema = r#"{"anyOf":[{"type":"object","properties":{"x":{}}}],"properties":{"p":{}}}"#;
    check(schema, &[r#"{"p": 1, "x": 1}"#, r#"{"x": 1}"#, "{}"], &[]);
}
