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
                assert_eq!(state.commit_token(u32::from(byte)), allowed, "{schema} {text}: mask and commit differ");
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

/// A declared name can't come as an undeclared one in another spelling.
#[test]
fn an_escaped_name_does_not_escape_its_schema() {
    let open = r#"{"type":"object","properties":{"a":{"type":"integer"},"bc":{"type":"integer"}}}"#;
    check(
        open,
        &[r#"{"a": 1}"#, r#"{"x": null}"#, r#"{"a": 1, "ab": null}"#, r#"{"\u00e9": null}"#, r#"{"é": null}"#, r#"{"\n\"\/": null}"#, r#"{"\u0001\u001F\u007f": null}"#, r#"{"\ud83d\uDE00": null}"#],
        &[r#"{"a": null}"#, r#"{"\u0061": null}"#, r#"{"b\u0063": null}"#, r#"{"\u0062c": null}"#, r#"{"\u000a": null}"#, r#"{"\u": null}"#],
    );
    let typed = r#"{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"string"}}"#;
    check(typed, &[r#"{"a": 1, "b": "x"}"#], &[r#"{"\u0061": "x"}"#, r#"{"a": "x"}"#]);
}

#[test]
fn a_name_that_json_can_spell_in_two_ways_is_declared_in_both() {
    for closed in [false, true] {
        let schema = |names: &str| format!(r#"{{"type":"object","properties":{{{names}}},"additionalProperties":{}}}"#, !closed);
        let accented = schema(r#""é":{"type":"integer"},"😀":{"type":"string","pattern":"^x$"}"#);
        check(
            &accented,
            &[r#"{"é": 1}"#, r#"{"\u00e9": 1}"#, r#"{"\u00E9": 1, "\ud83d\ude00": "x"}"#, r#"{"😀": "x"}"#],
            &[r#"{"é": null}"#, r#"{"\u00e9": null}"#, r#"{"\u00E9": null}"#, r#"{"\uD83D\uDE00": "y"}"#, r#"{"😀": "y"}"#],
        );
        let others = schema(r#""a/b":{"type":"integer"},"\u0001":{"type":"integer"},"\t":{"type":"integer"}"#);
        check(
            &others,
            &[r#"{"a/b": 1}"#, r#"{"a\/b": 1}"#, r#"{"\u0001": 1}"#, r#"{"\t": 1}"#],
            &[r#"{"a/b": null}"#, r#"{"a\/b": null}"#, r#"{"\u0001": null}"#, r#"{"\t": null}"#, r#"{"\u0009": null}"#],
        );
    }
}

#[test]
fn an_escaped_name_does_not_pass_as_one_that_matches_a_pattern() {
    let patterns = r#"{"type":"object","properties":{"ab":{"type":"integer"}},"patternProperties":{"^a":{"type":["integer","null"]}}}"#;
    check(
        patterns,
        &[r#"{"ab": 1, "ac": null, "x": "y"}"#, r#"{"\u0061c": null}"#],
        &[r#"{"ab": null}"#, r#"{"\u0061c": "x"}"#],
    );
    check_as_users(
        patterns,
        &[r#"{"ab": 1, "ac": null, "x": "y"}"#],
        &[r#"{"ab": null}"#, r#"{"\u0061b": null}"#, r#"{"a\u0062": null}"#, r#"{"\u0061\u0062": null}"#, r#"{"\u0061c": "x"}"#],
    );
    let names = r#"{"type":"object","properties":{"ab":{"type":"integer"}},"propertyNames":{"pattern":"^a"}}"#;
    check(names, &[r#"{"ab": 1, "ac": null}"#], &[r#"{"ab": null}"#, r#"{"x": 1}"#]);
    check_as_users(names, &[r#"{"ab": 1, "ac": null}"#], &[r#"{"\u0061b": null}"#, r#"{"x": 1}"#]);
}

/// The tests run with every JSON spelling allowed. What users get is narrower: see docs/json-schema.md.
fn check_as_users(schema: &str, right: &[&str], wrong: &[&str]) {
    use glrmask::__private::ConstraintExt as _;
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) { glrmask::ConstraintInner::set_test_compat_mode(false); }
    }
    let _back = Back;
    glrmask::ConstraintInner::set_test_compat_mode(true);
    check(schema, right, wrong);
}

#[test]
fn users_cannot_get_around_a_declared_name() {
    check_as_users(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"bc":{"type":"integer"}}}"#,
        &[r#"{"a": 1}"#, r#"{"x": null}"#, r#"{"a": 1, "ab": null}"#, r#"{"é😀": null}"#, r#"{"\n\"\\": null}"#, r#"{"\u0001\u001f/": null}"#, "{\"\x7f\": null}", r#"{"\/\u001F\u007f\u00e9": null}"#, r#"{"\ud83d\ude00": null}"#],
        &[r#"{"a": null}"#, r#"{"\u0061": null}"#, r#"{"b\u0063": null}"#, r#"{"\u0062c": null}"#, r#"{"\u0061": 1}"#, r#"{"\u000a": null}"#, r#"{"\u002f": null}"#],
    );
    for closed in [false, true] {
        let names = r#""é":{"type":"integer"},"😀":{"type":"integer"},"a/b":{"type":"integer"},"\u001f":{"type":"integer"},"\t":{"type":"integer"}"#;
        check_as_users(
            &format!(r#"{{"type":"object","properties":{{{names}}},"additionalProperties":{}}}"#, !closed),
            &[r#"{"é": 1}"#, r#"{"😀": 1}"#, r#"{"a/b": 1}"#, r#"{"\u001f": 1}"#, r#"{"\t": 1}"#],
            &[
                r#"{"é": null}"#, r#"{"\u00e9": null}"#, r#"{"\ud83d\ude00": null}"#, r#"{"a/b": null}"#, r#"{"a\/b": null}"#,
                r#"{"\u001f": null}"#, r#"{"\u001F": null}"#, r#"{"\t": null}"#, r#"{"\u0009": null}"#,
            ],
        );
    }
}

#[test]
fn users_cannot_get_around_a_name_pattern() {
    let object = |pattern: &str| serde_json::json!({"type": "object", "patternProperties": {pattern: {"type": "integer"}}}).to_string();
    check_as_users(&object("^a"), &[r#"{"ab": 1}"#, r#"{"b": null}"#], &[r#"{"ab": null}"#, r#"{"\u0061": null}"#]);
    check_as_users(&object("^😀"), &[r#"{"😀": 1}"#, r#"{"b": null}"#], &[r#"{"😀": null}"#, r#"{"\ud83d\ude00": null}"#]);
    check_as_users(&object("^\"x"), &[r#"{"\"x": 1}"#], &[r#"{"\"x": null}"#, r#"{"\u0022x": null}"#]);
    check_as_users(&object("^\\x1f"), &[r#"{"\u001f": 1}"#], &[r#"{"\u001f": null}"#, r#"{"\u001F": null}"#]);
    // A slash has two spellings, and a pattern takes only one of them.
    check_as_users(&object("^a.c$"), &[r#"{"a/c": 1}"#, r#"{"b": null}"#], &[r#"{"a/c": null}"#, r#"{"a\/c": null}"#]);
    check_as_users(&object("^[a-z]+$"), &[r#"{"ac": 1}"#, r#"{"a\/c": null}"#, r#"{"a/c": null}"#], &[r#"{"ac": null}"#, r#"{"a\u0063": null}"#]);
    for any in ["", ".*"] {
        check_as_users(&object(any), &[r#"{"a": 1}"#, r#"{"\/é": 1}"#, r#"{"\u00e9": 1}"#], &[r#"{"a": null}"#, r#"{"\/": null}"#, r#"{"\u00e9": null}"#, "{\"\x7f\": null}"]);
    }
    check_as_users(&object("^a"), &[], &["{\"a\x7f\": null}", r#"{"a\u007f": null}"#]);
}

/// The names of another object's pattern can be undeclared here, but not in a spelling that gets around this object's pattern.
#[test]
fn users_cannot_get_around_a_name_pattern_through_another_one() {
    for other in ["^\\S+$", "^[^/]+$", "^[^b]+$", "^[a-z]+$", ".*", ""] {
        let schema = serde_json::json!({"type": "object", "properties": {
            "o": {"type": "object", "properties": {"d": {"type": "integer"}}, "patternProperties": {"^x-": {"type": "integer"}}},
            "p": {"type": "object", "patternProperties": {other: {}}},
        }}).to_string();
        check_as_users(
            &schema,
            &[r#"{"o": {"x-a": 1}}"#, r#"{"o": {"y": null, "é": null, "d": 1}}"#, r#"{"p": {"x-a": null}}"#],
            &[r#"{"o": {"x-a": null}}"#, r#"{"o": {"\u0078-a": null}}"#, r#"{"o": {"x\/a": null, "x-\/": null}}"#, r#"{"o": {"d": null}}"#, r#"{"o": {"\u0064": null}}"#],
        );
    }
}

/// One pattern takes U+007F only as `\u007f`, the other one only as it is.
#[test]
fn users_cannot_get_around_a_name_pattern_with_a_raw_delete_character() {
    let schema = serde_json::json!({"type": "object", "properties": {
        "o": {"type": "object", "patternProperties": {"^[^b]+$": {"type": "integer"}}},
        "p": {"type": "object", "patternProperties": {"^\\x7f$": {}}},
    }}).to_string();
    check_as_users(&schema, &[r#"{"o": {"a": 1, "b": null}}"#], &[r#"{"o": {"a": null}}"#, "{\"o\": {\"\u{7f}\": null}}"]);
}

#[test]
fn a_property_name_pattern_that_matches_every_name_is_ignored() {
    for any in ["", ".*"] {
        let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}, "propertyNames": {"pattern": any}}).to_string();
        let (right, wrong) = ([r#"{"a": 1, "b": null}"#, r#"{"é": null}"#], [r#"{"a": null}"#, r#"{"\u0061": null}"#]);
        check(&schema, &right, &wrong);
        check_as_users(&schema, &right, &wrong);
    }
}

#[test]
fn a_name_that_matches_a_pattern_is_never_a_declared_one_in_disguise() {
    for pattern in ["^[^x]", "^.", "", "^.*$", r"^\S+$", "[^/]"] {
        let schema = serde_json::json!({
            "type": "object", "properties": {"ab": {"type": "integer"}, "c\t": {"type": "integer"}},
            "patternProperties": {pattern: {}}, "additionalProperties": false,
        }).to_string();
        let right = [r#"{"ab": 1}"#, r#"{"c\t": 1}"#, r#"{"zq": null}"#];
        let wrong = [r#"{"ab": null}"#, r#"{"\u0061b": null}"#, r#"{"a\u0062": null}"#, r#"{"c\t": null}"#, r#"{"c\u0009": null}"#];
        check(&schema, &right, &[r#"{"ab": null}"#, r#"{"c\t": null}"#]);
        check_as_users(&schema, &right, &wrong);
    }
}

/// `foo` is declared in another object, which means nothing here.
#[test]
fn names_that_match_a_pattern_can_be_declared_elsewhere() {
    let schema = r#"{"properties":{"x":{"type":"object","properties":{"foo":{"type":"integer"}}},"y":{"type":"object","propertyNames":{"pattern":"^f"}},"z":{"type":"object","properties":{"fa":{"type":"integer"}},"propertyNames":{"pattern":"^f"}}}}"#;
    let right = [r#"{"y": {"foo": 1}}"#, r#"{"y": {"foo": null, "fa": 1}}"#, r#"{"x": {"foo": 1}}"#, r#"{"z": {"fa": 1, "foo": null}}"#];
    let wrong = [r#"{"y": {"g": 1}}"#, r#"{"x": {"foo": null}}"#, r#"{"z": {"fa": null}}"#];
    check(schema, &right, &wrong);
    check_as_users(schema, &right, &wrong);
}

/// Without declared names there is nothing to get around.
#[test]
fn maps_take_names_in_any_spelling() {
    check(r#"{"type":"object","additionalProperties":{"type":"integer"}}"#, &[r#"{"\u0061": 1}"#, r#"{"a": 1}"#], &[r#"{"\u0061": null}"#]);
}
