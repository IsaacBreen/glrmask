//! Names in every spelling that JSON has. Programs with "test" in their name take all of them;
//! what users get is narrower, and `importer_faults.rs` tests it.
#[path = "byte_by_byte.rs"]
mod byte_by_byte;
use byte_by_byte::check;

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
    let names = r#"{"type":"object","properties":{"ab":{"type":"integer"}},"propertyNames":{"pattern":"^a"}}"#;
    check(names, &[r#"{"ab": 1, "ac": null}"#], &[r#"{"ab": null}"#, r#"{"x": 1}"#]);
}

#[test]
fn a_property_name_pattern_that_matches_every_name_is_ignored() {
    for any in ["", ".*"] {
        let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}, "propertyNames": {"pattern": any}}).to_string();
        let (right, wrong) = ([r#"{"a": 1, "b": null}"#, r#"{"é": null}"#], [r#"{"a": null}"#, r#"{"\u0061": null}"#]);
        check(&schema, &right, &wrong);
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
        check(&schema, &right, &[r#"{"ab": null}"#, r#"{"c\t": null}"#]);
    }
}

/// `foo` is declared in another object, which means nothing here.
#[test]
fn names_that_match_a_pattern_can_be_declared_elsewhere() {
    let schema = r#"{"properties":{"x":{"type":"object","properties":{"foo":{"type":"integer"}}},"y":{"type":"object","propertyNames":{"pattern":"^f"}},"z":{"type":"object","properties":{"fa":{"type":"integer"}},"propertyNames":{"pattern":"^f"}}}}"#;
    let right = [r#"{"y": {"foo": 1}}"#, r#"{"y": {"foo": null, "fa": 1}}"#, r#"{"x": {"foo": 1}}"#, r#"{"z": {"fa": 1, "foo": null}}"#];
    let wrong = [r#"{"y": {"g": 1}}"#, r#"{"x": {"foo": null}}"#, r#"{"z": {"fa": null}}"#];
    check(schema, &right, &wrong);
}

/// Without declared names there is nothing to get around.
#[test]
fn maps_take_names_in_any_spelling() {
    check(r#"{"type":"object","additionalProperties":{"type":"integer"}}"#, &[r#"{"\u0061": 1}"#, r#"{"a": 1}"#], &[r#"{"\u0061": null}"#]);
}
