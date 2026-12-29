use glrmask::test_modes::MaskMode;
use glrmask::{Grammar, Vocab};
use serde_json::{Value, json};

fn check(schema: Value, examples: &[(&str, bool)]) {
    let vocab = Vocab::new((0..=255).map(|b| (b, vec![b as u8])).collect::<Vec<_>>()).unwrap();
    let text = schema.to_string();
    for mode in MaskMode::ALL {
        let constraint = Grammar::from_json_schema(&text).unwrap().compile_with_build_options(&vocab, mode.build_options()).unwrap_or_else(|e| panic!("{schema} {mode:?}: {e}"));
        for (text, expected) in examples {
            let mut state = constraint.start();
            let mut possible = true;
            for byte in text.bytes() {
                let mask = state.mask();
                if mask.get(byte as usize/32).is_none_or(|m| m & (1 << (byte as usize%32)) == 0) { possible = false; break; }
                assert!(state.commit_token(u32::from(byte)));
            }
            assert_eq!(possible && state.is_accepting(), *expected, "{schema} {text} {mode:?}");
        }
    }
}
fn matches_nothing(schema: Value) {
    let vocab = Vocab::new((0..=255).map(|b| (b, vec![b as u8])).collect::<Vec<_>>()).unwrap();
    let text = schema.to_string();
    // A schema that matches nothing compiles to a constraint that accepts nothing.
    for mode in MaskMode::ALL {
        let grammar = Grammar::from_json_schema(&text).unwrap_or_else(|e| panic!("{schema}: {e}"));
        let constraint = grammar
            .compile_with_build_options(&vocab, mode.build_options())
            .unwrap_or_else(|e| panic!("{schema} {mode:?}: {e}"));
        let state = constraint.start();
        assert!(state.mask().iter().all(|&word| word == 0), "{schema} {mode:?}: mask not empty");
        assert!(!state.is_accepting(), "{schema} {mode:?}: accepting");
    }
}
fn refuses(schema: Value, location: &str) {
    let text=schema.to_string();
    let error = Grammar::from_json_schema(&text).expect_err("must fail closed").to_string();
    assert!(error.contains(location), "{error}");
    assert!(error.contains("unsupported") || error.contains("Unimplemented"), "{error}");
}
#[test]
fn exact_oneof_and_restricted_assertions_enforce_instances() {
    check(json!({"oneOf":[{"type":"string"},{"type":"integer"}]}), &[("1",true),("\"s\"",true),("false",false)]);
    check(json!({"type":"array","maxItems":1,"uniqueItems":true,"items":{"type":"integer"}}), &[("[]",true),("[1]",true),("[1, 1]",false)]);
    check(json!({"not":{"type":"string"}}), &[("1",true),("false",true),("\"s\"",false)]);
    check(json!({"if":true,"then":{"type":"integer","minimum":2},"else":false}), &[("1",false),("2",true),("\"s\"",false)]);
}
#[test]
fn unsupported_assertions_keep_paths_in_nested_contexts() {
    refuses(json!({"properties":{"x":{"uniqueItems":true}}}), "#/properties/x/uniqueItems");
    refuses(json!({"not":{"uniqueItems":true}}), "#/not/uniqueItems");
    refuses(json!({"oneOf":[{"type":"integer"},{"type":"number"}]}), "#/oneOf/1");
    refuses(json!({"if":{"type":"integer"},"then":false}), "#/if");
    refuses(json!({"unevaluatedProperties":false}), "#");
    refuses(json!({"type":"object","properties":{"a":true},"minProperties":1}), "#");
}
#[test]
fn annotations_are_opaque_and_vocabularies_are_checked() {
    check(json!({"type":"string","format":"email","default":{"uniqueItems":true},"x-extension":{"not":true}}), &[("\"a@b.org\"",true),("\"anything\"",false),("1",false)]);
    check(json!({"$vocabulary":{"https://json-schema.org/draft/2020-12/vocab/format-assertion":true},"format":"email"}), &[("\"a@b.org\"",true),("\"anything\"",false),("1",true)]);
    refuses(json!({"$vocabulary":{"https://example.invalid/required":true}}), "#/$vocabulary");
    check(json!({"$vocabulary":{"https://example.invalid/optional":false},"type":"boolean"}), &[("true",true),("1",false)]);
}
#[test]
fn formats_are_enforced() {
    for (format, valid, invalid) in [
        ("date-time", "2024-02-29T08:30:06.5Z", "2024-02-30T08:30:06Z"),
        ("date", "2024-02-29", "2023-02-29"),
        ("time", "08:30:06+01:00", "08:30:06"),
        ("duration", "P1Y2M3DT4H5M6S", "PT1D"),
        ("email", "a.b@example.com", "a..b@example.com"),
        ("hostname", "www.example.com", "www..example.com"),
        ("ipv4", "192.168.0.1", "192.168.0.256"),
        ("ipv6", "::ffff:192.168.0.1", "1::2::3"),
        ("uuid", "2eb8aa08-aa98-11ea-b4aa-73b441d16380", "2eb8aa08aa9811eab4aa73b441d16380"),
        ("uri", "https://example.com/a?b=c#d", "example.com/a"),
    ] {
        let (yes, no) = (format!("\"{valid}\""), format!("\"{invalid}\""));
        check(json!({"type":"string","format":format}), &[(&yes,true),(&no,false),("\"\"",false),("1",false)]);
        // Without `type`, other values stay allowed.
        check(json!({"format":format}), &[(&yes,true),(&no,false),("1",true),("null",true)]);
        check(json!({"enum":[valid, invalid, 1],"format":format}), &[(&yes,true),(&no,false),("1",true)]);
        let (yes, no) = (format!("{{\"a\": [{yes}, {yes}]}}"), format!("{{\"a\": [{yes}, {no}]}}"));
        check(json!({"type":"object","properties":{"a":{"type":"array","items":{"type":"string","format":format}}},"additionalProperties":false}), &[(&yes,true),(&no,false),("{\"a\": []}",true)]);
    }
}
#[test]
fn formats_combine_with_pattern_length_and_type() {
    check(json!({"type":"string","format":"uri","pattern":"^https:"}), &[("\"https://a.org\"",true),("\"http://a.org\"",false),("\"https:\\\"\"",false)]);
    // An unanchored pattern.
    check(json!({"type":"string","format":"date","pattern":"-1"}), &[("\"2024-10-01\"",true),("\"2024-01-15\"",true),("\"2024-01-01\"",false),("\"-1\"",false)]);
    check(json!({"type":"object","properties":{"d":{"type":"string","format":"date","pattern":"-1"}},"additionalProperties":false}), &[("{\"d\": \"2024-10-01\"}",true),("{\"d\": \"2024-01-01\"}",false),("{\"d\": \"-1\"}",false)]);
    check(json!({"type":"string","format":"date","pattern":"^2","maxLength":255}), &[("\"2024-10-01\"",true),("\"1024-10-01\"",false),("\"2\"",false)]);
    check(json!({"type":"string","format":"email","minLength":5,"maxLength":7}), &[("\"a@b\"",false),("\"abc@d\"",true),("\"abc@d.e\"",true),("\"abc@d.ef\"",false),("\"abcde\"",false)]);
    check(json!({"type":"string","format":"uuid","minLength":1,"maxLength":36}), &[("\"2eb8aa08-aa98-11ea-b4aa-73b441d16380\"",true),("\"a\"",false)]);
    check(json!({"type":["string","null"],"format":"date"}), &[("null",true),("\"2024-10-01\"",true),("\"x\"",false),("1",false)]);
    check(json!({"allOf":[{"type":"string","format":"date"},{"type":"string","minLength":2}]}), &[("\"2024-10-01\"",true),("\"xx\"",false)]);
    check(json!({"anyOf":[{"type":"string","format":"date"},{"type":"string","format":"ipv4"}]}), &[("\"2024-10-01\"",true),("\"1.2.3.4\"",true),("\"x\"",false)]);
    matches_nothing(json!({"type":"string","format":"uuid","pattern":"^abc$"}));
    matches_nothing(json!({"type":"string","format":"uuid","maxLength":35}));
    matches_nothing(json!({"type":"string","format":"date","minLength":11}));
    // Two formats: both hold.
    check(json!({"allOf":[{"type":"string","format":"date"},{"type":"string","format":"hostname"}]}), &[("\"2024-10-01\"",true),("\"2024-13-01\"",false),("\"a.b\"",false)]);
    matches_nothing(json!({"allOf":[{"type":"string","format":"date"},{"type":"string","format":"ipv4"}]}));
}
#[test]
fn unknown_formats_are_refused_where_a_string_is_possible() {
    refuses(json!({"type":"string","format":"color"}), "#/format");
    refuses(json!({"properties":{"a/b":{"items":{"format":"color"}}}}), "#/properties/a~1b/items/format");
    check(json!({"type":"integer","format":"int32"}), &[("1",true),("\"1\"",false)]);
    check(json!({"type":["integer","null"],"format":"date"}), &[("1",true),("null",true),("\"2024-10-01\"",false)]);
}
#[test]
fn pattern_and_finite_assertions_intersect_without_dropping_length() {
    check(json!({"enum":["a","aa"],"pattern":"a","minLength":2}), &[("\"a\"",false),("\"aa\"",true)]);
    check(json!({"const":1,"enum":[1.0]}), &[("1",true),("2",false)]);
    check(json!({"type":"object","additionalProperties":false,"properties":{"a":true,"b":true},"propertyNames":{"pattern":"^a$"}}), &[("{}",true),("{\"a\": 1}",true),("{\"b\": 1}",false)]);
}
#[test]
fn older_ref_siblings_follow_declared_dialect() {
    check(json!({"$schema":"http://json-schema.org/draft-07/schema#","definitions":{"x":{"type":"integer"}},"$ref":"#/definitions/x","type":"string"}), &[("1",true),("\"s\"",false)]);
    check(json!({"$defs":{"x":{"type":"integer"}},"$ref":"#/$defs/x","minimum":2}), &[("1",false),("2",true)]);
}

#[test]
fn object_union_merges_and_dynamic_minima_cannot_broaden_assertions() {
    refuses(json!({"anyOf":[
        {"type":"object","allOf":[
            {"properties":{"a":true},"additionalProperties":false},
            {"properties":{"b":true},"additionalProperties":false}
        ]},
        {"type":"object","properties":{"c":true},"additionalProperties":false}
    ]}), "#/anyOf/0/allOf");
    refuses(json!({"anyOf":[
        {"allOf":[
            {"type":"object","propertyNames":{"pattern":"^a$"}},
            {"type":"object","propertyNames":{"pattern":"^b$"}}
        ]},
        {"type":"object","additionalProperties":false}
    ]}), "#/anyOf/0/allOf");
    // Repeating a dynamic key would satisfy a textual member count of two but
    // leave only one property after ordinary JSON parsing. Refuse that shape.
    refuses(json!({"minProperties":2}), "#");
    refuses(json!({"type":"object","minProperties":2,"patternProperties":{"^a":true},"additionalProperties":false}), "#");
    check(json!({"type":"object","minProperties":1}), &[
        ("{}",false), ("{\"a\": 1}",true), ("{\"a\": 1, \"a\": 2}",true)
    ]);
    // Distinct required fixed names and finite literals can still prove the
    // bound without imposing uniqueness on an unrestricted key language.
    check(json!({"type":"object","minProperties":2,"required":["a","b"]}), &[
        ("{\"a\": 1, \"b\": 2}",true), ("{\"a\": 1, \"a\": 2}",false)
    ]);
    check(json!({"const":{"a":1,"b":2},"minProperties":2}), &[
        ("{\"a\": 1, \"b\": 2}",true), ("{\"a\": 1}",false)
    ]);
}

#[test]
fn allof_identity_and_object_type_guards_are_preserved() {
    for schema in [
        json!({"allOf":[{"type":"object"},true]}),
        json!({"allOf":[true,{"type":"object"}]}),
        json!({"type":"object","allOf":[true]}),
        json!({"allOf":[{"type":"object"},{},true]})
    ] { check(schema, &[("{}",true),("1",false),("\"s\"",false),("true",false)]); }
    check(json!({"allOf":[true,true]}), &[("{}",true),("1",true)]);
    refuses(json!({"allOf":[{"type":"object"},{"$ref":"#/$defs/r"}],"$defs":{"r":{"anyOf":[{"$ref":"#/$defs/r"},{"type":"string"}]}}}), "#");
}

#[test]
fn allof_preserves_untyped_and_union_string_alternatives() {
    check(json!({"allOf":[{"minLength":2}]}), &[("5",true),("true",true),("\"ab\"",true),("\"a\"",false)]);
    check(json!({"allOf":[{"type":["string","boolean"],"minLength":2}]}), &[("true",true),("false",true),("\"ab\"",true),("\"a\"",false),("5",false)]);
    check(json!({"allOf":[{"type":["string","null"],"minLength":2}]}), &[("null",true),("\"ab\"",true),("\"a\"",false)]);
    // Multiple untyped operands require a parser-language intersection. An
    // explicit refusal is preferable to discarding every nonstring value.
    refuses(json!({"allOf":[{"minLength":2},{"maxLength":3}]}), "#");
}

#[test]
fn nested_allof_boolean_identities_preserve_type_intersections() {
    for schema in [
        json!({"allOf":[{"type":"object"},{"allOf":[true,true]}]}),
        json!({"allOf":[true,{"allOf":[{"type":"object"},true]}]}),
        json!({"allOf":[{"type":"object"},{"anyOf":[true]},{"anyOf":[true]}]})
    ] { check(schema, &[("{}",true),("1",false),("\"s\"",false)]); }
    for schema in [
        json!({"allOf":[{"type":"object"},{"allOf":[true,false]}]}),
        json!({"allOf":[{"allOf":[{"type":"object"},true]},{"allOf":[true,false]}]}),
        json!({"allOf":[{"allOf":[{"type":"object"},true]},{"type":"string"}]}),
        json!({"allOf":[{"type":"object"},{"allOf":[{"type":"array"},true]}]})
    ] { matches_nothing(schema); }
    for schema in [
        json!({"allOf":[{"allOf":[{"type":"integer"},true]},{"type":"number"}]}),
        json!({"allOf":[{"allOf":[{"type":"number"},true]},{"type":"integer"}]})
    ] { check(schema, &[("1",true),("1.5",false),("\"s\"",false)]); }
    check(json!({"allOf":[{"type":["object","string"]},{"allOf":[{"type":"string"},true]}]}), &[("\"s\"",true),("{}",false),("1",false)]);
}

#[test]
fn allof_string_guards_survive_untyped_and_union_families() {
    check(json!({"allOf":[{"type":"string"},{"minLength":2}]}), &[("\"ab\"",true),("\"a\"",false),("5",false),("{}",false)]);
    check(json!({"allOf":[{"type":"string"},{"type":["object","string"]}]}), &[("\"s\"",true),("{}",false)]);
}
