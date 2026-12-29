//! Reading a JSON Schema is quick for every input. What takes long is left to the build, which can
//! have limits.
use std::time::{Duration, Instant};

use glrmask::{CompileOptions, ErrorKind, Grammar, MaskStrategy, Vocab};

const NEXT_AND_NULL: &str = r#"{"anyOf":[NEXT,{"type":"null"}]}"#;

/// `length` definitions, each made from a reference to the next one.
fn chain(length: usize, link: &str) -> String {
    chain_to(r#"{"type":"object"}"#, length, link)
}

fn chain_to(end: &str, length: usize, link: &str) -> String {
    let links = (0..length)
        .map(|index| format!(r#""d{index}":{}"#, link.replace("NEXT", &reference(index + 1))))
        .collect::<Vec<_>>();
    format!(r##"{{"$defs":{{{},"d{length}":{end}}},"$ref":"#/$defs/d0"}}"##, links.join(","))
}

fn reference(index: usize) -> String {
    format!(r##"{{"$ref":"#/$defs/d{index}"}}"##)
}

fn optional_keys(count: usize) -> String {
    let keys = (0..count).map(|index| format!(r#""key_{index}":{{"type":"integer"}}"#)).collect::<Vec<_>>();
    format!(r#"{{"type":"object","properties":{{{}}},"additionalProperties":false}}"#, keys.join(","))
}

/// Reads a schema on a thread with the stack that Rust gives by default.
fn read(schema: String) -> glrmask::Result<Grammar> {
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || Grammar::from_json_schema(&schema))
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn long_chains_of_references_fit_on_a_small_stack() {
    for link in [
        r#"{"type":"object","properties":{"x":NEXT}}"#,
        r#"{"type":"array","items":NEXT}"#,
        NEXT_AND_NULL,
        r#"{"type":"array","items":{"oneOf":[NEXT,{"type":"null"}]}}"#,
        "NEXT",
    ] {
        read(chain(1500, link)).unwrap_or_else(|error| panic!("{link}: {error}"));
    }
}

#[test]
fn references_that_are_nested_too_deep_are_a_resource_limit() {
    let error = read(chain(10_001, r#"{"type":"array","items":NEXT}"#)).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
    assert!(error.to_string().contains("$ref nesting exceeds 10000 levels"), "{error}");
}

#[test]
fn a_schema_with_too_many_parts_is_a_resource_limit() {
    let parts = vec!["{}"; 100_001].join(",");
    let error = read(format!(r#"{{"anyOf":[{parts}]}}"#)).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResourceLimit);
}

#[test]
fn schemas_that_unfold_without_end_are_read_and_end_at_the_time_limit() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    for (name, schema) in [
        ("allOf twice", chain(60, r#"{"allOf":[NEXT,NEXT]}"#)),
        ("anyOf twice", chain(60, r#"{"anyOf":[NEXT,NEXT]}"#)),
        ("anyOf twice, strings", chain_to(r#"{"type":"string"}"#, 60, r#"{"anyOf":[NEXT,NEXT]}"#)),
        ("anyOf twice, keys", chain_to(r#"{"properties":{"a":{"type":"string"}}}"#, 60, r#"{"anyOf":[NEXT,NEXT]}"#)),
        ("anyOf with a list, keys", chain_to(r#"{"properties":{"a":{"type":"string"}}}"#, 60, r#"{"anyOf":[NEXT,{"type":"array","items":NEXT}]}"#)),
        ("allOf", chain(200, r#"{"allOf":[NEXT,{"type":"object"}]}"#)),
        ("keys", optional_keys(6000)),
    ] {
        let started = Instant::now();
        let grammar = read(schema).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(started.elapsed() < Duration::from_secs(20), "{name}: {:?}", started.elapsed());
        let started = Instant::now();
        let options = CompileOptions::default()
            .mask_strategy(MaskStrategy::FAST_MASKS)
            .time_limit(Duration::from_millis(300));
        let error = grammar.compile_with(&vocab, options).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit, "{name}: {error}");
        assert!(started.elapsed() < Duration::from_secs(20), "{name}: {:?}", started.elapsed());
    }
}

#[test]
fn a_schema_that_is_left_to_the_build_means_the_same() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    let grammar = read(chain(1000, NEXT_AND_NULL)).unwrap();
    for strategy in [MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        let constraint = grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap();
        let mut state = constraint.start();
        assert!(state.commit_token(u32::from(b'n')));
        assert!(!state.commit_token(u32::from(b'x')));
        let mut state = constraint.start();
        assert!(state.commit_token(u32::from(b'{')) && state.commit_token(u32::from(b'}')));
    }
}
