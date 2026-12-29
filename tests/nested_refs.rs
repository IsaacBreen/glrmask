//! Long chains of references in a JSON Schema fit on a small stack.
use glrmask::{CompileOptions, ErrorKind, Grammar, MaskStrategy, Vocab};

const NEXT_AND_NULL: &str = r#"{"anyOf":[NEXT,{"type":"null"}]}"#;

/// `length` definitions, each made from a reference to the next one.
fn chain(length: usize, link: &str) -> String {
    let links = (0..length)
        .map(|index| format!(r#""d{index}":{}"#, link.replace("NEXT", &reference(index + 1))))
        .collect::<Vec<_>>();
    format!(r##"{{"$defs":{{{},"d{length}":{{"type":"object"}}}},"$ref":"#/$defs/d0"}}"##, links.join(","))
}

fn reference(index: usize) -> String {
    format!(r##"{{"$ref":"#/$defs/d{index}"}}"##)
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
fn a_long_chain_of_references_keeps_its_meaning() {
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
