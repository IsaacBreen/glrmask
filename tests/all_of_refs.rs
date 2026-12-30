//! `allOf` with references to definitions that are themselves an `allOf`.
use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Vocab};

/// Enough levels to never finish if each one doubles the work.
const LEVELS: usize = 60;

/// `d0` to `d59`, each made from `link`, and `d60` = `end`. In `link`, `NEXT` is a
/// reference to the next definition and `INDEX` the number of this one.
fn chain(link: &str, end: &str) -> String {
    let links = (0..LEVELS)
        .map(|index| {
            let next = format!(r##"{{"$ref":"#/$defs/d{}"}}"##, index + 1);
            format!(r#""d{index}":{}"#, link.replace("NEXT", &next).replace("INDEX", &index.to_string()))
        })
        .collect::<Vec<_>>();
    format!(r##"{{"$defs":{{{},"d{LEVELS}":{end}}},"$ref":"#/$defs/d0"}}"##, links.join(","))
}

fn compile(schema: String) -> [Constraint; 2] {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
            let grammar = Grammar::from_json_schema(&schema).unwrap_or_else(|error| panic!("{schema}: {error}"));
            [MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS]
                .map(|strategy| grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap())
        })
        .unwrap()
        .join()
        .unwrap()
}

fn check(schema: String, values: &[(&str, bool)]) {
    for constraint in compile(schema.clone()) {
        for &(value, valid) in values {
            let mut state = constraint.start();
            let accepted = value.bytes().all(|byte| state.commit_token(u32::from(byte))) && state.is_accepting();
            assert_eq!(accepted, valid, "{value} for {schema}");
        }
    }
}

#[test]
fn each_level_can_add_a_property() {
    check(
        chain(r#"{"allOf":[NEXT,{"type":"object","properties":{"pINDEX":{"type":"string"}}}]}"#, r#"{"type":"object"}"#),
        &[("{}", true), (r#"{"p59":"a"}"#, true), (r#"{"p59":1}"#, false), (r#"{"p0":1}"#, false), ("3", false)],
    );
}

#[test]
fn a_definition_named_twice_counts_once() {
    let twice = r#"{"allOf":[NEXT,NEXT]}"#;
    check(chain(twice, r#"{"type":"string","maxLength":2}"#), &[(r#""ab""#, true), (r#""abc""#, false), ("1", false)]);
    check(chain(twice, r#"{"type":"integer"}"#), &[("12", true), ("1.5", false), ("null", false)]);
    check(chain(twice, r#"{"type":"array","items":{"type":"null"}}"#), &[("[null]", true), ("[1]", false)]);
    check(
        chain(twice, r#"{"type":"object","properties":{"x":{"type":"null"}},"required":["x"]}"#),
        &[(r#"{"x":null}"#, true), (r#"{"x":1}"#, false), ("{}", false)],
    );
}

#[test]
fn two_parents_can_share_an_ancestor() {
    let link = r##"{"allOf":[{"$ref":"#/$defs/aINDEX"},{"$ref":"#/$defs/bINDEX"}]},
        "aINDEX":{"allOf":[NEXT,{"type":"object","properties":{"aINDEX":{"type":"null"}}}]},
        "bINDEX":{"allOf":[NEXT,{"type":"object","properties":{"bINDEX":{"type":"null"}}}]}"##;
    let end = r#"{"type":"object","properties":{"x":{"type":"object","properties":{"y":{"type":"null"}}}},"required":["x"]}"#;
    check(
        chain(link, end),
        &[
            (r#"{"x":{"y":null},"a59":null}"#, true),
            (r#"{"x":{"y":1}}"#, false),
            (r#"{"x":{},"b0":1}"#, false),
            ("{}", false),
        ],
    );
}
