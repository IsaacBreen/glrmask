//! End-to-end smoke tests for grammar/schema construction, masks, commits, and
//! serialization. Narrow regressions live in dedicated test files.

use glrmask_vocab::__private::VocabExt as _;
use std::{
    env,
    ffi::OsString,
    sync::{Mutex, RwLock},
};

use glrmask::{ConstraintInner as Constraint, ConstraintState, DynamicConstraint, Grammar, TokenSet, Vocab};
use glrmask::__private::{ConstraintExt as _, ConstraintStateExt as _};

static URI_ENV_LOCK: Mutex<()> = Mutex::new(());
static TI_ENV_LOCK: RwLock<()> = RwLock::new(());

struct EnvVarGuard {
    key: &'static str,
    original: Option<OsString>,
}

impl EnvVarGuard {
    fn unset(key: &'static str) -> Self {
        let original = env::var_os(key);
        unsafe {
            glrmask::__private::set_env_var(key, None);
        }
        if key == "GLRMASK_LLGUIDANCE_COMPAT" {
            glrmask::ConstraintInner::set_test_compat_mode(false);
        }
        Self { key, original }
    }

    fn set(key: &'static str, value: &str) -> Self {
        let original = env::var_os(key);
        unsafe {
            glrmask::__private::set_env_var(key, Some(value));
        }
        if key == "GLRMASK_LLGUIDANCE_COMPAT" {
            let enabled = value != "0" && !value.is_empty();
            glrmask::ConstraintInner::set_test_compat_mode(enabled);
        }
        Self { key, original }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        let original_enabled = match &self.original {
            Some(value) => unsafe {
                glrmask::__private::set_env_var(self.key, Some(value.to_str().expect("environment override is valid UTF-8")));
                let val = value.to_string_lossy();
                val != "0" && !val.is_empty()
            },
            None => unsafe {
                glrmask::__private::set_env_var(self.key, None);
                false
            },
        };
        if self.key == "GLRMASK_LLGUIDANCE_COMPAT" {
            glrmask::ConstraintInner::set_test_compat_mode(original_enabled);
        }
    }
}

fn vocab(entries: &[&str]) -> Vocab {
    Vocab::new(
        entries
            .iter()
            .enumerate()
            .map(|(id, text)| (id as u32, text.as_bytes().to_vec()))
            .collect::<Vec<_>>()).unwrap()
}

fn bytes_vocab() -> Vocab {
    Vocab::new((0u8..=255).map(|b| (b as u32, vec![b])).collect::<Vec<_>>()).unwrap()
}

fn with_stable_ti_env<T>(f: impl FnOnce() -> T) -> T {
    let _guard = TI_ENV_LOCK.read().expect("TI env lock poisoned");
    f()
}

fn ebnf(entries: &[&str], grammar: &str) -> Constraint {
    with_stable_ti_env(|| Constraint::compile(glrmask::Grammar::ebnf(grammar), &vocab(entries)).unwrap())
}

fn lark_unlocked(entries: &[&str], grammar: &str) -> Constraint {
    Constraint::compile(glrmask::Grammar::lark(grammar), &vocab(entries)).unwrap()
}

fn lark(entries: &[&str], grammar: &str) -> Constraint {
    with_stable_ti_env(|| lark_unlocked(entries, grammar))
}

fn schema(entries: &[&str], schema: &str) -> Constraint {
    with_stable_ti_env(|| Constraint::compile(glrmask::Grammar::json_schema(schema), &vocab(entries)).unwrap())
}

fn byte_schema(schema: &str) -> Constraint {
    with_stable_ti_env(|| Constraint::compile(glrmask::Grammar::json_schema(schema), &bytes_vocab()).unwrap())
}

fn allowed(mask: &[u32]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .flat_map(|(word, &bits)| {
            (0..32).filter_map(move |bit| {
                ((bits >> bit) & 1 != 0).then_some(word * 32 + bit as usize)
            })
        })
        .collect()
}

fn assert_allowed(state: &ConstraintState, expected: &[usize]) {
    assert_eq!(allowed(&state.mask()), expected);
}

fn commit_each_token(state: &mut ConstraintState, tokens: &[u32]) {
    for &token in tokens {
        assert!(state.commit_token(token).unwrap());
    }
}

fn assert_accepts_tokens(constraint: &Constraint, tokens: &[u32]) {
    let mut state = constraint.start();
    commit_each_token(&mut state, tokens);
    assert!(state.is_accepting());
}

fn assert_rejects_token(constraint: &Constraint, prefix: &[u32], token: u32) {
    let mut state = constraint.start();
    commit_each_token(&mut state, prefix);
    assert!(!state.commit_token(token).unwrap());
}

fn assert_accepts_bytes(constraint: &Constraint, bytes: &[u8]) {
    let mut state = constraint.start();
    assert!(state.commit_bytes(bytes).unwrap());
    assert!(state.is_accepting());
}

fn assert_rejects_bytes(constraint: &Constraint, bytes: &[u8]) {
    let mut state = constraint.start();
    assert!(!state.commit_bytes(bytes).unwrap());
}

#[test]
fn lark_direct_unicode_uses_original_utf8_bytes() {
    let vocab = Vocab::new(vec![
        (0, b" ".to_vec()),
        (1, b" \xe2".to_vec()),
        (2, b" \xe2\x80".to_vec()),
        (3, b" \xe2\x80\x94".to_vec()),
        (4, b" \xc3".to_vec()),
        (5, b" \xc3\xa2".to_vec()),
    ]).unwrap();

    let static_constraint = Constraint::compile(glrmask::Grammar::lark(r#"start: " —""#), &vocab).unwrap();
    let dynamic_constraint = DynamicConstraint::compile(glrmask::Grammar::lark(r#"start: / —/"#), &vocab).unwrap();

    assert_eq!(allowed(&static_constraint.start().mask()), vec![0, 1, 2, 3]);
    assert_eq!(allowed(&dynamic_constraint.start().mask()), vec![0, 1, 2, 3]);

    let mut static_state = static_constraint.start();
    assert!(static_state.commit_token(3).unwrap());
    assert!(static_state.is_accepting());

    let mut dynamic_state = dynamic_constraint.start();
    assert!(dynamic_state.commit_token(3).unwrap());
    assert!(dynamic_state.is_accepting());
}

#[test]
fn ebnf_and_glrm_direct_unicode_use_original_utf8_bytes() {
    let vocab = Vocab::new(vec![
        (0, b" ".to_vec()),
        (1, b" \xe2".to_vec()),
        (2, b" \xe2\x80".to_vec()),
        (3, b" \xe2\x80\x94".to_vec()),
        (4, b" \xc3".to_vec()),
        (5, b" \xc3\xa2".to_vec()),
        (6, b"\xe2".to_vec()),
        (7, b"\xe2\x80".to_vec()),
        (8, b"\xe2\x80\x94".to_vec()),
        (9, b"\xc3".to_vec()),
        (10, b"\xc3\xa2".to_vec()),
    ]).unwrap();

    let constraints = [
        Constraint::compile(glrmask::Grammar::ebnf(r#"start ::= " —""#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::ebnf(r#"start ::= " " [—]"#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::glrm(r#"start start; t RX = / —/; nt start = RX;"#), &vocab)
        .unwrap(),
        Constraint::compile(glrmask::Grammar::glrm(r#"start start; t CLASS = /[—]/; nt start = " " CLASS;"#), &vocab)
        .unwrap(),
    ];
    for (index, constraint) in constraints.iter().enumerate() {
        assert_eq!(
            allowed(&constraint.start().mask()),
            vec![0, 1, 2, 3],
            "static constraint {index}",
        );
        let mut state = constraint.start();
        assert!(state.commit_token(3).unwrap());
        assert!(state.is_accepting());
    }

    let dynamic_constraints = [
        DynamicConstraint::compile(glrmask::Grammar::ebnf(r#"start ::= " —""#), &vocab).unwrap(),
        DynamicConstraint::compile(glrmask::Grammar::glrm(r#"start start; t RX = / —/; nt start = RX;"#), &vocab)
        .unwrap(),
    ];
    for (index, constraint) in dynamic_constraints.iter().enumerate() {
        assert_eq!(
            allowed(&constraint.start().mask()),
            vec![0, 1, 2, 3],
            "dynamic constraint {index}",
        );
        let mut state = constraint.start();
        assert!(state.commit_token(3).unwrap());
        assert!(state.is_accepting());
    }
}

#[test]
fn unicode_regex_scalars_ranges_and_classes_are_runtime_safe() {
    let vocab = Vocab::new(vec![
        (0, b"\xe2".to_vec()),
        (1, b"\xe2\x80".to_vec()),
        (2, b"\xe2\x80\x94".to_vec()),
        (3, b"\xf0".to_vec()),
        (4, b"\xf0\x9f".to_vec()),
        (5, b"\xf0\x9f\x98".to_vec()),
        (6, b"\xf0\x9f\x98\x80".to_vec()),
        (7, b"a".to_vec()),
        (8, b"\xc3".to_vec()),
        (9, b"\xc3\xa9".to_vec()),
        (10, b"\xc3\xaa".to_vec()),
        (11, b"\xc3\xab".to_vec()),
    ]).unwrap();

    for constraint in [
        Constraint::compile(glrmask::Grammar::lark("start: /—+/"), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::glrm(r#"start start; t RX = /—+/; nt start = RX;"#), &vocab)
        .unwrap(),
    ] {
        assert_eq!(allowed(&constraint.start().mask()), vec![0, 1, 2]);
        let mut state = constraint.start();
        assert!(state.commit_token(2).unwrap());
        assert!(state.is_accepting());
    }

    for constraint in [
        Constraint::compile(glrmask::Grammar::ebnf("start ::= [😀]"), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::glrm(r#"start start; t FACE = /[😀]/; nt start = FACE;"#), &vocab)
        .unwrap(),
    ] {
        assert_eq!(allowed(&constraint.start().mask()), vec![3, 4, 5, 6]);
        let mut state = constraint.start();
        assert!(state.commit_token(6).unwrap());
        assert!(state.is_accepting());
    }

    let range = Constraint::compile(glrmask::Grammar::lark("start: /[é-ê]/"), &vocab).unwrap();
    assert_eq!(allowed(&range.start().mask()), vec![8, 9, 10]);
    assert_accepts_tokens(&range, &[9]);
    assert_accepts_tokens(&range, &[10]);
    assert_rejects_token(&range, &[], 11);

    let negated = Constraint::compile(glrmask::Grammar::lark("start: /[^—]/"), &vocab).unwrap();
    assert_accepts_tokens(&negated, &[7]);
    assert_accepts_tokens(&negated, &[6]);
    assert_rejects_token(&negated, &[], 2);

    let dynamic = DynamicConstraint::compile(glrmask::Grammar::lark("start: /[😀]|—+/"), &vocab).unwrap();
    assert_eq!(allowed(&dynamic.start().mask()), vec![0, 1, 2, 3, 4, 5, 6]);
    let mut state = dynamic.start();
    assert!(state.commit_token(6).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn unicode_escape_spellings_preserve_runtime_prefixes() {
    let vocab = Vocab::new(vec![
        (0, b" ".to_vec()),
        (1, b" \xe2".to_vec()),
        (2, b" \xe2\x80".to_vec()),
        (3, b" \xe2\x80\x94".to_vec()),
        (4, b" \xf0".to_vec()),
        (5, b" \xf0\x9f".to_vec()),
        (6, b" \xf0\x9f\x98".to_vec()),
        (7, b" \xf0\x9f\x98\x80".to_vec()),
        (8, b"\xe2".to_vec()),
        (9, b"\xe2\x80".to_vec()),
        (10, b"\xe2\x80\x94".to_vec()),
        (11, b"\xf0".to_vec()),
        (12, b"\xf0\x9f".to_vec()),
        (13, b"\xf0\x9f\x98".to_vec()),
        (14, b"\xf0\x9f\x98\x80".to_vec()),
    ]).unwrap();

    let static_constraints = [
        Constraint::compile(glrmask::Grammar::lark(r#"start: " \u2014""#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::lark(r#"start: / \u2014/"#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::lark(r#"start: / \U00002014/"#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::ebnf(r#"start ::= " \u2014""#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::ebnf(r#"start ::= " " [\u2014]"#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::glrm(r#"start start; t RX = / \u2014/; nt start = RX;"#), &vocab)
        .unwrap(),
    ];
    for (index, constraint) in static_constraints.iter().enumerate() {
        assert_eq!(
            allowed(&constraint.start().mask()),
            vec![0, 1, 2, 3],
            "static escape constraint {index}",
        );
        assert_accepts_tokens(constraint, &[3]);
    }

    let emoji_constraints = [
        Constraint::compile(glrmask::Grammar::lark(r#"start: " \U0001F600""#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::lark(r#"start: " \uD83D\uDE00""#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::lark(r#"start: / \uD83D\uDE00/"#), &vocab).unwrap(),
        Constraint::compile(glrmask::Grammar::ebnf(r#"start ::= " \uD83D\uDE00""#), &vocab).unwrap(),
    ];
    for (index, constraint) in emoji_constraints.iter().enumerate() {
        assert_eq!(
            allowed(&constraint.start().mask()),
            vec![0, 4, 5, 6, 7],
            "emoji escape constraint {index}",
        );
        assert_accepts_tokens(constraint, &[7]);
    }

    let dynamic = DynamicConstraint::compile(glrmask::Grammar::lark(r#"start: /[\u2014\U0001F600]/"#), &vocab).unwrap();
    assert_eq!(
        allowed(&dynamic.start().mask()),
        vec![8, 9, 10, 11, 12, 13, 14]
    );
    let mut state = dynamic.start();
    assert!(state.commit_token(14).unwrap());
    assert!(state.is_accepting());
}

fn max_paths_and_stacks(constraint: &Constraint, text: &str) -> (usize, usize) {
    let mut state = constraint.start();
    let mut max_paths = state.parser_path_count(1_000_000);
    let mut max_stacks = stack_count(&state);

    for &byte in text.as_bytes() {
        assert!(state.commit_bytes(&[byte]).unwrap());
        max_paths = max_paths.max(state.parser_path_count(1_000_000));
        max_stacks = max_stacks.max(stack_count(&state));
    }

    (max_paths, max_stacks)
}

fn stack_count(state: &ConstraintState) -> usize {
    state
        .debug_parser_stacks()
        .iter()
        .map(|(_, stacks)| stacks.len())
        .sum()
}

fn unique_parser_path_count(state: &ConstraintState) -> usize {
    let mut paths = state
        .debug_parser_stacks()
        .into_iter()
        .flat_map(|(_, stacks)| stacks)
        .collect::<Vec<_>>();
    paths.sort();
    paths.dedup();
    paths.len()
}

#[test]
fn ebnf_masks_and_commits() {
    let constraint = ebnf(&["a", "b", "c"], r#"start ::= "a" ("b" | "c")"#);
    let mut state = constraint.start();
    assert_allowed(&state, &[0]);

    assert!(state.commit_token(0).unwrap());
    assert_allowed(&state, &[1, 2]);

    assert!(state.commit_token(2).unwrap());
    assert!(state.is_accepting());
    assert_rejects_token(&constraint, &[0], 0);
}

#[test]
fn ebnf_repetition_and_optional_separator() {
    let constraint = ebnf(
        &["x", ",", ";"],
        r#"start ::= "x" ("," "x")* ";"?"#,
    );

    assert_accepts_tokens(&constraint, &[0]);
    assert_accepts_tokens(&constraint, &[0, 1, 0, 1, 0]);
    assert_accepts_tokens(&constraint, &[0, 1, 0, 2]);
    assert_rejects_token(&constraint, &[0, 1], 2);
}

#[test]
fn lark_literals_choices_and_terminals() {
    let constraint = lark(
        &["a", "b", "."],
        r#"
        start: ITEM "."
        ITEM: "a" | "b"
        "#,
    );

    let mut state = constraint.start();
    assert_allowed(&state, &[0, 1]);
    assert!(state.commit_token(1).unwrap());
    assert_allowed(&state, &[2]);
    assert!(state.commit_token(2).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn lark_rejects_parser_refs_inside_terminals() {
    let result = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::lark(r#"
            start: A
            A: inner
            inner: "a"
            "#), &vocab(&["a"]))
    });
    assert!(result.is_err());
}

#[test]
fn json_schema_scalar_and_enum() {
    let scalar = schema(&["true", "false"], r#"{"type":"boolean"}"#);
    assert_accepts_tokens(&scalar, &[0]);
    assert_accepts_tokens(&scalar, &[1]);

    let enum_schema = schema(&[r#""red""#, r#""blue""#, r#""green""#], r#"{"enum":["red","blue"]}"#);
    assert_accepts_tokens(&enum_schema, &[0]);
    assert_accepts_tokens(&enum_schema, &[1]);
    assert_rejects_token(&enum_schema, &[], 2);
}

#[test]
fn json_schema_filtered_enum_does_not_overaccept_merged_group() {
    let enum_schema = schema(
        &[r#""a""#, r#""bb""#],
        r#"{"enum":["a","bb"],"minLength":2}"#,
    );
    assert_rejects_token(&enum_schema, &[], 0);
    assert_accepts_tokens(&enum_schema, &[1]);
}

#[test]
fn json_schema_closed_object_all_optional_accepts_sparse_in_order_members() {
    let _compat = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"},
                "c": {"type": "string"}
            },
            "additionalProperties": false
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x"}"#);
    assert_accepts_bytes(&constraint, br#"{"c": "z"}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x", "c": "z"}"#);
    assert_rejects_bytes(&constraint, br#"{"c": "z", "a": "x"}"#);
}

#[test]
fn json_schema_closed_object_min_properties_one_requires_a_property() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "minProperties": 1,
            "additionalProperties": false
        }"#,
    );

    assert_rejects_bytes(&constraint, br#"{}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x"}"#);
    assert_accepts_bytes(&constraint, br#"{"b": "y"}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x", "b": "y"}"#);
}

#[test]
fn json_schema_closed_object_required_property_still_mandatory() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "required": ["a"],
            "additionalProperties": false
        }"#,
    );

    assert_rejects_bytes(&constraint, br#"{}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x"}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x", "b": "y"}"#);
}

#[test]
fn json_schema_anyof_required_property_factoring_preserves_acceptance() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "boolean"},
                "b": {"type": "boolean"},
                "c": {"type": "boolean"}
            },
            "additionalProperties": false,
            "anyOf": [
                {"required": ["a"]},
                {"required": ["b"]}
            ]
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"a": true}"#);
    assert_accepts_bytes(&constraint, br#"{"b": false}"#);
    assert_accepts_bytes(&constraint, br#"{"a": true, "b": false}"#);
    assert_rejects_bytes(&constraint, br#"{}"#);
    assert_rejects_bytes(&constraint, br#"{"c": true}"#);
    assert_rejects_bytes(&constraint, br#"{"b": false, "a": true}"#);
}

#[test]
fn json_schema_anyof_closed_object_variants_preserve_acceptance() {
    let constraint = byte_schema(
        r#"{
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "a": {"type": "boolean"}
                    },
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {
                        "a": {"type": "boolean"},
                        "x": {"type": "boolean"}
                    },
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {
                        "a": {"type": "boolean"},
                        "y": {"type": "boolean"}
                    },
                    "additionalProperties": false
                }
            ]
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{}"#);
    assert_accepts_bytes(&constraint, br#"{"a": true}"#);
    assert_accepts_bytes(&constraint, br#"{"x": true}"#);
    assert_accepts_bytes(&constraint, br#"{"a": true, "x": false}"#);
    assert_accepts_bytes(&constraint, br#"{"y": true}"#);
    assert_rejects_bytes(&constraint, br#"{"x": true, "y": false}"#);
    assert_rejects_bytes(&constraint, br#"{"z": true}"#);
}

#[test]
fn json_schema_open_object_all_optional_fixed_props_accepts_tail_only_after_prefix() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "additionalProperties": {"type": "string"}
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x"}"#);
    assert_accepts_bytes(&constraint, br#"{"z": "extra"}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x", "z": "extra", "y": "more"}"#);
}

#[test]
fn json_schema_open_object_rejects_additional_property_before_later_fixed_property() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "additionalProperties": {"type": "string"}
        }"#,
    );

    assert_rejects_bytes(&constraint, br#"{"z": "extra", "b": "y"}"#);
}

#[test]
fn json_schema_open_object_tail_rejects_fixed_property_name() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"}
            },
            "additionalProperties": {"type": "string"}
        }"#,
    );

    assert_rejects_bytes(&constraint, br#"{"a": "x", "a": "again"}"#);
}

#[test]
fn json_schema_large_closed_object_rejects_duplicate_keys_and_trailing_commas() {
    let property_entries = (0..64)
        .map(|index| format!(r#""k{index}": {{"type": "boolean"}}"#))
        .collect::<Vec<_>>();
    let schema_text = format!(
        r#"{{
            "type": "object",
            "properties": {{ {} }},
            "additionalProperties": false
        }}"#,
        property_entries.join(", ")
    );
    let constraint = byte_schema(&schema_text);

    let valid_body = (0..64)
        .map(|index| format!(r#""k{index}": true"#))
        .collect::<Vec<_>>()
        .join(", ");
    let valid = format!("{{{valid_body}}}");
    let duplicate = format!("{{{valid_body}, \"k0\": true}}");
    let trailing_comma = format!("{{{valid_body},}}");

    assert_accepts_bytes(&constraint, valid.as_bytes());
    assert_rejects_bytes(&constraint, duplicate.as_bytes());
    assert_rejects_bytes(&constraint, trailing_comma.as_bytes());
}

#[test]
fn json_schema_optional_label_with_additional_tail_reaches_multiple_gss_paths() {
    let constraint = schema(
        &[r#"{"label": "#, r#""x","#, r#" "id": "#, "1", "}"],
        r#"{
            "type": "object",
            "properties": {
                "label": {"type": "string"}
            },
            "additionalProperties": true
        }"#,
    );
    let mut state = constraint.start();

    assert!(state.commit_token(0).unwrap());
    assert_eq!(unique_parser_path_count(&state), 1);
    assert!(state.commit_token(1).unwrap());
    assert_eq!(unique_parser_path_count(&state), 1);
    assert!(state.commit_token(2).unwrap());
    assert_eq!(unique_parser_path_count(&state), 1);
    assert!(state.commit_token(3).unwrap());

    let stacks = state.debug_parser_stacks();
    assert_eq!(unique_parser_path_count(&state), 2, "{stacks:?}");

    // Preserve the public semantic oracle as well as the exact internal-path
    // regression above: the multi-path witness must remain completable.
    assert!(state.commit_token(4).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn json_schema_open_object_required_fixed_property_remains_mandatory_with_ap_tail() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "required": ["a"],
            "additionalProperties": {"type": "string"}
        }"#,
    );

    assert_rejects_bytes(&constraint, br#"{"z": "extra"}"#);
    assert_accepts_bytes(&constraint, br#"{"a": "x", "z": "extra"}"#);
}

#[test]
fn json_schema_rejects_invalid_utf8_in_string() {
    let constraint = byte_schema(r#"{"type":"string"}"#);
    let mut state = constraint.start();
    assert!(state.commit_bytes(b"\"").unwrap());
    assert!(!state.commit_bytes(&[0xff]).unwrap());
}

#[test]
fn json_schema_uri_format_default_mode_accepts_basic_uri() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _uri_mode = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_URI_MODE");

    let constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    let mut state = constraint.start();
    assert!(state.commit_bytes(br#""https://example.com""#).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn json_schema_uri_format_structured_mode_accepts_basic_uri() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _uri_mode = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_URI_MODE", "structured");

    let constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    let mut state = constraint.start();
    assert!(state.commit_bytes(br#""https://example.com""#).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn json_schema_uri_format_approx_mode_annotation_accepts_bracketed_host() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _approx = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_URI_MODE", "approx");

    let approx_constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    assert_accepts_bytes(&approx_constraint, br#""http://[not::strict::]/path""#);
}

#[test]
fn json_schema_uri_format_default_annotation_accepts_bracketed_host() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _uri_mode = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_URI_MODE");

    let strict_constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    assert_accepts_bytes(&strict_constraint, br#""http://[not::strict::]/path""#);
}

#[test]
fn json_schema_uri_format_approx_mode_annotation_accepts_non_uri_string() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _approx = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_URI_MODE", "approx");

    let constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    assert_accepts_bytes(&constraint, br#""not a uri""#);
}

#[test]
fn json_schema_uri_format_default_annotation_accepts_missing_scheme() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _uri_mode = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_URI_MODE");

    let constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    assert_accepts_bytes(&constraint, br#""not a uri""#);
}

#[test]
fn json_schema_uri_format_default_annotation_accepts_relative_path() {
    let _lock = URI_ENV_LOCK.lock().unwrap();
    let _uri_mode = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_URI_MODE");

    let constraint = byte_schema(r#"{"type":"string","format":"uri"}"#);
    assert_accepts_bytes(&constraint, br#""/not-absolute""#);
}

#[test]
fn json_schema_email_format_accepts_basic_email() {
    let constraint = byte_schema(r#"{"type":"string","format":"email"}"#);
    assert_accepts_bytes(&constraint, br#""john.doe@example.com""#);
}

#[test]
fn json_schema_date_format_accepts_valid_date() {
    let constraint = byte_schema(r#"{"type":"string","format":"date"}"#);
    assert_accepts_bytes(&constraint, br#""2021-01-15""#);
}

#[test]
fn json_schema_date_format_annotation_accepts_zero_month() {
    let constraint = byte_schema(r#"{"type":"string","format":"date"}"#);
    assert_accepts_bytes(&constraint, br#""2021-00-15""#);
}

#[test]
fn json_schema_date_format_annotation_accepts_thirteenth_month() {
    let constraint = byte_schema(r#"{"type":"string","format":"date"}"#);
    assert_accepts_bytes(&constraint, br#""2021-13-15""#);
}

#[test]
fn json_schema_date_format_annotation_accepts_zero_day() {
    let constraint = byte_schema(r#"{"type":"string","format":"date"}"#);
    assert_accepts_bytes(&constraint, br#""2021-12-00""#);
}

#[test]
fn json_schema_date_format_annotation_accepts_day_thirty_two() {
    let constraint = byte_schema(r#"{"type":"string","format":"date"}"#);
    assert_accepts_bytes(&constraint, br#""2021-12-32""#);
}

#[test]
fn json_schema_email_format_annotation_accepts_empty_string() {
    let constraint = byte_schema(r#"{"type":"string","format":"email"}"#);
    assert_accepts_bytes(&constraint, br#""""#);
}

#[test]
fn json_schema_email_format_annotation_accepts_missing_at_sign() {
    let constraint = byte_schema(r#"{"type":"string","format":"email"}"#);
    assert_accepts_bytes(&constraint, br#""not an email""#);
}

#[test]
fn json_schema_number_multiple_of_001_accepts_two_decimal_places() {
    let constraint = byte_schema(r#"{"type":"number","multipleOf":0.01}"#);
    assert_accepts_bytes(&constraint, b"1.23");
}

#[test]
fn json_schema_number_multiple_of_001_rejects_three_decimal_places() {
    let constraint = byte_schema(r#"{"type":"number","multipleOf":0.01}"#);
    let mut state = constraint.start();
    assert!(!state.commit_bytes(b"1.234").unwrap());
}

#[test]
fn json_schema_number_multiple_of_001_rejects_extra_significant_digits() {
    let constraint = byte_schema(r#"{"type":"number","multipleOf":0.01}"#);
    let mut state = constraint.start();
    assert!(!state.commit_bytes(b"1.001").unwrap());
}

#[test]
fn json_schema_number_multiple_of_001_rejects_trailing_zero_spelling() {
    let constraint = byte_schema(r#"{"type":"number","multipleOf":0.01}"#);
    assert_rejects_bytes(&constraint, b"1.230");
}

#[test]
fn json_schema_number_multiple_of_05_accepts_half_steps() {
    let constraint = byte_schema(r#"{"type":"number","multipleOf":0.5}"#);
    assert_accepts_bytes(&constraint, b"1.5");
}

#[test]
fn json_schema_number_multiple_of_05_rejects_non_half_steps() {
    let constraint = byte_schema(r#"{"type":"number","multipleOf":0.5}"#);
    let mut state = constraint.start();
    assert!(!state.commit_bytes(b"1.2").unwrap());
}

#[test]
fn json_schema_number_multiple_of_10_accepts_integer_multiple() {
    let constraint = byte_schema(
        r#"{"type":"array","items":{"type":"number","multipleOf":10},"minItems":1,"maxItems":1}"#,
    );
    assert_accepts_bytes(&constraint, b"[20]");
}

#[test]
fn json_schema_number_multiple_of_10_rejects_non_multiple() {
    let constraint = byte_schema(
        r#"{"type":"array","items":{"type":"number","multipleOf":10},"minItems":1,"maxItems":1}"#,
    );
    let mut state = constraint.start();
    assert!(!state.commit_bytes(b"[21]").unwrap());
}

#[test]
fn json_schema_pattern_with_max_length_token_mask_rejects_overlong_identifier() {
    let schema_text = r#"{
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 18,
                    "pattern": "^[A-Za-z][A-Za-z0-9_]*"
                }
            },
            "required": ["name"],
            "additionalProperties": false
        }"#;
    let token_constraint = schema(
        &["OptionsItemSelected", "TemperatureSensor"],
        schema_text,
    );

    let mut token_state = token_constraint.start();
    assert!(token_state.commit_bytes(br#"{"name": ""#).unwrap());
    assert_eq!(allowed(&token_state.mask()), vec![1]);

    let mut overlong_token_state = token_constraint.start();
    assert!(overlong_token_state.commit_bytes(br#"{"name": ""#).unwrap());
    assert!(!overlong_token_state.commit_token(0).unwrap());

    let mut allowed_token_state = token_constraint.start();
    assert!(allowed_token_state.commit_bytes(br#"{"name": ""#).unwrap());
    assert!(allowed_token_state.commit_token(1).unwrap());

    let mut token_prefix_state = token_constraint.start();
    assert!(token_prefix_state.commit_bytes(br#"{"name": ""#).unwrap());
    assert!(!token_prefix_state.commit_bytes(b"OptionsItemSelected").unwrap());

    let constraint = byte_schema(
        schema_text,
    );

    let mut prefix_state = constraint.start();
    assert!(prefix_state.commit_bytes(br#"{"name": "#).unwrap());
    assert!(!prefix_state.commit_bytes(b"OptionsItemSelected").unwrap());

    let mut state = constraint.start();
    assert!(!state
        .commit_bytes(br#"{"name": "OptionsItemSelected"}"#).unwrap());
}

#[test]
fn json_schema_pattern_with_s_separator_accepts_tab_and_formfeed_prefixes() {
    let constraint = byte_schema(
        r#"{
            "type": "string",
            "pattern": "^(KONG_\\w+=\\S+)*(\\sKONG_\\w+=\\S+)*$"
        }"#,
    );

    let mut tab_state = constraint.start();
    assert!(tab_state.commit_bytes(br#"""#).unwrap());
    assert!(tab_state.commit_bytes(br#"\t"#).unwrap());

    let mut formfeed_state = constraint.start();
    assert!(formfeed_state.commit_bytes(br#"""#).unwrap());
    assert!(formfeed_state.commit_bytes(br#"\f"#).unwrap());

    assert_accepts_bytes(&constraint, br#""\tKONG_A=x""#);
    assert_accepts_bytes(&constraint, br#""\fKONG_A=x""#);
}

#[test]
fn json_schema_bounded_free_text_pattern_rejects_leading_space_slash_token() {
    let constraint = byte_schema(
        r#"{
            "type": "string",
            "maxLength": 200,
            "minLength": 0,
            "pattern": "^$|(^(?:\\S+\\s+){0,19}\\S+$)"
        }"#,
    );

    assert_accepts_bytes(&constraint, br#""REST API""#);
    assert_rejects_bytes(&constraint, br#"" /""#);
}

#[test]
fn json_schema_optional_decimal_pattern_rejects_backslash_prefix_token() {
    let constraint = byte_schema(
        r#"{
            "type": "string",
            "pattern": "^$|^\\d{1,15}(?:\\.\\d{1,5})?$"
        }"#,
    );

    assert_accepts_bytes(&constraint, br#""""#);
    assert_accepts_bytes(&constraint, br#""123.45""#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#""\\"#).unwrap());
}

#[test]
fn json_schema_pattern_accepts_decoded_quote_string() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^\"$"}"#);
    assert_accepts_bytes(&constraint, br#""\"""#);

    let mut state = constraint.start();
    assert!(state.commit_bytes(b"\"").unwrap());
    assert!(!state.commit_bytes(b"\"").unwrap());
}

#[test]
fn json_schema_pattern_accepts_decoded_backslash_string() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^\\\\$"}"#);
    assert_accepts_bytes(&constraint, br#""\\""#);
}

#[test]
fn json_schema_pattern_accepts_decoded_backslash_incrementally() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^[\\\\]+$"}"#);
    let mut state = constraint.start();

    assert!(state.commit_bytes(b"\"").unwrap());
    assert!(state.commit_bytes(b"\\").unwrap());
    assert!(state.commit_bytes(b"\\").unwrap());
    assert!(allowed(&state.mask()).contains(&(b'"' as usize)));
    assert!(state.commit_bytes(b"\"").unwrap());
    assert!(state.is_accepting());
}

#[test]
fn json_schema_pattern_accepts_decoded_backslash_fused_token() {
    let constraint = schema(
        &["\"", "\\\\\"", "\\\\", "\\u"],
        r#"{"type":"string","pattern":"^[\\\\]+$"}"#,
    );
    let mut state = constraint.start();

    assert!(state.commit_token(0).unwrap());
    assert!(allowed(&state.mask()).contains(&1));
    assert!(state.commit_token(1).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn json_schema_pattern_range_accepts_backslash_fused_token() {
    let constraint = schema(
        &["\"", "\\\\\"", "\\\\", "\\u"],
        r#"{"type":"string","pattern":"^[.-_]+$"}"#,
    );
    let mut state = constraint.start();

    assert!(state.commit_token(0).unwrap());
    assert!(allowed(&state.mask()).contains(&1));
    assert!(state.commit_token(1).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn json_schema_pattern_accepts_decoded_newline_escape_spellings() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^\\n$"}"#);
    assert_accepts_bytes(&constraint, br#""\n""#);
    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#""\u000A""#).unwrap());
}

#[test]
fn json_schema_pattern_accepts_multi_digit_dimensions_string() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^[0-9]+x[0-9]+$"}"#);
    assert_accepts_bytes(&constraint, br#""1920x1080""#);
}

#[test]
fn json_schema_pattern_rejects_extra_separator_in_dimensions_string() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^[0-9]+x[0-9]+$"}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#""1920x108x0""#).unwrap());
}

#[test]
fn json_schema_pattern_dimensions_prefix_rejects_second_separator_token() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^[0-9]+x[0-9]+$"}"#);
    let mut state = constraint.start();

    assert!(state.commit_bytes(br#""1920x108"#).unwrap());
    let mask = allowed(&state.mask());
    assert!(mask.contains(&(b'0' as usize)));
    assert!(!mask.contains(&(b'x' as usize)));
    assert!(!state.commit_bytes(b"x").unwrap());

    let mut ok_state = constraint.start();
    assert!(ok_state.commit_bytes(br#""1920x108"#).unwrap());
    assert!(ok_state.commit_bytes(b"0").unwrap());
}

#[test]
fn json_schema_dot_pattern_rejects_invalid_utf8_bytes() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^.$"}"#);
    assert_accepts_bytes(&constraint, br#""a""#);

    let mut state = constraint.start();
    assert!(state.commit_bytes(b"\"").unwrap());
    assert!(!state.commit_bytes(&[0xff]).unwrap());
}

#[test]
fn json_schema_suffix_dot_pattern_allows_valid_utf8_lead_byte_token() {
    let constraint = byte_schema(r#"{"type":"string","pattern":"^.*.txt$"}"#);

    let mut state = constraint.start();
    assert!(state.commit_bytes(b"\"").unwrap());
    assert!(allowed(&state.mask()).contains(&0xd3));
}

#[test]
fn json_schema_pattern_properties_accepts_encoded_quote_key() {
    let constraint = byte_schema(
        r#"{"type":"object","patternProperties":{"^\"$":{"type":"integer"}},"additionalProperties":false}"#,
    );
    assert_accepts_bytes(&constraint, br#"{"\"": 1}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"": 1}"#).unwrap());
}

#[test]
fn json_schema_pattern_properties_match_decoded_fixed_quote_key() {
    let constraint = byte_schema(
        r#"{
            "type":"object",
            "properties":{"\"":{"type":"integer"}},
            "patternProperties":{"^\"$":{"minimum":2,"maximum":5}},
            "additionalProperties":false
        }"#,
    );
    assert_accepts_bytes(&constraint, br#"{"\"": 2}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"\"": 1}"#).unwrap());
}

#[test]
fn json_schema_pattern_properties_do_not_reaccept_declared_key() {
    let constraint = byte_schema(
        r#"{
            "type":"object",
            "properties":{"kind":{"const":"event"}},
            "patternProperties":{"^.*$":{"type":"integer"}},
            "additionalProperties":false
        }"#,
    );
    let mut event_state = constraint.start();
    assert!(!event_state.commit_bytes(br#"{"kind": "event"}"#).unwrap());

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"kind": 1}"#).unwrap());
}

#[test]
fn json_schema_additional_properties_exclude_pattern_matched_keys() {
    let constraint = byte_schema(
        r#"{
            "type":"object",
            "patternProperties":{"^x":{"type":"string"}},
            "additionalProperties":{"type":"integer"}
        }"#,
    );
    assert_accepts_bytes(&constraint, br#"{"x1": "ok"}"#);
    assert_accepts_bytes(&constraint, br#"{"y": 1}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"x1": 1}"#).unwrap());
}

#[test]
fn json_schema_additional_property_pattern_addback_does_not_reaccept_declared_key() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "applicationId": {"type": "string"},
                "nested": {
                    "type": "object",
                    "patternProperties": {
                        "^[0-9A-Za-z_-]{1,255}$": {"type": "number"}
                    },
                    "additionalProperties": true
                }
            },
            "additionalProperties": true
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"x_key": 123}"#);
    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"applicationId": 123}"#).unwrap());
}

#[test]
fn json_schema_additional_property_literal_addback_restores_globally_excluded_key() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {
                    "type": "object",
                    "properties": {"known": {"type": "string"}},
                    "additionalProperties": false
                },
                "b": {
                    "type": "object",
                    "additionalProperties": {"type": "integer"}
                }
            },
            "required": ["b"],
            "additionalProperties": false
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"b": {"known": 1}}"#);
}

#[test]
fn json_schema_additional_property_pattern_addback_restores_globally_excluded_pattern() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "a": {
                    "type": "object",
                    "patternProperties": {"^x": {"type": "integer"}},
                    "additionalProperties": false
                },
                "b": {
                    "type": "object",
                    "additionalProperties": {"type": "string"}
                }
            },
            "required": ["b"],
            "additionalProperties": false
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"b": {"x1": "ok"}}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"b": {"x1": 1}}"#).unwrap());
}

#[test]
fn json_schema_open_anyof_variant_additional_properties_allow_other_variant_keys() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "a": {"type": "string"}
                    }
                },
                {
                    "type": "object",
                    "properties": {
                        "b": {"type": "boolean"}
                    }
                }
            ]
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"a": []}"#);
    assert_accepts_bytes(&constraint, br#"{"b": []}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"[]"#).unwrap());
}

#[test]
fn json_schema_number_multiple_of_keeps_exclusive_maximum() {
    let constraint = byte_schema(
        r#"{
            "type": "number",
            "multipleOf": 10,
            "exclusiveMaximum": 100
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"20"#);

    let mut too_large = constraint.start();
    assert!(!too_large.commit_bytes(br#"600"#).unwrap());

    let mut boundary = constraint.start();
    assert!(!boundary.commit_bytes(br#"100"#).unwrap());
}

#[test]
fn json_schema_object_property_untyped_numeric_assertions_allow_non_numbers() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "size": {"maximum": 100000}
            }
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"size": 50000}"#);
    assert_accepts_bytes(&constraint, br#"{"size": "free"}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"size": 100001}"#).unwrap());
}

#[test]
fn json_schema_object_property_untyped_string_assertions_allow_non_strings() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "name": {"pattern": "^.*.txt$"}
            }
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"name": "example.txt"}"#);
    assert_accepts_bytes(&constraint, br#"{"name": []}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"name": "example.csv"}"#).unwrap());
}

#[test]
fn json_schema_object_property_untyped_array_assertions_allow_non_arrays() {
    let constraint = byte_schema(
        r#"{
            "type": "object",
            "properties": {
                "dataFormats": {
                    "maxItems": 1,
                    "items": {"enum": ["application/json"]}
                }
            }
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"dataFormats": ["application/json"]}"#);
    assert_accepts_bytes(&constraint, br#"{"dataFormats": true}"#);
    assert_accepts_bytes(&constraint, br#"{"dataFormats": "anything"}"#);

    let mut invalid_item = constraint.start();
    assert!(!invalid_item.commit_bytes(br#"{"dataFormats": ["text/plain"]}"#).unwrap());

    let mut too_many_items = constraint.start();
    assert!(!too_many_items
        .commit_bytes(br#"{"dataFormats": ["application/json", "application/json"]}"#).unwrap());

    let mut state = constraint.start();
    assert!(state.commit_bytes(br#"{"dataFormats":"#).unwrap());
    assert!(state.commit_bytes(b" true").unwrap());
}

#[test]
fn json_schema_additional_property_required_only_key_does_not_fall_back_through_ap() {
    let constraint = byte_schema(
        r#"{
            "type":"object",
            "required":["id"],
            "additionalProperties":{"type":"string"}
        }"#,
    );

    assert_accepts_bytes(&constraint, br#"{"id": "ok"}"#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#"{"id": 1}"#).unwrap());
}

#[test]
fn json_schema_const_quote_reencodes_literal() {
    let constraint = byte_schema(r#"{"const":"\""}"#);
    assert_accepts_bytes(&constraint, br#""\"""#);

    let mut state = constraint.start();
    assert!(!state.commit_bytes(br#""\\""#).unwrap());
}

#[test]
fn json_schema_pattern_and_date_format_annotation_accepts_invalid_month_token() {
    let constraint = byte_schema(
        r#"{
            "type": "string",
            "format": "date",
            "pattern": "^([0-9]{4})(-([0-9]{2}))?(-([0-9]{2}))?$"
        }"#,
    );

    assert_accepts_bytes(&constraint, br#""2023-09-01""#);
    assert_accepts_bytes(&constraint, br#""2023-93""#);

    let mut state = constraint.start();
    assert!(state.commit_bytes(br#""2023-"#).unwrap());
    assert!(state.commit_bytes(b"93\"").unwrap());
    assert!(state.is_accepting());
    assert_rejects_bytes(&constraint, br#""2023-aa""#);
}

#[test]
fn nullable_repeat_alternative_accepts_nonempty_branch_before_nullable_suffix() {
    let grammar = r#"
        start s;

        nt s = "a" host "c"* "a";
        nt host = "d" | "b"*;
    "#;

    let tiny_vocab = vocab(&["a", "b"]);
    let constraint =
        with_stable_ti_env(|| Constraint::compile(glrmask::Grammar::glrm(grammar), &tiny_vocab).unwrap());

    let mut empty_host = constraint.start();
    assert!(empty_host.commit_bytes(b"aa").unwrap());
    assert!(empty_host.is_accepting());

    let mut single_repeat_host = constraint.start();
    assert!(single_repeat_host.commit_bytes(b"aba").unwrap());
    assert!(single_repeat_host.is_accepting());
}

#[test]
fn commit_bytes_and_repeated_commit_token_agree() {
    let constraint = ebnf(&["a", "b", "ab"], r#"start ::= "a" "b" | "ab""#);

    let mut by_tokens = constraint.start();
    assert!(by_tokens.commit_token(0).unwrap());
    assert!(by_tokens.commit_token(1).unwrap());
    assert!(by_tokens.is_accepting());

    let mut by_bytes = constraint.start();
    assert!(by_bytes.commit_bytes(b"ab").unwrap());
    assert!(by_bytes.is_accepting());
}

#[test]
fn forced_reports_deterministic_prefix() {
    let constraint = ebnf(&["a", "b", "c"], r#"start ::= "a" "b" ("c")?"#);
    let mut state = constraint.start();
    assert_eq!(state.forced_canonical_reference(), vec![0, 1]); // acceptance competes with the optional c

    assert!(state.commit_token(0).unwrap());
    assert!(state.commit_token(1).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn save_load_roundtrip_preserves_behavior() {
    let constraint = ebnf(&["a", "b"], r#"start ::= "a" "b""#);
    let bytes = constraint.save();
    let loaded = Constraint::load(&bytes, &vocab(&["a", "b"])).unwrap();
    assert_accepts_tokens(&loaded, &[0, 1]);
}

fn special_token_vocab() -> Vocab {
    Vocab::new(
        vec![
            (0, b"a".to_vec()),
            (1, b"b".to_vec()),
            (2, b"SPEC".to_vec()),
            (3, b"SPECIAL".to_vec()),
            (7, b"SPECIAL".to_vec()),
        ]).unwrap()
}

fn assert_special_token_sequence(constraint: &Constraint) {
    let mut state = constraint.start();
    assert_eq!(allowed(&state.mask()), vec![0]);
    assert!(state.commit_token(0).unwrap());
    assert_eq!(allowed(&state.mask()), vec![7]);

    let mut by_bytes = state.clone();
    assert!(!by_bytes.commit_bytes(b"SPECIAL").unwrap());

    assert!(state.commit_token(7).unwrap());
    assert_eq!(allowed(&state.mask()), vec![1]);
    assert!(state.commit_token(1).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn glrm_special_token_is_exact_token_id_not_byte_language() {
    let constraint = with_stable_ti_env(|| {
        let grammar = Grammar::from_glrm(r#"
                start start;
                extern token SPECIAL;
                nt start = "a" SPECIAL "b";
            "#)
        .unwrap()
        .bind_snapshot("SPECIAL", TokenSet::new([7]))
        .unwrap();
        Constraint::compile(grammar, &special_token_vocab()).unwrap()
    });
    assert_special_token_sequence(&constraint);
}

#[test]
fn internal_ebnf_and_bound_lark_accept_special_tokens() {
    let vocab = special_token_vocab();
    let ebnf = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::ebnf(r#"start ::= "a" @token(7) "b""#), &vocab).unwrap()
    });
    assert_special_token_sequence(&ebnf);

    let lark = with_stable_ti_env(|| {
        let g = glrmask::Grammar::from_lark(r#"start: "a" <|event|> "b""#).unwrap();
        let mut module = glrmask::Module::new(&g);
        module = module.bind("event", TokenSet::new([7])).unwrap();
        module.compile(&vocab).unwrap().__into_inner()
    });
    assert_special_token_sequence(&lark);
}

#[test]
fn byte_less_special_token_extends_mask_token_space() {
    let vocab = Vocab::new(Vec::new()).unwrap();
    let res = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::glrm(r#"
                start start;
                nt start = @token(100);
            "#), &vocab)
    });
    assert!(res.is_err());
}

#[test]
fn grammar_def_json_supports_special_token_terminals() {
    let grammar = serde_json::json!({
        "rules": [{"lhs": 0, "rhs": [{"Terminal": 0}]}],
        "start": 0,
        "terminals": [{"SpecialToken": {"id": 0, "token_id": 100}}],
        "nonterminal_names": {"0": "start"},
        "terminal_names": {"0": "SPECIAL"}
    });
    let constraint = Constraint::compile_grammar_def_json(
        &grammar.to_string(),
        &Vocab::new(Vec::new()).unwrap(),
    )
    .unwrap();
    assert_eq!(allowed(&constraint.start().mask()), vec![100]);
    let mut state = constraint.start();
    assert!(state.commit_token(100).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn special_token_static_dynamic_and_serialized_constraints_agree() {
    let vocab = special_token_vocab();
    let grammar = || {
        Grammar::from_glrm(r#"
        start start;
        extern token SPECIAL;
        nt start = "a" SPECIAL "b";
    "#)
        .unwrap()
        .bind_snapshot("SPECIAL", TokenSet::new([7]))
        .unwrap()
    };
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(grammar(), &vocab).unwrap()
    });
    let dynamic = DynamicConstraint::compile(grammar(), &vocab).unwrap();

    let mut static_state = constraint.start();
    let mut dynamic_state = dynamic.start();
    assert_eq!(static_state.mask(), dynamic_state.mask());
    assert!(static_state.commit_token(0).unwrap());
    assert!(dynamic_state.commit_token(0).unwrap());
    assert_eq!(static_state.mask(), dynamic_state.mask());
    assert_eq!(allowed(&static_state.mask()), vec![7]);
    assert!(static_state.commit_token(7).unwrap());
    assert!(dynamic_state.commit_token(7).unwrap());
    assert_eq!(static_state.mask(), dynamic_state.mask());

    let loaded = Constraint::load(constraint.save(), &vocab).unwrap();
    assert_special_token_sequence(&loaded);
    let dynamic_loaded = DynamicConstraint::load(&dynamic.save(), &vocab).unwrap();
    let mut dynamic_loaded_state = dynamic_loaded.start();
    assert!(dynamic_loaded_state.commit_token(0).unwrap());
    assert_eq!(allowed(&dynamic_loaded_state.mask()), vec![7]);
    assert!(dynamic_loaded_state.commit_token(7).unwrap());
    assert!(dynamic_loaded_state.commit_token(1).unwrap());
    assert!(dynamic_loaded_state.is_accepting());
}

#[test]
fn named_special_terminal_and_explicit_end_token_are_parser_controlled() {
    let vocab = Vocab::new(vec![(0, b"a".to_vec()), (100, b"[100]".to_vec())]).unwrap();
    let grammar = || {
        Grammar::from_glrm(r#"
        start start;
        extern token END;
        nt start = "a" END;
    "#)
        .unwrap()
        .bind_snapshot("END", TokenSet::new([100]))
        .unwrap()
    };
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(grammar(), &vocab).unwrap()
    });
    let dynamic = DynamicConstraint::compile(grammar(), &vocab).unwrap();

    let mut state = constraint.start();
    assert_eq!(allowed(&state.mask()), vec![0]);
    assert!(state.commit_token(0).unwrap());
    assert!(!state.is_accepting());
    assert_eq!(allowed(&state.mask()), vec![100]);
    assert!(state.commit_token(100).unwrap());
    assert!(state.is_accepting());

    let mut dynamic_state = dynamic.start();
    assert!(dynamic_state.commit_token(0).unwrap());
    assert_eq!(allowed(&dynamic_state.mask()), vec![100]);
    assert!(dynamic_state.commit_token(100).unwrap());
    assert!(dynamic_state.is_accepting());
}

#[test]
fn special_token_commit_unions_special_and_byte_paths() {
    let vocab = Vocab::new(
        vec![
            (0, b"x".to_vec()),
            (1, b"z".to_vec()),
            (7, b"a".to_vec()),
        ]).unwrap();
    let grammar = Grammar::from_glrm(r#"
        start start;
        extern token SPECIAL;
        nt start = "a" SPECIAL | "x" "a" "z";
    "#)
    .unwrap()
    .bind_snapshot("SPECIAL", TokenSet::new([7]))
    .unwrap();
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(grammar, &vocab).unwrap()
    });

    let mut byte_only_at_position = constraint.start();
    assert!(byte_only_at_position.commit_token(0).unwrap());
    assert_eq!(allowed(&byte_only_at_position.mask()), vec![7]);
    assert!(byte_only_at_position.commit_token(7).unwrap());
    assert_eq!(allowed(&byte_only_at_position.mask()), vec![1]);
    assert!(byte_only_at_position.commit_token(1).unwrap());
    assert!(byte_only_at_position.is_accepting());

    let mut both_paths = constraint.start();
    assert!(both_paths.commit_token(7).unwrap());
    assert_eq!(allowed(&both_paths.mask()), vec![7]);
    assert!(both_paths.commit_token(7).unwrap());
    assert!(both_paths.is_accepting());
}

#[test]
fn special_token_commit_profiling_entry_points_preserve_semantics() {
    let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    let mut grammar = glrmask::Grammar::from_glrm(r#"
            glrm 1;
            start start;
            extern token SPECIAL;
            nt start = SPECIAL;
        "#).unwrap();
    grammar=grammar.bind_snapshot("SPECIAL", glrmask::TokenSet::new(vec![100])).unwrap();
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(grammar, &vocab).unwrap()
    });

    let mut timed = constraint.start();
    timed.commit_token_timed_ns(100).unwrap();
    assert!(timed.is_accepting());

    let mut profiled = constraint.start();
    let profile = profiled.commit_token_profiled(100).unwrap();
    assert_eq!(profile.n_advances, 1);
    assert!(profile.advance_ns > 0);
    assert!(profiled.is_accepting());

    let mut per_advance = constraint.start();
    let (advances, _, profile) = per_advance.commit_token_per_advance(100).unwrap();
    assert_eq!(profile.n_advances, 1);
    assert_eq!(advances.len(), 1);
    assert!(advances[0].match_bytes.is_empty());
    assert!(per_advance.is_accepting());
}

#[test]
fn special_token_cannot_be_configured_as_ignore_terminal() {
    // A declared exact-token extern is never a valid ignore terminal.
    let error = Grammar::from_glrm(r#"
            start start;
            ignore SPECIAL;
            extern token SPECIAL;
            nt start = "a";
        "#)
    .unwrap_err();
    assert!(error.to_string().contains("can't match a token ID"));
}

#[test]
fn special_token_atoms_compose_in_parser_choices_and_repetition() {
    let vocab = Vocab::new(vec![(100, b"A".to_vec()), (101, b"B".to_vec())]).unwrap();
    let grammar = Grammar::from_glrm(r#"
                start start;
                extern token FIRST;
                extern token SECOND;
                nt start = (FIRST | SECOND)+;
            "#)
    .unwrap()
    .bind_snapshot("FIRST", TokenSet::new([100]))
    .unwrap()
    .bind_snapshot("SECOND", TokenSet::new([101]))
    .unwrap();
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(grammar, &vocab).unwrap()
    });

    let mut state = constraint.start();
    assert_eq!(allowed(&state.mask()), vec![100, 101]);
    assert!(state.commit_token(101).unwrap());
    assert!(state.is_accepting());
    assert_eq!(allowed(&state.mask()), vec![100, 101]);
    assert!(state.commit_token(100).unwrap());
    assert!(state.commit_token(101).unwrap());
    assert!(state.is_accepting());
}

#[test]
fn isolated_and_monolithic_lexer_partitions_are_end_to_end_equivalent() {
    let vocab = vocab(&[
        "a", "aa", "b", "c", "ab", "ac", " b", " c", " ", "  ", "ba", "ca",
        "aa b", "aa c",
    ]);
    let isolated_grammar = r#"
        start start;
        ignore WS;
        pragma glrmask {
            lexer group ws = WS;
            lexer group a = A;
            lexer group b = B;
            lexer group c = C;
        }
        t WS = " "+;
        t A = "a"+;
        t B = "b";
        t C = "c";
        nt start = A B | A C | B A | C A;
    "#;
    let monolithic_grammar = r#"
        start start;
        ignore WS;
        pragma glrmask {
            lexer group all = WS, A, B, C;
        }
        t WS = " "+;
        t A = "a"+;
        t B = "b";
        t C = "c";
        nt start = A B | A C | B A | C A;
    "#;
    let isolated = Constraint::compile(glrmask::Grammar::glrm(isolated_grammar), &vocab).unwrap();
    let monolithic = Constraint::compile(glrmask::Grammar::glrm(monolithic_grammar), &vocab).unwrap();

    let mut frontier = vec![(isolated.start(), monolithic.start(), Vec::<u32>::new())];
    for depth in 0..=4 {
        let mut next = Vec::new();
        for (isolated_state, monolithic_state, path) in frontier {
            assert_eq!(
                isolated_state.mask(),
                monolithic_state.mask(),
                "mask differed after token path {path:?}",
            );
            assert_eq!(
                isolated_state.is_accepting(),
                monolithic_state.is_accepting(),
                "completion differed after token path {path:?}",
            );
            if depth == 4 {
                continue;
            }
            for token in allowed(&isolated_state.mask()) {
                let token = token as u32;
                let mut next_isolated = isolated_state.clone();
                let mut next_monolithic = monolithic_state.clone();
                let isolated_result = next_isolated.commit_token(token).unwrap();
                let monolithic_result = next_monolithic.commit_token(token).unwrap();
                assert_eq!(
                    isolated_result,
                    monolithic_result,
                    "commit result differed for token {token} after path {path:?}",
                );
                if isolated_result {
                    let mut next_path = path.clone();
                    next_path.push(token);
                    next.push((next_isolated, next_monolithic, next_path));
                }
            }
        }
        frontier = next;
    }

    let loaded = Constraint::load(isolated.save(), &vocab).unwrap();
    assert_eq!(loaded.start().mask(), isolated.start().mask());
}

fn assert_partitioned_runtime_matches_dynamic(
    grammar: &str,
    vocab: &Vocab,
    max_depth: usize,
) {
    let partitioned = Constraint::compile(glrmask::Grammar::glrm(grammar), vocab).unwrap();
    let dynamic = DynamicConstraint::compile(glrmask::Grammar::glrm(grammar), vocab).unwrap();

    let mut frontier = vec![(partitioned.start(), Vec::<u32>::new())];
    for depth in 0..=max_depth {
        let mut next = Vec::new();
        for (partitioned_state, path) in frontier {
            let mut dynamic_state = dynamic.start();
            for &token in &path {
                assert!(dynamic_state.commit_token(token).unwrap());
            }
            assert_eq!(
                partitioned_state.mask(),
                dynamic_state.mask(),
                "partitioned parser-DWA mask differed from DynamicConstraint after token path {path:?}\ngrammar:\n{grammar}",
            );
            if depth == max_depth {
                continue;
            }

            let mask = partitioned_state.mask();
            for (token, _) in vocab.iter() {
                let word = token as usize / 32;
                let bit = token % 32;
                let expected_allowed = mask
                    .get(word)
                    .is_some_and(|mask_word| mask_word & (1u32 << bit) != 0);
                let mut next_partitioned = partitioned_state.clone();
                let partitioned_result = next_partitioned.commit_token(token).unwrap();
                let mut next_dynamic = dynamic.start();
                for &token in &path {
                    assert!(next_dynamic.commit_token(token).unwrap());
                }
                let dynamic_result = next_dynamic.commit_token(token).unwrap();
                assert_eq!(
                    partitioned_result,
                    expected_allowed,
                    "commit result disagreed with mask for token {token} after path {path:?}\ngrammar:\n{grammar}",
                );
                assert_eq!(
                    dynamic_result,
                    expected_allowed,
                    "DynamicConstraint commit result disagreed with mask for token {token} after path {path:?}\ngrammar:\n{grammar}",
                );
                if expected_allowed {
                    let mut next_path = path.clone();
                    next_path.push(token);
                    next.push((next_partitioned, next_path));
                }
            }
        }
        frontier = next;
    }
}

#[test]
#[ignore = "slow (~16s); run with --ignored"]
fn partitioned_runtime_matches_dynamic_across_lexer_shapes() {
    let vocab = vocab(&[
        "a", "b", "c", "aa", "bb", "cc", "ab", "ac", "ba", "bc", "abc",
        "aab", "abb", "acc", " ", "  ", " a", "a ", " a ", "ab c",
    ]);
    let cases: &[&str] = &[
            r#"
                start start;
                ignore WS;
                pragma glrmask {
                    lexer group ws = WS;
                    lexer group a = A;
                    lexer group b = B;
                    lexer group c = C;
                }
                t WS = " "+;
                t A = "a"+;
                t B = "b";
                t C = "c";
                nt item = A | B | C;
                nt start = item item? item?;
            "#,
            r#"
                start start;
                pragma glrmask {
                    lexer group a = A;
                    lexer group b = B;
                    lexer group c = C;
                }
                t A = "a"*;
                t B = "ab" | "b";
                t C = "c"+;
                nt item = A | B | C;
                nt start = item item?;
            "#,
            r#"
                start start;
                pragma glrmask {
                    lexer group a = A;
                    lexer group b = B;
                    lexer group c = C;
                }
                t A = "a" | "ab";
                t B = "ab" | "b" | "ba";
                t C = "abc" | "bc" | "c";
                nt item = A | B | C;
                nt start = item item? item?;
            "#,
            r#"
                start start;
                pragma glrmask {
                    lexer group a = A;
                    lexer group b = B;
                    lexer group c = C;
                }
                t A = b/[abc]/ - "b";
                t B = b/[ab]/ & b/[bc]/;
                t C = "b" | "bc";
                nt item = A | B | C;
                nt start = item item? item?;
            "#,
            r#"
                start start;
                ignore WS;
                pragma glrmask {
                    lexer group ws = WS;
                    lexer group a = A;
                    lexer group b = B;
                    lexer group c = C;
                }
                t WS = " "+;
                t A = /a(?:b|c)*/;
                t B = /b+/;
                t C = /c+/;
                nt item = A | B | C;
                nt start = item item?;
            "#,
    ];

    for &grammar in cases {
        assert_partitioned_runtime_matches_dynamic(grammar, &vocab, 3);
    }
}

#[test]
fn residual_terminal_continuation_survives_across_vocab_tokens() {
    let vocab = vocab(&["a", "b", "c", "ab", "ba", "bc", "abc"]);
    let grammar = r#"
        start start;
        t A = "a";
        t B = "b" | "ba";
        nt item = A | B;
        nt start = item item? item?;
    "#;
    let constraint = Constraint::compile(glrmask::Grammar::glrm(grammar), &vocab).unwrap();
    let mut state = constraint.start();

    assert!(state.commit_token(1).unwrap()); // "b"
    assert!(state.commit_token(3).unwrap()); // "ab"; bytes "bab" = B("ba") B("b")

    let mask = state.mask();
    assert!(
        mask[3 / 32] & (1u32 << 3) != 0,
        "next token ab must be admitted: babab = B(ba) B(ba) B(b)"
    );
}

#[test]
fn monolithic_runtime_matches_dynamic_for_ignore_and_repeated_terminals() {
    let vocab = vocab(&[
        "a", "b", "c", "aa", "bb", "cc", "ab", "ac", "ba", "bc", "abc",
        "aab", "abb", "acc", " ", "  ", " a", "a ", " a ", "ab c",
    ]);
    let grammar = r#"
        start start;
        ignore WS;
        t WS = " "+;
        t A = "a"+;
        t B = "b";
        t C = "c";
        nt item = A | B | C;
        nt start = item item? item?;
    "#;
    assert_partitioned_runtime_matches_dynamic(grammar, &vocab, 3);
}

#[test]
#[ignore = "slow (~14s); run with --ignored"]
fn monolithic_runtime_matches_dynamic_for_overlapping_residual_terminals() {
    let vocab = vocab(&[
        "a", "b", "c", "aa", "bb", "cc", "ab", "ac", "ba", "bc", "abc",
        "aab", "abb", "acc", " ", "  ", " a", "a ", " a ", "ab c",
    ]);
    let grammar = r#"
        start start;
        t A = "a" | "ab";
        t B = "ab" | "b" | "ba";
        t C = "abc" | "bc" | "c";
        nt item = A | B | C;
        nt start = item item? item?;
    "#;
    assert_partitioned_runtime_matches_dynamic(grammar, &vocab, 4);
}

#[test]
fn partitioned_repeat_continuation_survives_ignore_prefixed_token() {
    let vocab = vocab(&[
        "a", "b", "c", "aa", "bb", "cc", "ab", "ac", "ba", "bc", "abc",
        "aab", "abb", "acc", " ", "  ", " a", "a ", " a ", "ab c",
    ]);
    let grammar = r#"
        start start;
        ignore WS;
        pragma glrmask {
            lexer group ws = WS;
            lexer group a = A;
            lexer group b = B;
            lexer group c = C;
        }
        t WS = " "+;
        t A = "a"+;
        t B = "b";
        t C = "c";
        nt item = A | B | C;
        nt start = item item? item?;
    "#;
    let monolithic_grammar = r#"
        start start;
        ignore WS;
        pragma glrmask {
            lexer group all = WS, A, B, C;
        }
        t WS = " "+;
        t A = "a"+;
        t B = "b";
        t C = "c";
        nt item = A | B | C;
        nt start = item item? item?;
    "#;
    let partitioned = Constraint::compile(glrmask::Grammar::glrm(grammar), &vocab).unwrap();
    let dynamic = DynamicConstraint::compile(glrmask::Grammar::glrm(grammar), &vocab).unwrap();
    let monolithic = Constraint::compile(glrmask::Grammar::glrm(monolithic_grammar), &vocab).unwrap();
    let mut partitioned_state = partitioned.start();
    let mut dynamic_state = dynamic.start();
    let mut monolithic_state = monolithic.start();

    for token in [0, 6, 16] {
        assert!(partitioned_state.commit_token(token).unwrap());
        assert!(dynamic_state.commit_token(token).unwrap());
        assert!(monolithic_state.commit_token(token).unwrap());
    }

    assert_eq!(partitioned_state.mask(), monolithic_state.mask());
    assert_allowed(&partitioned_state, &[0, 3, 14, 15, 17]);
    assert_eq!(partitioned_state.mask(), dynamic_state.mask());
}

#[test]
fn nullable_terminal_root_loop_is_preserved_by_isolated_partitions() {
    let vocab = vocab(&["a", "aa", "b", "ab", "aab"]);
    let isolated = Constraint::compile(glrmask::Grammar::glrm(r#"
            start start;
            pragma glrmask {
                lexer group a = A;
                lexer group b = B;
            }
            t A = "a"*;
            t B = "b";
            nt start = A B;
        "#), &vocab)
    .unwrap();
    let monolithic = Constraint::compile(glrmask::Grammar::glrm(r#"
            start start;
            pragma glrmask {
                lexer group all = A, B;
            }
            t A = "a"*;
            t B = "b";
            nt start = A B;
        "#), &vocab)
    .unwrap();

    assert_eq!(isolated.start().mask(), monolithic.start().mask());
    for token_path in [&[2][..], &[3], &[4], &[0, 2], &[1, 2]] {
        let mut isolated_state = isolated.start();
        let mut monolithic_state = monolithic.start();
        for &token in token_path {
            assert!(isolated_state.commit_token(token).unwrap());
            assert!(monolithic_state.commit_token(token).unwrap());
            assert_eq!(isolated_state.mask(), monolithic_state.mask());
            assert_eq!(isolated_state.is_accepting(), monolithic_state.is_accepting());
        }
        assert!(isolated_state.is_accepting(), "path {token_path:?} did not finish");
    }
}

#[test]
fn plan_style_mask_buffer_matches_mask() {
    let constraint = ebnf(&["a", "b"], r#"start ::= "a" "b""#);
    let mut state = constraint.start();
    let mut buffer = vec![0; constraint.mask_bit_len().div_ceil(32)];

    state.fill_mask(&mut buffer);
    assert_eq!(buffer, state.mask());
    assert_allowed(&state, &[0]);

    assert!(state.commit_token(0).unwrap());
    state.fill_mask(&mut buffer);
    assert_eq!(buffer, state.mask());
    assert_allowed(&state, &[1]);
}

#[test]
fn direct_glrm_ordered_suffix_model_has_single_stack_path_after_prepass() {
    let grammar = r#"
        start start;
        nt f0 = "a";
        nt f1 = "b";
        nt f2 = "c";
        nt f3 = "d";
        nt f4 = "e";
        nt f5 = "f";
        nt f6 = "g";
        nt f7 = "h";
        nt f8 = "i";
        nt v0 = f0 "," f1 ("," f2)? "," f3 "," f4 "," f5 "," f6 ("," f7)? ("," f8)?;
        nt v1 = f0 "," f1 ("," f2)? "," f3 "," f4 "," f5 ("," f6)? "," f7 ("," f8)?;
        nt v2 = f0 "," f1 ("," f2)? "," f3 "," f4 "," f5 ("," f6)? ("," f7)? "," f8;
        nt start = v0 | v1 | v2;
    "#;

    let constraint = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::glrm(grammar), &bytes_vocab()).unwrap()
    });
    let (max_paths, max_stacks) = max_paths_and_stacks(&constraint, "a,b,c,d,e,f,g,h");
    // The default epsilon-free prepass folds the duplicated ordered suffix
    // variants into one parser stack path.
    assert_eq!((max_paths, max_stacks), (1, 1));
}


#[test]
fn json_schema_kubernetes_container_ports_prefix_has_single_stack_path() {
    // Minimized from Kubernetes kb_996: this keeps the same two-stack
    // ordered-object/additional-property split shape at an open exact key.
    // The empty property names are intentional minimization artifacts; the
    // required shape is one array property with an item schema ending in
    // open key `g`, plus a later sibling array whose item schema shares the
    // prefix but lacks `g`.
    const K8S_ORDERED_PORTS_SCHEMA_FRAGMENT: &str = r####"
    {
      "properties": {
        "a": {"items": {"properties": {"x": {"type": "string"}, "y": {"type": "string"}, "z": {"type": "string"}}}},
        "b": {"items": {"properties": {"x": {"type": "string"}, "y": {"type": "string"}}}}
      },
      "additionalProperties": false
    }"####;
    const K8S_ORDERED_PORTS_PREFIX: &[u8] = br####"{"a": [{"x": "", ""####;

    let constraint = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::json_schema(K8S_ORDERED_PORTS_SCHEMA_FRAGMENT), &bytes_vocab()).unwrap()
    });
    let mut state = constraint.start();
    assert!(state.commit_bytes(K8S_ORDERED_PORTS_PREFIX).unwrap());

    let stacks = state.debug_parser_stacks();
    let mut stack_values = stacks
        .iter()
        .flat_map(|(_, parser_stacks)| parser_stacks.iter())
        .map(|(stack, _)| stack.clone())
        .collect::<Vec<_>>();
    stack_values.sort_unstable();
    stack_values.dedup();
    assert_eq!(stack_values.len(), 1, "{stacks:?}");

    // The old regression shape kept two equivalent stack suffixes here.
    // Partitioned lexers may retain several lexer residuals, but they must all
    // carry the same parser stack rather than reintroducing parser ambiguity.
}

#[test]
fn direct_glrm_minimized_lowered_schema_has_two_stack_split() {
    let grammar = r#"start s;nt k="a""b"*;nt i=k"b"?;nt s="d"i;"#;
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::glrm(grammar), &bytes_vocab()).unwrap()
    });

    let mut state = constraint.start();
    for &byte in b"dab" {
        assert!(state.commit_bytes(&[byte]).unwrap());
    }
    let stacks = state.debug_parser_stacks();
    let path_count = state.parser_path_count(10);

    assert_eq!(path_count, 2, "{stacks:?}");
    assert_eq!(stacks.len(), 1, "{stacks:?}");
    assert_eq!(stack_count(&state), 2, "{stacks:?}");

    // This is the minimized GLRM lowering of the JSON-schema split above.
    // `k` models the ordered known-property continuation, while `i` adds the
    // following tail continuation. Both nonterminals are load-bearing for the
    // schema-shaped suffix lengths.
    let stack_values = stacks
        .iter()
        .flat_map(|(_, stacks)| stacks.iter().map(|(stack, _)| stack.clone()))
        .collect::<Vec<_>>();
    assert_eq!(stack_values.len(), 2, "{stacks:?}");
    assert_eq!(stack_values[0][..2], stack_values[1][..2], "{stacks:?}");
    let mut suffix_lengths = [stack_values[0].len() - 2, stack_values[1].len() - 2];
    suffix_lengths.sort_unstable();
    assert_eq!(suffix_lengths, [1, 2], "{stacks:?}");
}

#[test]
fn direct_glrm_minimized_lowered_schema_collapses_when_tail_token_differs() {
    let grammar = r#"start s;nt k="a""b"*;nt i=k"c"?;nt s="d"i;"#;
    let constraint = with_stable_ti_env(|| {
        Constraint::compile(glrmask::Grammar::glrm(grammar), &bytes_vocab()).unwrap()
    });

    let mut state = constraint.start();
    for &byte in b"dab" {
        assert!(state.commit_bytes(&[byte]).unwrap());
    }
    let stacks = state.debug_parser_stacks();

    // This differs from the split test by one literal: the tail continuation is
    // `"c"?` instead of `"b"?`. The consumed `b` can only be part of `k`'s
    // `"b"*`, so the parser has no competing "known-list vs tail" continuation.
    assert_eq!(state.parser_path_count(10), 1, "{stacks:?}");
    assert_eq!(stacks.len(), 1, "{stacks:?}");
    assert_eq!(stack_count(&state), 1, "{stacks:?}");
}


#[test]
fn terminal_interchangeability_minimal_two_byte_counterexample_matches_baseline() {
    let _lock = TI_ENV_LOCK.write().unwrap();
    let _force_l2p = EnvVarGuard::set("GLRMASK_FORCE_ALL_L2P", "1");
    let _disable_vocab_split = EnvVarGuard::set("GLRMASK_SPLIT_L2P_VOCAB", "0");
    let _disable_feature = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "1");
    let _disable_validation = EnvVarGuard::unset("GLRMASK_VALIDATE_L2P_TERMINAL_INTERCHANGEABILITY");

    // Minimal counterexample to label-only post-DWA reconstruction. A and B
    // share a restricted-DFA interchange map, but B's continuation after A
    // must come from a transported whole-DWA initial copy, not an A-edge clone.
    let entries = ["aa"];
    let grammar = r#"
        start: A B
        A: /a(aaaa)*/
        B: /aaa(aaaa)*/
    "#;
    let baseline = lark_unlocked(&entries, grammar);

    drop(_disable_feature);
    drop(_disable_validation);
    let _enable_feature = EnvVarGuard::unset("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
    let _assert_equal = EnvVarGuard::set(
        "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
        "1",
    );
    let expanded = lark_unlocked(&entries, grammar);

    let observe = |constraint: &Constraint, sequence: &[u32]| {
        let mut state = constraint.start();
        for &token in sequence {
            if !state.commit_token(token).unwrap() {
                return None;
            }
        }
        Some((state.is_accepting(), allowed(&state.mask())))
    };
    for first in 0..entries.len() as u32 {
        for second in 0..entries.len() as u32 {
            for sequence in [Vec::new(), vec![first], vec![first, second]] {
                assert_eq!(
                    observe(&baseline, &sequence),
                    observe(&expanded, &sequence),
                    "terminal interchangeability changed token prefix {sequence:?}",
                );
            }
        }
    }

    for prefix_len in 0..=12usize {
        let prefix = vec![b'a'; prefix_len];
        let observe_bytes = |constraint: &Constraint| {
            let mut state = constraint.start();
            if !state.commit_bytes(&prefix).unwrap() {
                return None;
            }
            Some((state.is_accepting(), allowed(&state.mask())))
        };
        assert_eq!(
            observe_bytes(&baseline),
            observe_bytes(&expanded),
            "terminal interchangeability changed byte prefill {prefix:?}",
        );
    }
}

#[test]
fn strict_terminal_interchangeability_reference_matches_baseline_l2p_artifact() {
    let _lock = TI_ENV_LOCK.write().unwrap();
    let _force_l2p = EnvVarGuard::set("GLRMASK_FORCE_ALL_L2P", "1");
    let _disable_vocab_split = EnvVarGuard::set("GLRMASK_SPLIT_L2P_VOCAB", "0");
    let _disable_feature = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "1");
    let _disable_validation = EnvVarGuard::unset("GLRMASK_VALIDATE_L2P_TERMINAL_INTERCHANGEABILITY");

    // Advancing through the `a` cycle exchanges the two terminal residuals.
    // The enabled build also performs its own local terminal-DWA/id-map
    // comparison against this baseline before returning.
    let entries = [
        "a", "aa", "aaa", "aaaa", "aaaaa", "aaaaaa", "aaaaaaa", "aaaaaaaa", "x",
    ];
    let grammar = r#"
        start: choice choice
        choice: A | B
        A: /a(?:aaaa)*/
        B: /aaa(?:aaaa)*/
    "#;
    let baseline = lark_unlocked(&entries, grammar);

    drop(_disable_feature);
    drop(_disable_validation);
    let _enable_feature = EnvVarGuard::unset("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
    let _assert_equal = EnvVarGuard::set(
        "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
        "1",
    );
    let expanded = lark_unlocked(&entries, grammar);

    let observe = |constraint: &Constraint, sequence: &[u32]| {
        let mut state = constraint.start();
        for &token in sequence {
            if !state.commit_token(token).unwrap() {
                return None;
            }
        }
        Some((state.is_accepting(), allowed(&state.mask())))
    };
    for first in 0..entries.len() as u32 {
        for second in 0..entries.len() as u32 {
            for sequence in [Vec::new(), vec![first], vec![first, second]] {
                assert_eq!(
                    observe(&baseline, &sequence),
                    observe(&expanded, &sequence),
                    "strict terminal interchangeability changed token prefix {sequence:?}",
                );
            }
        }
    }

    for prefix_len in 0..=12usize {
        let prefix = vec![b'a'; prefix_len];
        let observe_bytes = |constraint: &Constraint| {
            let mut state = constraint.start();
            if !state.commit_bytes(&prefix).unwrap() {
                return None;
            }
            Some((state.is_accepting(), allowed(&state.mask())))
        };
        assert_eq!(
            observe_bytes(&baseline),
            observe_bytes(&expanded),
            "strict terminal interchangeability changed byte prefill {prefix:?}",
        );
    }
}

#[test]
fn strict_terminal_interchangeability_reference_validates_one_terminal_position() {
    let _lock = TI_ENV_LOCK.write().unwrap();
    let _force_l2p = EnvVarGuard::set("GLRMASK_FORCE_ALL_L2P", "1");
    let _disable_vocab_split = EnvVarGuard::set("GLRMASK_SPLIT_L2P_VOCAB", "0");
    let _feature = EnvVarGuard::unset("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
    let _assert_equal = EnvVarGuard::set(
        "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
        "1",
    );
    let entries = ["a", "aa", "aaa", "aaaa", "aaaaa", "aaaaaa", "x"];
    let grammar = r#"
        start: A | B
        A: /a(?:aaaa)*/
        B: /aaa(?:aaaa)*/
    "#;
    let _ = lark_unlocked(&entries, grammar);
}

#[test]
fn transported_terminal_interchangeability_with_ignore_equals_baseline_artifact() {
    let _lock = TI_ENV_LOCK.write().unwrap();
    let _force_l2p = EnvVarGuard::set("GLRMASK_FORCE_ALL_L2P", "1");
    let _disable_vocab_split = EnvVarGuard::set("GLRMASK_SPLIT_L2P_VOCAB", "0");
    let _feature = EnvVarGuard::unset("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
    let _assert_equal = EnvVarGuard::set(
        "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
        "1",
    );

    let entries = [
        "a", "aa", "aaa", "aaaa", " ", "a ", " aaa", "aaaa ", "x",
    ];
    let grammar = r#"
        start: choice choice
        choice: A | B
        A: /a(?:aaaa)*/
        B: /aaa(?:aaaa)*/
        WS: / +/
        %ignore WS
    "#;
    let _ = lark_unlocked(&entries, grammar);
}

#[test]
fn three_member_terminal_interchangeability_equals_baseline_artifact() {
    let _lock = TI_ENV_LOCK.write().unwrap();
    let _force_l2p = EnvVarGuard::set("GLRMASK_FORCE_ALL_L2P", "1");
    let _disable_vocab_split = EnvVarGuard::set("GLRMASK_SPLIT_L2P_VOCAB", "0");
    let _feature = EnvVarGuard::unset("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
    let _assert_equal = EnvVarGuard::set(
        "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
        "1",
    );

    let entries = ["x", "xx", "xxx", "xxxx", "a"];
    let grammar = r#"
        start: item item item
        item: A | B | C
        A: "x"
        B: "x"
        C: "x"
    "#;
    let _ = lark_unlocked(&entries, grammar);
}

#[test]
fn independent_terminal_interchangeability_classes_equal_baseline_artifact() {
    let _lock = TI_ENV_LOCK.write().unwrap();
    let _force_l2p = EnvVarGuard::set("GLRMASK_FORCE_ALL_L2P", "1");
    let _disable_vocab_split = EnvVarGuard::set("GLRMASK_SPLIT_L2P_VOCAB", "0");
    let _feature = EnvVarGuard::unset("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
    let _assert_equal = EnvVarGuard::set(
        "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
        "1",
    );

    let entries = ["x", "y", "xx", "xy", "yx", "yy", "xxy", "yxx", "z"];
    let grammar = r#"
        start: item item item
        item: A | B | C | D
        A: "x"
        B: "x"
        C: "y"
        D: "y"
    "#;
    let _ = lark_unlocked(&entries, grammar);
}

#[path = "forcing_semantics.rs"]
mod forcing_semantics;

#[path = "forcing_semantics_oracle.rs"]
mod forcing_semantics_oracle;

#[path = "historical_public_nonstall_regressions.rs"]
mod historical_public_nonstall_regressions;

#[test]
fn every_failed_commit_returns_err_and_kills_the_state() {
    let constraint = ebnf(&["a", "b"], r#"start ::= "a" "b""#);
    let dead = |state: &ConstraintState| {
        assert!(state.mask().iter().all(|word| *word == 0), "dead state must have an empty mask");
        assert!(!state.is_accepting(), "dead state must not be accepting");
    };
    // Unknown ID.
    let mut state = constraint.start();
    assert!(!state.commit_token(99).unwrap());
    dead(&state);
    assert!(!state.commit_token(0).unwrap());
    // Forbidden ID.
    let mut state = constraint.start();
    assert!(!state.commit_token(1).unwrap());
    dead(&state);
    assert!(!state.commit_token(0).unwrap());
    // Bytes with no viable continuation.
    let mut state = constraint.start();
    assert!(!state.commit_bytes(b"z").unwrap());
    dead(&state);
    assert!(!state.commit_bytes(b"a").unwrap());
    // Rejection after acceptance leaves the state dead.
    let mut state = constraint.start();
    assert!(state.commit_token(0).unwrap());
    assert!(state.commit_token(1).unwrap());
    assert!(!state.commit_token(0).unwrap());
    dead(&state);
}

#[test]
fn commit_tokens_individually_and_post_end_commits_error() {
    let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec())]).unwrap();
    let constraint = module_expr(glrmask::Expr::sequence([
        glrmask::Expr::from(glrmask::Grammar::ebnf(r#"start ::= "a" "b""#)),
        glrmask::Expr::from(glrmask::TokenSet::new([7])),
    ]))
    .unwrap()
    .compile(&vocab)
    .unwrap();
    let mut state = constraint.start();
    for id in [0, 1, 7] { assert!(state.commit_token(id).unwrap()); }
    assert!(state.is_accepting());
    // After an end token every commit errors and the state is dead.
    assert!(!state.commit_token(0).unwrap());
    assert!(state.mask().iter().all(|word| *word == 0));
    assert!(!state.is_accepting());
    // A disallowed end token is an error too.
    let mut early = constraint.start();
    assert!(!early.commit_token(7).unwrap());
    assert!(!early.is_accepting());
    assert!(!early.commit_token(0).unwrap());
}

#[test]
fn constraint_artifacts_require_the_exact_vocabulary() {
    let vocab = vocab(&["a", "b"]);
    let constraint = ebnf(&["a", "b"], r#"start ::= "a" "b""#);
    let bytes = constraint.save();
    let loaded = Constraint::load(bytes.clone(), &vocab).unwrap();
    assert_eq!(loaded.start().mask(), constraint.start().mask());
    // Same size, different mapping.
    let wrong = Vocab::new(vec![(0, b"a".to_vec()), (1, b"c".to_vec())]).unwrap();
    assert!(Constraint::load(bytes, &wrong).is_err());
}

#[test]
fn module_retained_work_is_checked_against_the_compile_vocabulary() {
    let vocab = vocab(&["a", "b"]);
    let mut module = glrmask::Module::new(&glrmask::Grammar::ebnf(r#"start ::= "a" "b""#));
    module = module.precompile(&vocab).unwrap();
    let loaded = glrmask::Module::load(&module.save(), Some(&vocab)).unwrap();
    assert_eq!(
        loaded.compile(&vocab).unwrap().start().mask(),
        module.compile(&vocab).unwrap().start().mask(),
    );
    let wrong = Vocab::new(vec![(0, b"a".to_vec()), (1, b"c".to_vec())]).unwrap();
    assert!(loaded.compile(&wrong).is_err());
}

#[test]
fn rejection_preserves_original_clone() {
    let vocab = Vocab::new([(0, b"a".to_vec()), (1, b"b".to_vec())]).unwrap();
    let constraint = glrmask::Grammar::from_lark("start: \"a\" \"a\" \"a\" \"a\" \"a\"").unwrap().compile(&vocab).unwrap();
    let original = constraint.start();
    let mut copy = original.clone();
    assert!(copy.commit_token(0).unwrap());
    assert!(copy.commit_token(0).unwrap());
    assert!(!copy.commit_token(1).unwrap());
    assert!(copy.is_terminated());
    assert!(!original.is_terminated());
    assert!(!original.is_accepting());
}

fn module_expr(value: impl Into<glrmask::Expr>) -> glrmask::Result<glrmask::Module> {
    let grammar = glrmask::Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE")?;
    let mut module = glrmask::Module::new(&grammar);
    module = module.bind("VALUE", value)?;
    Ok(module)
}
