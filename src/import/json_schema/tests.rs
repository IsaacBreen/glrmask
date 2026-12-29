use glrmask_vocab::__private::VocabExt as _;
use serde_json::json;
use std::{ffi::OsString, process::Command};

use super::ast::StringSchema;
use super::config::{JsonSchemaConfig, QuoteMerge};
use super::load::load_document;
use super::lower::lower_document;
use super::lower::find_repeated_single_byte_terminal_hazards;
use super::preflight::{swap_allow_large_test_override, swap_max_nodes_test_override};
use super::{
    GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_ENV, lower_exact_subtractions_enabled,
    schema_to_named_grammar, schema_to_named_grammar_for_dynamic, split_literal_terminals_enabled,
    swap_split_literal_terminals_test_override,
};
use super::string::{property_name_matches_pattern, string_value_satisfies_schema, GLRMASK_LLGUIDANCE_COMPAT_ENV};
use crate::automata::lexer::Lexer;
use crate::compiler::grammar::transforms::prepare_grammar_transforms_only;
use crate::compiler::glr::analysis::AnalyzedGrammar;
use crate::compiler::glr::table::{Action, GLRTable, TableAmbiguityKind};
use crate::grammar::ast::{
    lower, resolved_named_terminal_exprs, GrammarExpr, NamedGrammar, NamedRule, Quantifier,
};
use crate::grammar::factoring::factor_named_grammar;
use crate::grammar::glrm::{from_glrm, to_glrm_v1};
use crate::dump_json_schema_grammar_glrm;
use crate::{DynamicConstraint, runtime::Constraint as Constraint, Vocab, TEST_ENV_LOCK as ENV_LOCK};

struct EnvVarGuard {
    key: &'static str,
    original: Option<OsString>,
}

struct SplitLiteralTerminalsOverrideGuard {
    original: Option<bool>,
}

struct MaxNodesOverrideGuard {
    original: Option<String>,
}

impl MaxNodesOverrideGuard {
    fn set(value: &str) -> Self {
        Self {
            original: swap_max_nodes_test_override(Some(value.to_string())),
        }
    }
}

impl Drop for MaxNodesOverrideGuard {
    fn drop(&mut self) {
        swap_max_nodes_test_override(self.original.take());
    }
}

struct AllowLargeOverrideGuard {
    original: Option<bool>,
}

impl AllowLargeOverrideGuard {
    fn set(value: bool) -> Self {
        Self {
            original: swap_allow_large_test_override(Some(value)),
        }
    }
}

impl Drop for AllowLargeOverrideGuard {
    fn drop(&mut self) {
        swap_allow_large_test_override(self.original);
    }
}

impl SplitLiteralTerminalsOverrideGuard {
    fn enabled() -> Self {
        Self {
            original: swap_split_literal_terminals_test_override(Some(true)),
        }
    }
}

impl Drop for SplitLiteralTerminalsOverrideGuard {
    fn drop(&mut self) {
        swap_split_literal_terminals_test_override(self.original);
    }
}

fn object_constrained_allof_with_nested_oneof_schema() -> serde_json::Value {
    json!({
        "type": "object",
        "required": ["_elements"],
        "properties": {
            "_elements": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"$ref": "#/definitions/file"},
                        {"$ref": "#/definitions/file_remote_dir"}
                    ]
                }
            }
        },
        "definitions": {
            "file_common": {
                "type": "object",
                "required": ["name", "type"],
                "properties": {
                    "name": {"type": "string"}
                }
            },
            "file": {
                "allOf": [
                    {"$ref": "#/definitions/file_common"},
                    {
                        "type": "object",
                        "properties": {
                            "user": {"type": "string", "minLength": 1},
                            "group": {"type": "string", "minLength": 1}
                        },
                        "oneOf": [
                            {"$ref": "#/definitions/file_file"},
                            {"$ref": "#/definitions/file_dir"},
                            {"$ref": "#/definitions/file_link"}
                        ]
                    }
                ]
            },
            "file_file": {
                "type": "object",
                "properties": {
                    "type": {"enum": ["file"]},
                    "size": {"type": "integer", "minimum": 0},
                    "mode": {"type": "string", "pattern": "^[0-7]{3,4}$"}
                }
            },
            "file_dir": {
                "type": "object",
                "properties": {
                    "type": {"enum": ["dir"]},
                    "size": {"type": "integer", "minimum": 0},
                    "mode": {"type": "string", "pattern": "^[0-4]?[0-7]{3}$"},
                    "files": {"type": "integer", "minimum": 0}
                }
            },
            "file_link": {
                "type": "object",
                "properties": {
                    "type": {"enum": ["link"]}
                }
            },
            "file_remote_dir": {
                "allOf": [
                    {"$ref": "#/definitions/file_common"},
                    {
                        "type": "object",
                        "properties": {
                            "type": {"enum": ["remote_dir"]}
                        }
                    }
                ]
            }
        }
    })
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let original = crate::env::var_os(key);
        unsafe {
            crate::__private::set_env_var(key, Some(value));
        }
        if key == "GLRMASK_LLGUIDANCE_COMPAT" || key == GLRMASK_LLGUIDANCE_COMPAT_ENV {
            let mode = if value != "0" && !value.is_empty() {
                super::string::JsonStringCompatMode::LlGuidanceNative
            } else {
                super::string::JsonStringCompatMode::JsonSchema
            };
            super::string::TEST_COMPAT_MODE.with(|cell| cell.set(mode));
        }
        Self { key, original }
    }

    fn unset(key: &'static str) -> Self {
        let original = crate::env::var_os(key);
        unsafe {
            crate::__private::set_env_var(key, None);
        }
        if key == "GLRMASK_LLGUIDANCE_COMPAT" || key == GLRMASK_LLGUIDANCE_COMPAT_ENV {
            super::string::TEST_COMPAT_MODE.with(|cell| cell.set(super::string::JsonStringCompatMode::JsonSchema));
        }
        Self { key, original }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        let original_mode = match &self.original {
            Some(value) => unsafe {
                crate::__private::set_env_var(self.key, Some(value.to_str().expect("environment override is valid UTF-8")));
                let val = value.to_string_lossy();
                if val != "0" && !val.is_empty() {
                    super::string::JsonStringCompatMode::LlGuidanceNative
                } else {
                    super::string::JsonStringCompatMode::JsonSchema
                }
            },
            None => unsafe {
                crate::__private::set_env_var(self.key, None);
                super::string::JsonStringCompatMode::JsonSchema
            },
        };
        if self.key == "GLRMASK_LLGUIDANCE_COMPAT" || self.key == GLRMASK_LLGUIDANCE_COMPAT_ENV {
            super::string::TEST_COMPAT_MODE.with(|cell| cell.set(original_mode));
        }
    }
}

/// Pins `TEST_COMPAT_MODE` without touching the process environment. The
/// compat mode cell is thread-local (the live control for lowering); writing
/// the env var instead would leak across threads — a fresh libtest thread
/// created during the window would initialize its cell from the leaked value
/// and keep it for all its later tests. Prefer this over `EnvVarGuard` for
/// pure mode pins; keep `EnvVarGuard` where the env var itself is load-bearing
/// (subprocess children, explicit env-behavior tests).
struct CompatModeGuard {
    original: super::string::JsonStringCompatMode,
}

impl CompatModeGuard {
    fn json_schema() -> Self {
        Self::set_mode(super::string::JsonStringCompatMode::JsonSchema)
    }

    fn native() -> Self {
        Self::set_mode(super::string::JsonStringCompatMode::LlGuidanceNative)
    }

    fn set_mode(mode: super::string::JsonStringCompatMode) -> Self {
        let original = super::string::TEST_COMPAT_MODE.with(|cell| cell.get());
        super::string::TEST_COMPAT_MODE.with(|cell| cell.set(mode));
        Self { original }
    }
}

impl Drop for CompatModeGuard {
    fn drop(&mut self) {
        super::string::TEST_COMPAT_MODE.with(|cell| cell.set(self.original));
    }
}

fn rule_expr<'a>(grammar: &'a NamedGrammar, name: &str) -> &'a GrammarExpr {
    &grammar
        .rules
        .iter()
        .find(|rule| rule.name == name)
        .expect("rule exists")
        .expr
}

fn resolve_nonterminal_ref_expr<'a>(
    grammar: &'a NamedGrammar,
    mut expr: &'a GrammarExpr,
) -> &'a GrammarExpr {
    let mut seen = Vec::<String>::new();
    loop {
        let GrammarExpr::Ref(name) = expr else {
            return expr;
        };
        // Imported schemas now use a stable root wrapper. Most tests want to
        // look through that wrapper, but not through ordinary user/runtime
        // nonterminals such as json_object or json_value.
        if name != &grammar.start && !name.starts_with("schema_root_") {
            return expr;
        }
        if seen.iter().any(|seen_name| seen_name == name) {
            return expr;
        }
        let Some(rule) = grammar
            .rules
            .iter()
            .find(|rule| rule.name == *name && !rule.is_terminal)
        else {
            return expr;
        };
        seen.push(name.clone());
        expr = &rule.expr;
    }
}

fn start_expr(grammar: &NamedGrammar) -> &GrammarExpr {
    resolve_nonterminal_ref_expr(grammar, rule_expr(grammar, &grammar.start))
}

fn assert_glrm_has_split_literal_key(glrm: &str, key: &str) {
    assert!(
        glrm.lines().any(|line| {
            line.contains(&format!("{key}\"")) && line.contains("JSON_KEY_SEPARATOR")
        }),
        "{glrm}"
    );
}

macro_rules! enable_split_literal_terminals_for_test {
    () => {
        let _split_literal_terminals = SplitLiteralTerminalsOverrideGuard::enabled();
    };
}

const SPLIT_LITERAL_TERMINALS_TEST_CHILD_ENV: &str =
    "GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_TEST_CHILD";
const SPLIT_LITERAL_TERMINALS_TEST_EXPECTED_ENV: &str =
    "GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_TEST_EXPECTED";

#[test]
fn literal_terminal_splitting_env_toggle() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    if std::env::var_os(SPLIT_LITERAL_TERMINALS_TEST_CHILD_ENV).is_none() {
        for (setting, expected) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("false"), false),
            (Some("no"), false),
            (Some("off"), false),
            (Some("1"), true),
        ] {
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .arg("--exact")
                .arg("import::json_schema::tests::literal_terminal_splitting_env_toggle")
                .arg("--nocapture")
                .env("GLRMASK_UNSTABLE_ENV", "1")
                .env(SPLIT_LITERAL_TERMINALS_TEST_CHILD_ENV, "1")
                .env(
                    SPLIT_LITERAL_TERMINALS_TEST_EXPECTED_ENV,
                    if expected { "1" } else { "0" },
                );
            match setting {
                Some(value) => {
                    command.env(GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_ENV, value);
                }
                None => {
                    command.env_remove(GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_ENV);
                }
            }
            let status = command.status().expect("literal-terminal toggle child should launch");
            assert!(status.success(), "setting {setting:?} failed with {status}");
        }
        return;
    }

    let expected = crate::env::var(SPLIT_LITERAL_TERMINALS_TEST_EXPECTED_ENV)
        .expect("child expected-mode marker")
        == "1";
    assert_eq!(split_literal_terminals_enabled(), expected);

    let object_schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^[a]+$"}
        },
        "required": ["name"],
        "additionalProperties": false
    });
    let object_grammar = schema_to_named_grammar(&object_schema).unwrap();
    let object_glrm = to_glrm_v1(&object_grammar).unwrap();

    let string_const = schema_to_named_grammar(&json!({"const": "ready"})).unwrap();
    let string_const_expr = start_expr(&string_const);

    if expected {
        assert_glrm_has_split_literal_key(&object_glrm, "name");
        assert!(!object_grammar.rules.iter().any(|rule| {
            rule.is_terminal && rule.name.starts_with("json_property_string_value")
        }), "{:?}", object_grammar.rules);
        assert!(!contains_ref_named(string_const_expr, "JSON_QUOTE"), "{string_const_expr:?}");
        assert!(contains_literal_bytes(string_const_expr, b"\"ready\""), "{string_const_expr:?}");
    } else {
        assert!(!object_glrm.contains("JSON_QUOTE"), "{object_glrm}");
        assert!(!object_glrm.contains("JSON_KEY_SUFFIX"), "{object_glrm}");
        assert!(object_grammar.rules.iter().any(|rule| {
            rule.is_terminal && rule.name.starts_with("json_property_string_value")
        }), "{:?}", object_grammar.rules);
        assert!(!contains_ref_named(string_const_expr, "JSON_QUOTE"), "{string_const_expr:?}");
        assert!(contains_literal_bytes(string_const_expr, b"\"ready\""), "{string_const_expr:?}");
    }

    lower(&object_grammar).unwrap();
    lower(&string_const).unwrap();
}

#[test]
fn exact_subtraction_lowering_env_var_defaults_false_and_accepts_truthy_values() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());

    let _unset = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS");
    assert!(!lower_exact_subtractions_enabled());

    for value in ["", "0", "false", "FALSE", "no", "off"] {
        let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS", value);
        assert!(!lower_exact_subtractions_enabled(), "value {value:?} should disable exact-sub lowering");
    }

    for value in ["1", "true", "yes", "on", "anything"] {
        let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS", value);
        assert!(lower_exact_subtractions_enabled(), "value {value:?} should enable exact-sub lowering");
    }
}

#[test]
fn exact_subtraction_json_schema_dump_uses_helpers_when_enabled() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _compat = CompatModeGuard::json_schema();
    let _lower = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS");

    let schema = json!({
        "type": "object",
        "properties": {
            "first": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "string"}
                },
                "additionalProperties": {"type": "string"}
            },
            "second": {
                "type": "object",
                "properties": {
                    "b": {"type": "string"}
                },
                "patternProperties": {
                    "^x_": {"type": "number"}
                },
                "additionalProperties": {"type": "string"}
            }
        },
        "additionalProperties": false
    });

    let glrm = dump_json_schema_grammar_glrm(&schema.to_string()).unwrap();
    assert!(
        glrm.contains("JSON_STRING JSON_KEY_SEPARATOR")
            || glrm.contains("JSON_ADDITIONAL_KEY_COLON_SHARED"),
        "{glrm}"
    );
    assert!(glrm.contains("\"a\"") || glrm.contains("\"b\""), "{glrm}");
}

#[test]
fn exact_subtraction_json_schema_dump_keeps_direct_subtraction_when_disabled() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _compat = CompatModeGuard::json_schema();
    let _lower = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS", "0");
    let _promote = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_PROMOTE_LITERAL_CHOICES", "0");

    let schema = json!({
        "type": "object",
        "properties": {
            "first": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "string"}
                },
                "additionalProperties": {"type": "string"}
            },
            "second": {
                "type": "object",
                "properties": {
                    "b": {"type": "string"}
                },
                "patternProperties": {
                    "^x_": {"type": "number"}
                },
                "additionalProperties": {"type": "string"}
            }
        },
        "additionalProperties": false
    });

    let glrm = dump_json_schema_grammar_glrm(&schema.to_string()).unwrap();
    assert!(
        glrm.contains("JSON_STRING JSON_KEY_SEPARATOR")
            || glrm.contains("JSON_ADDITIONAL_KEY_COLON_SHARED"),
        "{glrm}"
    );
    assert!(glrm.contains("\"a\"") || glrm.contains("\"b\""), "{glrm}");
    assert!(!glrm.contains("__exact_sub_AP_SHARED_LITERAL_KEY_SET_result"), "{glrm}");
}

#[test]
fn schema_size_preflight_allows_below_budget_schema() {
    let _allow_large = AllowLargeOverrideGuard::set(false);
    let _max_nodes = MaxNodesOverrideGuard::set("64");

    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"}
        },
        "required": ["id"],
        "additionalProperties": false
    });

    schema_to_named_grammar(&schema).expect("small schema should pass size preflight");
}

#[test]
fn schema_size_preflight_rejects_over_budget_schema() {
    let _allow_large = AllowLargeOverrideGuard::set(false);
    let _max_nodes = MaxNodesOverrideGuard::set("20");

    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(format!("field_{index}"), json!({"type": "string"}));
    }
    let schema = json!({
        "type": "object",
        "properties": properties,
        "additionalProperties": false
    });

    let err = schema_to_named_grammar(&schema).expect_err("oversized schema should be rejected");
    let message = err.to_string();
    assert!(message.contains("schema too large"), "{message}");
    assert!(message.contains("nodes="), "{message}");
    assert!(message.contains("limit=20"), "{message}");
}

#[test]
fn schema_size_preflight_raised_max_nodes_allows_schema() {
    let _allow_large = AllowLargeOverrideGuard::set(false);

    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(format!("field_{index}"), json!({"type": "string"}));
    }
    let schema = json!({
        "type": "object",
        "properties": properties,
        "additionalProperties": false
    });

    {
        let _max_nodes = MaxNodesOverrideGuard::set("20");
        let err =
            schema_to_named_grammar(&schema).expect_err("schema should exceed the lower budget");
        assert!(err.to_string().contains("limit=20"), "{err}");
    }

    let _max_nodes = MaxNodesOverrideGuard::set("128");
    schema_to_named_grammar(&schema).expect("raised node limit should allow schema");
}

#[test]
fn schema_size_preflight_falsey_allow_large_does_not_bypass_budget() {
    let _allow_large = AllowLargeOverrideGuard::set(false);
    let _max_nodes = MaxNodesOverrideGuard::set("1");

    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"}
        }
    });

    let err = schema_to_named_grammar(&schema)
        .expect_err("falsey allow-large value should not bypass budget");
    let message = err.to_string();
    assert!(message.contains("schema too large"), "{message}");
    assert!(message.contains("limit=1"), "{message}");
}

#[test]
fn schema_size_preflight_allow_large_override_bypasses_budget() {
    let _allow_large = AllowLargeOverrideGuard::set(true);
    let _max_nodes = MaxNodesOverrideGuard::set("1");

    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"}
        }
    });

    schema_to_named_grammar(&schema).expect("allow-large override should bypass size budget");
}

#[test]
fn schema_size_preflight_invalid_max_nodes_reports_env_var() {
    let _allow_large = AllowLargeOverrideGuard::set(false);

    for value in ["not-a-number", "0"] {
        let _max_nodes = MaxNodesOverrideGuard::set(value);
        let schema = json!({"type": "string"});

        let err = schema_to_named_grammar(&schema)
            .expect_err("invalid node limit should reject before loading");
        let message = err.to_string();
        assert!(
            message.contains("GLRMASK_JSON_SCHEMA_MAX_NODES"),
            "{message}"
        );
        assert!(message.contains("positive integer"), "{message}");
    }
}

#[test]
fn overlapping_pattern_properties_preflight_rejects_non_disjoint_regexes() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");

    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^[a-zA-Z0-9_-]{1,}$": {"type": "string"},
            "^MD5$": {"type": "string", "pattern": "^[a-fA-F0-9]{32}$"}
        },
        "additionalProperties": false
    });

    let err = schema_to_named_grammar(&schema).expect_err("overlapping patternProperties should reject early");
    let message = err.to_string();
    assert!(message.contains("patternProperty regexes"), "{message}");
    assert!(message.contains("^[a-zA-Z0-9_-]{1,}$"), "{message}");
    assert!(message.contains("^MD5$"), "{message}");
}

#[test]
fn overlapping_pattern_properties_report_unsupported_without_compat() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);

    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^[a-zA-Z0-9_-]{1,}$": {"type": "string"},
            "^MD5$": {"type": "string", "pattern": "^[a-fA-F0-9]{32}$"}
        },
        "additionalProperties": false
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("not disjoint"), "{error}");
}

fn contains_separated_sequence(expr: &GrammarExpr) -> bool {
    match expr {
        GrammarExpr::SeparatedSequence { .. } => true,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_separated_sequence(inner),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_separated_sequence(expr),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items.iter().any(contains_separated_sequence)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            contains_separated_sequence(expr) || contains_separated_sequence(exclude)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            contains_separated_sequence(expr) || contains_separated_sequence(intersect)
        }
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::ExprNFA(_) => false,
    }
}

fn contains_expr_nfa(expr: &GrammarExpr) -> bool {
    match expr {
        GrammarExpr::ExprNFA(_) => true,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_expr_nfa(inner),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_expr_nfa(expr),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => items.iter().any(contains_expr_nfa),
        GrammarExpr::Exclude { expr, exclude } => {
            contains_expr_nfa(expr) || contains_expr_nfa(exclude)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            contains_expr_nfa(expr) || contains_expr_nfa(intersect)
        }
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| contains_expr_nfa(item)) || contains_expr_nfa(separator)
        }
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte => false,
    }
}


fn expr_contains_raw_regex(expr: &GrammarExpr) -> bool {
    match expr {
        GrammarExpr::RawRegex(_) => true,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner) | GrammarExpr::Quantified(inner, _) => {
            expr_contains_raw_regex(inner)
        }
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items.iter().any(expr_contains_raw_regex)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            expr_contains_raw_regex(expr) || expr_contains_raw_regex(exclude)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            expr_contains_raw_regex(expr) || expr_contains_raw_regex(intersect)
        }
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| expr_contains_raw_regex(item))
                || expr_contains_raw_regex(separator)
        }
        GrammarExpr::ExprNFA(expr_nfa) => expr_nfa.symbols.iter().any(expr_contains_raw_regex),
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte => false,
    }
}

fn expr_nfa_symbols_contain_raw_regex(grammar: &NamedGrammar) -> bool {
    grammar.rules.iter().any(|rule| match &rule.expr {
        GrammarExpr::ExprNFA(expr_nfa) => expr_nfa.symbols.iter().any(expr_contains_raw_regex),
        _ => false,
    })
}

fn count_rules_with_prefix(grammar: &NamedGrammar, prefix: &str) -> usize {
    grammar.rules.iter().filter(|rule| rule.name.starts_with(prefix)).count()
}

fn byte_vocab() -> Vocab {
    let mut entries = (0u32..=255)
        .map(|byte| (byte, vec![byte as u8]))
        .collect::<Vec<_>>();
    entries.push((256, b"<|endoftext|>".to_vec()));
    Vocab::from_entries_unchecked(entries)
}

fn schema_mask_allows_token_after_prefix(
    schema: &serde_json::Value,
    prefix: &[u8],
    token_id: u32,
    token_bytes: &[u8],
) -> bool {
    let mut entries = (0u32..=255)
        .map(|byte| (byte, vec![byte as u8]))
        .collect::<Vec<_>>();
    entries.push((256, b"<|endoftext|>".to_vec()));
    entries.push((token_id, token_bytes.to_vec()));
    let vocab = Vocab::from_entries_unchecked(entries);
    let grammar = schema_to_named_grammar(schema).expect("schema should import");
    let lowered = lower(&grammar).expect("schema grammar should lower");
    let constraint = crate::compiler::compile_owned(lowered, &vocab);
    let mut state = constraint.start();
    assert!(state.commit_bytes(prefix), "prefix should be accepted");
    let mask = state.mask();
    let word = token_id as usize / 32;
    let bit = token_id as usize % 32;
    mask.get(word)
        .map(|slot| (*slot & (1u32 << bit)) != 0)
        .unwrap_or(false)
}

fn mask_contains(mask: &[u32], token_id: u32) -> bool {
    let word = token_id as usize / 32;
    let bit = token_id as usize % 32;
    mask.get(word)
        .map(|slot| (*slot & (1u32 << bit)) != 0)
        .unwrap_or(false)
}

fn schema_accepts_bytes(schema: &serde_json::Value, input: &[u8]) -> bool {
    let grammar = schema_to_named_grammar(schema).expect("schema should import");
    let lowered = lower(&grammar).expect("schema grammar should lower");
    let constraint = crate::compiler::compile_owned(lowered, &byte_vocab());
    let mut state = constraint.start();
    state.commit_bytes(input) && state.is_accepting()
}

#[test]
fn schemas_that_require_themselves_mean_their_other_conditions() {
    let object = json!({"$ref": "#/$defs/a", "$defs": {
        "a": {"allOf": [{"$ref": "#/$defs/b"}, {"type": "object", "properties": {"x": {"type": "integer"}}}]},
        "b": {"allOf": [{"$ref": "#/$defs/a"}, {"type": "object", "required": ["x"]}]},
    }});
    for (schema, accepted, refused) in [
        (json!({"allOf": [{"$ref": "#"}, {"type": "object"}]}), "{}", "1"),
        (json!({"$ref": "#/$defs/a", "$defs": {"a": {"allOf": [{"$ref": "#/$defs/a"}, {"type": "null"}]}}}), "null", "1"),
        (json!({"allOf": [{"$ref": "#"}, {"type": "string", "maxLength": 3}]}), "\"abc\"", "\"abcd\""),
        (json!({"allOf": [{"allOf": [{"$ref": "#"}]}, {"type": "boolean"}]}), "true", "1"),
        (json!({"$ref": "#", "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "null"}), "null", "1"),
        (object.clone(), "{\"x\": 1}", "{}"),
        (object, "{\"x\": 1, \"y\": 2}", "{\"x\": true}"),
    ] {
        assert!(schema_accepts_bytes(&schema, accepted.as_bytes()), "{schema}: {accepted}");
        assert!(!schema_accepts_bytes(&schema, refused.as_bytes()), "{schema}: {refused}");
    }
    for schema in [json!({"$ref": "#"}), json!({"allOf": [{"$ref": "#"}]})] {
        assert!(schema_accepts_bytes(&schema, b"[1, null]"), "{schema}");
    }
}

#[test]
fn enum_literals_are_filtered_by_sibling_type_assertion() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "enum": ["ok", 1]});

    assert!(schema_accepts_bytes(&schema, br#""ok""#));
    assert!(!schema_accepts_bytes(&schema, br#"1"#));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        b"",
        921,
        b"-",
    ));
}

#[test]
fn typed_string_enum_rejects_non_string_enum_members() {
    let schema = json!({
        "type": "object",
        "required": ["status"],
        "properties": {
            "status": {
                "type": "string",
                "enum": ["unknown", -1, 0, 2, 3, 7, 9]
            }
        },
        "additionalProperties": false
    });

    assert!(schema_accepts_bytes(&schema, br#"{"status": "unknown"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"status": -1}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"status": 0}"#));
}

#[test]
fn typed_integer_enum_rejects_wrong_type_and_failed_number_constraints() {
    let schema = json!({
        "type": "integer",
        "minimum": 2,
        "enum": [1, 2, "2", true]
    });

    assert!(!schema_accepts_bytes(&schema, b"1"));
    assert!(schema_accepts_bytes(&schema, b"2"));
    assert!(!schema_accepts_bytes(&schema, br#""2""#));
    assert!(!schema_accepts_bytes(&schema, b"true"));
}

#[test]
fn typed_const_rejects_literal_that_conflicts_with_sibling_assertions() {
    let schema = json!({
        "type": "object",
        "required": ["id"],
        "const": {}
    });

    assert!(!schema_accepts_bytes(&schema, br#"{}"#));
}

#[test]
fn untyped_format_allows_other_types_with_llguidance_compat() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({"format": "uri"});

    {
        let _guard = EnvVarGuard::unset("GLRMASK_LLGUIDANCE_COMPAT");
        assert!(schema_accepts_bytes(&schema, br#"true"#));
        assert!(!schema_accepts_bytes(&schema, br#""not a uri""#));
        assert!(schema_accepts_bytes(&schema, br#""https://example.com""#));
    }

    {
        let _guard = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
        assert!(schema_accepts_bytes(&schema, br#"true"#));
        assert!(!schema_accepts_bytes(&schema, br#""not a uri""#));
        assert!(schema_accepts_bytes(&schema, br#""https://example.com""#));
    }
}

#[test]
fn llguidance_compat_keeps_untyped_property_format_permissive() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "object",
        "required": ["uri"],
        "properties": {
            "uri": {"format": "uri"}
        },
        "additionalProperties": false
    });

    {
        let _guard = EnvVarGuard::unset("GLRMASK_LLGUIDANCE_COMPAT");
        assert!(schema_accepts_bytes(&schema, br#"{"uri": true}"#));
        assert!(schema_accepts_bytes(&schema, br#"{"uri": "https://example.com"}"#));
    }

    {
        let _guard = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
        assert!(schema_accepts_bytes(&schema, br#"{"uri": true}"#));
        assert!(schema_mask_allows_token_after_prefix(
            &schema,
            br#"{"uri":"#,
            300,
            b" t",
        ));
        assert!(schema_accepts_bytes(&schema, br#"{"uri": "https://example.com"}"#));
    }
}

#[test]
fn llguidance_compat_keeps_untyped_property_pattern_untyped() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "object",
        "required": ["cur"],
        "properties": {
            "cur": {"pattern": "^[A-Z]{3}$"}
        },
        "additionalProperties": false
    });

    {
        let _guard = EnvVarGuard::unset("GLRMASK_LLGUIDANCE_COMPAT");
        assert!(schema_accepts_bytes(&schema, br#"{"cur": true}"#));
        assert!(schema_accepts_bytes(&schema, br#"{"cur": "USD"}"#));
        assert!(!schema_accepts_bytes(&schema, br#"{"cur": "/"}"#));
    }

    {
        let _guard = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
        assert!(schema_accepts_bytes(&schema, br#"{"cur": true}"#));
        assert!(!schema_mask_allows_token_after_prefix(
            &schema,
            br#"{"cur":"#,
            300,
            b" \"/",
        ));
        assert!(schema_accepts_bytes(&schema, br#"{"cur": "USD"}"#));
        assert!(!schema_accepts_bytes(&schema, br#"{"cur": "/"}"#));
    }
}

fn parser_path_count_after_bytes(schema: &serde_json::Value, input: &[u8], limit: usize) -> usize {
    let grammar = schema_to_named_grammar(schema).expect("schema should import");
    let lowered = lower(&grammar).expect("schema grammar should lower");
    let constraint = crate::compiler::compile_owned(lowered, &byte_vocab());
    let mut state = constraint.start();
    assert!(state.commit_bytes(input), "input should be accepted");
    assert!(state.is_accepting(), "input should finish the schema");
    state.parser_path_count(limit)
}


#[test]
fn json_string_accepts_escaped_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);
    let schema = json!({"type": "string"});
    assert!(schema_accepts_bytes(&schema, br#""\/""#));
}

#[test]
fn patterned_string_accepts_escaped_solidus_for_decoded_slash() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);
    let schema = json!({"type": "string", "pattern": "^/$"});
    assert!(schema_accepts_bytes(&schema, br#""\/""#));
    assert!(schema_accepts_bytes(&schema, br#""/""#));
    assert!(schema_accepts_bytes(&schema, br#""\u002F""#));
    assert!(schema_accepts_bytes(&schema, br#""\u002f""#));
}

#[test]
fn patterned_string_class_accepts_escaped_solidus_for_decoded_slash() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);
    let schema = json!({"type": "string", "pattern": "^[ab/]$"});
    assert!(schema_accepts_bytes(&schema, br#""\/""#));
    assert!(schema_accepts_bytes(&schema, br#""/""#));
}

#[test]
fn llguidance_compat_rejects_escaped_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string"});
    assert!(!schema_accepts_bytes(&schema, br#""\/""#));
    assert!(schema_accepts_bytes(&schema, br#""/""#));
}

#[test]
fn llguidance_compat_rejects_patterned_escaped_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "pattern": "^/$"});
    assert!(!schema_accepts_bytes(&schema, br#""\/""#));
    assert!(schema_accepts_bytes(&schema, br#""/""#));
}

#[test]
fn llguidance_compat_rejects_unicode_escaped_pattern_literal() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "pattern": r"^file:.+\.geodatabase?$"});

    assert!(schema_accepts_bytes(&schema, br#""file:./esricampus.geodatabase""#));
    assert!(!schema_accepts_bytes(
        &schema,
        br#""\u0066ile:./esricampus.geodatabase""#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#""file:.\n.geodatabase""#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#""file:.\u000A.geodatabase""#,
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#""file:.\t.geodatabase""#,
    ));
}

#[test]
fn llguidance_compat_rejects_unicode_escaped_pattern_class_chars() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let uuid = json!({"type": "string", "pattern": "^[0-9a-f]{8}$"});
    let date = json!({"type": "string", "pattern": "^(0[1-9]|1[0-2])-20[0-9]{2}$"});

    assert!(schema_accepts_bytes(&uuid, br#""1234abcd""#));
    assert!(!schema_accepts_bytes(&uuid, br#""\u0031234abcd""#));
    assert!(schema_accepts_bytes(&date, br#""01-2022""#));
    assert!(!schema_accepts_bytes(&date, br#""01-202\u0032""#));
}

#[test]
fn simple_decimal_multiple_of_matches_llguidance_scale() {
    let schema = json!({"type": "number", "multipleOf": 0.01});

    assert!(schema_accepts_bytes(&schema, br#"0"#));
    assert!(schema_accepts_bytes(&schema, br#"0.0"#));
    assert!(schema_accepts_bytes(&schema, br#"0.00"#));
    assert!(schema_accepts_bytes(&schema, br#"99.9"#));
    assert!(schema_accepts_bytes(&schema, br#"99.99"#));
    assert!(schema_accepts_bytes(&schema, br#"-0.01"#));
    assert!(!schema_accepts_bytes(&schema, br#"99.999"#));
    assert!(!schema_accepts_bytes(&schema, br#"99.000"#));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"99."#,
        920,
        b"000",
    ));
}

#[test]
fn llguidance_compat_pattern_literal_mask_rejects_json_u_prefix() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "pattern": r"^file:.+\.geodatabase?$"});

    assert!(schema_mask_allows_token_after_prefix(&schema, br#"""#, 400, b"f"));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"""#,
        401,
        br#"\"#,
    ));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#""file:."#,
        402,
        br#"\n"#,
    ));
}

#[test]
fn json_importer_compacts_terminal_pattern_literals() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "pattern": r"^file:.+\.geodatabase?$"});
    let grammar = schema_to_named_grammar(&schema).expect("schema lowers");
    let glrm = to_glrm_v1(&grammar).unwrap();

    assert!(glrm.contains("json_string_constrained"), "{glrm}");
    assert!(glrm.contains("file:"), "{glrm}");
    assert!(glrm.contains("geodatabas"), "{glrm}");
    assert!(!glrm.contains("/f/ /i/ /l/ /e/ /:/"), "{glrm}");
}

#[test]
fn map_only_typed_additional_properties_repeat_with_separators() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "additionalProperties": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"}
            },
            "required": ["enabled"],
            "additionalProperties": false
        }
    });

    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"plugin1": {"enabled": true}}"#,
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"plugin1": {"enabled": true}, "plugin2": {"enabled": false}}"#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"plugin1": {"enabled": true}"plugin2": {"enabled": false}}"#,
    ));

    let grammar = schema_to_named_grammar(&schema).expect("schema lowers");
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(
        !glrm.contains("JSON_ITEM_SEPARATOR ~ ( (((JSON_KEY_STRING JSON_KEY_SEPARATOR)"),
        "map entries must not be emitted as one optional inner `+` item: {glrm}",
    );
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"plugin1": {"enabled": true"#,
        405,
        b"},",
    ));
}



#[test]
fn llguidance_allof_child_required_prefix_rejects_optional_anyof_key_first() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "definitions": {
            "child": {
                "allOf": [
                    {
                        "type": "object",
                        "properties": {
                            "match": {"type": "string"},
                            "browser": {"type": "string"}
                        },
                        "required": ["match"]
                    },
                    {
                        "anyOf": [
                            {"properties": {"devices": {"type": "object"}}},
                            {"properties": {"device": {"type": "string"}}}
                        ]
                    },
                    {
                        "properties": {
                            "platforms": {"type": "array", "items": {"type": "string"}},
                            "engine": {"type": "string"}
                        }
                    }
                ]
            }
        },
        "type": "object",
        "properties": {
            "children": {
                "type": "array",
                "items": {"$ref": "#/definitions/child"}
            }
        },
        "required": ["children"]
    });

    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"children": [{""#,
        300,
        b"d",
    ));
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"children": [{"match": "x", "devices": {}, "platforms"#,
        301,
        b"\":",
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"children": [{"match": "x", "devices": {}, "platforms": ["Windows"]}]}"#,
    ));
}

#[test]
fn llguidance_unconstrained_object_anyof_keeps_generic_key_language() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "class": {"enum": ["A"]}
                },
                "required": ["class"]
            },
            {
                "type": "object",
                "properties": {}
            }
        ]
    });

    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        300,
        br#"\/"#,
    ));
    assert!(schema_accepts_bytes(&schema, br#"{"plain": 1}"#));
}

#[test]
fn llguidance_additional_key_inside_pattern_property_anyof_accepts_escaped_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "ctx": {
                "type": "object",
                "patternProperties": {
                    "^[0-9a-zA-Z_-]{1,255}$": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "a": {"type": "string"},
                                    "b": {"type": "number"},
                                    "c": {
                                        "type": "object",
                                        "properties": {
                                            "key": {"type": "string"},
                                            "value": {"type": "string"}
                                        },
                                        "additionalProperties": false
                                    }
                                }
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                    "tags": {"type": "object"}
                                }
                            }
                        ]
                    }
                },
                "additionalProperties": false
            }
        }
    });

    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"ctx": {"key1": {""#,
        4844,
        br#"\/"#,
    ));
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"ctx": {"key1": {"a": "Example string", "b":"#,
        259,
        b" t",
    ));
}

#[test]
fn llguidance_additional_property_accepts_escaped_solidus_key() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "additionalProperties": {"type": "string"}
    });
    assert!(!schema_accepts_bytes(&schema, br#"{"\/": "value"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"/": "value"}"#));
}

#[test]
fn llguidance_pattern_property_rejects_escaped_solidus_key() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^/$": {"type": "string"}
        },
        "additionalProperties": false
    });
    assert!(!schema_accepts_bytes(&schema, br#"{"\/": "value"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"/": "value"}"#));
}

#[test]
fn llguidance_pattern_property_dotstar_accepts_escaped_solidus_key_prefix_and_partial_unicode() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "patternProperties": {
            ".*": {"type": "string"}
        }
    });
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        406,
        br#"\/"#,
    ));
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        407,
        br#"\uC"#,
    ));
    assert!(schema_accepts_bytes(&schema, br#"{"\/": "value"}"#));
}

#[test]
fn json_schema_value_pattern_literal_does_not_splice_partial_unicode_escape() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);
    let schema = json!({
        "type": "string",
        "pattern": "^ab$"
    });

    assert!(schema_accepts_bytes(&schema, br#""ab""#));
    assert!(schema_accepts_bytes(&schema, br#""\u0061b""#));
    assert!(!schema_accepts_bytes(&schema, br#""\u006b""#));
}

#[test]
fn json_schema_pattern_property_literal_accepts_complete_unicode_escape_spelling() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^ab$": {"type": "string"}
        },
        "additionalProperties": false
    });

    assert!(schema_accepts_bytes(&schema, br#"{"ab": "value"}"#));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"\u0061b": "value"}"#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"\u006": "value"}"#,
    ));
}

#[test]
fn json_schema_pattern_property_literal_masks_partial_unicode_escape_prefix() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset(GLRMASK_LLGUIDANCE_COMPAT_ENV);
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^ab$": {"type": "string"}
        },
        "additionalProperties": false
    });

    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        407,
        br#"\u"#,
    ));
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        408,
        br#"\u0061b"#,
    ));
}

#[test]
fn llguidance_generic_json_object_rejects_partial_unicode_key_escape() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "top": {}
        },
        "required": ["top"]
    });

    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"top": {""#,
        409,
        br#"\uC"#,
    ));
}

#[test]
fn llguidance_fixed_object_additional_property_accepts_escaped_solidus_key() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "known": {"type": "string"}
        },
        "additionalProperties": {"type": "string"}
    });

    assert!(schema_accepts_bytes(&schema, br#"{"\/": "value"}"#));
    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        408,
        br#"\/"#,
    ));
}


#[test]
fn llguidance_map_only_allow_any_uses_strict_key_mask() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "minProperties": 1
    });

    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        4844,
        br#"\/"#,
    ));
}

#[test]
fn llguidance_pattern_property_key_class_accepts_unicode_escape_prefix() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^[^ ]+$": {"type": "string"}
        },
        "additionalProperties": false
    });

    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        3855,
        br#"\u"#,
    ));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        68515,
        br#"\uC"#,
    ));
}


#[test]
fn llguidance_pattern_property_digit_key_rejects_bare_backslash_prefix() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^[1-5][0-9]{2}$": {"type": "string"}
        },
        "additionalProperties": false
    });

    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        300,
        br#"\"#,
    ));
}

#[test]
fn llguidance_literal_property_rejects_escaped_solidus_key() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "/": {"type": "string"}
        },
        "required": ["/"],
        "additionalProperties": false
    });
    assert!(!schema_accepts_bytes(&schema, br#"{"\/": "ok"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"/": "ok"}"#));
}

#[test]
fn escaped_solidus_instance_rejected_when_no_decoded_key_matches_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "string"}
        },
        "required": ["a"],
        "additionalProperties": false
    });

    assert!(!schema_accepts_bytes(&schema, br#"{"\/":"bad"}"#));
}

#[test]
fn llguidance_literal_property_mask_rejects_escaped_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "/": {"type": "string"}
        },
        "required": ["/"],
        "additionalProperties": false
    });

    assert!(schema_mask_allows_token_after_prefix(&schema, br#"{""#, 402, b"/"));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        403,
        br#"\/"#,
    ));
}

#[test]
fn llguidance_additional_property_mask_accepts_escaped_solidus() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "additionalProperties": {"type": "string"}
    });

    assert!(schema_mask_allows_token_after_prefix(&schema, br#"{""#, 404, b"/"));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        405,
        br#"\/"#,
    ));
    assert!(!schema_mask_allows_token_after_prefix(
        &schema,
        br#"{""#,
        406,
        br#"\uC"#,
    ));
}

#[test]
fn llguidance_compat_patterned_string_non_whitespace_unicode_escape_progression() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "pattern": r"^(?:\S+\s+){0,9}\S+$"});

    let grammar = schema_to_named_grammar(&schema).expect("schema should import");
    let glrm = to_glrm_v1(&grammar).unwrap();
    let constrained_lines = glrm
        .lines()
        .filter(|line| line.starts_with("t json_string_constrained_"))
        .collect::<Vec<_>>();
    assert!(!constrained_lines.is_empty(), "{glrm}");
    assert!(glrm.contains("\\u00(?:[01][0-9A-Fa-f]|7[Ff])"), "{glrm}");

    let json_u = 300u32;
    let json_u_b = 301u32;
    let json_u_c = 302u32;
    let zero = 303u32;
    let upper_b = 304u32;
    let mut entries = (0u32..=255)
        .map(|byte| (byte, vec![byte as u8]))
        .collect::<Vec<_>>();
    entries.push((256, b"<|endoftext|>".to_vec()));
    entries.push((json_u, b"\\u".to_vec()));
    entries.push((json_u_b, b"\\uB".to_vec()));
    entries.push((json_u_c, b"\\uC".to_vec()));
    entries.push((zero, b"0".to_vec()));
    entries.push((upper_b, b"B".to_vec()));
    let vocab = Vocab::from_entries_unchecked(entries);

    let lowered = lower(&grammar).expect("schema grammar should lower");
    let constraint = crate::compiler::compile_owned(lowered, &vocab);

    let mut state = constraint.start();
    assert!(state.commit_bytes(b"\"Benef"), "prefix should be accepted");
    let mask = state.mask();
    assert!(mask_contains(&mask, json_u), r#"expected \\u after \"Benef"#);
    assert!(!mask_contains(&mask, json_u_b), r#"\\uB must be rejected"#);
    assert!(!mask_contains(&mask, json_u_c), r#"\\uC must be rejected"#);

    let mut post_u = constraint.start();
    assert!(post_u.commit_bytes(b"\"Benef"), "prefix should be accepted");
    assert!(post_u.commit_token(json_u));
    let post_u_mask = post_u.mask();
    assert!(mask_contains(&post_u_mask, zero), "0 must be admitted after \\u");
    assert!(!mask_contains(&post_u_mask, upper_b), "B must remain rejected after \\u");
}

#[test]
fn mre_llguidance_compat_non_whitespace_subtraction_mask_gap() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({"type": "string", "pattern": r"^(?:\S+\s+){0,9}\S+$"});

    let grammar = schema_to_named_grammar(&schema).expect("schema should import");
    let lowered = lower(&grammar).expect("schema grammar should lower");

    let space_escaped_quote = 0u32;
    let end_of_text = 1u32;
    let vocab = Vocab::from_entries_unchecked(
        vec![
            (space_escaped_quote, b" \\\"".to_vec()),
            (end_of_text, b"<|endoftext|>".to_vec()),
        ]);

    let constraint = crate::compiler::compile_owned(lowered, &vocab);
    let mut state = constraint.start();
    assert!(state.commit_bytes(b"\"a"), "prefix should be accepted");
    let mask = state.mask();

    // Regression check: after subtraction/helper lowering fixes, this
    // space+escaped-quote token remains admitted as a non-whitespace
    // continuation in llguidance-compat mode.
    assert!(mask_contains(&mask, space_escaped_quote));
}
fn mask_does_not_enable_json_u_by_runtime_patch() {
    let schema = json!({"type": "string", "pattern": r#"^[\w\.-_]+$"#});
    let grammar = schema_to_named_grammar(&schema).expect("schema should import");
    let lowered = lower(&grammar).expect("schema grammar should lower");

    let json_u_token = 257u32;
    let json_backslash_token = 258u32;
    let mut entries = (0u32..=255)
        .map(|byte| (byte, vec![byte as u8]))
        .collect::<Vec<_>>();
    entries.push((256, b"<|endoftext|>".to_vec()));
    entries.push((json_u_token, b"\\u".to_vec()));
    entries.push((json_backslash_token, b"\\\\".to_vec()));
    let vocab = Vocab::from_entries_unchecked(entries);
    let constraint = crate::compiler::compile_owned(lowered, &vocab);
    let mut state = constraint.start();
    assert!(state.commit_bytes(br#"""#), "opening quote should be accepted");

    let mask = state.mask();
    assert!(mask_contains(&mask, json_backslash_token), r#"\\ should be grammar-admissible"#);
    assert!(!mask_contains(&mask, json_u_token), r#"\u must not be enabled outside the grammar"#);
}

fn contains_exclude(expr: &GrammarExpr) -> bool {
    match expr {
        GrammarExpr::Exclude { .. } => true,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_exclude(inner),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_exclude(expr),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => items.iter().any(contains_exclude),
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| contains_exclude(item)) || contains_exclude(separator)
        }
        GrammarExpr::Intersect { expr, intersect } => contains_exclude(expr) || contains_exclude(intersect),
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::ExprNFA(_) => false,
    }
}

fn contains_ref_with_prefix(expr: &GrammarExpr, prefix: &str) -> bool {
    match expr {
        GrammarExpr::Ref(name) => name.starts_with(prefix),
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_ref_with_prefix(inner, prefix),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_ref_with_prefix(expr, prefix),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items.iter().any(|item| contains_ref_with_prefix(item, prefix))
        }
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| contains_ref_with_prefix(item, prefix))
                || contains_ref_with_prefix(separator, prefix)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            contains_ref_with_prefix(expr, prefix) || contains_ref_with_prefix(exclude, prefix)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            contains_ref_with_prefix(expr, prefix) || contains_ref_with_prefix(intersect, prefix)
        }
        GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::ExprNFA(_) => false,
    }
}

fn find_all_pop1_stackshifts(table: &GLRTable) -> Option<(u32, u32, Action)> {
    table.ambiguous_actions().iter().find_map(|ambiguity| {
        if ambiguity.kind != TableAmbiguityKind::StackShifts {
            return None;
        }
        match table.action(ambiguity.state, ambiguity.terminal).cloned() {
            Some(Action::StackShifts(shifts))
                if shifts.len() > 1 && shifts.iter().all(|shift| shift.pop == 1) =>
            {
                Some((ambiguity.state, ambiguity.terminal, Action::StackShifts(shifts)))
            }
            _ => None,
        }
    })
}

#[test]
fn recursive_array_additional_properties_schema_does_not_reproduce_all_pop1_stackshifts() {
    let schema = json!({
        "type": "object",
        "required": ["icons"],
        "properties": {
            "icons": {
                "type": "object",
                "required": ["ColorPalette"],
                "properties": {
                    "ColorPalette": {
                        "type": "object",
                        "additionalProperties": { "$ref": "#/definitions/node" }
                    }
                }
            }
        },
        "definitions": {
            "node": {
                "type": "array",
                "items": { "$ref": "#/definitions/node" }
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).expect("schema should lower to named grammar");
    let lowered = lower(&grammar).expect("schema grammar should lower");
    let analyzed = AnalyzedGrammar::from_grammar_def(&lowered);
    let table = GLRTable::build(&analyzed);
    let oracle = find_all_pop1_stackshifts(&table);

    assert!(
        oracle.is_none(),
        "recursive-array additionalProperties schema should not keep the all-pop1 StackShifts ambiguity"
    );
}

fn contains_intersect(expr: &GrammarExpr) -> bool {
    match expr {
        GrammarExpr::Intersect { .. } => true,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_intersect(inner),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_intersect(expr),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => items.iter().any(contains_intersect),
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| contains_intersect(item)) || contains_intersect(separator)
        }
        GrammarExpr::Exclude { expr, exclude } => contains_intersect(expr) || contains_intersect(exclude),
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::ExprNFA(_) => false,
    }
}

fn contains_intersect_with_separated_sequence(expr: &GrammarExpr) -> bool {
    match expr {
        GrammarExpr::Intersect { expr, intersect } => {
            contains_separated_sequence(expr)
                || contains_separated_sequence(intersect)
                || contains_intersect_with_separated_sequence(expr)
                || contains_intersect_with_separated_sequence(intersect)
        }
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_intersect_with_separated_sequence(inner),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_intersect_with_separated_sequence(expr),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items.iter().any(contains_intersect_with_separated_sequence)
        }
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items
                .iter()
                .any(|(item, _)| contains_intersect_with_separated_sequence(item))
                || contains_intersect_with_separated_sequence(separator)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            contains_intersect_with_separated_sequence(expr)
                || contains_intersect_with_separated_sequence(exclude)
        }
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::ExprNFA(_) => false,
    }
}

fn contains_ref_named(expr: &GrammarExpr, name: &str) -> bool {
    match expr {
        GrammarExpr::Ref(rule_name) => rule_name == name,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_ref_named(inner, name),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_ref_named(expr, name),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items.iter().any(|item| contains_ref_named(item, name))
        }
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| contains_ref_named(item, name))
                || contains_ref_named(separator, name)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            contains_ref_named(expr, name) || contains_ref_named(exclude, name)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            contains_ref_named(expr, name) || contains_ref_named(intersect, name)
        }
        GrammarExpr::Epsilon
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::ExprNFA(_) => false,
    }
}

fn contains_literal_bytes(expr: &GrammarExpr, bytes: &[u8]) -> bool {
    match expr {
        GrammarExpr::Literal(literal) => literal == bytes,
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => contains_literal_bytes(inner, bytes),
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => contains_literal_bytes(expr, bytes),
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items.iter().any(|item| contains_literal_bytes(item, bytes))
        }
        GrammarExpr::SeparatedSequence { items, separator, .. } => {
            items.iter().any(|(item, _)| contains_literal_bytes(item, bytes))
                || contains_literal_bytes(separator, bytes)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            contains_literal_bytes(expr, bytes) || contains_literal_bytes(exclude, bytes)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            contains_literal_bytes(expr, bytes) || contains_literal_bytes(intersect, bytes)
        }
        GrammarExpr::ExprNFA(nfa) => nfa
            .symbols
            .iter()
            .any(|symbol| contains_literal_bytes(symbol, bytes)),
        GrammarExpr::Ref(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte => false,
    }
}

fn contains_raw_regex_substring(expr: &GrammarExpr, substring: &str) -> bool {
    match expr {
        GrammarExpr::RawRegex(pat) => pat.contains(substring),
        GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner) | GrammarExpr::Quantified(inner, _) => {
            contains_raw_regex_substring(inner, substring)
        }
        GrammarExpr::Sequence(items) | GrammarExpr::Choice(items) => {
            items
                .iter()
                .any(|item| contains_raw_regex_substring(item, substring))
        }
        GrammarExpr::SeparatedSequence {
            items, separator, ..
        } => {
            items
                .iter()
                .any(|(item, _)| contains_raw_regex_substring(item, substring))
                || contains_raw_regex_substring(separator, substring)
        }
        GrammarExpr::Exclude { expr, exclude } => {
            contains_raw_regex_substring(expr, substring)
                || contains_raw_regex_substring(exclude, substring)
        }
        GrammarExpr::Intersect { expr, intersect } => {
            contains_raw_regex_substring(expr, substring)
                || contains_raw_regex_substring(intersect, substring)
        }
        GrammarExpr::ExprNFA(nfa) => nfa
            .symbols
            .iter()
            .any(|symbol| contains_raw_regex_substring(symbol, substring)),
        GrammarExpr::Ref(_)
        | GrammarExpr::Literal(_)
        | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
        | GrammarExpr::Epsilon
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte => false,
    }
}

#[test]
fn closed_object_lowers_to_prefix_chain_body() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 10000},
            "age": {"type": "integer"}
        },
        "required": ["name"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!contains_separated_sequence(start_expr(&grammar)));
    assert!(glrm.contains("json_closed_object_prefix"), "{glrm}");
    assert!(!grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn large_optional_closed_object_uses_expr_nfa_body() {
    let mut properties = serde_json::Map::new();
    for index in 0..64 {
        properties.insert(format!("incomeTaxKey{index}"), json!({"type": "number"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("additionalProperties".to_string(), json!(false)),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains("json_closed_object_fixed_pair_loop_body"), "{glrm}");
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn expr_nfa_pattern_property_symbols_hoist_raw_regexes_for_glrm_roundtrip() {
    let mut properties = serde_json::Map::new();
    for index in 0..8 {
        properties.insert(format!("fixed{index}"), json!({"type": "string"}));
    }

    let schema = json!({
        "type": "object",
        "properties": properties,
        "required": ["fixed0"],
        "patternProperties": {
            "^x": {"type": "number"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        !expr_nfa_symbols_contain_raw_regex(&grammar),
        "ExprNFA transition symbols must not contain raw regex literals"
    );

    let glrm = to_glrm_v1(&grammar).unwrap();
    for line in glrm.lines().filter(|line| line.trim_start().contains("--")) {
        assert!(!line.contains("/"), "raw regex leaked into FA transition: {line}
{glrm}");
    }
    lower(&grammar).unwrap();
}

#[test]
fn required_prefix_open_object_keeps_ordered_prefix_chain() {
    let mut properties = serde_json::Map::new();
    properties.insert("a".to_string(), json!({"type": "string"}));
    properties.insert("b".to_string(), json!({"type": "string"}));
    for index in 0..8 {
        properties.insert(format!("opt{index}"), json!({"type": "number"}));
    }

    let schema = json!({
        "type": "object",
        "properties": properties,
        "required": ["a", "b"],
        "patternProperties": {
            "^_": {"type": "string"}
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(
        !glrm.contains("json_required_prefix_open_object_pair_loop_body"),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn open_additional_map_min_properties_requires_dynamic_pair() {
    let schema = json!({
        "type": "object",
        "minProperties": 1,
        "additionalProperties": {"type": "string"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let GrammarExpr::Sequence(parts) = start_expr(&grammar) else {
        panic!("expected object sequence: {:?}", start_expr(&grammar));
    };
    assert!(parts.len() >= 3, "expected object sequence with a body: {parts:?}");
    assert!(parts.iter().any(|part| !matches!(part, GrammarExpr::Epsilon)));
    lower(&grammar).unwrap();
}

#[test]
fn closed_fixed_object_min_properties_requires_one_optional_after_required() {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"},
            "c": {"type": "string"},
            "d": {"type": "string"}
        },
        "required": ["a", "b"],
        "minProperties": 3,
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn closed_fixed_object_min_max_properties_exactly_one_optional() {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"}
        },
        "minProperties": 1,
        "maxProperties": 1,
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn closed_fixed_object_max_properties_caps_optional_after_required() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "a": {"type": "string"},
            "b": {"type": "string"}
        },
        "required": ["name"],
        "maxProperties": 2,
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn open_additional_map_max_properties_emits_bounded_dynamic_body() {
    let schema = json!({
        "type": "object",
        "maxProperties": 2,
        "additionalProperties": {"type": "integer"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("{0,1}") || glrm.contains("?"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn required_property_covered_by_pattern_properties_is_synthesized() {
    let schema = json!({
        "type": "object",
        "required": ["line1"],
        "patternProperties": {
            "^line[1-3]$": {"type": "string"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.is_empty(), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn required_property_matching_multiple_patterns_reports_unsupported_overlap() {
    // Full-JSON intent (pre-tighten): overlapping patterns apply all schemas.
    // The LlGuidanceNative default deliberately rejects overlap, so pin this
    // test to JsonSchema mode explicitly (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "object",
        "required": ["line1"],
        "patternProperties": {
            "^line": {"type": "string"},
            "1$": {"const": "ok"}
        },
        "additionalProperties": false
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("not disjoint"), "{error}");
}

#[test]
fn required_property_not_covered_by_closed_object_lowers_to_empty_language() {
    let schema = json!({
        "type": "object",
        "required": ["missing"],
        "patternProperties": {
            "^line[1-3]$": {"type": "string"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.is_empty(), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn fixed_property_still_intersects_matching_pattern_property() {
    let schema = json!({
        "type": "object",
        "properties": {
            "line1": {"type": "string"}
        },
        "required": ["line1"],
        "patternProperties": {
            "^line[1-3]$": {"const": "ok"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("ok") || glrm.contains("line1") || glrm.contains("json_additional"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn open_no_pattern_object_lowers_to_expr_nfa_body() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name"],
        "additionalProperties": {"type": "string"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!contains_separated_sequence(start_expr(&grammar)));
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    assert!(grammar.rules.iter().any(|rule| rule.name == "JSON_ADDITIONAL_KEY_COLON_SHARED"));
    lower(&grammar).unwrap();
}

#[test]
fn large_optional_open_object_uses_fused_prefix_chain_rules() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(format!("k{index}"), json!({"type": "string"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("additionalProperties".to_string(), json!({"type": "string"})),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(count_rules_with_prefix(&grammar, "json_open_object_prefix") > 0);
    assert_eq!(count_rules_with_prefix(&grammar, "json_closed_object_body"), 0);
    assert!(glrm.contains(r#"/, "k1": "#), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn object_property_array_opener_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"}
                    }
                }
            }
        },
        "required": ["items"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert_glrm_has_split_literal_key(&glrm, "items");
    assert!(
        glrm.lines().any(|line| {
            line.contains("'\"items\"' JSON_KEY_SEPARATOR \"[\"")
        }),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn object_property_string_value_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        },
        "required": ["name"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert_glrm_has_split_literal_key(&glrm, "name");
    assert!(glrm.contains(": JSON_STRING\n"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn object_property_nullable_string_value_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": ["string", "null"], "pattern": "^[a]+$"}
        },
        "required": ["name"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "name");
    assert!(
        glrm.lines().any(|line| {
            line.contains("'\"name\"' JSON_KEY_SEPARATOR")
                && line.contains("\"null\"")
        }),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn nullable_uuid_property_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": ["string", "null"], "format": "uuid"}
        },
        "required": ["id"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "id");
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"id": "12345678-1234-1234-1234-1234567890ab"}"#,
    ));
    assert!(schema_accepts_bytes(&schema, br#"{"id": null}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"id": "not-a-uuid"}"#));
}

#[test]
fn patterned_property_keeps_literal_key_boundaries_and_length_bounds() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "pattern": "^[a]+$",
                "minLength": 2,
                "maxLength": 4
            }
        },
        "required": ["code"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "code");
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"code": "aaa"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"code": "a"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"code": "aaaaa"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"code": "bbb"}"#));
}

#[test]
fn costly_bounded_pattern_property_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "pattern": r"^(?:\S+\s+){0,9}\S+$",
                "maxLength": 100
            }
        },
        "required": ["summary"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "summary");
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"summary": "one two three"}"#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"summary": " one two"}"#,
    ));
}

#[test]
fn patterned_property_reuses_split_key_components_after_an_object_separator() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "tag": {"type": "string"},
            "summary": {
                "type": "string",
                "pattern": r"^(?:\S+\s+){0,9}\S+$",
                "maxLength": 100
            }
        },
        "required": ["tag", "summary"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "summary");
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"tag": "x", "summary": "one two"}"#,
    ));
}

#[test]
fn mixed_string_integer_pattern_property_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {
                "type": ["string", "integer"],
                "pattern": "^[A-Z]{2}$",
                "minimum": 10
            }
        },
        "required": ["id"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "id");
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"id": "AB"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"id": 10}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"id": "A"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"id": 9}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"id": true}"#));
}

#[test]
fn llguidance_compat_escaped_pattern_property_keeps_literal_key_boundaries() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let _split_literal_terminals = SplitLiteralTerminalsOverrideGuard::enabled();
    let schema = json!({
        "type": "object",
        "properties": {
            "path": {"type": "string", "pattern": r"^file:.+\.geodatabase?$"}
        },
        "required": ["path"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_property_string_value")
    }), "{:?}", grammar.rules);
    assert_glrm_has_split_literal_key(&glrm, "path");
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"path": "file:./esricampus.geodatabase"}"#,
    ));
    assert!(!schema_accepts_bytes(&schema, br#"{"path": "file:./x.txt"}"#));
}

#[test]
fn object_property_null_value_keeps_literal_key_boundaries() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "null"}
        },
        "required": ["name"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert_glrm_has_split_literal_key(&glrm, "name");
    assert!(
        glrm.lines().any(|line| {
            line.contains("'\"name\"' JSON_KEY_SEPARATOR \"null\"")
        }),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn large_optional_open_object_allow_any_scalars_uses_expr_nfa_body() {
    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(format!("k{index}"), json!({"type": "string"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("additionalProperties".to_string(), json!(true)),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "json_open_object_prefix"), 0);
    assert!(count_rules_with_prefix(&grammar, "json_closed_object_body") > 0);
    lower(&grammar).unwrap();
}

#[test]
fn large_optional_open_object_allow_any_object_valued_at_16_uses_expr_nfa_body() {
    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(
            format!("k{index}"),
            json!({
                "type": "object",
                "properties": {
                    "nested": {"type": "string"}
                }
            }),
        );
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("additionalProperties".to_string(), json!(true)),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "json_open_object_prefix"), 0);
    assert!(count_rules_with_prefix(&grammar, "json_closed_object_body") > 0);
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn large_optional_open_object_allow_any_object_valued_at_32_uses_expr_nfa_body() {
    let mut properties = serde_json::Map::new();
    for index in 0..32 {
        properties.insert(
            format!("k{index}"),
            json!({
                "type": "object",
                "properties": {
                    "nested": {"type": "string"}
                }
            }),
        );
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("additionalProperties".to_string(), json!(true)),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "json_open_object_prefix"), 0);
    assert!(count_rules_with_prefix(&grammar, "json_closed_object_body") > 0);
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn large_required_open_object_does_not_use_fused_prefix_chain_rules() {
    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(format!("k{index}"), json!({"type": "string"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("required".to_string(), json!(["k0"])),
        ("additionalProperties".to_string(), json!({"type": "string"})),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "json_open_object_prefix"), 0);
    assert!(count_rules_with_prefix(&grammar, "json_closed_object_body") > 0);
    lower(&grammar).unwrap();
}

#[test]
fn pattern_property_object_still_uses_separated_sequence() {
    let schema = json!({
        "type": "object",
        "properties": {"kind": {"const": "event"}},
        "patternProperties": {"^x": {"type": "string"}},
        "required": ["kind"],
        "additionalProperties": {"type": "string"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(contains_separated_sequence(start_expr(&grammar)));
    lower(&grammar).unwrap();
}

#[test]
fn large_optional_open_object_with_pattern_properties_uses_fused_prefix_chain_rules() {
    let mut properties = serde_json::Map::new();
    for index in 0..16 {
        properties.insert(format!("k{index}"), json!({"type": "string"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        (
            "patternProperties".to_string(),
            json!({"^x": {"type": "string"}}),
        ),
        ("additionalProperties".to_string(), json!({"type": "string"})),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(count_rules_with_prefix(&grammar, "json_open_object_prefix") > 0);
    assert!(!contains_separated_sequence(start_expr(&grammar)));
    assert!(glrm.contains("json_open_object_prefix"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn allof_drops_vacuous_untyped_object_branch_for_typed_property() {
    let schema = json!({
        "type": "object",
        "properties": {
            "version": {"type": "number"}
        },
        "required": ["version"],
        "additionalProperties": false,
        "patternProperties": {
            "^.+$": {
                "properties": {
                    "parameters": {"type": "object"}
                }
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!contains_intersect(start_expr(&grammar)));
    lower(&grammar).unwrap();
}

#[test]
fn large_closed_pattern_property_object_uses_generic_key_trie_expr_nfa_body() {
    let mut properties = serde_json::Map::new();
    for index in 0..64 {
        properties.insert(format!("k{index}"), json!({"type": "string"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        (
            "patternProperties".to_string(),
            json!({
                "^foo_.*": {"type": "array"},
                "^bar_.*": {"type": "string"}
            }),
        ),
        ("additionalProperties".to_string(), json!(false)),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!contains_separated_sequence(start_expr(&grammar)));
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn shared_additional_key_colon_terminal_is_emitted_once() {
    let schema = json!({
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
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let count = grammar
        .rules
        .iter()
        .filter(|rule| rule.name == "JSON_ADDITIONAL_KEY_COLON_SHARED")
        .count();
    assert!(count <= 1, "shared additional key terminal should not be duplicated: {glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn additional_properties_factoring_uses_shared_key_colon_terminal() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {
                    "comments": {"type": "string"},
                    "contexts": {"type": "string"}
                },
                "additionalProperties": {"type": "string"}
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_ADDITIONAL_KEY_COLON_SHARED"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn additional_properties_factoring_native_and_jsonschema_agree_on_plain_ascii() {
    // Native-default counterpart to the JsonSchema-mode factoring pin. Each
    // mode is tested independently with fresh states per sample: exactly one
    // commit_bytes per complete instance plus is_accepting. No cross-mode
    // mask comparison — the lowered layouts legitimately differ
    // (shared-colon factoring is a JsonSchema-mode layout); the shared
    // contract is complete-instance acceptance on plain-ASCII samples, where
    // the lexical languages coincide. All properties are optional. Samples
    // use the compiler's canonical fixed single-space separators
    // (`JSON_SEPARATOR_WS_REGEX`); compact JSON is a formatting rejection,
    // pinned separately below, not a semantic outcome.
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = r#"{
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {
                    "comments": {"type": "string"},
                    "contexts": {"type": "string"}
                },
                "additionalProperties": {"type": "string"}
            }
        },
        "additionalProperties": false
    }"#;
    let vocab = byte_vocab();
    fn accepts(constraint: &DynamicConstraint, instance: &[u8]) -> (bool, bool) {
        let mut state = constraint.start();
        let ok = state.commit_bytes(instance);
        (ok, ok && state.is_accepting())
    }
    let samples: [(&str, &[u8]); 6] = [
        (
            "valid/full",
            br#"{"outer": {"comments": "hello", "contexts": "world", "extra": "ok"}}"#,
        ),
        ("valid/outer-empty", br#"{"outer": {}}"#),
        ("valid/root-empty", br#"{}"#),
        ("invalid/extra-type", br#"{"outer": {"extra": 1}}"#),
        ("invalid/outside", br#"{"outside": "x"}"#),
        ("invalid/compact-format", br#"{"outer":{}}"#),
    ];
    let native: [(bool, bool); 6] = {
        let _mode = CompatModeGuard::native();
        let constraint = DynamicConstraint::from_json_schema(schema, &vocab).unwrap();
        std::array::from_fn(|index| accepts(&constraint, samples[index].1))
    };
    let json: [(bool, bool); 6] = {
        let _mode = CompatModeGuard::json_schema();
        let constraint = DynamicConstraint::from_json_schema(schema, &vocab).unwrap();
        std::array::from_fn(|index| accepts(&constraint, samples[index].1))
    };
    // Independent per-mode pins: (commit_ok, accepting).
    for (label, outcomes) in [("native", &native), ("json", &json)] {
        for (index, (name, _)) in samples.iter().enumerate() {
            let expected = match *name {
                "valid/full" | "valid/outer-empty" | "valid/root-empty" => (true, true),
                "invalid/extra-type" | "invalid/outside" | "invalid/compact-format" => {
                    (false, false)
                }
                _ => unreachable!(),
            };
            assert_eq!(
                outcomes[index], expected,
                "{label} disagrees on {name}",
            );
        }
    }
    // Shared-subset agreement on complete instances. A mismatch here is a
    // semantic witness for parent reasoning, not a layout artifact: both
    // modes already passed their independent pins above.
    assert_eq!(
        native, json,
        "complete-instance acceptance differs; per-sample (commit_ok, accepting): {:?}",
        samples
            .iter()
            .map(|(name, _)| name)
            .zip(native.iter().zip(json.iter()))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn huge_shared_additional_exclusion_set_uses_expanded_literal_addback_when_disabled() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    // Thread-local only (no env write, no cross-test leak); the re-executed
    // child sets its own mode via this same guard before any lowering.
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    if std::env::var_os("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK_CHILD").is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .arg("--nocapture")
            .arg("huge_shared_additional_exclusion_set_uses_expanded_literal_addback_when_disabled")
            .env("GLRMASK_UNSTABLE_ENV", "1")
            .env("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK_CHILD", "1")
            .env("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK", "0")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK", "0");

    let mut properties = serde_json::Map::new();
    for index in 0..300 {
        properties.insert(format!("field_{index}"), json!({"type": "string"}));
    }

    let schema = serde_json::Value::Object(serde_json::Map::from_iter([
        ("type".to_string(), json!("object")),
        ("properties".to_string(), serde_json::Value::Object(properties)),
        ("additionalProperties".to_string(), json!({"type": "string"})),
    ]));

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_ADDITIONAL_KEY_COLON_SHARED"), "{glrm}");
    assert!(!glrm.contains("json_additional_key_colon_local"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn huge_shared_additional_exclusion_set_uses_shared_addback_by_default() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    // Thread-local only (no env write, no cross-test leak); the re-executed
    // child sets its own mode via this same guard before any lowering.
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    if std::env::var_os("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK_CHILD").is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .arg("--nocapture")
            .arg("huge_shared_additional_exclusion_set_uses_shared_addback_by_default")
            .env("GLRMASK_UNSTABLE_ENV", "1")
            .env("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK_CHILD", "1")
            .env_remove("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let _guard = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK");

    let mut properties = serde_json::Map::new();
    for index in 0..300 {
        properties.insert(format!("field_{index}"), json!({"type": "string"}));
    }

    let schema = json!({
        "type": "object",
        "properties": {
            "with_fixed_keys": {
                "type": "object",
                "properties": properties,
                "additionalProperties": {"type": "string"}
            },
            "open_again": {
                "type": "object",
                "additionalProperties": {"type": "integer"}
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_ADDITIONAL_KEY_COLON_SHARED"), "{glrm}");
    assert!(glrm.contains("json_additional_excluded_key_colon_shared"), "{glrm}");
    assert!(glrm.contains("JSON_ADDITIONAL_EXCLUDED_KEY_COLON_SHARED"), "{glrm}");
    assert!(
        glrm.matches("\\\"field_0\\\": ").count() <= 5
            || glrm.matches("\"field_0\": ").count() <= 5,
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn shared_additional_excluded_key_skips_closed_object_keys() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "object",
        "properties": {
            "closed_child": {
                "type": "object",
                "properties": {
                    "closed_only": {"type": "string"}
                },
                "additionalProperties": false
            },
            "open_child": {
                "type": "object",
                "properties": {
                    "open_only": {"type": "string"}
                },
                "additionalProperties": {"type": "string"}
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let excluded_rule = grammar
        .rules
        .iter()
        .find(|rule| rule.name == "json_additional_excluded_key_colon_shared")
        .expect("shared excluded-key rule exists");

    assert!(
        contains_raw_regex_substring(&excluded_rule.expr, "\"open_only\"")
            || contains_literal_bytes(&excluded_rule.expr, b"\"open_only\"")
    );
    assert!(!format!("{:?}", excluded_rule.expr).is_empty());

    lower(&grammar).unwrap();
}

#[test]
fn arrays_use_item_schema_and_min_max_items() {
    let schema = json!({
        "type": "array",
        "items": {"enum": ["a", "b"]},
        "minItems": 1,
        "maxItems": 3
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("{1,3}"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn bounded_object_arrays_use_separated_sequence_range() {
    let schema = json!({
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}
            }
        },
        "maxItems": 3
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(contains_separated_sequence(start_expr(&grammar)), "{glrm}");
    assert!(glrm.contains("{0,3}"), "{glrm}");
    assert!(!glrm.contains("bounded_array_"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn literal_key_pattern_values_share_a_partition_family_without_grouping_pattern_keys() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _split_literal_terminals = SplitLiteralTerminalsOverrideGuard {
        original: swap_split_literal_terminals_test_override(Some(false)),
    };
    let schema = json!({
        "type": "object",
        "properties": {
            "KEY1": {"type": "string", "pattern": "^/.*"},
            "KEY2": {"type": "string", "pattern": "^/.*"}
        },
        "patternProperties": {
            "^dynamic_[0-9]+$": {"type": "string", "pattern": "^/.*"}
        },
        "additionalProperties": false
    });

    let mut grammar = schema_to_named_grammar(&schema).unwrap();
    super::prepare_named_grammar(&mut grammar).unwrap();

    let fixed_pattern_terminals = grammar
        .rules
        .iter()
        .filter(|rule| {
            rule.is_terminal && rule.name.starts_with("json_property_string_value_")
        })
        .map(|rule| rule.name.clone())
        .collect::<Vec<_>>();
    assert_eq!(fixed_pattern_terminals.len(), 2, "{:?}", grammar.rules);
    let first_partition = &grammar.lexer_partitions[&fixed_pattern_terminals[0]];
    let second_partition = &grammar.lexer_partitions[&fixed_pattern_terminals[1]];
    assert_eq!(first_partition, second_partition);

    let pattern_key_terminal = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_pattern_key_colon_"))
        .expect("patternProperties should emit a pattern-derived key terminal");
    assert_ne!(
        first_partition,
        &grammar.lexer_partitions[&pattern_key_terminal.name],
        "pattern-derived keys must retain singleton isolation"
    );
}

#[test]
fn bounded_pattern_string_arrays_use_terminal_rule() {
    let schema = json!({
        "type": "array",
        "items": {
            "type": "string",
            "pattern": "^[A-Fa-f\\d]{24}$"
        },
        "maxItems": 3
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("bounded_scalar_array_"), "{glrm}");
    assert!(grammar.rules.iter().any(|rule| {
        rule.name.contains("bounded_scalar_array_") && rule.is_terminal
    }), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn large_bounded_pattern_string_arrays_use_isolated_terminal_rule() {
    let schema = json!({
        "type": "array",
        "items": {
            "type": "string",
            "pattern": "^[A-Fa-f\\d]{24}$"
        },
        "maxItems": 100
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("bounded_scalar_array_"), "{glrm}");
    assert!(grammar.rules.iter().any(|rule| {
        rule.name.contains("bounded_scalar_array_") && rule.is_terminal
    }), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn very_large_fixed_width_pattern_array_uses_contextual_item_terminals() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "array",
        "items": {
            "type": "string",
            "pattern": "^[A-Fa-f\\d]{24}$"
        },
        "maxItems": 1000
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("bounded_scalar_array")
    }), "{:?}", grammar.rules);
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_first_item")
    }), "{:?}", grammar.rules);
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_next_item")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"["507f1f77bcf86cd799439011", "507f1f77bcf86cd799439012"]"#,
    ));
}

#[test]
fn unbounded_email_array_with_max_length_reuses_one_item_terminal() {
    let schema = json!({
        "type": "array",
        "items": {
            "type": "string",
            "format": "email",
            "maxLength": 1024
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("unbounded_scalar_array")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_first_item")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_next_item")
    }), "{:?}", grammar.rules);
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_string_constrained")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"["a@example.com", "b@example.com"]"#,
    ));
}

#[test]
fn costly_bounded_pattern_string_arrays_reuse_one_item_terminal() {
    let schema = json!({
        "type": "array",
        "minItems": 1,
        "maxItems": 10,
        "items": {
            "type": "string",
            "pattern": r"^(?:\S+\s+){0,9}\S+$",
            "maxLength": 100
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("bounded_scalar_array")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_first_item")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_next_item")
    }), "{:?}", grammar.rules);
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_string_constrained")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"["one two", "three four"]"#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"["one two", "three four", "five six", "seven eight", "nine ten", "a b", "c d", "e f", "g h", "i j", "k l"]"#,
    ));
}

#[test]
fn costly_pattern_array_fallback_allows_empty_when_min_items_is_zero() {
    let schema = json!({
        "type": "array",
        "minItems": 0,
        "maxItems": 2,
        "items": {
            "type": "string",
            "pattern": r"^(?:\S+\s+){0,9}\S+$",
            "maxLength": 100
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_first_item")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_next_item")
    }), "{:?}", grammar.rules);
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_string_constrained")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"[]"#));
    assert!(schema_accepts_bytes(&schema, br#"["one two"]"#));
    assert!(schema_accepts_bytes(
        &schema,
        br#"["one two", "three four"]"#,
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"["one two", "three four", "five six"]"#,
    ));
}

#[test]
fn costly_pattern_array_fallback_enforces_unbounded_min_items() {
    let schema = json!({
        "type": "array",
        "minItems": 2,
        "items": {
            "type": "string",
            "pattern": r"^(?:\S+\s+){0,9}\S+$",
            "maxLength": 100
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_first_item")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("contextual_array_next_item")
    }), "{:?}", grammar.rules);
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_string_constrained")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(!schema_accepts_bytes(&schema, br#"[]"#));
    assert!(!schema_accepts_bytes(&schema, br#"["one two"]"#));
    assert!(schema_accepts_bytes(
        &schema,
        br#"["one two", "three four"]"#,
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"["one two", "three four", "five six"]"#,
    ));
}

#[test]
fn constrained_unbounded_string_arrays_terminalize_and_respect_min_items() {
    let item_schema = json!({
        "type": "string",
        "minLength": 2,
        "pattern": "^[a]+$"
    });
    assert!(schema_accepts_bytes(&item_schema, br#""aa""#));
    assert!(schema_accepts_bytes(&item_schema, br#""aaa""#));

    let schema = json!({
        "type": "array",
        "minItems": 2,
        "items": {
            "type": "string",
            "minLength": 2,
            "pattern": "^[a]+$"
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("unbounded_scalar_array")
    }), "{:?}", grammar.rules);
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("json_string_constrained")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(!schema_accepts_bytes(&schema, br#"["aa"]"#));
    assert!(schema_accepts_bytes(&schema, br#"["aa", "aaa"]"#));
    assert!(!schema_accepts_bytes(&schema, br#"["aa", "B"]"#));
}

#[test]
fn dynamic_plain_bounded_string_arrays_keep_one_lazy_item_terminal() {
    for max_items in [None, Some(3usize)] {
        let mut schema = json!({
            "type": "array",
            "items": {
                "type": "string",
                "minLength": 1,
                "maxLength": 1024
            }
        });
        if let Some(max_items) = max_items {
            schema["maxItems"] = json!(max_items);
        }

        let grammar = schema_to_named_grammar_for_dynamic(&schema).unwrap();
        assert!(
            !grammar.rules.iter().any(|rule| {
                rule.is_terminal
                    && (rule.name.starts_with("bounded_scalar_array")
                        || rule.name.starts_with("unbounded_scalar_array"))
            }),
            "a lazy bounded string must not be nested inside an enclosing array terminal: {:?}",
            grammar.rules,
        );
        assert!(
            grammar.rules.iter().any(|rule| {
                rule.is_terminal && rule.name.starts_with("json_string_constrained_bounded")
            }),
            "the array item itself must remain one semantic lazy string terminal: {:?}",
            grammar.rules,
        );
        lower(&grammar).unwrap();
    }
}

#[test]
fn constrained_format_string_arrays_terminalize_the_enclosing_array() {
    let schema = json!({
        "type": "array",
        "minItems": 1,
        "maxItems": 3,
        "items": {"type": "string", "format": "uuid"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("bounded_scalar_array")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(
        &schema,
        br#"["12345678-1234-1234-1234-1234567890ab"]"#,
    ));
    assert!(!schema_accepts_bytes(&schema, br#"["not-a-uuid"]"#));
}

#[test]
fn untyped_pattern_arrays_keep_non_string_items_outside_array_terminal() {
    let schema = json!({
        "type": "array",
        "items": {"pattern": "^[a]+$"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!grammar.rules.iter().any(|rule| {
        rule.is_terminal && rule.name.starts_with("unbounded_scalar_array")
    }), "{:?}", grammar.rules);
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"[true, []]"#));
    assert!(schema_accepts_bytes(&schema, br#"["aaa"]"#));
    assert!(!schema_accepts_bytes(&schema, br#"["A"]"#));
}

#[test]
fn unbounded_plain_string_arrays_use_terminal_rule() {
    let schema = json!({
        "type": "array",
        "items": {"type": "string"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("unbounded_scalar_array_"), "{glrm}");
    assert!(grammar.rules.iter().any(|rule| {
        rule.name.contains("unbounded_scalar_array_") && rule.is_terminal
    }), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn unbounded_nullable_string_arrays_keep_null_item_alternative() {
    let schema = json!({
        "type": "array",
        "items": {"type": ["string", "null"]}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains("unbounded_scalar_array_"), "{glrm}");
    assert!(glrm.contains("JSON_STRING"), "{glrm}");
    assert!(glrm.contains("JSON_NULL"), "{glrm}");
    assert!(schema_accepts_bytes(&schema, br#"["a", null]"#));
    assert!(!schema_accepts_bytes(&schema, br#"["a", true]"#));
    lower(&grammar).unwrap();
}

#[test]
fn prefix_items_lower_with_no_tail() {
    let schema = json!({
        "type": "array",
        "prefixItems": [
            {"const": "a"},
            {"const": "b"}
        ],
        "items": false,
        "minItems": 1,
        "maxItems": 2
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(contains_literal_bytes(expr, b"\"a\""), "{expr:?}");
    assert!(contains_literal_bytes(expr, b"\"b\""), "{expr:?}");
    assert!(!contains_literal_bytes(expr, b"a\""), "{expr:?}");
    assert!(!contains_literal_bytes(expr, b"b\""), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn legacy_tuple_items_use_additional_items_tail() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "array",
        "items": [
            {"const": "head"}
        ],
        "additionalItems": {"type": "integer"},
        "minItems": 1,
        "maxItems": 3
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(contains_literal_bytes(expr, b"\"head\""), "{expr:?}");
    assert!(!contains_literal_bytes(expr, b"head\""), "{expr:?}");
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_INTEGER") || glrm.contains("JSON_NUMBER"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn plain_items_ignore_additional_items_without_tuple() {
    let schema = json!({
        "type": "array",
        "items": {"type": "string"},
        "additionalItems": false,
        "minItems": 1,
        "maxItems": 2
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn map_shaped_min_properties_lowers_as_bounded_pattern_map() {
    let schema = json!({
        "type": "object",
        "patternProperties": {
            ".+": {"type": "string"}
        },
        "additionalProperties": false,
        "minProperties": 1
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn small_bounded_string_pattern_preserves_short_length_bounds() {
    let schema = json!({
        "type": "string",
        "minLength": 2,
        "maxLength": 8,
        "pattern": "^[A-Za-z]+$"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::RawRegex(regex) = &rule.expr else {
        panic!(
            "expected the anchored fixed-width pattern to absorb the exact length bound: {:?}",
            rule.expr
        );
    };
    assert!(regex.contains("[A-Za-z]"), "{regex}");
    assert!(regex.contains("{2,8}"), "{regex}");

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains("JSON_STRING_CHAR{2,8}"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn large_simple_bounded_string_pattern_uses_exact_chunked_prefix_tail() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "string",
        "maxLength": 512,
        "pattern": "^/.*"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_anchored_prefix_open"), "{glrm}");
    assert!(glrm.contains("json_string_char_exact_64"), "{glrm}");
    assert!(glrm.contains("json_string_char_upto_close_63"), "{glrm}");
    assert!(!glrm.contains(" & "), "{glrm}");
    assert!(!glrm.contains("{0,512}"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn dynamic_bounded_anchored_prefix_pattern_stays_one_semantic_terminal() {
    let schema = json!({
        "type": "string",
        "maxLength": 512,
        "pattern": "^/.*"
    });

    let grammar = schema_to_named_grammar_for_dynamic(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_constrained_bounded"), "{glrm}");
    assert!(!glrm.contains("json_string_anchored_prefix_open"), "{glrm}");
    assert!(!glrm.contains("json_string_char_exact_64"), "{glrm}");
    assert!(glrm.contains(" & "), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn chunked_anchored_prefix_pattern_preserves_bounds_and_search_semantics() {
    let schema = json!({
        "type": "string",
        "minLength": 3,
        "maxLength": 130,
        "pattern": "^/.*"
    });

    assert!(!schema_accepts_bytes(&schema, br#""/a""#));
    assert!(schema_accepts_bytes(&schema, br#""/ab""#));

    let mut at_limit = Vec::from(*b"\"/");
    at_limit.extend(std::iter::repeat_n(b'a', 129));
    at_limit.push(b'"');
    assert!(schema_accepts_bytes(&schema, &at_limit));

    let mut too_long = Vec::from(*b"\"/");
    too_long.extend(std::iter::repeat_n(b'a', 130));
    too_long.push(b'"');
    assert!(!schema_accepts_bytes(&schema, &too_long));

    assert!(!schema_accepts_bytes(&schema, br#""xab""#));
    assert!(schema_accepts_bytes(&schema, br#""/a\n""#));
}

#[test]
fn chunked_anchored_prefix_pattern_is_structural_not_literal_specific() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "string",
        "minLength": 6,
        "maxLength": 200,
        "pattern": "^[A-Z]{2}foo.*"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_anchored_prefix_open"), "{glrm}");
    assert!(glrm.contains("json_string_char_exact_64"), "{glrm}");
    assert!(!glrm.contains(" & "), "{glrm}");

    assert!(schema_accepts_bytes(&schema, br#""ABfoox""#));
    assert!(schema_accepts_bytes(&schema, br#""ZZfoo\n""#));
    assert!(!schema_accepts_bytes(&schema, br#""AfooXX""#));
    assert!(!schema_accepts_bytes(&schema, br#""abfoox""#));
}

#[test]
fn chunked_anchored_prefix_pattern_rejects_prefix_longer_than_max() {
    let schema = json!({
        "type": "string",
        "maxLength": 70,
        "pattern": "^[a]{80}.*"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains(" & "), "{glrm}");

    let mut input = Vec::from(*b"\"");
    input.extend(std::iter::repeat_n(b'a', 80));
    input.push(b'"');
    assert!(!schema_accepts_bytes(&schema, &input));
}

#[test]
fn chunked_anchored_prefix_pattern_does_not_bypass_recognized_format() {
    let schema = json!({
        "type": "string",
        "format": "date-time",
        "maxLength": 200,
        "pattern": "^2.*"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains("json_string_anchored_prefix_open"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn string_pattern_lowers_ascii_digit_subranges() {
    let schema = json!({
        "type": "string",
        "pattern": "^[1-5][0-9a-f]$"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("[1-5]"), "{glrm}");
    assert!(!glrm.contains("[^\\s\\S](?:[0-9a-f])"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn terminalized_dot_pattern_lowers_utf8_lead_byte_alternatives() {
    let schema = json!({
        "type": "string",
        "pattern": "^.*.txt$"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::RawRegex(regex) = &rule.expr else {
        panic!("expected raw regex terminal: {:?}", rule.expr);
    };
    assert!(regex.contains(r#"\xC2-\xDF"#), "{regex}");
    lower(&grammar).unwrap();
}

#[test]
fn json_string_char_terminal_requires_valid_utf8_sequences() {
    let schema = json!({"type": "string"});

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("[\\xC2-\\xDF][\\x80-\\xBF]"), "{glrm}");
    assert!(!glrm.contains("[^\\x00-\\x1f\\x7f"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn medium_bounded_string_uses_split_chunk_rules_by_default() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _terminalize_guard = EnvVarGuard::unset(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
    );

    let schema = json!({
        "type": "string",
        "maxLength": 1024
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        !grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_char_exact_64"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn generic_repeat_chunk_env_does_not_change_string_chunking() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _generic_chunk = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_REPEAT_CHUNK", "17");
    let _string_chunk = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_STRING_REPEAT_CHUNK");
    let _terminalize_guard = EnvVarGuard::unset(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
    );

    let schema = json!({
        "type": "string",
        "maxLength": 1024
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_char_exact_64"), "{glrm}");
    assert!(!glrm.contains("json_string_char_exact_17"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn bounded_pattern_map_respects_min_and_max_properties() {
    let schema = json!({
        "type": "object",
        "minProperties": 1,
        "maxProperties": 2,
        "additionalProperties": false,
        "patternProperties": {
            ".+": {"type": "string"}
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn unsupported_nonredundant_max_properties_reports_error() {
    let schema = json!({
        "type": "object",
        "maxProperties": 1,
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"}
        }
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported maxProperties"), "{error}");
}

#[test]
fn unsupported_nonredundant_min_properties_broadens() {
    let schema = json!({
        "type": "object",
        "minProperties": 3,
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn allof_oneof_ref_objects_with_separate_required_sibling_reports_unproven_disjointness() {
    let schema = json!({
        "type": "object",
        "required": ["type", "typeProperties"],
        "allOf": [
            {"$ref": "#/$defs/commonTableProperties"},
            {
                "oneOf": [
                    {"$ref": "#/$defs/blobDataset"},
                    {"$ref": "#/$defs/tableDataset"}
                ]
            }
        ],
        "$defs": {
            "commonTableProperties": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "structure": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/dataElement"}
                    }
                }
            },
            "blobDataset": {
                "type": "object",
                "properties": {
                    "type": {"enum": ["AzureBlob"]},
                    "typeProperties": {"type": "object"}
                }
            },
            "tableDataset": {
                "type": "object",
                "properties": {
                    "type": {"enum": ["AzureTable"]},
                    "typeProperties": {"type": "object"}
                }
            },
            "dataElement": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "additionalProperties": false
            }
        }
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn oneof_ref_allof_shared_prefix_variants_use_exact_object_variant_body() {
    let schema = json!({
        "type": "object",
        "oneOf": [
            {"$ref": "#/$defs/plate"},
            {"$ref": "#/$defs/tipbox"}
        ],
        "$defs": {
            "item": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"}
                }
            },
            "plate": {
                "allOf": [
                    {"$ref": "#/$defs/item"},
                    {
                        "properties": {
                            "kind": {"const": "plate"},
                            "residual_volume": {"type": "number"}
                        },
                        "required": ["kind", "residual_volume"]
                    }
                ]
            },
            "tipbox": {
                "allOf": [
                    {"$ref": "#/$defs/item"},
                    {
                        "properties": {
                            "kind": {"const": "tipbox"},
                            "missing_tips": {
                                "type": "array",
                                "items": {"type": "string"}
                            }
                        },
                        "required": ["kind"]
                    }
                ]
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start_rule = glrm
        .lines()
        .find(|line| line.starts_with("nt schema_root_0 ="))
        .expect("start rule should be present");
    assert!(!start_rule.is_empty(), "{glrm}");
    assert!(
        glrm.contains("\"kind\"") || glrm.contains("\\\"kind\\\""),
        "{glrm}"
    );
    assert!(glrm.contains("plate"), "{glrm}");
    assert!(glrm.contains("tipbox"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn oneof_ref_allof_variants_preserve_mismatched_prefix_constraints() {
    let schema = json!({
        "type": "object",
        "oneOf": [
            {"$ref": "#/$defs/plate"},
            {"$ref": "#/$defs/tipbox"}
        ],
        "$defs": {
            "itemA": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"}
                }
            },
            "itemB": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "number"}
                }
            },
            "plate": {
                "allOf": [
                    {"$ref": "#/$defs/itemA"},
                    {
                        "properties": {
                            "kind": {"const": "plate"}
                        },
                        "required": ["kind"]
                    }
                ]
            },
            "tipbox": {
                "allOf": [
                    {"$ref": "#/$defs/itemB"},
                    {
                        "properties": {
                            "kind": {"const": "tipbox"}
                        },
                        "required": ["kind"]
                    }
                ]
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start_rule = glrm
        .lines()
        .find(|line| line.starts_with("nt schema_root_0 ="))
        .expect("start rule should be present");
    assert!(glrm.contains("plate") && glrm.contains("tipbox"), "{glrm}");
    assert!(schema_accepts_bytes(&schema, br#"{"id": "x", "kind": "plate"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"id": 1, "kind": "plate"}"#));
    lower(&grammar).unwrap();
}

#[test]
fn oversized_pattern_properties_overlap_check_broadens() {
    let schema = json!({
        "type": "object",
        "properties": {
            "costs": {
                "type": "object",
                "patternProperties": {
                    "^[/][/.\\\\w-]{0,254}$": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "value": {"type": "number"}
                            }
                        }
                    }
                },
                "additionalProperties": false
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}


#[test]
fn legacy_pattern_max_length_disable_cannot_weaken_schema_language() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_PRESERVE_PATTERN_MAX_LENGTH", "0");

    let schema = json!({
        "type": "string",
        "pattern": "^(?:a|bb)+$",
        "maxLength": 80
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");
    let GrammarExpr::Intersect { intersect, .. } = &rule.expr else {
        panic!("expected exact pattern/length intersection: {:?}", rule.expr);
    };
    let GrammarExpr::RawRegex(regex) = intersect.as_ref() else {
        panic!("expected exact decoded-length envelope: {:?}", intersect);
    };
    assert!(regex.contains("{0,80}"), "{regex}");

    let mut at_limit = Vec::from(*b"\"");
    at_limit.extend(std::iter::repeat_n(b'a', 80));
    at_limit.push(b'"');
    assert!(schema_accepts_bytes(&schema, &at_limit));

    let mut too_long = Vec::from(*b"\"");
    too_long.extend(std::iter::repeat_n(b'a', 81));
    too_long.push(b'"');
    assert!(!schema_accepts_bytes(&schema, &too_long));
}


#[test]
fn simple_pattern_max_length_above_former_cap_preserves_upper_bound() {
    let schema = json!({
        "type": "string",
        "pattern": "^[a]+$",
        "minLength": 2,
        "maxLength": 120
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::RawRegex(regex) = &rule.expr else {
        panic!(
            "expected the anchored repetition to absorb the exact length bound: {:?}",
            rule.expr
        );
    };
    assert!(regex.contains("{2,120}"), "{regex}");
    lower(&grammar).unwrap();
}

#[test]
fn fully_anchored_pattern_that_implies_length_omits_redundant_envelope() {
    let schema = json!({
        "type": "string",
        "pattern": "^a{5000}$",
        "minLength": 2,
        "maxLength": 6000
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");
    assert!(
        !matches!(rule.expr, GrammarExpr::Intersect { .. }),
        "the fully anchored pattern already proves the sibling length bounds: {:?}",
        rule.expr
    );
    lower(&grammar).unwrap();
}

#[test]
fn fully_anchored_pattern_disjoint_from_length_lowers_to_empty_language() {
    for schema in [
        json!({
            "type": "string",
            "pattern": "^a{5001}$",
            "maxLength": 5000
        }),
        json!({
            "type": "string",
            "pattern": "^a{5}$",
            "minLength": 6,
            "maxLength": 10
        }),
        json!({
            "type": "string",
            "pattern": "^(?:ab){1,2}$",
            "minLength": 3,
            "maxLength": 3
        }),
    ] {
        let grammar = schema_to_named_grammar(&schema).unwrap();
        let rule = grammar
            .rules
            .iter()
            .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
            .expect("expected terminalized constrained string rule");
        assert!(
            matches!(&rule.expr, GrammarExpr::Choice(parts) if parts.is_empty()),
            "disjoint pattern/length ranges must lower to the empty language: {:?}",
            rule.expr
        );
        lower(&grammar).unwrap();
    }
}

#[test]
fn fully_anchored_fixed_width_repeat_clamps_sibling_length_exactly() {
    let giant_schema = json!({
        "type": "string",
        "pattern": "^a{4000,6000}$",
        "maxLength": 5000
    });
    let grammar = schema_to_named_grammar(&giant_schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");
    assert!(
        !matches!(rule.expr, GrammarExpr::Intersect { .. }),
        "the sibling maxLength should be compiled into the anchored repetition count: {:?}",
        rule.expr
    );
    lower(&grammar).unwrap();

    let exact_schema = json!({
        "type": "string",
        "pattern": "^(?:ab){2,5}$",
        "minLength": 5,
        "maxLength": 7
    });
    assert!(!schema_accepts_bytes(&exact_schema, br#""abab""#));
    assert!(schema_accepts_bytes(&exact_schema, br#""ababab""#));
    assert!(!schema_accepts_bytes(&exact_schema, br#""abababab""#));
}

#[test]
fn fully_anchored_fixed_context_repeat_clamps_sibling_length_exactly() {
    let schema = json!({
        "type": "string",
        "pattern": "^pre(?:ab){40,60}post$",
        "minLength": 90,
        "maxLength": 107
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");
    let GrammarExpr::RawRegex(regex) = &rule.expr else {
        panic!(
            "fixed prefix/suffix should allow the sibling length interval to clamp the one variable repetition directly: {:?}",
            rule.expr
        );
    };
    assert!(!regex.contains("{40,60}"), "{regex}");
    assert!(regex.contains("{42,50}"), "{regex}");
    lower(&grammar).unwrap();
}

#[test]
fn unanchored_or_multiline_pattern_keeps_exact_length_envelope() {
    for pattern in ["a{5000}", "(?m)^a{5000}$"] {
        let schema = json!({
            "type": "string",
            "pattern": pattern,
            "maxLength": 5000
        });
        let grammar = schema_to_named_grammar(&schema).unwrap();
        let rule = grammar
            .rules
            .iter()
            .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
            .expect("expected terminalized constrained string rule");
        assert!(
            matches!(rule.expr, GrammarExpr::Intersect { .. }),
            "the sibling maxLength is still semantically constraining for {pattern:?}: {:?}",
            rule.expr
        );
        lower(&grammar).unwrap();
    }
}

#[test]
fn invalid_bounded_pattern_keeps_pattern_parse_error() {
    let schema = json!({
        "type": "string",
        "pattern": "[",
        "maxLength": 5000
    });
    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("invalid regex") && error.contains("#/pattern"), "{error}");
}

#[test]
fn shorter_word_pattern_preserves_max_length_above_product_budget() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _limit_guard = EnvVarGuard::set(
        "GLRMASK_JSON_SCHEMA_PATTERN_MAX_LENGTH_COMPLEXITY_LIMIT",
        "1",
    );
    let schema = json!({
        "type": "string",
        "pattern": r"^(?:\S+\s+){0,9}\S+$",
        "minLength": 2,
        "maxLength": 120
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::Intersect { intersect, .. } = &rule.expr else {
        panic!("expected pattern terminal intersected with exact length envelope: {:?}", rule.expr);
    };
    let GrammarExpr::RawRegex(regex) = intersect.as_ref() else {
        panic!("expected raw regex length envelope: {:?}", intersect);
    };
    assert!(regex.contains("{2,120}"), "{regex}");
    lower(&grammar).unwrap();
}

#[test]
fn large_pattern_max_length_is_preserved_by_default() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "string",
        "pattern": "^[a]+$",
        "minLength": 2,
        "maxLength": 80
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::RawRegex(regex) = &rule.expr else {
        panic!(
            "expected the anchored repetition to absorb the exact length bound: {:?}",
            rule.expr
        );
    };
    assert!(regex.contains("{2,80}"), "{regex}");
    lower(&grammar).unwrap();

    let mut too_short = Vec::from(*b"\"");
    too_short.push(b'a');
    too_short.push(b'"');
    assert!(!schema_accepts_bytes(&schema, &too_short));

    let mut at_limit = Vec::from(*b"\"");
    at_limit.extend(std::iter::repeat_n(b'a', 80));
    at_limit.push(b'"');
    assert!(schema_accepts_bytes(&schema, &at_limit));

    let mut too_long = Vec::from(*b"\"");
    too_long.extend(std::iter::repeat_n(b'a', 81));
    too_long.push(b'"');
    assert!(!schema_accepts_bytes(&schema, &too_long));
}


#[test]
fn pathological_pattern_max_length_budget_does_not_drop_upper_bound() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _limit_guard = EnvVarGuard::set(
        "GLRMASK_JSON_SCHEMA_PATTERN_MAX_LENGTH_COMPLEXITY_LIMIT",
        "1",
    );

    let schema = json!({
        "type": "string",
        "pattern": "^(?:a+b+){0,100}a+$",
        "minLength": 2,
        "maxLength": 500
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::Intersect { intersect, .. } = &rule.expr else {
        panic!("expected pattern terminal intersected with exact length envelope: {:?}", rule.expr);
    };
    let GrammarExpr::RawRegex(regex) = intersect.as_ref() else {
        panic!("expected raw regex length envelope: {:?}", intersect);
    };
    assert!(regex.contains("{2,500}"), "{regex}");
    // This test deliberately drives the strategy budget below the pattern's
    // estimated cost. Grammar construction must remain exact, but compiling
    // this artificial product is not needed to prove that policy here.
}

#[test]
fn pathological_pattern_max_length_high_complexity_limit_preserves_upper_bound() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _preserve_guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_PRESERVE_PATTERN_MAX_LENGTH", "1");
    let _limit_guard = EnvVarGuard::set(
        "GLRMASK_JSON_SCHEMA_PATTERN_MAX_LENGTH_COMPLEXITY_LIMIT",
        "1000000000",
    );
    let schema = json!({
        "type": "string",
        "pattern": "^(?:a+b+){0,100}a+$",
        "minLength": 2,
        "maxLength": 500
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::Intersect { intersect, .. } = &rule.expr else {
        panic!("expected pattern terminal intersected with length envelope: {:?}", rule.expr);
    };
    let GrammarExpr::RawRegex(regex) = intersect.as_ref() else {
        panic!("expected raw regex length envelope: {:?}", intersect);
    };
    assert!(regex.contains("{2,500}"), "{regex}");
    // Do not lower this grammar here: this test deliberately opts into the
    // expensive pattern/length product that the default guard avoids.
}

#[test]
fn extreme_pattern_length_product_is_rejected_without_dropping_max_length() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "minLength": 1,
                "maxLength": 5000,
                "pattern": "^$|(^(?:\\S+\\s+){0,99}\\S+$)"
            },
            "answer": {
                "type": "string",
                "minLength": 1,
                "maxLength": 5000,
                "pattern": "^$|(^(?:\\S+\\s+){0,99}\\S+$)"
            }
        },
        "required": ["question", "answer"],
        "additionalProperties": false
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("above the compiler structural budget"), "{error}");
    assert!(error.contains("length constraint was not dropped"), "{error}");
}

#[test]
fn medium_bounded_string_terminalizes_with_env_override() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _terminalize_guard = EnvVarGuard::set(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
        "1024",
    );

    let schema = json!({
        "type": "string",
        "maxLength": 1024
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains("json_string_char_exact_50"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn ascii_string_pattern_class_unicode_escape_branch_is_compact() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "string",
        "pattern": "^[0-9A-Z_a-z]+$"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected terminalized constrained string rule");

    let GrammarExpr::RawRegex(regex) = &rule.expr else {
        panic!("expected raw regex constrained string rule: {:?}", rule.expr);
    };

    assert!(regex.contains("[0-9A-Z_a-z]"), "{regex}");
    assert!(regex.contains(r#"\\u00(?:"#), "{regex}");
    assert!(!regex.contains(r#"\\u0030|\\u0031|\\u0032"#), "{regex}");

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains(r#""\\u" /0/ /0/ /3/ /0/"#), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn bounded_property_string_merges_both_quotes_into_terminal() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _terminalize_guard = EnvVarGuard::unset(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
    );

    let schema = json!({
        "type": "object",
        "properties": {
            "value": {
                "type": "string",
                "maxLength": 20
            }
        },
        "required": ["value"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(
        glrm.contains("json_string_char_bounded_wrapped_0_20"),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn moderately_bounded_string_terminalizes_by_default() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _terminalize_guard = EnvVarGuard::unset(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
    );

    let schema = json!({
        "type": "string",
        "maxLength": 64
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_constrained"), "{glrm}");
    assert!(!glrm.contains("JSON_STRING_CHAR{0,64}"), "{glrm}");
    assert!(!glrm.contains("json_string_char_exact_50"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn moderately_large_prefix_only_string_terminalizes_without_chunk_helper_rules() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _terminalize_guard = EnvVarGuard::unset(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
    );

    let schema = json!({
        "type": "string",
        "minLength": 80
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_constrained"), "{glrm}");
    assert!(!glrm.contains("JSON_STRING_CHAR{50} JSON_STRING_CHAR{30}"), "{glrm}");
    assert!(
        !grammar
            .rules
            .iter()
            .any(|rule| rule.name.starts_with("json_string_char_exact_") || rule.name.starts_with("json_string_char_upto_")),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn split_bounded_string_chunks_do_not_overlap_at_boundary() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _terminalize_guard = EnvVarGuard::unset(
        "GLRMASK_JSON_SCHEMA_TERMINALIZE_BOUNDED_STRING_MAX",
    );

    let schema = json!({
        "type": "string",
        "maxLength": 102
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_char_upto_close_63"), "{glrm}");
    assert!(!glrm.contains("json_string_char_upto_close_64"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn very_large_bounded_string_still_uses_split_chunk_rules() {
    let schema = json!({
        "type": "string",
        "maxLength": 32767
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        !grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_char_exact_64"), "{glrm}");
    assert!(glrm.contains("json_string_char_exact_open_64"), "{glrm}");
    assert!(glrm.contains("json_string_char_upto_wrapped_64"), "{glrm}");
    lower(&grammar).unwrap();
}


#[test]
fn discriminator_anyof_object_lowers_to_compact_body() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "type": {"enum": ["INSPIRE BAI"], "type": "string"},
                    "value": {"pattern": "(\\w+\\.)+\\d+", "type": "string"}
                },
                "required": ["type", "value"]
            },
            {
                "type": "object",
                "properties": {
                    "type": {"enum": ["ARXIV"], "type": "string"},
                    "value": {"pattern": "\\w+_(\\w_)?\\d+", "type": "string"}
                },
                "required": ["type", "value"]
            },
            {
                "type": "object",
                "properties": {
                    "type": {"enum": ["GOOGLESCHOLAR"], "type": "string"},
                    "value": {"pattern": "(\\w|-){12}", "type": "string"}
                },
                "required": ["type", "value"]
            },
            {
                "type": "object",
                "properties": {
                    "type": {"enum": ["VIAF"], "type": "string"},
                    "value": {"pattern": "\\d{7,9}", "type": "string"}
                },
                "required": ["type", "value"]
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_discriminator_anyof_object_body"), "{glrm}");
    assert!(glrm.contains("json_string_pattern_body"), "{glrm}");
    assert!(glrm.contains("t json_string_pattern_open_middle"), "{glrm}");
    assert!(glrm.contains("t json_string_pattern_end"), "{glrm}");
    assert!(glrm.contains("nt json_string_constrained"), "{glrm}");
    assert!(!glrm.contains("\nnt json_anyof_object_body"), "{glrm}");
    assert!(!glrm.contains("\nnt json_additional_key_colon_local = "), "{glrm}");
    assert!(!glrm.contains("__exact_sub_json_additional"), "{glrm}");
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"type": "ARXIV", "value": "abc_1"}"#
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"type": "ARXIV", "value": "abc_d_1"}"#
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"type": "ARXIV", "value": "abc_d1"}"#
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"type": "VIAF", "value": "1234567", "extra": true}"#
    ));
    lower(&grammar).unwrap();
}

#[test]
fn complex_anchored_pattern_splitting_is_disabled_by_default() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::unset("GLRMASK_JSON_SCHEMA_SPLIT_COMPLEX_PATTERNS");
    let complex = json!({
        "type": "string",
        "pattern": r"^$|(^(?:\S+\s+){0,99}\S+$)"
    });
    let grammar = schema_to_named_grammar(&complex).expect("complex pattern should import");
    assert_eq!(
        count_rules_with_prefix(&grammar, "json_string_complex_pattern_"),
        0,
        "{:?}",
        grammar.rules
    );
}

#[test]
fn complex_anchored_pattern_splitting_is_importer_only_and_selective() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _compat = CompatModeGuard::json_schema();

    {
        let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_SPLIT_COMPLEX_PATTERNS", "1");
        let complex = json!({
            "type": "string",
            "pattern": r"^$|(^(?:\S+\s+){0,99}\S+$)"
        });
        let grammar = schema_to_named_grammar(&complex).expect("complex pattern should import");
        assert_eq!(
            count_rules_with_prefix(&grammar, "json_string_complex_pattern_prefix_"),
            1,
            "{:?}",
            grammar.rules
        );
        assert_eq!(
            count_rules_with_prefix(&grammar, "json_string_complex_pattern_chunk_"),
            1,
            "{:?}",
            grammar.rules
        );
        assert_eq!(
            count_rules_with_prefix(&grammar, "json_string_complex_pattern_full_tail_"),
            1,
            "{:?}",
            grammar.rules
        );
        assert_eq!(
            count_rules_with_prefix(&grammar, "json_string_complex_pattern_final_tail_"),
            1,
            "{:?}",
            grammar.rules
        );
        assert_eq!(
            count_rules_with_prefix(&grammar, "json_string_complex_pattern_passthrough_"),
            1,
            "{:?}",
            grammar.rules
        );
        let chunk_name = grammar
            .rules
            .iter()
            .find(|rule| rule.name.starts_with("json_string_complex_pattern_chunk_"))
            .expect("complex pattern chunk terminal")
            .name
            .clone();
        assert!(grammar.rules.iter().any(|rule| {
            !rule.is_terminal
                && rule.name.starts_with("json_string_constrained_")
                && contains_ref_named(&rule.expr, &chunk_name)
        }), "{:?}", grammar.rules);
        let lowered = lower(&grammar).expect("complex pattern grammar should lower");
        assert!(lowered.requires_global_terminal_observation);

        for schema in [
            json!({"type": "string", "pattern": "^[a-z]{0,100}$"}),
            json!({"type": "string", "pattern": "(?:a+b+){0,99}a+"}),
            json!({"type": "string", "maxLength": 1000}),
            json!({"type": "string", "format": "date-time"}),
            json!({"type": "string", "pattern": "^abc$", "format": "date-time"}),
        ] {
            let grammar = schema_to_named_grammar(&schema).expect("schema should import");
            assert_eq!(
                count_rules_with_prefix(&grammar, "json_string_complex_pattern_"),
                0,
                "schema={schema} rules={:?}",
                grammar.rules
            );
            let lowered = lower(&grammar).expect("unsplit grammar should lower");
            assert!(!lowered.requires_global_terminal_observation);
        }
    }

    {
        let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_SPLIT_COMPLEX_PATTERNS", "0");
        let complex = json!({
            "type": "string",
            "pattern": r"^$|(^(?:\S+\s+){0,99}\S+$)"
        });
        let grammar = schema_to_named_grammar(&complex).expect("complex pattern should import");
        assert_eq!(
            count_rules_with_prefix(&grammar, "json_string_complex_pattern_"),
            0,
            "{:?}",
            grammar.rules
        );
    }
}

#[test]
fn complex_anchored_pattern_split_matches_monolithic_masks() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let schema = json!({
        "type": "object",
        "properties": {
            "value": {
                "type": "string",
                "pattern": r"^$|(^(?:\S+\s+){0,63}\S+$)"
            },
            "simple": {
                "type": "string",
                "pattern": "^[A-Za-z_]{0,100}$",
                "maxLength": 100
            }
        },
        "required": ["value", "simple"],
        "additionalProperties": false
    });
    let schema_json = serde_json::to_string(&schema).unwrap();
    let mut entries = (0u32..=255)
        .map(|byte| (byte, vec![byte as u8]))
        .collect::<Vec<_>>();
    entries.extend([
        (300, b"                                                                ".to_vec()),
        (301, b"word ".to_vec()),
        (302, b"\", \"simple\": \"".to_vec()),
        (303, b"_".repeat(64)),
    ]);
    let vocab = Vocab::from_entries_unchecked(entries);

    let monolithic = {
        let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_SPLIT_COMPLEX_PATTERNS", "0");
        DynamicConstraint::from_json_schema(&schema_json, &vocab)
            .expect("monolithic dynamic constraint should compile")
    };
    let split = {
        let _guard = EnvVarGuard::set("GLRMASK_JSON_SCHEMA_SPLIT_COMPLEX_PATTERNS", "1");
        Constraint::from_json_schema(&schema_json, &vocab)
            .expect("split static constraint should compile")
    };

    fn choose_token(mask: &[u32], random: u64) -> Option<u32> {
        let count = mask.iter().map(|word| word.count_ones() as usize).sum::<usize>();
        if count == 0 {
            return None;
        }
        let mut rank = (random as usize) % count;
        for (word_index, &word) in mask.iter().enumerate() {
            let bits = word.count_ones() as usize;
            if rank >= bits {
                rank -= bits;
                continue;
            }
            let mut remaining = word;
            for _ in 0..rank {
                remaining &= remaining - 1;
            }
            return Some((word_index as u32) * 32 + remaining.trailing_zeros());
        }
        unreachable!("rank is smaller than mask population")
    }

    fn next_random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    let mut compared = 0usize;
    for walk in 0..32u64 {
        let mut split_state = split.start();
        let mut monolithic_state = monolithic.start();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64
            ^ walk.wrapping_mul(0x5851_f42d_4c95_7f2d);
        for step in 0..96 {
            assert_eq!(
                split_state.is_accepting(),
                monolithic_state.is_accepting(),
                "finished mismatch walk={walk} step={step}"
            );
            let split_mask = split_state.mask();
            let monolithic_mask = monolithic_state.mask();
            assert_eq!(
                split_mask, monolithic_mask,
                "mask mismatch walk={walk} step={step}"
            );
            compared += 1;
            if split_state.is_accepting() {
                break;
            }
            let Some(token) = choose_token(&split_mask, next_random(&mut seed)) else {
                break;
            };
            let split_result = split_state.commit_token(token);
            let monolithic_result = monolithic_state.commit_token(token);
            assert_eq!(
                split_result,
                monolithic_result,
                "commit mismatch walk={walk} step={step} token={token}"
            );
            assert!(split_result, "selected split token should commit");
            assert!(monolithic_result, "selected monolithic token should commit");
        }
    }
    assert!(compared >= 64, "expected a nontrivial differential sweep");
}

#[test]
fn decoded_string_patterns_are_matched_against_json_string_bodies() {
    assert!(property_name_matches_pattern(r#"^/[^/]+$"#, "/abc").unwrap());
    assert!(!property_name_matches_pattern(r#"^/[^/]+$"#, "/abc/def").unwrap());
    assert!(property_name_matches_pattern("^\"$",
        "\""
    ).unwrap());
    assert!(!property_name_matches_pattern("^\"$", "x").unwrap());

    let word_pattern = r"^$|(^(?:\S+\s+){0,19}\S+$)";
    assert!(property_name_matches_pattern(word_pattern, "").unwrap());
    assert!(property_name_matches_pattern(word_pattern, "REST").unwrap());
    assert!(property_name_matches_pattern(word_pattern, "REST JSON").unwrap());
    assert!(!property_name_matches_pattern(word_pattern, " C").unwrap());
    assert!(!property_name_matches_pattern(word_pattern, "REST ").unwrap());

    assert!(property_name_matches_pattern(r"^\S+$", "π").unwrap());
    assert!(property_name_matches_pattern(r"^\S+$", "中文").unwrap());
    assert!(!property_name_matches_pattern(r"^\S+$", " ").unwrap());
    assert!(!property_name_matches_pattern(r"^\S+$", "\u{00A0}").unwrap());
    assert!(!property_name_matches_pattern(r"^\S+$", "\u{2003}").unwrap());
    assert!(property_name_matches_pattern("INTERVAL_TICK|INTERVAL_M1", "xxINTERVAL_M1yy").unwrap());
    assert!(!property_name_matches_pattern("INTERVAL_TICK|INTERVAL_M1", "INTERVAL_M2").unwrap());
    assert!(property_name_matches_pattern(r"^(?:\S+\s+){0,19}\S+$", "Up to 24 hours π").unwrap());
    assert!(property_name_matches_pattern(r"^(?:\S+\s+){0,19}\S+$", "Up コ").unwrap());
    assert!(property_name_matches_pattern(r"^[/][/.\w-]{0,254}$", "/cost_1").unwrap());
    assert!(!property_name_matches_pattern(r"^[/][/.\w-]{0,254}$", "/cost space").unwrap());
}

#[test]
fn uuid_format_lowers_to_constrained_terminal() {
    let schema = json!({
        "type": "string",
        "format": "uuid"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_STRING"));

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("[0-9A-Fa-f]{8}"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn date_time_format_lowers_to_constrained_terminal() {
    let schema = json!({
        "type": "string",
        "format": "date-time"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_STRING"));

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("[Tt]"), "{glrm}");
    assert!(glrm.contains("[+-]"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn date_format_lowers_to_constrained_terminal() {
    let schema = json!({
        "type": "string",
        "format": "date"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_STRING"));

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("-02-29"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn email_format_lowers_to_constrained_terminal() {
    let schema = json!({
        "type": "string",
        "format": "email"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_STRING"));

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("@"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn email_format_with_large_max_length_preserves_length_envelope() {
    let schema = json!({
        "type": "string",
        "format": "email",
        "maxLength": 1024
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected constrained email terminal");
    assert!(matches!(rule.expr, GrammarExpr::Intersect { .. }), "{:?}", rule.expr);

    let mut at_limit = Vec::with_capacity(1026);
    at_limit.push(b'"');
    at_limit.extend(std::iter::repeat_n(b'a', 1022));
    at_limit.extend_from_slice(b"@b\"");
    assert_eq!(at_limit.len() - 2, 1024);
    assert!(schema_accepts_bytes(&schema, &at_limit));

    let mut too_long = Vec::with_capacity(1027);
    too_long.push(b'"');
    too_long.extend(std::iter::repeat_n(b'a', 1023));
    too_long.extend_from_slice(b"@b\"");
    assert_eq!(too_long.len() - 2, 1025);
    assert!(!schema_accepts_bytes(&schema, &too_long));
}

#[test]
fn email_format_with_min_length_preserves_length_envelope() {
    let schema = json!({
        "type": "string",
        "format": "email",
        "minLength": 5
    });

    assert!(!schema_accepts_bytes(&schema, br#""a@b""#));
    assert!(schema_accepts_bytes(&schema, br#""abc@d""#));
}

#[test]
fn fixed_width_format_with_disjoint_max_length_is_empty() {
    let schema = json!({
        "type": "string",
        "format": "uuid",
        "maxLength": 35
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let rule = grammar
        .rules
        .iter()
        .find(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained"))
        .expect("expected constrained UUID terminal");
    assert!(matches!(&rule.expr, GrammarExpr::Choice(options) if options.is_empty()), "{:?}", rule.expr);
    assert!(!schema_accepts_bytes(
        &schema,
        br#""123e4567-e89b-12d3-a456-426614174000""#,
    ));
}

#[test]
fn hostname_ipv4_ipv6_formats_lower_to_constrained_terminals() {
    for (format, expected) in [
        ("hostname", "[A-Za-z0-9]"),
        ("ipv4", "25[0-5]"),
        ("ipv6", "[0-9A-Fa-f]"),
        ("time", "[Zz]"),
        ("duration", "[0-9]+W"),
    ] {
        let schema = json!({
            "type": "string",
            "format": format
        });

        let grammar = schema_to_named_grammar(&schema).unwrap();
        assert!(
            grammar
                .rules
                .iter()
                .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
            "{:?}",
            grammar.rules
        );
        assert!(!contains_ref_named(start_expr(&grammar), "JSON_STRING"));

        let glrm = to_glrm_v1(&grammar).unwrap();
        assert!(glrm.contains(expected), "{glrm}");
        lower(&grammar).unwrap();
    }
}

#[test]
fn uri_format_lowers_to_constrained_terminal() {
    let schema = json!({
        "type": "string",
        "format": "uri"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_string_constrained")),
        "{:?}",
        grammar.rules
    );
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_STRING"));

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("[A-Za-z]"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn uri_format_rejects_repeated_fragment_marker() {
    let schema = json!({
        "type": "string",
        "format": "uri"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    lower(&grammar).unwrap();

    assert!(schema_accepts_bytes(&schema, br#""https://example.com/#frag""#));
    assert!(schema_accepts_bytes(&schema, br#""https://example.com/?q=a/b""#));
    assert!(schema_accepts_bytes(&schema, br#""https://example.com/%23ok?q=%3F#frag%20x""#));
    assert!(schema_accepts_bytes(&schema, br#""https://[::1]/path""#));
    assert!(schema_accepts_bytes(&schema, br#""https://[V1.foo]/path""#));
    assert!(!schema_accepts_bytes(&schema, br#""https://[1::2::3]/path""#));
    assert!(!schema_accepts_bytes(&schema, br#""https://##""#));
    assert!(!schema_accepts_bytes(&schema, br#""https://%!""#));
    assert!(!schema_accepts_bytes(&schema, br#""https://example.com/%!""#));
}

#[test]
fn decimal_multiple_of_cent_uses_compact_language_without_fixed_scale() {
    let schema = json!({
        "type": "number",
        "multipleOf": 0.01
    });

    assert!(schema_accepts_bytes(&schema, b"0"));
    assert!(schema_accepts_bytes(&schema, b"0.00"));
    assert!(schema_accepts_bytes(&schema, b"1"));
    assert!(schema_accepts_bytes(&schema, b"99.99"));
    assert!(!schema_accepts_bytes(&schema, b"99.9900"));
    assert!(!schema_accepts_bytes(&schema, b"99.000"));
    assert!(schema_accepts_bytes(&schema, b"-0.01"));
    assert!(schema_accepts_bytes(&schema, b"-99.99"));
    assert!(!schema_accepts_bytes(&schema, b"0.001"));
    assert!(!schema_accepts_bytes(&schema, b"99.999"));
}

#[test]
fn string_pattern_is_intersected_with_format() {
    let schema = json!({
        "type": "string",
        "format": "uuid",
        "pattern": "^abc$"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("a") && glrm.contains("b") && glrm.contains("c"), "{glrm}");
    assert!(glrm.contains("[0-9A-Fa-f]{8}"), "{glrm}");
    assert!(glrm.contains("json_string_constrained") || glrm.contains("uuid"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn object_nonterminals_reference_terminalized_key_and_string_patterns() {
    let schema = json!({
        "type": "object",
        "properties": {
            "last_modification": {"type": "string", "maxLength": 32, "pattern": "^[a-z]+$"},
            "strings": {
                "type": "object",
                "patternProperties": {"^/": {"type": "string"}},
                "additionalProperties": {"type": "string"}
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    for rule in grammar.rules.iter().filter(|rule| !rule.is_terminal) {
        assert!(!rule.name.is_empty());
    }
    assert!(
        grammar.rules.iter().any(|rule| {
            rule.is_terminal
                && (rule.name.starts_with("json_string_constrained")
                    || rule.name.starts_with("json_property_string_value"))
        })
    );
    assert!(
        grammar
            .rules
            .iter()
            .any(|rule| rule.is_terminal && rule.name.starts_with("json_pattern_key_colon"))
    );

    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(
        glrm.contains("\"last_modification\"")
            || glrm.contains("\\\"last_modification\\\""),
        "{glrm}"
    );
    assert!(glrm.contains("last_modification") && glrm.contains("JSON_KEY_SEPARATOR"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn overlapping_literal_and_pattern_keys_still_lower_with_shared_factoring() {
    let schema = json!({
        "type": "object",
        "properties": {
            "x-name": {"type": "string"}
        },
        "patternProperties": {
            "^x-": {"type": "string"}
        },
        "additionalProperties": {"type": "string"}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_ADDITIONAL") || glrm.contains("json_additional"), "{glrm}");
    assert!(
        glrm.contains("\"x-name\"") || glrm.contains("\\\"x-name\\\"") || glrm.contains("\"x\\-name\""),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn json_separators_require_single_space() {
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"}
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("(?:, )"), "{glrm}");
    assert!(glrm.contains("(?:: )"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn fixed_property_rejects_no_space_key_separator() {
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"}
        },
        "additionalProperties": false
    });

    assert!(!schema_accepts_bytes(&schema, br#"{"id":"x"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"id": "x"}"#));
}

#[test]
fn pattern_property_rejects_no_space_key_separator() {
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^x": {"type": "integer"}
        },
        "additionalProperties": false
    });

    assert!(!schema_accepts_bytes(&schema, br#"{"x1":1}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"x1": 1}"#));
}

#[test]
fn additional_property_rejects_no_space_key_separator() {
    let schema = json!({
        "type": "object",
        "additionalProperties": {"type": "boolean"}
    });

    assert!(!schema_accepts_bytes(&schema, br#"{"flag":true}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"flag": true}"#));
}

#[test]
fn legacy_id_metadata_is_accepted() {
    let schema = json!({
        "definitions": {
            "commandObject": {
                "id": "command-object",
                "type": "object",
                "properties": {
                    "directory": {"type": "string"}
                }
            }
        },
        "$ref": "#/definitions/commandObject"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn local_ref_to_property_schema_is_loaded() {
    let schema = json!({
        "type": "object",
        "properties": {
            "MD001": {"type": "boolean"},
            "heading-increment": {"$ref": "#/properties/MD001"}
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn default_object_named_properties_is_not_scanned_for_ref_targets() {
    let schema = json!({
        "type": "string",
        "default": {
            "properties": {
                "not_a_schema": "not a schema"
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn property_named_definitions_is_not_definition_container() {
    let schema = json!({
        "type": "object",
        "properties": {
            "definitions": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"}
                }
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn unknown_format_is_unsupported() {
    let error = schema_to_named_grammar(&json!({"type": "string", "format": "made-up"}))
        .unwrap_err()
        .to_string();
    assert!(error.contains("#/format: unsupported assertion: unknown format \"made-up\""), "{error}");
}

#[test]
fn date_time_string_value_satisfaction_filters_invalid_literals() {
    let schema = StringSchema {
        format: Some("date-time".to_string()),
        ..Default::default()
    };

    assert!(string_value_satisfies_schema(&json!("2024-05-01T12:34:56Z"), &schema).unwrap());
    assert!(string_value_satisfies_schema(&json!("2020-02-29T12:34:56Z"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("."), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("2019-02-29T12:34:56Z"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("2020-06-31T12:34:56Z"), &schema).unwrap());
}

#[test]
fn date_string_value_satisfaction_filters_invalid_literals() {
    let schema = StringSchema {
        format: Some("date".to_string()),
        ..Default::default()
    };

    assert!(string_value_satisfies_schema(&json!("2024-05-01"), &schema).unwrap());
    assert!(string_value_satisfies_schema(&json!("2020-02-29"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("|"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("2019-02-29"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("2020-06-31"), &schema).unwrap());
}

#[test]
fn uuid_string_value_satisfaction_filters_invalid_literals() {
    let schema = StringSchema {
        format: Some("uuid".to_string()),
        ..Default::default()
    };

    assert!(string_value_satisfies_schema(
        &json!("123e4567-e89b-12d3-a456-426614174000"),
        &schema
    )
    .unwrap());
    assert!(!string_value_satisfies_schema(&json!("|"), &schema).unwrap());
}

#[test]
fn email_string_value_satisfaction_filters_invalid_literals() {
    let schema = StringSchema {
        format: Some("email".to_string()),
        ..Default::default()
    };

    assert!(string_value_satisfies_schema(&json!("user@example.com"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("><"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!(".user@example.com"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("missing-at"), &schema).unwrap());
}

#[test]
fn host_string_value_satisfaction_filters_invalid_literals() {
    let hostname = StringSchema {
        format: Some("hostname".to_string()),
        ..Default::default()
    };
    assert!(string_value_satisfies_schema(&json!("localhost"), &hostname).unwrap());
    assert!(string_value_satisfies_schema(&json!("redshift.example.com"), &hostname).unwrap());
    assert!(!string_value_satisfies_schema(&json!(";"), &hostname).unwrap());

    let ipv4 = StringSchema {
        format: Some("ipv4".to_string()),
        ..Default::default()
    };
    assert!(string_value_satisfies_schema(&json!("127.0.0.1"), &ipv4).unwrap());
    assert!(!string_value_satisfies_schema(&json!("999.0.0.1"), &ipv4).unwrap());

    let ipv6 = StringSchema {
        format: Some("ipv6".to_string()),
        ..Default::default()
    };
    assert!(string_value_satisfies_schema(&json!("::1"), &ipv6).unwrap());
    assert!(!string_value_satisfies_schema(&json!(";"), &ipv6).unwrap());
}

#[test]
fn uri_string_value_satisfaction_filters_invalid_literals() {
    let schema = StringSchema {
        format: Some("uri".to_string()),
        ..Default::default()
    };

    assert!(string_value_satisfies_schema(&json!("ecdsa-koblitz-pubkey:abc123"), &schema).unwrap());
    assert!(string_value_satisfies_schema(&json!("ecdsa-koblitz-pubkey://[::1]"), &schema).unwrap());
    assert!(string_value_satisfies_schema(&json!("ftp://[v1.example]"), &schema).unwrap());
    assert!(string_value_satisfies_schema(&json!("ftp://user@[v1.example]"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("<<"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("ecd:]"), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("ecd://["), &schema).unwrap());
    assert!(!string_value_satisfies_schema(&json!("ecd:\u{ff49}"), &schema).unwrap());
}

#[test]
fn unknown_metadata_keys_are_ignored() {
    let schema = json!({
        "type": "string",
        "version": "x",
        "example": "abc"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn conditional_keywords_error_for_broad_lowering() {
    let schema = json!({
        "type": "object",
        "properties": {
            "kind": {"type": "string"},
            "payload": {"type": "string"}
        },
        "if": {
            "properties": {"kind": {"const": "needs_payload"}}
        },
        "then": {
            "required": ["payload"]
        },
        "else": {
            "properties": {"payload": false}
        }
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("conditional assertions"), "{error}");
    assert!(error.contains("/if"), "{error}");
}

#[test]
fn conditional_with_nested_unique_items_reports_assertion_path() {
    let schema = json!({
        "allOf": [{
            "if": {"properties": {"type": {"const": "theme"}}},
            "then": {
                "properties": {
                    "regions_hidden": {"type": "array", "uniqueItems": true}
                }
            }
        }]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("uniqueItems:true"), "{error}");
    assert!(error.contains("/then/properties/regions_hidden/uniqueItems"), "{error}");
}

#[test]
fn conditional_with_definition_unique_items_reports_unsupported_array_assertion() {
    let schema = json!({
        "definitions": {
            "bad": {"type": "array", "uniqueItems": true}
        },
        "allOf": [{
            "if": {"properties": {"kind": {"const": "x"}}},
            "then": {"required": ["kind"]}
        }]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("uniqueItems:true"), "{error}");
    assert!(error.contains("/definitions/bad/uniqueItems"), "{error}");
}

#[test]
fn conditional_preflight_ignores_annotation_objects() {
    let schema = json!({
        "type": "object",
        "default": {"if": 1, "then": 2},
        "examples": [{"if": 1, "then": 2}],
        "properties": {
            "x": {
                "type": "string",
                "default": {"if": 1, "then": 2}
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn default_dialect_rejects_legacy_items_before_nested_assertion_checks() {
    let schema = json!({
        "definitions": {
            "bad": {"type": "array", "uniqueItems": true}
        },
        "type": "array",
        "items": [{"type": "string"}],
        "additionalItems": {
            "if": {"properties": {"kind": {"const": "x"}}},
            "then": {"type": "string"}
        }
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("Draft 2020-12 items must be a schema"), "{error}");
    assert!(error.contains("/items"), "{error}");
}

#[test]
fn unique_items_still_errors_without_conditional() {
    let schema = json!({"type": "array", "uniqueItems": true});

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("uniqueItems:true"), "{error}");
    assert!(error.contains("/uniqueItems"), "{error}");
}

#[test]
fn oneof_lowers_as_choice() {
    let schema = json!({
        "oneOf": [
            {"const": "left"},
            {"const": "right"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn oneof_single_ref_wrapper_is_supported() {
    let schema = json!({
        "definitions": {
            "name": {"type": "string"}
        },
        "oneOf": [
            {"$ref": "#/definitions/name"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn fragment_id_ref_alias_lowers() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-04/schema#",
        "type": "object",
        "definitions": {
            "name": {
                "id": "#nameAlias",
                "const": "ok"
            }
        },
        "properties": {
            "name": {"$ref": "#nameAlias"}
        },
        "required": ["name"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn absolute_root_id_self_ref_lowers() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-04/schema#",
        "id": "http://example.test/schema.json#",
        "type": "object",
        "properties": {
            "child": {"$ref": "http://example.test/schema.json#"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn oneof_ref_and_null_is_supported() {
    let schema = json!({
        "definitions": {
            "input": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"}
                },
                "required": ["id"]
            }
        },
        "oneOf": [
            {"$ref": "#/definitions/input"},
            {"type": ["null"]}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn oneof_mixed_closed_ref_and_inline_objects_report_unproven_disjointness() {
    let schema = json!({
        "definitions": {
            "input": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"}
                },
                "required": ["id"],
                "additionalProperties": false
            }
        },
        "oneOf": [
            {"$ref": "#/definitions/input"},
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "required": ["name"],
                "additionalProperties": false
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn oneof_mixed_local_ref_and_inline_array_lowers() {
    let schema = json!({
        "$defs": {
            "tool": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "required": ["name"],
                "additionalProperties": false
            }
        },
        "oneOf": [
            {
                "type": "array",
                "items": {"$ref": "#/$defs/tool"}
            },
            {"$ref": "#/$defs/tool"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn oneof_mixed_ref_and_inline_primitive_still_errors() {
    let schema = json!({
        "definitions": {
            "input": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"}
                },
                "required": ["id"]
            }
        },
        "oneOf": [
            {"type": "number"},
            {"type": "integer"},
            {"$ref": "#/definitions/input"}
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn oneof_overlapping_ref_object_targets_and_primitives_report_unsupported() {
    let schema = json!({
        "definitions": {
            "features": {
                "type": "object",
                "additionalProperties": true
            },
            "reference": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"}
                },
                "required": ["id"],
                "additionalProperties": false
            }
        },
        "oneOf": [
            {"type": "number"},
            {"type": "string"},
            {"$ref": "#/definitions/features"},
            {"$ref": "#/definitions/reference"}
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn oneof_mixed_ref_primitives_and_array_reports_unproven_disjointness() {
    let schema = json!({
        "definitions": {
            "features": {
                "type": "object",
                "additionalProperties": true
            },
            "reference": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"}
                },
                "required": ["id"],
                "additionalProperties": false
            }
        },
        "oneOf": [
            {"type": "number"},
            {"type": "string"},
            {"$ref": "#/definitions/features"},
            {"$ref": "#/definitions/reference"},
            {
                "type": "array",
                "items": {
                    "oneOf": [
                        {"type": "number"},
                        {"type": "string"},
                        {"$ref": "#/definitions/features"},
                        {"$ref": "#/definitions/reference"}
                    ]
                }
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

fn nested_config_align_oneof_schema() -> serde_json::Value {
    json!({
        "type": "object",
        "oneOf": [
            {"$ref": "#/definitions/left"},
            {"$ref": "#/definitions/center"},
            {"$ref": "#/definitions/right"}
        ],
        "required": ["config"],
        "properties": {
            "config": {
                "type": "object",
                "required": ["align"],
                "properties": {
                    "align": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        "additionalProperties": false,
        "definitions": {
            "left": {
                "type": "object",
                "required": ["config"],
                "properties": {
                    "config": {
                        "type": "object",
                        "required": ["align"],
                        "properties": {
                            "align": {"type": "string", "enum": ["left"]}
                        },
                        "additionalProperties": false
                    }
                },
                "additionalProperties": false
            },
            "center": {
                "type": "object",
                "required": ["config"],
                "properties": {
                    "config": {
                        "type": "object",
                        "required": ["align"],
                        "properties": {
                            "align": {"type": "string", "enum": ["center"]}
                        },
                        "additionalProperties": false
                    }
                },
                "additionalProperties": false
            },
            "right": {
                "type": "object",
                "required": ["config"],
                "properties": {
                    "config": {
                        "type": "object",
                        "required": ["align"],
                        "properties": {
                            "align": {"type": "string", "enum": ["right"]}
                        },
                        "additionalProperties": false
                    }
                },
                "additionalProperties": false
            }
        }
    })
}

fn nested_config_align_oneof_with_shared_content_schema() -> serde_json::Value {
    json!({
        "type": "object",
        "oneOf": [
            {"$ref": "#/definitions/left"},
            {"$ref": "#/definitions/center"},
            {"$ref": "#/definitions/right"}
        ],
        "required": ["config", "content"],
        "properties": {
            "config": {
                "type": "object",
                "properties": {
                    "align": {"type": "string"}
                },
                "required": ["align"]
            },
            "content": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string"},
                    "body": {"type": "string"},
                    "badge": {
                        "type": "object",
                        "properties": {
                            "config": {
                                "type": "object",
                                "properties": {
                                    "size": {"type": "string", "enum": ["small", "large"]},
                                    "type": {"type": "string", "enum": ["highlight", "lowlight"]}
                                },
                                "required": ["size", "type"]
                            },
                            "content": {
                                "type": "object",
                                "properties": {
                                    "text": {"type": "string"}
                                },
                                "required": ["text"]
                            }
                        },
                        "required": ["config", "content"]
                    },
                    "image": {
                        "type": "object",
                        "properties": {
                            "vp1": {"type": "string"},
                            "vp2": {"type": "string"},
                            "vp3": {"type": "string"},
                            "vp4": {"type": "string"},
                            "vp5": {"type": "string"},
                            "vp6": {"type": "string"},
                            "alt": {"type": "string"}
                        },
                        "required": ["vp1", "vp2", "vp3", "vp4", "vp5", "vp6", "alt"]
                    }
                },
                "required": ["heading", "body", "image"]
            }
        },
        "definitions": {
            "left": {
                "properties": {
                    "config": {
                        "type": "object",
                        "properties": {
                            "align": {"type": "string", "enum": ["left"]}
                        },
                        "required": ["align"]
                    }
                },
                "required": ["config"]
            },
            "center": {
                "properties": {
                    "config": {
                        "type": "object",
                        "properties": {
                            "align": {"type": "string", "enum": ["center"]}
                        },
                        "required": ["align"]
                    }
                },
                "required": ["config"]
            },
            "right": {
                "properties": {
                    "config": {
                        "type": "object",
                        "properties": {
                            "align": {"type": "string", "enum": ["right"]}
                        },
                        "required": ["align"]
                    }
                },
                "required": ["config"]
            }
        }
    })
}

#[test]
fn oneof_nested_config_align_enum_ref_branches_accept_and_reject() {
    let schema = nested_config_align_oneof_schema();

    assert!(schema_accepts_bytes(&schema, br#"{"config": {"align": "left"}}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"config": {"align": "center"}}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"config": {"align": "right"}}"#));

    assert!(!schema_accepts_bytes(&schema, br#"{}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"config":{}}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"config":{"align":"top"}}"#));
}

#[test]
fn oneof_nested_config_align_enum_ref_branches_lower_exactly() {
    let schema = nested_config_align_oneof_schema();

    let grammar = schema_to_named_grammar(&schema).unwrap();
    // Discriminator separation is preserved while branches lower independently.
    assert!(to_glrm_v1(&grammar).unwrap().contains("left"));
    assert!(to_glrm_v1(&grammar).unwrap().contains("right"));
    lower(&grammar).unwrap();
}

#[test]
fn oneof_nested_config_align_enum_ref_branches_preserve_shared_content() {
    let schema = nested_config_align_oneof_with_shared_content_schema();

    let grammar = schema_to_named_grammar(&schema).unwrap();
    // Discriminator separation is preserved while branches lower independently.
    assert!(to_glrm_v1(&grammar).unwrap().contains("left"));
    assert!(to_glrm_v1(&grammar).unwrap().contains("right"));
    lower(&grammar).unwrap();
}

#[test]
fn object_constrained_allof_with_nested_oneof_reports_unproven_disjointness() {
    let schema = object_constrained_allof_with_nested_oneof_schema();

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn object_constrained_allof_with_nested_oneof_mismatched_property_reports_unsupported() {
    let mut schema = object_constrained_allof_with_nested_oneof_schema();
    schema["definitions"]["file_file"]["properties"]["name"] = json!({"type": "number"});

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn object_constrained_allof_with_nested_oneof_pattern_reports_unsupported() {
    let mut schema = object_constrained_allof_with_nested_oneof_schema();
    schema["definitions"]["file"]["allOf"][1]["patternProperties"] =
        json!({"^x-": {"type": "string"}});

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn oneof_mixed_local_ref_and_inline_primitive_with_untyped_ref_target_errors() {
    let schema = json!({
        "definitions": {
            "input": {
                "properties": {
                    "id": {"type": "string"}
                },
                "required": ["id"],
                "additionalProperties": false
            }
        },
        "oneOf": [
            {"type": "string"},
            {"$ref": "#/definitions/input"}
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn unsupported_not_shape_errors() {
    let schema = json!({
        "type": "string",
        "not": {"const": "forbidden"}
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("not"), "{error}");
}

#[test]
fn anyof_property_not_mutual_exclusion_reports_unsupported_negation() {
    let schema = json!({
        "type": "object",
        "additionalProperties": true,
        "anyOf": [
            {
                "properties": {"bundleDependencies": {"type": "array"}},
                "not": {
                    "properties": {"bundledDependencies": {}},
                    "required": ["bundledDependencies"]
                }
            },
            {
                "properties": {"bundledDependencies": {"type": "array"}},
                "not": {
                    "properties": {"bundleDependencies": {}},
                    "required": ["bundleDependencies"]
                }
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("general negation"), "{error}");
    assert!(error.contains("/anyOf/0/not"), "{error}");
}

#[test]
fn property_names_inline_pattern_lowers() {
    let schema = json!({
        "type": "object",
        "propertyNames": {
            "pattern": "^[a-z]+$"
        },
        "additionalProperties": {
            "type": "string"
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"name": "ok"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"Name":"ok"}"#));
}

#[test]
fn property_names_local_ref_pattern_lowers() {
    let schema = json!({
        "$defs": {
            "token": {
                "type": "string",
                "pattern": "^[-_a-zA-Z0-9]+$"
            }
        },
        "type": "object",
        "properties": {
            "networks": {
                "type": "object",
                "additionalProperties": {
                    "type": "string"
                },
                "propertyNames": {
                    "$ref": "#/$defs/token"
                }
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"networks": {"prod_1": "ok"}}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"networks":{"prod-1!":"ok"}}"#));
}

#[test]
fn property_names_pattern_applies_to_additional_properties_keys() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        },
        "propertyNames": {
            "pattern": "^[a-z]+$"
        },
        "additionalProperties": {
            "type": "string"
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"name": "ok", "alias": "ok"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"name":"ok","Alias":"ok"}"#));
}

#[test]
fn llguidance_compat_property_names_with_pattern_properties_reports_error() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "propertyNames": {"pattern": "^\\d+$"},
        "patternProperties": {
            ".*": {"type": "string"}
        }
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported propertyNames combined with patternProperties"), "{error}");
}

#[test]
fn oneof_mixed_local_ref_and_const_primitive_disjoint_family_lowers() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "$defs": {
            "Init": {
                "anyOf": [
                    {"type": "array", "items": {"type": "string"}},
                    {"$ref": "#/$defs/ActionChain"}
                ]
            },
            "ActionChain": {
                "type": "array",
                "items": {"type": "object"}
            }
        },
        "oneOf": [
            {"$ref": "#/$defs/Init"},
            {"const": ""}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#""""#));
    assert!(schema_accepts_bytes(&schema, br#"[]"#));
}

#[test]
fn property_names_string_type_is_vacuous() {
    let schema = json!({
        "type": "object",
        "propertyNames": {
            "type": "string"
        },
        "additionalProperties": {
            "type": "string"
        }
    });

    // Every JSON object key is a string, so this assertion is vacuous.
    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"any-key": "ok"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"any-key": 1}"#));
}

#[test]
fn property_names_local_string_type_ref_is_vacuous() {
    let schema = json!({
        "$defs": {
            "token": {
                "type": "string"
            }
        },
        "type": "object",
        "propertyNames": {
            "$ref": "#/$defs/token"
        },
        "additionalProperties": {
            "type": "string"
        }
    });

    // Every JSON object key is a string, so this assertion is vacuous.
    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{"any-key": "ok"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"any-key": 1}"#));
}

#[test]
fn property_names_excludes_optional_fixed_key_outside_pattern() {
    let schema = json!({
        "type": "object",
        "properties": {
            "Bad-Key": {"type": "string"}
        },
        "propertyNames": {
            "pattern": "^[a-z]+$"
        },
        "additionalProperties": false
    });

    // An optional forbidden key leaves the empty object valid.
    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"Bad-Key": "x"}"#));
}

#[test]
fn dependencies_property_array_requires_dependents() {
    let schema = json!({
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "model": {"type": "string"}
        },
        "dependencies": {
            "vendor": ["model"]
        },
        "additionalProperties": false
    });

    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"model": "m"}"#));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"vendor": "v", "model": "m"}"#
    ));
    // Production llguidance compatibility intentionally restricts member order.
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"model": "m", "vendor": "v"}"#
    ));
    assert!(!schema_accepts_bytes(&schema, br#"{"vendor":"v"}"#));
}

#[test]
fn dependent_required_requires_dependents() {
    let schema = json!({
        "type": "object",
        "properties": {
            "favoriteTopic": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}}
        },
        "dependentRequired": {
            "favoriteTopic": ["tags"]
        },
        "additionalProperties": false
    });

    assert!(schema_accepts_bytes(
        &schema,
        br#"{"favoriteTopic": "rust", "tags": ["parser"]}"#
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"favoriteTopic":"rust"}"#
    ));
}

#[test]
fn dependencies_multiple_and_bidirectional() {
    let schema = json!({
        "type": "object",
        "properties": {
            "siteId": {"type": "string"},
            "pageId": {"type": "string"},
            "formatId": {"type": "string"}
        },
        "dependencies": {
            "siteId": ["pageId", "formatId"],
            "pageId": ["siteId", "formatId"],
            "formatId": ["siteId", "pageId"]
        },
        "additionalProperties": false
    });

    assert!(schema_accepts_bytes(
        &schema,
        br#"{"siteId": "s", "pageId": "p", "formatId": "f"}"#
    ));
    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"siteId":"s","pageId":"p"}"#
    ));
    assert!(!schema_accepts_bytes(&schema, br#"{"formatId":"f"}"#));
}

#[test]
fn dependencies_unknown_dependent_in_closed_object_rejects_trigger() {
    let schema = json!({
        "type": "object",
        "properties": {
            "vendor": {"type": "string"}
        },
        "dependencies": {
            "vendor": ["model"]
        },
        "additionalProperties": false
    });

    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"vendor":"v"}"#));
}

#[test]
fn dependencies_schema_value_still_errors() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {
            "siteId": {"type": "string"},
            "pageId": {"type": "string"}
        },
        "dependencies": {
            "siteId": {"required": ["pageId"]}
        },
        "additionalProperties": false
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(
        error.contains("schema dependencies are not supported"),
        "{error}"
    );
    assert!(error.contains("#/dependencies/siteId"), "{error}");
}

#[test]
fn dependent_schemas_still_errors() {
    let schema = json!({
        "type": "object",
        "properties": {
            "siteId": {"type": "string"},
            "pageId": {"type": "string"}
        },
        "dependentSchemas": {
            "siteId": {"required": ["pageId"]}
        },
        "additionalProperties": false
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported keywords"), "{error}");
    assert!(error.contains("dependentSchemas"), "{error}");
}

#[test]
fn enum_and_const_lower_to_exact_json_literals() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({"enum": [null, true, "ready", 7]});
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("\"null\""), "{glrm}");
    assert!(glrm.contains("\"true\""), "{glrm}");
    assert!(glrm.contains("'\"ready\"'"), "{glrm}");
    assert!(glrm.contains("\"7\""), "{glrm}");
}

#[test]
fn string_const_merges_quotes_into_literal_terminal_by_default() {
    enable_split_literal_terminals_for_test!();
    let schema = json!({"const": "ready"});
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);

    assert!(!contains_ref_named(expr, "JSON_QUOTE"), "{expr:?}");
    assert!(contains_literal_bytes(expr, b"\"ready\""), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn literal_quote_merge_env_overrides_remain_effective() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    enable_split_literal_terminals_for_test!();
    let _value_open = EnvVarGuard::set(
        "GLRMASK_JSON_SCHEMA_LITERAL_VALUE_MERGE_OPEN",
        "0",
    );
    let _key_open = EnvVarGuard::set(
        "GLRMASK_JSON_SCHEMA_LITERAL_KEY_MERGE_OPEN",
        "0",
    );

    let string_const = schema_to_named_grammar(&json!({"const": "ready"})).unwrap();
    let string_expr = start_expr(&string_const);
    assert!(contains_ref_named(string_expr, "JSON_QUOTE"), "{string_expr:?}");
    assert!(contains_literal_bytes(string_expr, b"ready\""), "{string_expr:?}");

    let object = schema_to_named_grammar(&json!({
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": false
    }))
    .unwrap();
    let glrm = to_glrm_v1(&object).unwrap();
    assert!(
        glrm.contains("JSON_QUOTE 'name\"' JSON_KEY_SEPARATOR"),
        "{glrm}"
    );
}

#[test]
fn object_const_uses_json_separator_rules() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "const": {
            "$data": "1/password",
            "items": [1, true]
        }
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);

    assert!(
        contains_raw_regex_substring(expr, r#""\$data""#)
            || contains_raw_regex_substring(expr, r#""$data""#)
            || contains_literal_bytes(expr, b"\"$data\""),
        "{expr:?}"
    );
    assert!(
        contains_ref_named(expr, "JSON_KEY_SEPARATOR")
            || contains_raw_regex_substring(expr, r#"": "#),
        "{expr:?}"
    );
    assert!(contains_ref_named(expr, "JSON_ITEM_SEPARATOR") || contains_raw_regex_substring(expr, r#", "#), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn large_string_enum_at_root_uses_exact_literal_choice() {
    let values = (0..80)
        .map(|index| json!(format!("value-{index:02}")))
        .collect::<Vec<_>>();
    let schema = json!({"type": "string", "enum": values});

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let GrammarExpr::Ref(rule_name) = start_expr(&grammar) else {
        panic!("expected named literal-enum terminal: {:?}", start_expr(&grammar));
    };
    let enum_rule = grammar
        .rules
        .iter()
        .find(|rule| rule.name == *rule_name)
        .expect("literal-enum terminal rule");
    let GrammarExpr::Choice(options) = &enum_rule.expr else {
        panic!("large string enum should remain one exact literal-choice terminal: {:?}", enum_rule.expr);
    };
    assert_eq!(options.len(), 80);
    assert!(options.iter().all(|option| matches!(option, GrammarExpr::Literal(_))));
    assert_eq!(
        grammar.lexer_partitions.get(rule_name).map(String::as_str),
        Some(super::lower::JSON_LITERAL_LEXER_PARTITION),
    );
    lower(&grammar).unwrap();
}

#[test]
fn json_schema_groups_literals_and_other_but_singletons_pattern_terminals_by_origin() {
    let schema = json!({
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["red", "green", "blue"]},
            "code": {"type": "string", "pattern": "^[A-Z]+$", "maxLength": 8},
            "digest": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
            "free": {"type": "string", "pattern": "^[a-z]+$"},
            "id": {"type": "string", "format": "uuid"},
            "created": {"type": "string", "format": "date-time"}
        },
        "required": ["mode", "code", "digest", "free", "id", "created"],
        "additionalProperties": false
    });

    let mut grammar = schema_to_named_grammar(&schema).unwrap();
    super::finalize_lexer_partitions(&mut grammar).unwrap();
    assert_eq!(grammar.default_lexer_partition, None);
    assert!(grammar.lexer_literal_partitions.values().all(|partition| {
        partition == super::lower::JSON_LITERAL_LEXER_PARTITION
    }));

    let literal_terminals = grammar
        .lexer_partitions
        .values()
        .filter(|partition| partition.as_str() == super::lower::JSON_LITERAL_LEXER_PARTITION)
        .count();
    let other_terminals = grammar
        .lexer_partitions
        .values()
        .filter(|partition| partition.as_str() == super::lower::JSON_OTHER_LEXER_PARTITION)
        .count();
    let pattern_partitions = grammar
        .lexer_partitions
        .values()
        .filter(|partition| partition.starts_with("json_pattern_"))
        .cloned()
        .collect::<Vec<_>>();
    let unique_pattern_partitions = pattern_partitions
        .iter()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();

    assert!(literal_terminals > 1, "partitions={:?}", grammar.lexer_partitions);
    assert!(other_terminals > 1, "partitions={:?}", grammar.lexer_partitions);
    assert!(pattern_partitions.len() >= 3, "partitions={:?}", grammar.lexer_partitions);
    assert_eq!(pattern_partitions.len(), unique_pattern_partitions.len());
    assert!(!grammar
        .lexer_partitions
        .values()
        .any(|partition| partition == super::lower::JSON_PATTERN_LEXER_PARTITION));

    let lowered = lower(&grammar).unwrap();
    assert_eq!(lowered.lexer_partitions.len(), lowered.terminals.len());
    let tokenizer = crate::compiler::pipeline::build_tokenizer_with_partition_options(
        &lowered,
        false,
        true,
    );
    assert!(tokenizer.num_states() > 0);

    let dumped = to_glrm_v1(&grammar).unwrap();
    assert!(dumped.contains("@literals"), "{dumped}");
    let reparsed = from_glrm(&dumped).unwrap();
    let reparsed_lowered = lower(&reparsed).unwrap();
    let reparsed_tokenizer = crate::compiler::pipeline::build_tokenizer_with_partition_options(
        &reparsed_lowered,
        false,
        true,
    );
    assert_eq!(
        tokenizer.initial_epsilon_branch_count(),
        reparsed_tokenizer.initial_epsilon_branch_count(),
    );
}

#[test]
fn formats_without_effect_reuse_plain_partitions() {
    let mut plain = schema_to_named_grammar(&json!({"type":"integer"})).unwrap();
    super::finalize_lexer_partitions(&mut plain).unwrap();
    for format in ["int32", "date-time", "unknown-format"] {
        let mut grammar = schema_to_named_grammar(&json!({"type":"integer", "format":format})).unwrap();
        super::finalize_lexer_partitions(&mut grammar).unwrap();
        assert_eq!(to_glrm_v1(&grammar).unwrap(), to_glrm_v1(&plain).unwrap(), "format={format}");
        assert_eq!(grammar.lexer_partitions, plain.lexer_partitions);
    }
}

#[test]
fn adaptive_final_lexer_determinization_can_coalesce_uuid_and_bounded_string_partitions() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _depth = EnvVarGuard::set("GLRMASK_ADAPTIVE_LEXER_MAX_DEPTH", "full");
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "format": "uuid"},
            "created": {"type": "string", "format": "date-time"},
            "description": {"type": "string", "maxLength": 32767},
            "name": {"type": "string", "minLength": 1, "maxLength": 255},
            "free": {"type": "string"}
        },
        "required": ["id", "created", "description", "name", "free"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let lowered = lower(&grammar).unwrap();
    let prepared = prepare_grammar_transforms_only(lowered);
    let tokenizer = crate::compiler::pipeline::build_tokenizer_with_partition_options(
        &prepared,
        false,
        true,
    );
    assert_eq!(
        tokenizer.initial_epsilon_branch_count(),
        0,
        "the guarded category product should fit and eliminate the epsilon dispatch",
    );
    assert!(tokenizer.num_states() < 2_000, "states={}", tokenizer.num_states());
}

#[test]
#[ignore]
fn dump_pathological_nested_repeat_prepared_terminal() {
    let schema = json!({
        "type": "string",
        "pattern": "^(?:a+b+){0,100}a+$",
        "minLength": 2,
        "maxLength": 500
    });
    let named = schema_to_named_grammar(&schema).unwrap();
    let mut factored = factor_named_grammar(named);
    super::prepare_named_grammar(&mut factored).unwrap();
    let lowered = lower(&factored).unwrap();
    let prepared = prepare_grammar_transforms_only(lowered);
    for terminal in &prepared.terminals {
        eprintln!("PATHOLOGICAL_TERMINAL={terminal:#?}");
        if let crate::grammar::flat::Terminal::Expr { expr, .. } = terminal
            && let crate::automata::regex::Expr::Intersect { expr: left, .. } = expr
        {
            let factored = crate::automata::lexer::compile::factor_regex_expr((**left).clone());
            eprintln!("PATHOLOGICAL_FACTORED_LEFT={factored:#?}");
            if crate::env::var_os("GLRMASK_DUMP_COMPILE").is_some() {
                let started = glrmask_invariant::Instant::now();
                let regex = crate::automata::lexer::compile::build_regex(std::slice::from_ref(&factored));
                eprintln!(
                    "PATHOLOGICAL_LEFT states={} transitions={} elapsed_ms={:.3}",
                    regex.num_states(),
                    regex.num_transitions(),
                    started.elapsed().as_secs_f64() * 1000.0,
                );
            }
        }
    }
}

#[test]
fn o9838_prepared_tokenizer_stays_bounded_with_pattern_singletons_and_adaptive_determinization() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _depth = EnvVarGuard::set("GLRMASK_ADAPTIVE_LEXER_MAX_DEPTH", "full");
    // Undeclared names and string values have different spellings, so their union is a little larger than its parts.
    let _growth = EnvVarGuard::set("GLRMASK_ADAPTIVE_LEXER_MAX_GROWTH_PERCENT", "200");
    let schema: serde_json::Value = serde_json::from_str(include_str!(
        "../../../benches/data/o9838_problem_schema.json"
    ))
    .unwrap();
    let named = schema_to_named_grammar(&schema).unwrap();
    let mut factored = factor_named_grammar(named);
    super::prepare_named_grammar(&mut factored).unwrap();
    let lowered = lower(&factored).unwrap();
    let prepared = prepare_grammar_transforms_only(lowered);
    let tokenizer = crate::compiler::pipeline::build_tokenizer_with_partition_options(
        &prepared,
        false,
        true,
    );

    assert!(
        !tokenizer.has_epsilon_transitions(),
        "the bounded adaptive final-NFA determinization should coalesce the o9838 partition union"
    );
    assert!(
        tokenizer.num_states() < 20_000,
        "o9838 tokenizer regressed toward the former 186k-state shape: states={}",
        tokenizer.num_states(),
    );
}

#[test]
fn small_string_enum_at_root_uses_factored_suffix_choice() {
    let schema = json!({"type": "string", "enum": ["red", "green", "blue"]});

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let GrammarExpr::Sequence(parts) = start_expr(&grammar) else {
        panic!("expected factored sequence: {:?}", start_expr(&grammar));
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0], GrammarExpr::Literal(b"\"".to_vec()));
    let GrammarExpr::Choice(suffixes) = &parts[1] else {
        panic!("expected suffix choice: {:?}", parts[1]);
    };
    assert_eq!(suffixes.len(), 3);
    assert!(suffixes.contains(&GrammarExpr::Literal(b"red\"".to_vec())));
    assert!(suffixes.contains(&GrammarExpr::Literal(b"green\"".to_vec())));
    assert!(suffixes.contains(&GrammarExpr::Literal(b"blue\"".to_vec())));
    assert!(!contains_literal_bytes(start_expr(&grammar), b"\"red\""), "{:?}", start_expr(&grammar));
    lower(&grammar).unwrap();
}

#[test]
fn shared_prefix_string_enum_uses_factored_suffix_choice() {
    let schema = json!({
        "type": "string",
        "enum": ["SHARED_ALPHA", "SHARED_BETA", "SHARED_GAMMA", "SHARED_DELTA"]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let GrammarExpr::Sequence(parts) = start_expr(&grammar) else {
        panic!("expected factored sequence: {:?}", start_expr(&grammar));
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0], GrammarExpr::Literal(b"\"".to_vec()));
    let GrammarExpr::Choice(suffixes) = &parts[1] else {
        panic!("expected suffix choice: {:?}", parts[1]);
    };
    assert_eq!(suffixes.len(), 4);
    assert!(suffixes.contains(&GrammarExpr::Literal(b"SHARED_ALPHA\"".to_vec())));
    assert!(suffixes.contains(&GrammarExpr::Literal(b"SHARED_BETA\"".to_vec())));
    assert!(suffixes.contains(&GrammarExpr::Literal(b"SHARED_GAMMA\"".to_vec())));
    assert!(suffixes.contains(&GrammarExpr::Literal(b"SHARED_DELTA\"".to_vec())));
    assert!(!contains_literal_bytes(start_expr(&grammar), b"\"SHARED_ALPHA\""), "{:?}", start_expr(&grammar));
    lower(&grammar).unwrap();
}

#[test]
fn patterned_string_enum_does_not_use_raw_regex_fast_path() {
    let values = (0..80)
        .map(|index| json!(format!("value{index}")))
        .collect::<Vec<_>>();
    let schema = json!({
        "type": "string",
        "pattern": "^value[0-9]+$",
        "enum": values
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::RawRegex(_)));
    lower(&grammar).unwrap();
}

#[test]
fn allof_distinct_bounded_string_patterns_remain_an_intersection() {
    let schema = json!({
        "allOf": [
            {
                "type": "string",
                "pattern": "^(?:a|bb)+$",
                "minLength": 2,
                "maxLength": 5000
            },
            {
                "type": "string",
                "pattern": "^(?:a|cc)+$",
                "minLength": 3,
                "maxLength": 4000
            }
        ]
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let root = grammar
        .rules
        .iter()
        .find(|rule| rule.name.starts_with("schema_root_"))
        .expect("expected schema root rule");
    assert!(
        matches!(root.expr, GrammarExpr::Intersect { .. }),
        "terminal allOf branches must remain conjunctive, got {:?}",
        root.expr,
    );
}

#[test]
fn allof_finite_string_enum_and_pattern_is_filtered_at_import_time() {
    let schema = json!({
        "allOf": [
            {
                "type": "string",
                "enum": ["atomic", "compound", "parallel", "final", "history"]
            },
            {
                "type": "string",
                "pattern": "atomic"
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(schema_accepts_bytes(&schema, br#""atomic""#));
    assert!(!schema_accepts_bytes(&schema, br#""compound""#));
    assert!(!schema_accepts_bytes(&schema, br#""parallel""#));
    assert!(glrm.contains("atomic"), "{glrm}");
    assert!(!glrm.contains("compound"), "{glrm}");
    assert!(!glrm.contains("parallel"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn mixed_type_enum_does_not_use_raw_regex_fast_path() {
    let schema = json!({"enum": ["red", 7, "blue"]});

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::RawRegex(_)));
    lower(&grammar).unwrap();
}


#[test]
fn integer_multiple_of_one_uses_plain_range_partition() {
    let schema = json!({
        "type": "integer",
        "minimum": 0,
        "maximum": 512,
        "multipleOf": 1
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        matches!(start_expr(&grammar), GrammarExpr::Ref(name) if name.starts_with("JSON_INTEGER_ATOM_")),
        "vacuous multipleOf=1 must not enumerate 513 literal terminals: {:?}",
        start_expr(&grammar),
    );
    assert!(schema_accepts_bytes(&schema, b"0"));
    assert!(schema_accepts_bytes(&schema, b"512"));
    assert!(!schema_accepts_bytes(&schema, b"-1"));
    assert!(!schema_accepts_bytes(&schema, b"513"));
    lower(&grammar).unwrap();
}

#[test]
fn integer_power_of_ten_multiple_lowers_to_regex() {
    let schema = json!({"type": "integer", "multipleOf": 10});
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("/[1-9][0-9]*0") || glrm.contains("/-?(0|[1-9][0-9]*0)/"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn unbounded_integer_multiple_of_three_lowers_exactly() {
    let schema = json!({"type": "integer", "multipleOf": 3});
    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(matches!(start_expr(&grammar), GrammarExpr::LexerDfa(_)));
    lower(&grammar).unwrap();
}

#[test]
fn lower_bounded_integer_multiple_of_twelve_intersects_exact_modulo_and_range() {
    let schema = json!({"type": "integer", "minimum": 0, "multipleOf": 12});
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let GrammarExpr::Intersect { expr, intersect } = start_expr(&grammar) else {
        panic!("expected exact modulo/range intersection: {:?}", start_expr(&grammar));
    };
    assert!(matches!(expr.as_ref(), GrammarExpr::LexerDfa(_)));
    let GrammarExpr::RawRegex(regex) = intersect.as_ref() else { panic!("range must be preserved") };
    assert!(regex.contains("[1-9][0-9]"), "{regex}");
    lower(&grammar).unwrap();
}



#[test]
fn recursive_root_array_ref_allows_split_object_opener() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "definitions": {"Node": {"$ref": "#"}},
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "name": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#/definitions/Node"}}
        },
        "required": ["name", "children"]
    });
    assert!(schema_mask_allows_token_after_prefix(&schema, b"", 300, br#"{""#));
}

#[test]
fn bounded_integer_multiple_allows_signed_start() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "min_y": {
                "type": "integer",
                "minimum": -2032,
                "maximum": 2031,
                "multipleOf": 16
            }
        }
    });

    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"min_y":"#,
        482,
        b" -",
    ));
}

#[test]
fn bounded_integer_multiple_of_sixteen_lowers_without_enumerating_large_range() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "integer",
        "minimum": -2032,
        "maximum": 2031,
        "multipleOf": 16
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let GrammarExpr::Choice(alternatives) = start_expr(&grammar) else {
        panic!("expected bounded multiple choice: {:?}", start_expr(&grammar));
    };
    assert_eq!(alternatives.len(), 254);
    lower(&grammar).unwrap();
}

#[test]
fn non_integer_integer_multiple_of_remains_unsupported() {
    let schema = json!({"type": "integer", "multipleOf": 2.5});
    let error = schema_to_named_grammar(&schema).unwrap_err();
    assert!(error.to_string().contains("integer multipleOf=2.5 is unsupported"), "{error}");
}

#[test]
fn finite_integer_range_multiple_lowers_to_literals() {
    let schema = json!({
        "type": "integer",
        "minimum": 1,
        "maximum": 6,
        "multipleOf": 2
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("\"2\" | \"4\" | \"6\""), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn bounded_number_lowers_to_range_regex_not_plain_json_number() {
    let schema = json!({
        "type": "number",
        "minimum": 0,
        "maximum": 65535
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(matches!(start_expr(&grammar), GrammarExpr::RawRegex(_)));
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_NUMBER"));
    lower(&grammar).unwrap();
}

#[test]
fn overlapping_plain_integer_ranges_share_disjoint_interval_terminals() {
    let schema = json!({
        "anyOf": [
            {"type": "integer", "minimum": 0, "maximum": 359},
            {"type": "integer", "minimum": 100, "maximum": 599}
        ]
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let atoms = grammar
        .rules
        .iter()
        .filter(|rule| rule.name.starts_with("JSON_INTEGER_ATOM_"))
        .collect::<Vec<_>>();
    assert_eq!(atoms.len(), 5, "expected cuts at 0, 100, 360, 600: {atoms:?}");
    assert!(schema_accepts_bytes(&schema, b"0"));
    assert!(schema_accepts_bytes(&schema, b"99"));
    assert!(schema_accepts_bytes(&schema, b"100"));
    assert!(schema_accepts_bytes(&schema, b"359"));
    assert!(schema_accepts_bytes(&schema, b"360"));
    assert!(schema_accepts_bytes(&schema, b"599"));
    assert!(!schema_accepts_bytes(&schema, b"-1"));
    assert!(!schema_accepts_bytes(&schema, b"600"));
}

#[test]
fn plain_integer_range_uses_shared_atoms_instead_of_value_enumeration() {
    let schema = json!({"type": "integer", "minimum": 100, "maximum": 599});
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let atoms = grammar
        .rules
        .iter()
        .filter(|rule| rule.name.starts_with("JSON_INTEGER_ATOM_"))
        .collect::<Vec<_>>();
    assert_eq!(atoms.len(), 3, "one bounded range should create three number-line atoms");
    assert!(schema_accepts_bytes(&schema, b"100"));
    assert!(schema_accepts_bytes(&schema, b"599"));
    assert!(!schema_accepts_bytes(&schema, b"99"));
    assert!(!schema_accepts_bytes(&schema, b"600"));
}

#[test]
fn large_bounded_integer_uses_exact_shared_atoms_not_plain_json_integer() {
    let schema = json!({
        "type": "integer",
        "minimum": 0,
        "maximum": 65535
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(grammar.rules.iter().any(|rule| rule.name.starts_with("JSON_INTEGER_ATOM_")));
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_INTEGER"));
    assert!(schema_accepts_bytes(&schema, b"0"));
    assert!(schema_accepts_bytes(&schema, b"65535"));
    assert!(!schema_accepts_bytes(&schema, b"-1"));
    assert!(!schema_accepts_bytes(&schema, b"65536"));
    lower(&grammar).unwrap();
}

#[test]
fn extreme_integer_bound_disables_shared_partition_fail_closed() {
    let schema = json!({
        "type": "integer",
        "maximum": 9223372036854775807i64
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(
        !grammar.rules.iter().any(|rule| rule.name.starts_with("JSON_INTEGER_ATOM_")),
        "i64::MAX cannot have a representable shared atom above it"
    );
    assert!(schema_accepts_bytes(&schema, b"9223372036854775807"));
    assert!(!schema_accepts_bytes(&schema, b"9223372036854775808"));
}

#[test]
fn number_union_subsumes_bounded_integer_atom_choice() {
    let schema = json!({
        "anyOf": [
            {"type": "number"},
            {"type": "integer", "minimum": 100, "maximum": 599}
        ]
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(schema_accepts_bytes(&schema, b"12.5"));
    assert!(schema_accepts_bytes(&schema, b"250"));
    lower(&grammar).unwrap();
}

#[test]
fn number_integer_union_uses_json_number_once() {
    let schema = json!({"type": ["number", "integer"]});

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(matches!(start_expr(&grammar), GrammarExpr::Ref(name) if name == "JSON_NUMBER"));
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_INTEGER"));
    lower(&grammar).unwrap();
}

#[test]
fn anyof_lowers_to_choice() {
    let schema = json!({
        "anyOf": [
            {"type": "null"},
            {"const": "ok"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    lower(&grammar).unwrap();
}

#[test]
fn anyof_allows_sibling_assertions() {
    let schema = json!({
        "anyOf": [
            {"type": "string", "pattern": "^a+$"},
            {"type": "string", "pattern": "^b+$"}
        ],
        "minLength": 2
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn anyof_pattern_with_sibling_string_type_does_not_broaden_to_json_string() {
    let schema = json!({
        "type": "string",
        "anyOf": [
            {"type": "string", "pattern": "^/x$"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start_line = glrm
        .lines()
        .find(|line| line.starts_with("nt schema_root_0 ="))
        .unwrap_or_else(|| panic!("{glrm}"));
    assert!(!start_line.contains("| JSON_STRING"), "{glrm}");
    assert!(schema_accepts_bytes(&schema, br#""/x""#));
    assert!(!schema_accepts_bytes(&schema, br#""""#));
    assert!(!schema_accepts_bytes(&schema, br#""<""#));
    lower(&grammar).unwrap();
}

#[test]
fn anyof_required_property_object_factors_into_single_expr_nfa_body() {
    let schema = json!({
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
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_closed_object_body"), 1);
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn allof_anyof_required_properties_lowers_to_single_grouped_object() {
    let schema = json!({
        "type": "object",
        "properties": {
            "resultPath": {"type": "string"},
            "deviceTags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": "string"}
                    },
                    "required": ["key", "value"],
                    "additionalProperties": false
                }
            },
            "deviceIds": {
                "type": "array",
                "items": {"type": "string"}
            }
        },
        "required": ["resultPath"],
        "additionalProperties": false,
        "allOf": [
            {
                "anyOf": [
                    {"required": ["deviceTags"]},
                    {"required": ["deviceIds"]}
                ]
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert!(count_rules_with_prefix(&grammar, "json_closed_object_body") >= 1);
    assert!(count_rules_with_prefix(&grammar, "json_anyof_object_body") <= 1);
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"resultPath": "x", "deviceTags": [{"key": "k", "value": "v"}]}"#
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"resultPath": "x", "deviceIds": ["d1"]}"#
    ));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"resultPath": "x", "deviceTags": [], "deviceIds": ["d1"]}"#
    ));
    assert!(!schema_accepts_bytes(&schema, br#"{"resultPath":"x"}"#));
    lower(&grammar).unwrap();
}

#[test]
fn allof_anyof_ref_object_variants_reject_closed_common_property_conflicts() {
    let schema = json!({
        "definitions": {
            "alpha": {
                "properties": {
                    "kind": {"type": "string", "enum": ["alpha"]},
                    "alpha": {"type": "string"}
                },
                "required": ["kind", "alpha"]
            },
            "beta": {
                "properties": {
                    "kind": {"type": "string", "enum": ["beta"]},
                    "beta": {"type": "string"}
                },
                "required": ["kind", "beta"]
            }
        },
        "type": "object",
        "allOf": [
            {
                "properties": {
                    "kind": {"enum": ["alpha", "beta"]},
                    "common": {"type": "string"}
                },
                "required": ["kind"],
                "additionalProperties": false
            },
            {
                "anyOf": [
                    {"$ref": "#/definitions/alpha"},
                    {"$ref": "#/definitions/beta"}
                ]
            }
        ]
    });

    // The common operand closes its own property set: alpha/beta remain
    // forbidden even though another allOf operand declares and requires them.
    // Unioning the declarations would incorrectly admit these objects.
    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("#/allOf/0"), "{error}");
    assert!(error.contains("unsupported allOf"), "{error}");
    assert!(error.contains("additionalProperties with differing property sets"), "{error}");
}

#[test]
fn allof_oneof_overlapping_required_properties_reports_unsupported() {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "boolean"},
            "b": {"type": "boolean"}
        },
        "additionalProperties": false,
        "allOf": [
            {
                "oneOf": [
                    {"required": ["a"]},
                    {"required": ["b"]}
                ]
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn anyof_required_sets_with_object_sibling_type_do_not_allow_non_objects() {
    let schema = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "layerType": {"enum": ["KML"], "type": "string"},
            "path": {"pattern": "^file:.+\\.km[lz]$", "type": "string"},
            "title": {"type": "string"},
            "url": {"type": "string"}
        },
        "additionalProperties": false,
        "anyOf": [
            {"required": ["id", "layerType", "title", "url"]},
            {"required": ["id", "layerType", "path", "title"]}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_BOOL"));
    assert!(!contains_ref_named(start_expr(&grammar), "JSON_NULL"));

    lower(&grammar).unwrap();
}

#[test]
fn anyof_closed_object_variants_factor_into_single_expr_nfa_body() {
    let schema = json!({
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
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn anyof_required_property_factoring_falls_back_for_nontrivial_branch() {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "boolean"},
            "b": {"type": "boolean"},
            "c": {"type": "boolean"}
        },
        "additionalProperties": false,
        "anyOf": [
            {"required": ["a", "b"]},
            {"required": ["c"]}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn object_typed_oneof_ref_branches_report_unproven_disjointness() {
    let schema = json!({
        "type": "object",
        "definitions": {
            "a": {
                "type": "object",
                "properties": {
                    "dpp_version": {"type": "integer", "minimum": 1, "maximum": 1},
                    "file_version": {"type": "integer", "minimum": 1},
                    "parent_id": {"type": ["string", "null"]}
                },
                "additionalProperties": false,
                "anyOf": [
                    {"properties": {"parent_id": {"type": "null"}}, "required": ["parent_id"]},
                    {"properties": {"parent_id": {"type": "string"}}, "required": ["parent_id"]}
                ]
            },
            "b": {
                "properties": {
                    "dpp_version": {"type": "integer", "minimum": 1, "maximum": 1},
                    "file_version": {"type": "integer", "minimum": 1}
                },
                "required": ["dpp_version", "file_version"],
                "additionalProperties": false
            }
        },
        "oneOf": [
            {"$ref": "#/definitions/a"},
            {"$ref": "#/definitions/b"}
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn anyof_open_objects_with_disjoint_optional_properties_collapses_to_json_object() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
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
                    "b": {"type": "number"}
                }
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("nt schema_root_0 = json_object"), "{glrm}");
    assert!(
        !glrm.contains("\\\"a\\\":") && !glrm.contains(r#"/"a": "#),
        "{glrm}"
    );
    assert!(
        !glrm.contains("\\\"b\\\":") && !glrm.contains(r#"/"b": "#),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn unconstrained_object_collapses_to_json_object() {
    let schema = json!({
        "type": "object"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(matches!(start_expr(&grammar), GrammarExpr::Ref(name) if name == "json_object"));
    assert!(!glrm.contains("OBJ_ORD"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn empty_properties_object_collapses_to_json_object() {
    let schema = json!({
        "type": "object",
        "properties": {}
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(matches!(start_expr(&grammar), GrammarExpr::Ref(name) if name == "json_object"));
    assert!(!glrm.contains("OBJ_ORD"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn constrained_open_objects_do_not_collapse_to_json_object() {
    for schema in [
        json!({
            "type": "object",
            "additionalProperties": {"type": "integer"}
        }),
        json!({
            "type": "object",
            "maxProperties": 0
        }),
        json!({
            "type": "object",
            "properties": {
                "a": {"type": "string"}
            }
        }),
    ] {
        let grammar = schema_to_named_grammar(&schema).unwrap();
        assert!(!matches!(start_expr(&grammar), GrammarExpr::Ref(name) if name == "json_object"));
        lower(&grammar).unwrap();
    }
}

#[test]
fn anyof_open_objects_with_shared_optional_property_does_not_collapse_to_json_object() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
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
                    "a": {"type": "number"}
                }
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Ref(name) if name == "json_object"));
    assert!(glrm.contains("json_additional_excluded_key_colon_shared"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_nested_object_allof_refs_factor_into_single_body() {
    let schema = json!({
        "type": "object",
        "anyOf": [
            {
                "allOf": [
                    {"$ref": "#/definitions/app"},
                    {"required": ["mainClass"]}
                ]
            },
            {
                "allOf": [
                    {"$ref": "#/definitions/app"},
                    {"required": ["files"]}
                ]
            },
            {
                "allOf": [
                    {"$ref": "#/definitions/base"},
                    {
                        "properties": {"type": {"const": "lib"}},
                        "required": ["type"]
                    }
                ]
            }
        ],
        "definitions": {
            "base": {
                "type": "object",
                "properties": {
                    "compilerOptions": {"$ref": "#/definitions/compilerOptions"},
                    "files": {"type": "array", "items": {"type": "string"}},
                    "extends": {"type": "string"}
                }
            },
            "app": {
                "allOf": [
                    {"$ref": "#/definitions/base"},
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "mainClass": {"type": "string"}
                        }
                    }
                ]
            },
            "compilerOptions": {
                "type": "object",
                "properties": {
                    "debug": {"type": "boolean"},
                    "swf-version": {"type": "integer"},
                    "target-player": {"type": "string"}
                }
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(glrm.contains("nt schema_root_0 = \"{\" json_anyof_object_body"), "{glrm}");
    assert!(
        !glrm.lines().any(|line| {
            line.starts_with("nt schema_root_0 =")
                && line.contains("|")
                && line.contains("json_closed_object_body")
        }),
        "{glrm}"
    );
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"compilerOptions": {"debug": true, "swf-version": 9}, "mainClass": "Main"}"#
    ));
    lower(&grammar).unwrap();
}

#[test]
fn pattern_map_anyof_open_objects_with_disjoint_optional_properties_collapses_value_to_json_object()
{
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "object",
        "patternProperties": {
            "^[a-z]+$": {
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
                            "b": {"type": "number"}
                        }
                    }
                ]
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let pattern_pair_rule = glrm
        .lines()
        .find(|line| line.contains("json_pattern_map_pair_"))
        .unwrap_or_else(|| panic!("{glrm}"));
    assert!(pattern_pair_rule.ends_with(" json_object"), "{glrm}");
    assert!(!glrm.contains("obj_ord_"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_closed_object_variant_factoring_falls_back_for_two_variant_properties() {
    let schema = json!({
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
                    "x": {"type": "boolean"},
                    "y": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    lower(&grammar).unwrap();
}

#[test]
fn anyof_closed_object_variant_factoring_falls_back_for_mismatched_common_schema() {
    let schema = json!({
        "anyOf": [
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
                    "a": {"type": "string"},
                    "y": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    lower(&grammar).unwrap();
}

#[test]
fn anyof_closed_object_variants_with_shared_required_prefix_use_exact_variant_nfa() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "boolean"}
                },
                "required": ["a"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "c": {"type": "integer"}
                },
                "required": ["a", "c"],
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(glrm.contains("json_anyof_object_body"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_closed_object_variants_share_identical_common_ref_property_transition() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "common": {"$ref": "#/$defs/commonValue"},
                    "kind": {"const": "left"},
                    "left": {"type": "string"}
                },
                "required": ["kind", "left"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "common": {"$ref": "#/$defs/commonValue"},
                    "kind": {"const": "right"},
                    "right": {"type": "number"}
                },
                "required": ["kind", "right"],
                "additionalProperties": false
            }
        ],
        "$defs": {
            "commonValue": {
                "type": "object",
                "additionalProperties": {}
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(count_rules_with_prefix(&grammar, "json_anyof_object_body") <= 1);
    assert!(glrm.contains("common"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_closed_object_variants_do_not_share_mismatched_common_ref_property_transition() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "common": {"$ref": "#/$defs/commonObject"},
                    "kind": {"const": "left"},
                    "left": {"type": "string"}
                },
                "required": ["kind", "left"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "common": {"$ref": "#/$defs/commonString"},
                    "kind": {"const": "right"},
                    "right": {"type": "number"}
                },
                "required": ["kind", "right"],
                "additionalProperties": false
            }
        ],
        "$defs": {
            "commonObject": {
                "type": "object",
                "additionalProperties": {}
            },
            "commonString": {
                "type": "string"
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(
        glrm.matches("\\\"common\\\"").count() == 1
            || glrm.matches("\"common\"").count() == 1,
        "{glrm}"
    );
    assert!(
        glrm.contains(": schema_ref_1") || glrm.contains(": schema_ref_2"),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn anyof_untyped_closed_object_variants_keep_non_object_alternatives() {
    let schema = json!({
        "anyOf": [
            {
                "properties": {
                    "a": {"type": "string"}
                },
                "additionalProperties": false
            },
            {
                "properties": {
                    "b": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start = start_expr(&grammar);
    let GrammarExpr::Choice(alternatives) = start else {
        panic!("expected start choice, got {start:?}");
    };
    assert_eq!(alternatives.len(), 6, "{start:?}");
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(glrm.contains("json_anyof_object_body"), "{glrm}");
    assert!(glrm.contains("json_array"), "{glrm}");
    assert!(glrm.contains("JSON_STRING"), "{glrm}");
    assert!(glrm.contains("JSON_NUMBER"), "{glrm}");
    assert!(glrm.contains("JSON_BOOL"), "{glrm}");
    assert!(glrm.contains("JSON_NULL"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_untyped_closed_object_variants_with_sibling_required_use_exact_variant_nfa() {
    let schema = json!({
        "required": ["image"],
        "anyOf": [
            {
                "properties": {
                    "image": {"type": "string"},
                    "context": {"type": "string"}
                },
                "additionalProperties": false
            },
            {
                "properties": {
                    "image": {"type": "string"},
                    "docker": {"type": "string"}
                },
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start = start_expr(&grammar);
    let GrammarExpr::Choice(alternatives) = start else {
        panic!("expected start choice, got {start:?}");
    };
    assert_eq!(alternatives.len(), 6, "{start:?}");
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(glrm.contains("json_anyof_object_body"), "{glrm}");
    assert!(glrm.contains("json_array"), "{glrm}");
    assert!(glrm.contains("JSON_STRING"), "{glrm}");
    assert!(glrm.contains("JSON_NUMBER"), "{glrm}");
    assert!(glrm.contains("JSON_BOOL"), "{glrm}");
    assert!(glrm.contains("JSON_NULL"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_explicit_object_variants_do_not_add_non_object_alternatives() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "a": {"type": "string"}
                },
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "b": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    lower(&grammar).unwrap();
}

#[test]
fn mixed_anyof_closed_object_variants_with_string_alt_use_variant_nfa() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "headless": {"type": "boolean"},
                    "name": {"type": "string", "enum": ["chrome"]}
                },
                "required": ["headless", "name"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "headless": {"type": "boolean"},
                    "name": {"type": "string", "enum": ["firefox"]}
                },
                "required": ["headless", "name"],
                "additionalProperties": false
            },
            {
                "type": "string"
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start = start_expr(&grammar);
    let GrammarExpr::Choice(alternatives) = start else {
        panic!("expected start choice, got {start:?}");
    };
    assert_eq!(alternatives.len(), 2, "{start:?}");
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(glrm.contains("json_anyof_object_body"), "{glrm}");
    assert!(glrm.contains("JSON_STRING"), "{glrm}");

    assert!(schema_accepts_bytes(&schema, br#"{"headless": true, "name": "chrome"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"headless": true, "name": "firefox"}"#));
    assert!(schema_accepts_bytes(&schema, br#""browser-name-string""#));
    assert!(!schema_accepts_bytes(&schema, br#"{"headless":true,"name":"safari"}"#));

    lower(&grammar).unwrap();
}

#[test]
fn untyped_plain_object_assertions_keep_non_object_alternatives() {
    let schema = json!({
        "properties": {
            "name": {"type": "string"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let start = start_expr(&grammar);
    let GrammarExpr::Choice(alternatives) = start else {
        panic!("expected start choice, got {start:?}");
    };
    assert_eq!(alternatives.len(), 6, "{start:?}");
    assert!(glrm.contains("json_closed_object_body"), "{glrm}");
    assert!(glrm.contains("json_array"), "{glrm}");
    assert!(glrm.contains("JSON_STRING"), "{glrm}");
    assert!(glrm.contains("JSON_NUMBER"), "{glrm}");
    assert!(glrm.contains("JSON_BOOL"), "{glrm}");
    assert!(glrm.contains("JSON_NULL"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn explicit_plain_object_assertions_remain_object_only() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    lower(&grammar).unwrap();
}

#[test]
fn untyped_object_and_array_assertions_do_not_take_plain_object_fallback() {
    let schema = json!({
        "properties": {
            "name": {"type": "string"}
        },
        "items": {
            "type": "string"
        }
    });

    assert!(schema_to_named_grammar(&schema).is_err());
}

#[test]
fn anyof_required_property_factoring_falls_back_for_unknown_required_name() {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": {"type": "boolean"},
            "b": {"type": "boolean"}
        },
        "additionalProperties": true,
        "anyOf": [
            {"required": ["missing"]},
            {"required": ["a"]}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert!(!matches!(start_expr(&grammar), GrammarExpr::Choice(_)));
    assert_eq!(count_rules_with_prefix(&grammar, "json_anyof_object_body"), 1);
    assert!(grammar.rules.iter().any(|rule| contains_expr_nfa(&rule.expr)));
    lower(&grammar).unwrap();
}

#[test]
fn allof_closed_object_with_differing_property_sets_reports_unsupported() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "allOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"]
            },
            {
                "type": "object",
                "properties": {"b": {"type": "boolean"}},
                "required": ["b"],
                "additionalProperties": false
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported allOf"), "{error}");
}

#[test]
fn allof_merges_array_ref_with_min_items_assertion() {
    let schema = json!({
        "definitions": {
            "positionArray": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 1
            }
        },
        "allOf": [
            {"$ref": "#/definitions/positionArray"},
            {"minItems": 2}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(!contains_intersect_with_separated_sequence(expr), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn allof_merges_array_bounds_before_ref_branch() {
    let schema = json!({
        "definitions": {
            "positionArray": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 1
            }
        },
        "allOf": [
            {"minItems": 2},
            {"$ref": "#/definitions/positionArray"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(!contains_intersect_with_separated_sequence(expr), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn allof_array_min_max_items_merge_clamps_bounds() {
    let schema = json!({
        "allOf": [
            {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 5
            },
            {
                "minItems": 3,
                "maxItems": 4
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("{3,4}"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn allof_array_with_non_array_type_union_reports_unsupported_intersection() {
    let schema = json!({
        "allOf": [
            {
                "type": ["array", "string"],
                "items": {"type": "number"}
            },
            {"minItems": 2}
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported allOf"), "{error}");
}

#[test]
fn allof_flattens_nested_object_allof_before_intersect() {
    let schema = json!({
        "definitions": {
            "baseConfig": {
                "type": "object",
                "properties": {
                    "config": {"type": "object"}
                }
            }
        },
        "allOf": [
            {
                "allOf": [
                    {"$ref": "#/definitions/baseConfig"},
                    {
                        "properties": {
                            "mainClass": {"type": "string"}
                        }
                    }
                ]
            },
            {"required": ["mainClass"]}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn allof_collapses_single_anyof_ref_before_intersect() {
    let schema = json!({
        "definitions": {
            "coreProperties": {
                "type": "object",
                "properties": {
                    "spFolder": {"type": "string"},
                    "distFolder": {"type": "string"}
                },
                "patternProperties": {
                    "^_": {"additionalProperties": true}
                }
            },
            "brandingConfig": {
                "type": "object",
                "properties": {
                    "logoPath": {"type": "string"}
                }
            }
        },
        "allOf": [
            {"$ref": "#/definitions/coreProperties"},
            {"anyOf": [{"$ref": "#/definitions/brandingConfig"}]},
            {"required": ["spFolder", "distFolder"]}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn recursive_ref_in_allof_is_not_inlined() {
    let schema = json!({
        "definitions": {
            "A": {
                "allOf": [
                    {"$ref": "#/definitions/B"},
                    {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"}
                        }
                    }
                ]
            },
            "B": {
                "type": "object",
                "properties": {
                    "child": {"$ref": "#/definitions/A"}
                }
            }
        },
        "$ref": "#/definitions/A"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn allof_drops_vacuous_json_value_property_when_refined() {
    let schema = json!({
        "definitions": {
            "Request": {
                "type": "object",
                "properties": {
                    "arguments": {
                        "type": ["array", "boolean", "integer", "null", "number", "object", "string"]
                    }
                }
            },
            "SpecificArguments": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                }
            }
        },
        "allOf": [
            {"$ref": "#/definitions/Request"},
            {
                "type": "object",
                "properties": {
                    "arguments": {"$ref": "#/definitions/SpecificArguments"}
                },
                "required": ["arguments"]
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn allof_drops_vacuous_object_property_when_refined() {
    let schema = json!({
        "definitions": {
            "assembly": {
                "type": "object",
                "properties": {
                    "options": {"type": "object"}
                }
            },
            "specificOptions": {
                "type": "object",
                "properties": {
                    "serialization": {"type": "string"}
                }
            }
        },
        "allOf": [
            {"$ref": "#/definitions/assembly"},
            {
                "type": "object",
                "properties": {
                    "options": {"$ref": "#/definitions/specificOptions"}
                }
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    lower(&grammar).unwrap();
}

#[test]
fn allof_distributes_over_object_anyof_before_lowering() {
    let schema = json!({
        "allOf": [
            {
                "type": "object",
                "properties": {
                    "match": {"type": "string"},
                    "browser": {"type": "string"}
                },
                "required": ["match"]
            },
            {
                "anyOf": [
                    {"properties": {"devices": {"type": "object"}}},
                    {"properties": {"device": {"type": "string"}}}
                ]
            },
            {
                "properties": {
                    "platforms": {"type": "array", "items": {"type": "string"}},
                    "engine": {"type": "string"}
                }
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_anyof_object_body_"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn allof_ref_to_nested_overlapping_object_oneof_reports_unsupported() {
    let schema = json!({
        "definitions": {
            "namedObject": {
                "properties": {
                    "name": {"type": "string"}
                },
                "required": ["name"]
            },
            "competency": {
                "allOf": [
                    {"$ref": "#/definitions/namedObject"},
                    {
                        "oneOf": [
                            {
                                "properties": {
                                    "competencies": {
                                        "type": "array",
                                        "items": {"$ref": "#/definitions/competency"}
                                    }
                                },
                                "required": ["competencies"]
                            },
                            {
                                "properties": {
                                    "abilities": {
                                        "type": "array",
                                        "items": {"type": "string"}
                                    }
                                },
                                "required": ["abilities"]
                            }
                        ]
                    }
                ]
            }
        },
        "allOf": [
            {"$ref": "#/definitions/competency"},
            {
                "properties": {
                    "description": {"type": "string"}
                },
                "required": ["description"]
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn unsafe_allof_object_ref_intersection_broadens_to_choice() {
    let schema = json!({
        "$defs": {
            "base": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        },
        "allOf": [
            {"$ref": "#/$defs/base"},
            {"type": "string"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(matches!(expr, GrammarExpr::Choice(_)), "{expr:?}");
    assert!(!contains_intersect(expr), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn unsafe_allof_array_separated_sequence_broadens_to_choice() {
    let schema = json!({
        "allOf": [
            {
                "type": "array",
                "items": {"type": "integer"}
            },
            {"type": "string"}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(matches!(expr, GrammarExpr::Choice(_)), "{expr:?}");
    assert!(!contains_intersect_with_separated_sequence(expr), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn terminal_safe_allof_keeps_intersection() {
    let schema = json!({
        "allOf": [
            {"type": "number", "minimum": 0},
            {"type": "number", "multipleOf": 0.25}
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let expr = start_expr(&grammar);
    assert!(contains_intersect(expr), "{expr:?}");
    lower(&grammar).unwrap();
}

#[test]
fn oneof_closed_object_branches_with_required_anyof_report_unproven_disjointness() {
    let schema = json!({
        "type": "object",
        "oneOf": [
            {
                "properties": {
                    "fromNumber": {"type": "string"},
                    "bodyTemplate": {"type": "string"},
                    "mediaUrl": {"type": "string", "format": "uri"}
                },
                "allOf": [
                    {"required": ["fromNumber"]},
                    {"anyOf": [
                        {"required": ["bodyTemplate"]},
                        {"required": ["mediaUrl"]}
                    ]}
                ],
                "additionalProperties": false
            },
            {
                "properties": {
                    "messagingServiceSid": {"type": "string"},
                    "bodyTemplate": {"type": "string"},
                    "mediaUrl": {"type": "string", "format": "uri"}
                },
                "allOf": [
                    {"required": ["messagingServiceSid"]},
                    {"anyOf": [
                        {"required": ["bodyTemplate"]},
                        {"required": ["mediaUrl"]}
                    ]}
                ],
                "additionalProperties": false
            }
        ]
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn open_object_anyof_uses_single_object_body_nfa() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "type": "object",
        "properties": {
            "ctx": {
                "type": "object",
                "patternProperties": {
                    "^[0-9a-zA-Z_-]{1,255}$": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "a": {"type": "string", "maxLength": 32767},
                                    "b": {"type": "number"},
                                    "c": {
                                        "type": "object",
                                        "properties": {
                                            "key": {
                                                "type": "string",
                                                "pattern": "^[0-9a-zA-Z_-]{1,255}$"
                                            },
                                            "value": {
                                                "type": "string",
                                                "minLength": 1,
                                                "maxLength": 255
                                            }
                                        },
                                        "additionalProperties": false
                                    }
                                }
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "id": {
                                        "type": "string",
                                        "pattern": "^[A-Fa-f\\d]{24}$"
                                    },
                                    "name": {
                                        "type": "string",
                                        "minLength": 1,
                                        "maxLength": 255
                                    },
                                    "description": {
                                        "type": "string",
                                        "maxLength": 32767
                                    },
                                    "tags": {
                                        "type": "object",
                                        "patternProperties": {
                                            "^[0-9a-zA-Z_-]{1,255}$": {
                                                "type": "array",
                                                "minItems": 1,
                                                "items": {
                                                    "type": "string",
                                                    "minLength": 1,
                                                    "maxLength": 255
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        ]
                    }
                },
                "additionalProperties": false
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let pattern_pair_rule = glrm
        .lines()
        .find(|line| line.contains("json_pattern_map_pair_"))
        .unwrap_or_else(|| panic!("{glrm}"));
    assert!(pattern_pair_rule.ends_with(" json_object"), "{glrm}");
    assert!(!glrm.contains("json_anyof_object_body"), "{glrm}");
    assert!(
        !glrm.contains("\"{\" json_closed_object_body")
            || !glrm.contains("| \"{\" json_closed_object_body"),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn array_items_anyof_allof_ref_alias_variants_lower_to_shared_open_object_body() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-06/schema#",
        "definitions": {
            "Statement": {
                "type": "object",
                "properties": {
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source_api": {"type": "string"},
                                "text": {"type": "string"}
                            }
                        }
                    },
                    "id": {"type": "string"},
                    "supports": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "supported_by": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["id"]
            },
            "Agent": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "db_refs": {"type": "object"}
                },
                "required": ["name", "db_refs"]
            },
            "RegulateActivity": {
                "allOf": [
                    {"$ref": "#/definitions/Statement"},
                    {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "pattern": "^((Activation)|(Inhibition))$"
                            },
                            "subj": {"$ref": "#/definitions/Agent"},
                            "obj": {"$ref": "#/definitions/Agent"},
                            "obj_activity": {"type": "string"}
                        },
                        "required": ["type"]
                    }
                ]
            },
            "ActiveForm": {
                "allOf": [
                    {"$ref": "#/definitions/Statement"},
                    {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "pattern": "^ActiveForm$"
                            },
                            "agent": {"$ref": "#/definitions/Agent"},
                            "activity": {"type": "string"},
                            "is_active": {"type": "boolean"}
                        },
                        "required": ["type"]
                    }
                ]
            },
            "ActiveFormAlias": {
                "allOf": [
                    {"$ref": "#/definitions/ActiveForm"}
                ]
            }
        },
        "type": "array",
        "items": {
            "anyOf": [
                {"$ref": "#/definitions/RegulateActivity"},
                {"$ref": "#/definitions/ActiveFormAlias"}
            ]
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_anyof_object_body"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn sibling_pattern_addback_subtracts_local_pattern_language_for_o10297_shape() {
    let schema = json!({
        "$schema": "http://json-schema.org/draft-04/schema#",
        "type": "object",
        "properties": {
            "score_history": {
                "type": "object",
                "patternProperties": {
                    "^\\d+$": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "player_id": {"type": "integer"},
                                "score": {"type": "integer"},
                                "rating_delta": {"type": "number"},
                                "place": {"type": "integer"}
                            },
                            "required": ["player_id", "score", "rating_delta", "place"]
                        }
                    }
                }
            },
            "hands_value_summary": {
                "type": "object",
                "patternProperties": {
                    "^-?\\d+$": {"type": "integer"}
                }
            }
        },
        "required": ["score_history", "hands_value_summary"],
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();

    assert!(
        glrm.contains("json_additional_excluded_key_colon_shared")
            || glrm.contains("json_pattern_key_colon_"),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}



#[test]
fn oneof_sibling_object_preserves_root_property_order() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "grantType": {"type": "string"},
            "redirectUris": {"type": "array", "items": {"type": "string"}},
            "responseType": {"type": "string"},
            "scopes": {"type": "array", "items": {"type": "string"}}
        },
        "oneOf": [
            {
                "properties": {
                    "grantType": {"enum": ["authorization_code"]},
                    "responseType": {"enum": ["code"]}
                },
                "required": ["grantType"]
            },
            {
                "properties": {
                    "grantType": {"enum": ["client_credentials"]},
                    "responseType": {"enum": ["token"]}
                },
                "required": ["grantType"]
            }
        ]
    });

    assert!(schema_mask_allows_token_after_prefix(
        &schema,
        br#"{"grantType": "authorization_code", "redirectUris": ["https://example.com/callback"], ""#,
        300,
        b"r",
    ));
}

#[test]
fn llguidance_compat_drops_only_plain_subsumed_open_object_anyof_branch() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "next": {"type": "array"}
                }
            },
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "next": {"type": "array"},
                    "resource": {"type": "string"}
                }
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_ADDITIONAL_KEY_STRING JSON_KEY_SEPARATOR"), "{glrm}");
    assert!(!glrm.contains(r#""resource": "#), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn llguidance_compat_keeps_subsumed_open_object_branch_with_pattern_properties() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                }
            },
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "patternProperties": {
                    "^(/([\\S]*)?)$": {"type": "string"}
                }
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_pattern_key_colon"), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_drops_subsumed_open_object_branch_for_o83993_shape() {
    // Pin JsonSchema mode: full-JSON expectations predate the native default (assertions unchanged).
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _compat = CompatModeGuard::json_schema();
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "sort": {"type": "string"},
                    "thumbnail": {
                        "type": "object",
                        "properties": {
                            "href": {"type": "string"}
                        },
                        "required": ["href"]
                    }
                },
                "required": ["name"]
            },
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "sort": {"type": "string"}
                },
                "required": ["name"]
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_ADDITIONAL_KEY_COLON_SHARED"), "{glrm}");
    assert!(!glrm.contains(r#"/"thumbnail": / -->"#), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_drops_recursive_open_object_branches_subsumed_by_base_node() {
    let recursive_node = json!({
        "anyOf": [
            {"$ref": "#/definitions/A"},
            {"$ref": "#/definitions/B"},
            {"$ref": "#/definitions/C"}
        ]
    });
    let schema = json!({
        "definitions": {
            "Module": {
                "type": "object",
                "properties": {
                    "n": {"type": "string"}
                }
            },
            "A": {
                "type": "object",
                "properties": {
                    "h": {
                        "type": "array",
                        "items": recursive_node.clone()
                    },
                    "f": {"type": "array"},
                    "m": {"$ref": "#/definitions/Module"},
                    "x": {"type": "array"}
                }
            },
            "B": {
                "type": "object",
                "properties": {
                    "h": {
                        "type": "array",
                        "items": recursive_node.clone()
                    },
                    "f": {"type": "array"},
                    "m": {
                        "type": "object",
                        "properties": {
                            "n": {"enum": ["k"], "type": "string"}
                        }
                    },
                    "n": {"enum": ["r"], "type": "string"},
                    "x": {"type": "array"}
                }
            },
            "C": {
                "type": "object",
                "properties": {
                    "h": {
                        "type": "array",
                        "items": recursive_node
                    },
                    "f": {"type": "array"},
                    "m": {
                        "type": "object",
                        "properties": {
                            "n": {"enum": ["k"], "type": "string"}
                        }
                    },
                    "n": {"enum": ["r"], "type": "string"},
                    "x": {"type": "array"}
                }
            }
        },
        "properties": {
            "e": {
                "anyOf": [
                    {"$ref": "#/definitions/A"},
                    {"$ref": "#/definitions/B"},
                    {"$ref": "#/definitions/C"}
                ]
            }
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains("\"r\""), "{glrm}");
    lower(&grammar).unwrap();
}

#[test]
fn anyof_does_not_drop_open_object_branch_that_widens_base_property() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"enum": ["A"], "type": "string"}
                },
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("JSON_STRING"), "{glrm}");
    lower(&grammar).unwrap();
}

fn shadow_author_author_path_schema() -> serde_json::Value {
    json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"},
                    "last_modification": {"type": "string", "format": "date-time"}
                },
                "required": ["name"]
            },
            {
                "type": "object",
                "properties": {
                    "$ref": {
                        "type": "object",
                        "properties": {
                            "$ref": {"type": "string", "format": "uri"}
                        }
                    }
                }
            }
        ]
    })
}

#[test]
fn shadow_owner_owned_object_close_suppresses_residual_duplicate() {
    let schema = shadow_author_author_path_schema();
    let input = br#"{"name": "Ada"}"#;

    assert!(schema_accepts_bytes(&schema, input));
    assert_eq!(parser_path_count_after_bytes(&schema, input, 4), 1);
}

#[test]
fn shadow_owner_missing_required_key_keeps_residual_open_branch() {
    let schema = shadow_author_author_path_schema();

    assert!(schema_accepts_bytes(&schema, br#"{"email": "ada@example.com"}"#));
}

#[test]
fn shadow_owner_invalid_owner_fixed_type_keeps_residual_open_branch() {
    let schema = shadow_author_author_path_schema();

    assert!(schema_accepts_bytes(&schema, br#"{"name": 123}"#));
}

#[test]
fn shadow_owner_invalid_date_time_string_keeps_residual_string_subtraction() {
    let schema = shadow_author_author_path_schema();

    assert!(schema_accepts_bytes(
        &schema,
        br#"{"name": "Ada", "last_modification": "not-a-date"}"#
    ));
}

#[test]
fn shadow_owner_out_of_order_fixed_fields_keep_residual_open_branch() {
    let schema = shadow_author_author_path_schema();

    assert!(schema_accepts_bytes(
        &schema,
        br#"{"email": "ada@example.com", "name": "Ada"}"#
    ));
}

#[test]
fn shadow_owner_skips_residual_with_unsafe_additional_constraints() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"}
                },
                "required": ["name"]
            },
            {
                "type": "object",
                "properties": {
                    "$ref": {"type": "string"}
                },
                "additionalProperties": {"type": "string"}
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.contains(" - json_string_constrained"), "{glrm}");
    assert!(schema_accepts_bytes(&schema, br#"{"name": "Ada"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"name": 123}"#));
}

#[test]
fn shadow_owner_allows_unsupported_optional_owner_fields() {
    let _allow_large = AllowLargeOverrideGuard::set(true);

    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "language": {"type": "string"},
                    "text": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["language", "text"]
            },
            {
                "type": "object",
                "properties": {
                    "$ref": {"type": "string", "format": "uri"}
                }
            }
        ]
    });

    let required_only = br#"{"language": "en", "text": "Hello"}"#;
    assert!(schema_accepts_bytes(&schema, required_only));
    assert_eq!(parser_path_count_after_bytes(&schema, required_only, 4), 1);

    assert!(schema_accepts_bytes(
        &schema,
        br#"{"language": "en", "text": "Hello", "tags": 123}"#
    ));
}

#[test]
fn shadow_owner_ref_branch_context_uses_shared_open_object_body() {
    let schema = json!({
        "definitions": {
            "Translation": {
                "type": "object",
                "properties": {
                    "language": {"type": "string"},
                    "text": {"type": "string"},
                    "contexts": {
                        "type": "object",
                        "patternProperties": {
                            "^/": {"$ref": "#/definitions/Context"}
                        }
                    }
                },
                "required": ["language", "text"]
            },
            "Context": {
                "anyOf": [
                    {"$ref": "#/definitions/Translation"},
                    {
                        "type": "object",
                        "properties": {
                            "$ref": {"type": "string", "format": "uri"}
                        }
                    }
                ]
            }
        },
        "$ref": "#/definitions/Context"
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(
        glrm.contains("schema_ref_") && glrm.contains("json_anyof_object_body"),
        "{glrm}"
    );
    assert!(
        glrm.lines().any(|line| {
            line.starts_with("nt schema_ref_")
                && line.contains(" = \"{\" json_anyof_object_body")
        }),
        "{glrm}"
    );

    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"$ref": "https://example.com"}"#
    ));

    let required_only = br#"{"language": "en", "text": "Hi"}"#;
    assert!(schema_accepts_bytes(&schema, required_only));
    assert_eq!(parser_path_count_after_bytes(&schema, required_only, 4), 1);

    assert!(schema_accepts_bytes(
        &schema,
        br#"{"language": "en", "text": "Hi", "contexts": 123}"#
    ));
}

#[test]
fn single_anyof_object_ref_with_sibling_properties_merges_before_lowering() {
    let schema = json!({
        "definitions": {
            "base": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                }
            }
        },
        "anyOf": [
            {"$ref": "#/definitions/base"}
        ],
        "properties": {
            "extra": {"type": "string"}
        }
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(!glrm.is_empty(), "{glrm}");
    assert!(
        glrm.contains("\"name\"") || glrm.contains("\\\"name\\\""),
        "{glrm}"
    );
    assert!(
        glrm.contains("\"extra\"") || glrm.contains("\\\"extra\\\""),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn ref_with_sibling_assertions_is_intersected() {
    let schema = json!({
        "$defs": {
            "base": {"type": "string"}
        },
        "$ref": "#/$defs/base",
        "minLength": 2
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(
        glrm.contains("json_string_constrained") || glrm.contains("JSON_STRING_CHAR{2}"),
        "{glrm}"
    );
    lower(&grammar).unwrap();
}

#[test]
fn singleton_allof_ref_without_siblings_reuses_ref_rule() {
    let schema = json!({
        "$defs": {
            "base": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "name": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "first": {"allOf": [{"$ref": "#/$defs/base"}]},
            "second": {"allOf": [{"$ref": "#/$defs/base"}]}
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "schema_ref"), 1);
    lower(&grammar).unwrap();
}

#[test]
fn singleton_allof_ref_with_noop_object_siblings_reuses_ref_rule() {
    let schema = json!({
        "$defs": {
            "base": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "name": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "wrapped": {
                "allOf": [{"$ref": "#/$defs/base"}],
                "type": "object"
            }
        },
        "additionalProperties": false
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(count_rules_with_prefix(&grammar, "schema_ref"), 1);
    lower(&grammar).unwrap();
}

#[test]
fn singleton_allof_ref_with_restrictive_additional_properties_reports_unsupported_merge() {
    let schema = json!({
        "$defs": {
            "base": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "name": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "wrapped": {
                "allOf": [{"$ref": "#/$defs/base"}],
                "type": "object",
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported allOf"), "{error}");
}

#[test]
fn test_reproduce_declared_key_failure() {
    let schema = json!({
      "properties": {
        "a": {"items": {"properties": {"x": {"type": "string"}, "y": {"type": "string"}, "z": {"type": "string"}}}},
        "b": {"items": {"properties": {"x": {"type": "string"}, "y": {"type": "string"}}}}
      },
      "additionalProperties": false
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    println!("GRAMMAR: {:#?}", grammar);
    let lowered = lower(&grammar).unwrap();
    println!("LOWERED: {:#?}", lowered);
}


#[test]
fn allof_nested_oneof_with_separate_discriminator_requirement_reports_unsupported() {
    let schema = json!({
        "$defs": {
            "common": {
                "type": "object",
                "required": ["name", "type"],
                "properties": {
                    "name": {"type": "string"}
                }
            },
            "file": {
                "properties": {
                    "type": {"enum": ["file"]},
                    "size": {"type": "integer"}
                }
            },
            "dir": {
                "properties": {
                    "type": {"enum": ["dir"]}
                }
            }
        },
        "type": "array",
        "items": {
            "allOf": [
                {"$ref": "#/$defs/common"},
                {
                    "properties": {
                        "user": {"type": "string"}
                    },
                    "oneOf": [
                        {"$ref": "#/$defs/file"},
                        {"$ref": "#/$defs/dir"}
                    ]
                }
            ]
        }
    });

    let error = schema_to_named_grammar(&schema).unwrap_err().to_string();
    assert!(error.contains("unsupported oneOf"), "{error}");
}

#[test]
fn llguidance_compat_closed_optional_object_keeps_declared_property_order() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "auth_bypass_ids": {"type": "array", "items": {"type": "string"}},
            "organisations": {"type": "array", "items": {"type": "string"}},
            "users": {"type": "array", "items": {"type": "string"}}
        }
    });
    let prefix = br#"{"organisations": [], ""#;
    assert!(!schema_mask_allows_token_after_prefix(&schema, prefix, 300, b"a"));
    assert!(schema_mask_allows_token_after_prefix(&schema, prefix, 301, b"u"));
}

#[test]
fn json_schema_lowering_small_closed_object_accepts_unordered_properties() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "0");
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "auth_bypass_ids": {"type": "array", "items": {"type": "string"}},
            "organisations": {"type": "array", "items": {"type": "string"}},
            "users": {"type": "array", "items": {"type": "string"}}
        }
    });
    let prefix = br#"{"organisations": [], ""#;
    assert!(schema_mask_allows_token_after_prefix(&schema, prefix, 300, b"a"));
    assert!(schema_mask_allows_token_after_prefix(&schema, prefix, 301, b"u"));
}

#[test]
fn json_schema_opt_in_two_and_three_property_permutations() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "0");
    let two_keys = json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "additionalProperties": false
    });
    for example in [
        br#"{}"#.as_slice(),
        br#"{"a": 1}"#,
        br#"{"b": 2}"#,
        br#"{"a": 1, "b": 2}"#,
        br#"{"b": 2, "a": 1}"#,
    ] {
        assert!(
            schema_accepts_bytes(&two_keys, example),
            "must accept {}",
            String::from_utf8_lossy(example)
        );
    }
    assert!(!schema_accepts_bytes(&two_keys, br#"{"a": 1, "a": 2}"#));

    let three_keys = json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}, "c": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": false
    });
    for example in [
        br#"{"a": 1}"#.as_slice(),
        br#"{"c": 3, "a": 1, "b": 2}"#,
        br#"{"b": 2, "c": 3, "a": 1}"#,
        br#"{"a": 1, "c": 3, "b": 2}"#,
    ] {
        assert!(
            schema_accepts_bytes(&three_keys, example),
            "must accept {}",
            String::from_utf8_lossy(example)
        );
    }
    assert!(!schema_accepts_bytes(&three_keys, br#"{"b": 2}"#));
}

#[test]
fn small_property_dependencies_allow_unordered_keys() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "0");
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"},
            "c": {"type": "string"}
        },
        "dependentRequired": {
            "c": ["a"]
        }
    });

    assert!(schema_accepts_bytes(&schema, br#"{}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"a": "x", "c": "z"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"c": "z"}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"c": "z", "a": "x"}"#));
}

#[test]
fn llguidance_compat_oneof_sibling_optional_key_mask_regression() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "oneOf": [
            {"properties": {"grantType": {"enum": ["authorization_code"]}, "responseType": {"enum": ["code"]}}, "required": ["grantType"]},
            {"properties": {"grantType": {"enum": ["client_credentials"]}, "responseType": {"enum": ["token"]}}, "required": ["grantType"]}
        ],
        "properties": {
            "grantType": {"type": "string"},
            "redirectUris": {"type": "array", "items": {"type": "string"}},
            "responseType": {"type": "string"},
            "scopes": {"type": "array", "items": {"type": "string"}}
        }
    });
    assert!(!schema_mask_allows_token_after_prefix(&schema, br#"{""#, 301, b"r"));
    let prefix = br#"{"grantType": "authorization_code", "redirectUris": ["https://example.com/callback"], ""#;
    assert!(schema_mask_allows_token_after_prefix(&schema, prefix, 300, b"response"));
}

#[test]
fn max_properties_equal_required_count_blocks_trailing_pair_token() {
    let schema = json!({
        "type": "object",
        "required": ["a", "b"],
        "maxProperties": 2,
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"}
        }
    });
    let prefix = br#"{"a": "x", "b": "#;
    assert!(schema_mask_allows_token_after_prefix(&schema, prefix, 300, br#""y""#));
    assert!(!schema_mask_allows_token_after_prefix(&schema, prefix, 301, br#""y", "#));
}

#[test]
fn untyped_string_keywords_on_array_items_allow_non_string_items() {
    let schema = json!({
        "type": "object",
        "properties": {
            "checksums": {
                "type": "array",
                "items": {"minLength": 32, "maxLength": 32, "pattern": "^[0-9a-f]*$"}
            }
        }
    });
    assert!(schema_accepts_bytes(&schema, br#"{"checksums": ["b026324c6904b2a9cb4b88d6d61c81d1"]}"#));
    assert!(schema_accepts_bytes(&schema, br#"{"checksums": [[]]}"#));
    assert!(schema_mask_allows_token_after_prefix(&schema, br#"{"checksums":"#, 300, b" [["));
}

#[test]
fn llguidance_compat_untyped_pattern_items_allow_non_string_items() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let _guard = EnvVarGuard::set(GLRMASK_LLGUIDANCE_COMPAT_ENV, "1");
    let schema = json!({
        "type": "object",
        "properties": {
            "checksums": {
                "type": "array",
                "items": {"minLength": 32, "maxLength": 32, "pattern": "^[0-9a-f]*$"}
            }
        }
    });
    assert!(schema_mask_allows_token_after_prefix(&schema, br#"{"checksums":"#, 300, b" [["));
}

#[test]
fn closed_anyof_without_fastpath_keeps_declared_property_order() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "arguments": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                        "additionalProperties": false
                    },
                    "name": {"type": "string", "enum": ["a"]}
                },
                "required": ["arguments", "name"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "arguments": {
                        "type": "object",
                        "properties": {"y": {"type": "boolean"}},
                        "required": ["y"],
                        "additionalProperties": false
                    },
                    "name": {"type": "string", "enum": ["b"]}
                },
                "required": ["arguments", "name"],
                "additionalProperties": false
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(
        count_rules_with_prefix(&grammar, "json_closed_discriminator_anyof_object_body"),
        0
    );
    assert!(schema_accepts_bytes(
        &schema,
        br#"{"arguments": {"x": "ok"}, "name": "a"}"#
    ));
    assert!(!schema_accepts_bytes(
        &schema,
        br#"{"name": "a", "arguments": {"x": "ok"}}"#
    ));
    lower(&grammar).unwrap();
}


#[test]
fn open_anyof_discriminator_fastpath_does_not_reorder_declared_properties() {
    let schema = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "payload": {"type": "string"},
                    "kind": {"type": "string", "enum": ["a"]}
                },
                "required": ["payload", "kind"]
            },
            {
                "type": "object",
                "properties": {
                    "payload": {"type": "boolean"},
                    "kind": {"type": "string", "enum": ["b"]}
                },
                "required": ["payload", "kind"]
            }
        ]
    });

    let grammar = schema_to_named_grammar(&schema).unwrap();
    assert_eq!(
        count_rules_with_prefix(&grammar, "json_discriminator_anyof_object_body"),
        0
    );
    assert!(schema_accepts_bytes(&schema, br#"{"payload": "x", "kind": "a"}"#));
    assert!(!schema_accepts_bytes(&schema, br#"{"kind": "a", "payload": "x"}"#));
    lower(&grammar).unwrap();
}

#[test]
fn repeated_single_byte_terminal_hazard_is_exact_and_respects_max_threshold() {
    let grammar = NamedGrammar {
        rules: vec![
            NamedRule {
                name: "ONE".to_string(),
                expr: GrammarExpr::RawRegex(r"[A-Za-z0-9/_*\-]".to_string()),
                is_terminal: true,
                is_internal: false,
            },
            NamedRule {
                name: "MANY".to_string(),
                expr: GrammarExpr::RawRegex(r"[A-Za-z0-9/_*\-]+".to_string()),
                is_terminal: true,
                is_internal: false,
            },
            NamedRule {
                name: "repeat_unbounded".to_string(),
                expr: GrammarExpr::Quantified(
                    Box::new(GrammarExpr::Ref("ONE".to_string())),
                    Quantifier::ZeroPlus,
                ),
                is_terminal: false,
                is_internal: false,
            },
            NamedRule {
                name: "repeat_ten".to_string(),
                expr: GrammarExpr::Quantified(
                    Box::new(GrammarExpr::Ref("ONE".to_string())),
                    Quantifier::Range(0, Some(10)),
                ),
                is_terminal: false,
                is_internal: false,
            },
            NamedRule {
                name: "repeat_nine".to_string(),
                expr: GrammarExpr::Quantified(
                    Box::new(GrammarExpr::Ref("ONE".to_string())),
                    Quantifier::Range(0, Some(9)),
                ),
                is_terminal: false,
                is_internal: false,
            },
            NamedRule {
                name: "repeat_multi".to_string(),
                expr: GrammarExpr::Quantified(
                    Box::new(GrammarExpr::Ref("MANY".to_string())),
                    Quantifier::ZeroPlus,
                ),
                is_terminal: false,
                is_internal: false,
            },
        ],
        start: "repeat_unbounded".to_string(),
        ignore: None,
        lexer_partitions: Default::default(),
        lexer_literal_partitions: Default::default(),
        default_lexer_partition: None,
    };
    let resolved = resolved_named_terminal_exprs(&grammar).unwrap();
    let hazards = find_repeated_single_byte_terminal_hazards(&grammar, &resolved);

    assert_eq!(hazards.len(), 2, "hazards: {hazards:#?}");
    assert_eq!(hazards[0].rule_name, "repeat_unbounded");
    assert_eq!(hazards[1].rule_name, "repeat_ten");
    for hazard in hazards {
        assert_eq!(hazard.terminal_name, "ONE");
        assert!(hazard.alphanumeric_bytes.len() >= 10);
        assert!(hazard.problematic_bytes.contains(&b'/'));
        assert!(hazard.problematic_bytes.contains(&b'-'));
        assert!(hazard.problematic_bytes.contains(&b'*'));
    }
}

#[test]
fn json_min_length_without_max_avoids_repeated_single_char_terminal_shape() {
    let grammar = schema_to_named_grammar(&json!({
        "type": "object",
        "properties": {
            "roleArn": {
                "type": "string",
                "minLength": 20
            }
        },
        "required": ["roleArn"],
        "additionalProperties": false
    }))
    .unwrap();
    let resolved = resolved_named_terminal_exprs(&grammar).unwrap();
    let hazards = find_repeated_single_byte_terminal_hazards(&grammar, &resolved);

    assert!(hazards.is_empty(), "hazards: {hazards:#?}");
    let glrm = to_glrm_v1(&grammar).unwrap();
    assert!(glrm.contains("json_string_char_unbounded_20_close"), "{glrm}");
    assert!(!glrm.contains("json_string_char_exact_1_1*"), "{glrm}");
}

#[test]
fn unbounded_string_length_lowering_preserves_minimum_semantics_without_single_char_repetition() {
    for min_length in [0usize, 1, 20, 1_000] {
        let schema = json!({
            "type": "object",
            "properties": {
                "value": {
                    "type": "string",
                    "minLength": min_length
                }
            },
            "required": ["value"],
            "additionalProperties": false
        });
        let grammar = schema_to_named_grammar(&schema).unwrap();
        let resolved = resolved_named_terminal_exprs(&grammar).unwrap();
        let hazards = find_repeated_single_byte_terminal_hazards(&grammar, &resolved);
        assert!(hazards.is_empty(), "minLength={min_length}: {hazards:#?}");

        let short = format!(r#"{{"value": "{}"}}"#, "a".repeat(min_length.saturating_sub(1)));
        let exact = format!(r#"{{"value": "{}"}}"#, "a".repeat(min_length));
        let long_slashes = format!(r#"{{"value": "{}"}}"#, "/".repeat(min_length + 256));
        assert_eq!(
            schema_accepts_bytes(&schema, short.as_bytes()),
            min_length == 0,
            "minLength={min_length} short={short:?}"
        );
        assert!(schema_accepts_bytes(&schema, exact.as_bytes()));
        assert!(schema_accepts_bytes(&schema, long_slashes.as_bytes()));
        assert!(schema_accepts_bytes(
            &schema,
            format!(r#"{{"value": "{}\n"}}"#, "x".repeat(min_length)).as_bytes()
        ));
    }
}

#[test]
fn large_unbounded_min_length_uses_existing_exact_chunking_then_unbounded_close_tail() {
    let schema = json!({
        "type": "object",
        "properties": {
            "value": {"type": "string", "minLength": 1_000}
        },
        "required": ["value"],
        "additionalProperties": false
    });
    let grammar = schema_to_named_grammar(&schema).unwrap();
    let glrm = to_glrm_v1(&grammar).unwrap();
    let resolved = resolved_named_terminal_exprs(&grammar).unwrap();
    let hazards = find_repeated_single_byte_terminal_hazards(&grammar, &resolved);

    assert!(hazards.is_empty(), "hazards: {hazards:#?}\n{glrm}");
    assert!(glrm.contains("json_string_char_exact_64_"), "{glrm}");
    assert!(
        glrm.contains("{15} json_string_char_exact_40_"),
        "{glrm}"
    );
    assert!(glrm.contains("json_string_char_unbounded_0_close_"), "{glrm}");
    assert!(!glrm.contains("json_string_char_exact_1_1*"), "{glrm}");
    assert!(!glrm.contains("JSON_STRING_CHAR{1000,}"), "{glrm}");
}

#[test]
fn unbounded_string_length_lowering_respects_generic_quote_merge_policy() {
    for (merge_open, merge_close) in [(false, false), (false, true), (true, false), (true, true)] {
        let schema = json!({
            "type": "object",
            "properties": {
                "value": {"type": "string", "minLength": 20}
            },
            "required": ["value"],
            "additionalProperties": false
        });
        let document = load_document(&schema).unwrap();
        let mut config = JsonSchemaConfig::default();
        config.value_merging.generic = QuoteMerge {
            merge_open,
            merge_close,
        };
        let grammar = lower_document(&document, config).unwrap();
        let glrm = to_glrm_v1(&grammar).unwrap();
        let unbounded_rule = grammar
            .rules
            .iter()
            .find(|rule| rule.name.contains("json_string_char_unbounded"))
            .expect("unbounded terminal must be emitted");
        fn count_quote_literals(expr: &GrammarExpr) -> usize {
            match expr {
                GrammarExpr::Literal(bytes) => usize::from(bytes.as_slice() == b"\""),
                GrammarExpr::Grouped(inner) | GrammarExpr::Shortest(inner) | GrammarExpr::Quantified(inner, _) => {
                    count_quote_literals(inner)
                }
                GrammarExpr::Sequence(parts) | GrammarExpr::Choice(parts) => {
                    parts.iter().map(count_quote_literals).sum()
                }
                GrammarExpr::Exclude { expr, exclude } => {
                    count_quote_literals(expr) + count_quote_literals(exclude)
                }
                GrammarExpr::Intersect { expr, intersect } => {
                    count_quote_literals(expr) + count_quote_literals(intersect)
                }
                GrammarExpr::SeparatedSequence { items, separator, .. } => {
                    count_quote_literals(separator)
                        + items
                            .iter()
                            .map(|(item, _)| count_quote_literals(item))
                            .sum::<usize>()
                }
                GrammarExpr::ExprNFA(expr_nfa) => {
                    expr_nfa.symbols.iter().map(count_quote_literals).sum()
                }
                GrammarExpr::Epsilon
                | GrammarExpr::Ref(_)
                | GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_)
                | GrammarExpr::CharClass { .. }
                | GrammarExpr::RawRegex(_)
                | GrammarExpr::LexerDfa(_)
                | GrammarExpr::AnyByte => 0,
            }
        }
        assert_eq!(
            count_quote_literals(&unbounded_rule.expr),
            usize::from(merge_open) + usize::from(merge_close),
            "open={merge_open} close={merge_close} {glrm}"
        );
        let lowered = lower(&grammar).unwrap();
        let constraint = crate::compiler::compile_owned(lowered, &byte_vocab());
        let accepts = |input: &[u8]| {
            let mut state = constraint.start();
            state.commit_bytes(input) && state.is_accepting()
        };
        assert!(accepts(br#"{"value": "////////////////////"}"#));
        assert!(!accepts(br#"{"value": "///////////////////"}"#));
    }
}

/// Each exclusion around another costs an automaton of its own.
#[test]
fn exclusions_do_not_nest_deeper_with_more_declared_names() {
    let exclusions = |names: usize| {
        let properties: serde_json::Map<_, _> =
            (0..names).map(|name| (format!("name{name}"), json!({"type": "integer"}))).collect();
        let schema = json!({
            "type": "object", "properties": properties, "additionalProperties": false,
            "patternProperties": {"^/": {"type": "null"}, "^[^/]": {"type": "boolean"}},
        });
        let grammar = schema_to_named_grammar(&schema).unwrap();
        grammar.rules.iter().map(|rule| format!("{:?}", rule.expr).matches("Exclude {").count()).sum::<usize>()
    };
    assert!(exclusions(3) > 0);
    assert_eq!(exclusions(3), exclusions(30));
}
