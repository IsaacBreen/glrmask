use std::{env, ffi::OsString};

use glrmask::{ConstraintInner as Constraint, Vocab};
use glrmask::__private::ConstraintExt as _;

struct EnvVarGuard {
    key: &'static str,
    original: Option<OsString>,
}

impl EnvVarGuard {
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
        match &self.original {
            Some(value) => unsafe {
                glrmask::__private::set_env_var(self.key, Some(value.to_str().expect("environment override is valid UTF-8")));
            },
            None => unsafe {
                glrmask::__private::set_env_var(self.key, None);
            },
        }
        if self.key == "GLRMASK_LLGUIDANCE_COMPAT" {
            let original_enabled = self.original.as_ref().is_some_and(|value| value != "0" && !value.is_empty());
            glrmask::ConstraintInner::set_test_compat_mode(original_enabled);
        }
    }
}

fn vocab(entries: &[&[u8]]) -> Vocab {
    Vocab::new(
        entries
            .iter()
            .enumerate()
            .map(|(id, bytes)| (id as u32, bytes.to_vec()))
            .collect::<Vec<_>>()).unwrap()
}

fn token_allowed(mask: &[u32], id: usize) -> bool {
    mask.get(id / 32)
        .map(|word| (word >> (id % 32)) & 1 != 0)
        .unwrap_or(false)
}

/// As in every other name. It was allowed as an undeclared one, whose value nothing checked.
#[test]
fn o4836_pattern_property_key_rejects_partial_unicode_escape_token() {
    let _compat = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
    let schema = r#"{
        "type": "object",
        "properties": {
            "attributes": {
                "type": "object",
                "patternProperties": {
                    "^.*$": {"type": "array"}
                }
            }
        }
    }"#;
    let prefix = br#"{"attributes": {""#;
    let token = br#"\uC"#;
    let constraint = Constraint::compile(glrmask::Grammar::json_schema(schema), &vocab(&[token])).unwrap();

    let mut token_state = constraint.start();
    assert!(token_state.commit_bytes(prefix));
    assert!(!token_allowed(&token_state.mask(), 0));
    assert!(!token_state.commit_token(0));
}

#[test]
fn string_rejects_partial_unicode_escape_token_like_llguidance_native() {
    let _compat = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
    let schema = r#"{"type": "string"}"#;
    let token = br#"\uC"#;
    let constraint = Constraint::compile(glrmask::Grammar::json_schema(schema), &vocab(&[token])).unwrap();

    let mut token_state = constraint.start();
    assert!(token_state.commit_bytes(b"\""));
    assert!(!token_allowed(&token_state.mask(), 0));
    assert!(!token_state.commit_token(0));
}

#[test]
fn string_mask_allows_bare_unicode_escape_prefix_token_but_rejects_partial_hex_token() {
    let _compat = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
    let schema = r#"{"type": "string"}"#;
    let bare_unicode_prefix = br#"\u"#;
    let partial_hex_escape = br#"\uC"#;
    let newline_escape = br#"\n"#;
    let constraint = Constraint::compile(glrmask::Grammar::json_schema(schema), &vocab(&[bare_unicode_prefix, partial_hex_escape, newline_escape]))
    .unwrap();

    let mut token_state = constraint.start();
    assert!(token_state.commit_bytes(b"\""));
    let mask = token_state.mask();
    assert!(token_allowed(&mask, 0));
    assert!(!token_allowed(&mask, 1));
    assert!(token_allowed(&mask, 2));
}

#[test]
fn unrestricted_object_key_rejects_partial_unicode_escape_token_like_llguidance_native() {
    let _compat = EnvVarGuard::set("GLRMASK_LLGUIDANCE_COMPAT", "1");
    let schema = r#"{"type": "object", "additionalProperties": true}"#;
    let prefix = br#"{""#;
    let token = br#"\uC"#;
    let constraint = Constraint::compile(glrmask::Grammar::json_schema(schema), &vocab(&[token])).unwrap();

    let mut token_state = constraint.start();
    assert!(token_state.commit_bytes(prefix));
    assert!(!token_allowed(&token_state.mask(), 0));
    assert!(!token_state.commit_token(0));
}
