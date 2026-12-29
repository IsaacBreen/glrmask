//! Assertion policy runs before optimizations, including in negative contexts.
//! Only schema positions are visited; instance/annotation payloads are opaque.
use serde_json::{Map, Value, json};
use super::error::{ImportResult, SchemaImportError};
use super::place::Place;

pub fn prepare_document(root: Value) -> ImportResult<Value> {
    prepare(root, &Place::Root)
}

fn unsupported(path: &Place<'_>, feature: &str) -> SchemaImportError {
    SchemaImportError::at(path, format!("unsupported assertion: {feature}"))
}

fn prepare(schema: Value, path: &Place<'_>) -> ImportResult<Value> {
    let input = match schema {
        Value::Object(input) => input,
        Value::Bool(_) => return Ok(schema),
        _ => return Err(SchemaImportError::at(path, "malformed schema: expected object or boolean")),
    };
    // Validate before simplification, so unsupported assertions never become
    // `false` (especially under not/if/unevaluated*).
    let mut out = Map::with_capacity(input.len());
    for (key, value) in input {
        let value = prepare_keyword(&key, value, &Place::Key(path, &key))?;
        out.insert(key, value);
    }
    // A format only concerns strings, so one like "int32" on an integer has no effect.
    if excludes_type(&out, "string") { out.remove("format"); }
    if let Some(format) = out.get("format").and_then(Value::as_str)
        && super::format::body_regex(format).is_none() {
            return Err(unsupported(&Place::Key(path, "format"), &format!(
                "format {format:?}. Supported formats: {}. Remove \"format\" to accept every string that the rest of the schema allows",
                super::format::SUPPORTED,
            )));
        }
    if let Some(unique) = out.remove("uniqueItems") {
        let unique = unique.as_bool().ok_or_else(|| SchemaImportError::at(Place::Key(path, "uniqueItems"), "malformed uniqueItems: expected boolean"))?;
        let no_arrays = excludes_type(&out, "array");
        let at_most_one = out.get("maxItems").and_then(Value::as_u64).is_some_and(|m| m <= 1)
            || (out.get("items") == Some(&Value::Bool(false))
                && out.get("prefixItems").and_then(Value::as_array).is_none_or(|p| p.len() <= 1));
        if unique && !no_arrays && !at_most_one {
            return Err(unsupported(&Place::Key(path, "uniqueItems"), "uniqueItems:true requires arrays of at most one item"));
        }
    }
    if let Some(negated) = out.remove("not") {
        let complement = if negated == Value::Bool(false) || negated == json!({"not":true}) { Value::Bool(true) }
        else if negated == Value::Bool(true) || negated == json!({}) { Value::Bool(false) }
        else if let Some(map) = negated.as_object().filter(|m| m.len() == 1 && m.contains_key("type")) {
            let types = match &map["type"] {
                Value::String(t) => vec![t.as_str()],
                Value::Array(ts) => ts.iter().filter_map(Value::as_str).collect(),
                _ => return Err(unsupported(&Place::Key(path, "not"), "negation of malformed type")),
            };
            if types.contains(&"integer") || types.iter().any(|t| !["null","boolean","object","array","string","number"].contains(t)) {
                return Err(unsupported(&Place::Key(path, "not"), "only boolean and primitive type complements are supported"));
            }
            let remaining: Vec<_> = ["null","boolean","object","array","string","number"].into_iter().filter(|t| !types.contains(t)).collect();
            if remaining.is_empty() { Value::Bool(false) } else { json!({"type":remaining}) }
        } else {
            return Err(unsupported(&Place::Key(path, "not"), "general negation; only boolean and primitive type complements are supported"));
        };
        append_all_of(&mut out, complement);
    }
    let test = out.remove("if");
    let then = out.remove("then");
    let otherwise = out.remove("else");
    if let Some(test) = test {
        let selected = if test == Value::Bool(true) || test == json!({}) { then }
        else if test == Value::Bool(false) { otherwise }
        else if then.as_ref().is_none_or(is_true) && otherwise.as_ref().is_none_or(is_true) { None }
        else { return Err(unsupported(&Place::Key(path, "if"), "conditional assertions require a constant condition or vacuous branches")); };
        if let Some(selected) = selected { append_all_of(&mut out, selected); }
    }
    // Current combinator sibling extraction cannot preserve two independent
    // combinators. Refuse the combination before either assertion is lost.
    if ["allOf", "anyOf", "oneOf"].iter().filter(|key| out.contains_key(**key)).count() > 1 {
        return Err(unsupported(path, "multiple sibling combinators require an exact intersection"));
    }
    for key in ["unevaluatedProperties", "unevaluatedItems"] {
        if out.get(key) == Some(&Value::Bool(true)) { out.remove(key); }
    }
    if !out.contains_key("contains") { out.remove("minContains"); out.remove("maxContains"); }
    if out.get("dependentSchemas") == Some(&json!({})) { out.remove("dependentSchemas"); }
    // Orphan then/else have no validation effect.
    Ok(Value::Object(out))
}

/// Whether the schema's own `type` rules out every value of one type.
fn excludes_type(schema: &Map<String, Value>, name: &str) -> bool {
    schema.get("type").is_some_and(|t| match t {
        Value::String(t) => t != name,
        Value::Array(ts) => ts.iter().all(|t| t.as_str().is_some_and(|t| t != name)),
        _ => false,
    })
}

/// Prepares the schemas under one keyword.
fn prepare_keyword(key: &str, value: Value, path: &Place<'_>) -> ImportResult<Value> {
    Ok(match key {
        "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas" => {
            let Value::Object(map) = value else {
                return Err(SchemaImportError::at(path, "malformed schema map"));
            };
            Value::Object(map.into_iter().map(|(name, child)| {
                let child = prepare(child, &Place::Key(path, &name))?;
                Ok((name, child))
            }).collect::<ImportResult<_>>()?)
        }
        "dependencies" => {
            let Value::Object(map) = value else {
                return Err(SchemaImportError::at(path, "malformed dependencies"));
            };
            Value::Object(map.into_iter().map(|(name, child)| {
                let child = if child.is_array() { child } else { prepare(child, &Place::Key(path, &name))? };
                Ok((name, child))
            }).collect::<ImportResult<_>>()?)
        }
        "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
            let Value::Array(items) = value else {
                return Err(SchemaImportError::at(path, "malformed schema array"));
            };
            if items.is_empty() { return Err(SchemaImportError::at(path, "malformed schema: schema array must be nonempty")); }
            prepare_list(items, path)?
        }
        "items" | "additionalItems" | "additionalProperties" | "propertyNames" | "not" | "if" | "then" | "else" | "contains" | "unevaluatedProperties" | "unevaluatedItems" => match value {
            Value::Array(items) if key == "items" => prepare_list(items, path)?,
            value => prepare(value, path)?,
        },
        _ => value,
    })
}

fn prepare_list(items: Vec<Value>, path: &Place<'_>) -> ImportResult<Value> {
    items.into_iter().enumerate().map(|(index, child)| prepare(child, &Place::Index(path, index)))
        .collect::<ImportResult<_>>().map(Value::Array)
}
fn is_true(value: &Value) -> bool { value == &Value::Bool(true) || value == &json!({}) }
fn append_all_of(out: &mut Map<String, Value>, constraint: Value) {
    if is_true(&constraint) { return; }
    out.entry("allOf").or_insert_with(|| json!([])).as_array_mut().expect("validated allOf").push(constraint);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unsupported_remains_error_in_negative_and_dead_contexts() {
        for schema in [json!({"not":{"uniqueItems":true}}),json!({"allOf":[false,{"if":{"type":"string"},"then":false}]}),json!({"properties":{"a/b":{"uniqueItems":true}}})] {
            let err = prepare_document(schema.clone()).unwrap_err();
            assert!(err.message().contains("unsupported assertion"), "{err:?}");
        }
        assert!(prepare_document(json!({"properties":{"a/b":{"uniqueItems":true}}})).unwrap_err().message().contains("#/properties/a~1b/uniqueItems"));
    }
    #[test]
    fn unknown_formats_are_errors_where_a_string_is_possible() {
        for schema in [json!({"format":"color"}), json!({"type":"string","format":"color"}), json!({"type":["integer","string"],"format":"color"}), json!({"enum":["a"],"format":"color"}), json!({"not":{"format":"color"}})] {
            let err = prepare_document(schema.clone()).unwrap_err();
            assert!(err.message().contains("/format: unsupported assertion: format \"color\". Supported formats: date-time, "), "{err:?}");
            assert!(err.message().contains("Remove \"format\""), "{err:?}");
        }
        assert_eq!(prepare_document(json!({"type":"integer","format":"int32"})).unwrap(), json!({"type":"integer"}));
        assert_eq!(prepare_document(json!({"type":["number","null"],"format":"date"})).unwrap(), json!({"type":["number","null"]}));
        assert_eq!(prepare_document(json!({"type":"string","format":"date"})).unwrap(), json!({"type":"string","format":"date"}));
    }
    #[test]
    fn exact_redundant_uniqueness_and_constant_conditionals() {
        for schema in [json!({"uniqueItems":false}),json!({"uniqueItems":true,"maxItems":1}),json!({"uniqueItems":true,"type":"string"}),json!({"if":true,"then":{"type":"integer"}}),json!({"not":{"type":"string"}})] {
            assert!(prepare_document(schema.clone()).is_ok());
        }
        assert!(prepare_document(json!({"uniqueItems":"true"})).unwrap_err().message().contains("malformed"));
    }
    #[test]
    fn metadata_and_instance_payloads_are_opaque() {
        let schema = json!({"default":{"uniqueItems":true},"const":{"if":{},"not":{}},"examples":[{"not":{"uniqueItems":true}}]});
        assert_eq!(prepare_document(schema.clone()).unwrap(), schema);
    }
}
