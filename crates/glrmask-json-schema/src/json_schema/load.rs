use std::collections::BTreeSet;

use serde_json::{Map, Value};

use rayon::prelude::*;

use super::ast::{
    AdditionalProperties, ArraySchema, NumberSchema, ObjectSchema, PatternPropertySchema,
    PropertySchema, Schema, SchemaAssertions, SchemaDefinition, SchemaDocument, SchemaKind,
    SchemaType, StringSchema,
};
use super::error::{ImportResult, SchemaImportError};
use super::place::Place;
use super::self_reference::remove_self_references;

/// Raw-document facts needed before typed loading. A single scan avoids
/// repeatedly walking large schemas that have neither definitions nor refs.
#[derive(Default)]
pub struct DocumentFeatures {
    pub has_one_of: bool,
    has_definitions: bool,
    has_local_id_alias: bool,
    ref_pointers: BTreeSet<String>,
}

pub fn scan_document_features(root: &Value) -> DocumentFeatures {
    let mut features = DocumentFeatures::default();
    scan_document_features_inner(root, true, &mut features);
    features
}

fn scan_document_features_inner(value: &Value, is_root: bool, features: &mut DocumentFeatures) {
    match value {
        Value::Object(object) => {
            features.has_one_of |= object.contains_key("oneOf");
            features.has_definitions |= object.contains_key("$defs") || object.contains_key("definitions");
            if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
                features.ref_pointers.insert(reference.to_owned());
            }
            let has_local_alias = object
                .get("$id")
                .or_else(|| object.get("id"))
                .and_then(Value::as_str)
                .is_some_and(|alias| alias.starts_with('#') || (is_root && alias.ends_with('#')));
            features.has_local_id_alias |= has_local_alias;
            let scanned = visit_schema_children(object, &Place::Root, |_, _, child| {
                scan_document_features_inner(child, false, features);
                Ok(())
            });
            debug_assert!(scanned.is_ok());
        }
        Value::Array(items) => {
            for child in items {
                scan_document_features_inner(child, false, features);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn singleton_all_of_ref_without_siblings(assertions: &SchemaAssertions) -> Option<&str> {
    if assertions.all_of.len() != 1 {
        return None;
    }

    if assertions.has_value_assertions_without_combinators()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }

    match &assertions.all_of[0].kind {
        SchemaKind::Ref(reference) => Some(reference.as_str()),
        _ => None,
    }
}

fn one_of_mixes_ref_and_inline_branches(branches: &[Schema]) -> bool {
    branches.len() > 1
        && branches
            .iter()
            .any(|branch| matches!(branch.kind, SchemaKind::Ref(_)))
        && branches
            .iter()
            .any(|branch| {
                !matches!(branch.kind, SchemaKind::Ref(_))
                    && !schema_is_null_only_inline_branch(branch)
            })
}

fn schema_is_null_only_inline_branch(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };

    matches!(assertions.types.as_deref(), Some([SchemaType::Null]))
        && assertions.const_value.is_none()
        && assertions.enum_values.is_none()
        && assertions.object.is_none()
        && assertions.array.is_none()
        && assertions.string.is_none()
        && assertions.number.is_none()
        && assertions.any_of.is_empty()
        && assertions.one_of.is_empty()
        && assertions.all_of.is_empty()
}

fn schema_is_object_shaped_inline_branch(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };

    assertions.object.is_some()
}

fn schema_is_array_shaped_inline_branch(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };

    assertions.array.is_some()
}

fn one_of_can_normalize_mixed_local_refs(branches: &[Schema]) -> bool {
    branches.len() > 1
        && branches.iter().any(|branch| matches!(branch.kind, SchemaKind::Ref(_)))
        && branches.iter().all(|branch| match &branch.kind {
            SchemaKind::Ref(reference) => reference.starts_with('#'),
            _ => {
                schema_is_null_only_inline_branch(branch)
                    || schema_is_object_shaped_inline_branch(branch)
                    || schema_is_array_shaped_inline_branch(branch)
            }
        })
}

fn schema_has_single_primitive_inline_family(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };

    if assertions.object.is_some()
        || assertions.array.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return false;
    }

    if matches!(
        assertions.types.as_deref(),
        Some([SchemaType::String])
            | Some([SchemaType::Number])
            | Some([SchemaType::Integer])
            | Some([SchemaType::Boolean])
    ) {
        return true;
    }

    assertions.const_value.as_ref().is_some_and(|value| {
        value.is_string() || value.is_number() || value.is_boolean()
    })
}

fn one_of_can_defer_local_ref_disjoint_family_proof(branches: &[Schema]) -> bool {
    branches.len() > 1
        && branches.iter().any(|branch| matches!(branch.kind, SchemaKind::Ref(_)))
        && branches.iter().all(|branch| match &branch.kind {
            SchemaKind::Ref(reference) => reference.starts_with('#'),
            _ => {
                schema_has_single_primitive_inline_family(branch)
                    || schema_is_null_only_inline_branch(branch)
                    || schema_is_object_shaped_inline_branch(branch)
                    || schema_is_array_shaped_inline_branch(branch)
            }
        })
}

fn normalize_mixed_ref_one_of_branches(branches: &mut [Schema]) {
    for branch in branches {
        if matches!(branch.kind, SchemaKind::Ref(_)) {
            let wrapped_ref = branch.clone();
            *branch = Schema::assertions(
                format!("{}/<mixed-ref-oneof>", branch.location),
                SchemaAssertions {
                    all_of: vec![wrapped_ref],
                    ..SchemaAssertions::default()
                },
            );
        }
    }
}

/// Visits the schema-valued keyword positions of `object`, which stands at
/// `place`: the keyword, where the child stands, and the child. Literal data
/// (const/enum) and annotations must never be interpreted as schemas by
/// indexing scans.
pub(super) fn visit_schema_children<'a>(
    object: &'a Map<String, Value>,
    place: &Place<'_>,
    mut visit: impl FnMut(&str, &Place<'_>, &'a Value) -> ImportResult<()>,
) -> ImportResult<()> {
    for (key, value) in object {
        let place = Place::Key(place, key);
        match key.as_str() {
            "$defs" | "definitions" | "properties" | "patternProperties" | "dependentSchemas" | "dependencies" => {
                for (name, child) in value.as_object().into_iter().flatten() {
                    if key == "dependencies" && child.is_array() { continue; }
                    visit(key, &Place::Key(&place, name), child)?;
                }
            },
            "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                for (index, child) in value.as_array().into_iter().flatten().enumerate() {
                    visit(key, &Place::Index(&place, index), child)?;
                }
            },
            "items" if value.is_array() => {
                for (index, child) in value.as_array().into_iter().flatten().enumerate() {
                    visit(key, &Place::Index(&place, index), child)?;
                }
            },
            "items" | "additionalItems" | "additionalProperties" | "not" | "if" | "then" | "else" | "contains" | "propertyNames" | "unevaluatedProperties" | "unevaluatedItems" => {
                visit(key, &place, value)?;
            },
            _ => {},
        }
    }
    Ok(())
}

fn local_id_alias(object: &Map<String, Value>, is_root: bool) -> Option<String> {
    let alias = object
        .get("$id")
        .or_else(|| object.get("id"))
        .and_then(Value::as_str)?;
    if alias.starts_with("#") {
        return Some(alias.to_string());
    }
    if is_root && alias.ends_with("#") {
        return Some(alias.to_string());
    }
    None
}

pub fn load_document(root: &Value) -> ImportResult<SchemaDocument> {
    let features = scan_document_features(root);
    load_document_with_features(root, &features)
}

pub fn load_document_with_features(
    root: &Value,
    features: &DocumentFeatures,
) -> ImportResult<SchemaDocument> {
    let profile = glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some();
    let total_started = profile.then(glrmask_invariant::Instant::now);
    let definitions_started = profile.then(glrmask_invariant::Instant::now);
    let mut definitions = Vec::new();
    if features.has_definitions {
        collect_definitions(root, &Place::Root, &mut definitions)?;
    }
    let definitions_ms = definitions_started
        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);

    // JSON-pointer references are materialized below only if named by a $ref.
    // The independent index is needed solely for explicit local id aliases.
    let aliases_started = profile.then(glrmask_invariant::Instant::now);
    let mut ref_targets = Vec::new();
    if features.has_local_id_alias {
        collect_local_id_aliases(root, &Place::Root, &mut ref_targets)?;
    }
    let aliases_ms = aliases_started
        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);

    let refs_started = profile.then(glrmask_invariant::Instant::now);
    let mut known = definitions.iter().chain(&ref_targets)
        .map(|definition| definition.pointer.clone())
        .collect::<std::collections::HashSet<_>>();
    for reference in &features.ref_pointers {
        if reference == "#" || !reference.starts_with("#/") {
            continue;
        }
        let pointer_path = &reference[1..];
        if !known.contains(reference) && let Some(resolved_value) = root.pointer(pointer_path) {
            known.insert(reference.clone());
            let schema = load_schema_at(resolved_value, reference)?;
            ref_targets.push(SchemaDefinition {
                pointer: reference.clone(),
                schema,
            });
        }
    }
    let refs_ms = refs_started
        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);

    let root_started = profile.then(glrmask_invariant::Instant::now);
    let loaded_root = load_schema_at(root, "#")?;
    let root_ms = root_started
        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);

    if let Some(total_started) = total_started {
        eprintln!(
            "[glrmask/profile][json_schema_load] definitions={} ref_targets={} definitions_ms={:.3} aliases_ms={:.3} refs_ms={:.3} root_ms={:.3} total_ms={:.3}",
            definitions.len(),
            ref_targets.len(),
            definitions_ms,
            aliases_ms,
            refs_ms,
            root_ms,
            total_started.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let mut document = SchemaDocument {
        root: loaded_root,
        definitions,
        ref_targets,
    };
    remove_self_references(&mut document);
    Ok(document)
}

fn collect_definitions(
    value: &Value,
    place: &Place<'_>,
    out: &mut Vec<SchemaDefinition>,
) -> ImportResult<()> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };

    for container_key in ["$defs", "definitions"] {
        if let Some(defs) = object.get(container_key).and_then(Value::as_object) {
            let container = Place::Key(place, container_key);
            let parallel = defs.len() >= 16
                && crate::grammar::may_share_work_here()
                && glrmask_invariant::env::var("GLRMASK_JSON_SCHEMA_PARALLEL_DEFINITIONS")
                    .map(|value| {
                        !matches!(
                            value.trim().to_ascii_lowercase().as_str(),
                            "" | "0" | "false" | "no" | "off"
                        )
                    })
                    .unwrap_or(true);
            if parallel {
                let entries = defs.iter().collect::<Vec<_>>();
                let batches = entries
                    .par_iter()
                    .map(|(name, schema_value)| {
                        let place = Place::Key(&container, name);
                        let pointer = place.to_string();
                        let schema = load_schema_at(schema_value, &pointer)?;
                        let mut local = vec![SchemaDefinition { pointer, schema }];
                        collect_definitions(schema_value, &place, &mut local)?;
                        Ok(local)
                    })
                    .collect::<ImportResult<Vec<_>>>()?;
                out.extend(batches.into_iter().flatten());
            } else {
                for (name, schema_value) in defs {
                    let place = Place::Key(&container, name);
                    let pointer = place.to_string();
                    let schema = load_schema_at(schema_value, &pointer)?;
                    out.push(SchemaDefinition { pointer, schema });
                    collect_definitions(schema_value, &place, out)?;
                }
            }
        }
    }

    visit_schema_children(object, place, |keyword, place, child| {
        if matches!(keyword, "$defs" | "definitions") { return Ok(()); }
        collect_definitions(child, place, out)
    })
}

/// Index explicit local `$id` aliases without eagerly parsing every schema-position path.
fn collect_local_id_aliases(
    value: &Value,
    place: &Place<'_>,
    out: &mut Vec<SchemaDefinition>,
) -> ImportResult<()> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };

    if let Some(alias) = local_id_alias(object, matches!(place, Place::Root)) {
        out.push(SchemaDefinition {
            pointer: alias,
            schema: load_schema_at(value, &place.to_string())?,
        });
    }

    visit_schema_children(object, place, |_, place, child| {
        collect_local_id_aliases(child, place, out)
    })
}

fn load_schema_at(value: &Value, location: &str) -> ImportResult<Schema> {
    match value {
        Value::Bool(true) => Ok(Schema::any(location)),
        Value::Bool(false) => Ok(Schema::never(location)),
        Value::Object(object) => load_object_schema(object, location),
        _ => Err(SchemaImportError::at(location, "schema must be a boolean or object")),
    }
}

fn load_object_schema(object: &Map<String, Value>, location: &str) -> ImportResult<Schema> {
    if let Some(schema) = load_trivial_single_type_schema(object, location) {
        return Ok(schema);
    }
    if let Some(schema) = load_trivial_homogeneous_array_schema(object, location)? {
        return Ok(schema);
    }
    validate_supported_keys(object, location)?;

    if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
        let siblings = load_assertions(object, location)?;
        if siblings.is_empty() {
            return Ok(Schema { location: location.into(), kind: SchemaKind::Ref(reference.to_string()) });
        }
        return Ok(Schema::assertions(
            location,
            SchemaAssertions {
                all_of: vec![
                    Schema { location: location.into(), kind: SchemaKind::Ref(reference.to_string()) },
                    Schema::assertions(format!("{location}/<ref-siblings>"), siblings),
                ],
                ..SchemaAssertions::default()
            },
        ));
    }

    let assertions = load_assertions(object, location)?;
    if let Some(reference) = singleton_all_of_ref_without_siblings(&assertions) {
        return Ok(Schema { location: location.into(), kind: SchemaKind::Ref(reference.to_string()) });
    }

    Ok(Schema::assertions(location, assertions))
}

/// Fast path for the overwhelmingly common leaf form `{ "type": "…" }`.
///
/// The generic loader constructs precisely these default family assertions, but
/// first probes every other JSON Schema keyword. Keep this path deliberately
/// narrow: anything with another member, a type array, or an unknown type falls
/// through to the full validating loader.
fn load_trivial_single_type_schema(object: &Map<String, Value>, location: &str) -> Option<Schema> {
    if object.len() != 1 {
        return None;
    }
    let Value::String(name) = object.get("type")? else {
        return None;
    };
    let schema_type = match name.as_str() {
        "null" => SchemaType::Null,
        "boolean" => SchemaType::Boolean,
        "object" => SchemaType::Object,
        "array" => SchemaType::Array,
        "string" => SchemaType::String,
        "number" => SchemaType::Number,
        "integer" => SchemaType::Integer,
        _ => return None,
    };

    let mut assertions = SchemaAssertions {
        types: Some(vec![schema_type]),
        ..SchemaAssertions::default()
    };
    match schema_type {
        SchemaType::Object => assertions.object = Some(ObjectSchema::default()),
        SchemaType::Array => assertions.array = Some(ArraySchema::default()),
        SchemaType::String => assertions.string = Some(StringSchema::default()),
        SchemaType::Number | SchemaType::Integer => {
            assertions.number = Some(NumberSchema::default())
        }
        SchemaType::Null | SchemaType::Boolean => {}
    }
    Some(Schema::assertions(location, assertions))
}

/// Fast path for `{ "type": "array", "items": <schema> }` with no other
/// keywords. The ordinary loader produces this same default ArraySchema but
/// probes every unrelated assertion family first.
fn load_trivial_homogeneous_array_schema(
    object: &Map<String, Value>,
    location: &str,
) -> ImportResult<Option<Schema>> {
    if object.len() != 2
        || object.get("type").and_then(Value::as_str) != Some("array")
    {
        return Ok(None);
    }
    let Some(items) = object.get("items") else {
        return Ok(None);
    };
    let item = load_schema_at(items, &format!("{location}/items"))?;
    Ok(Some(Schema::assertions(
        location,
        SchemaAssertions {
            types: Some(vec![SchemaType::Array]),
            array: Some(ArraySchema {
                items: Box::new(item),
                ..ArraySchema::default()
            }),
            ..SchemaAssertions::default()
        },
    )))
}

fn load_assertions(object: &Map<String, Value>, location: &str) -> ImportResult<SchemaAssertions> {
    let mut assertions = SchemaAssertions {
        types: load_types(object, location)?,
        const_value: object.get("const").cloned(),
        enum_values: load_enum_values(object, location)?,
        any_of: load_schema_array(object, "anyOf", location)?,
        one_of: load_schema_array(object, "oneOf", location)?,
        ..Default::default()
    };
    if one_of_mixes_ref_and_inline_branches(&assertions.one_of) {
        // Normalize the narrow safe subset where local $ref branches are mixed
        // with object-shaped, array-shaped, or null-only inline branches.
        // Explicit primitive inline branches are only allowed through when
        // lowering can later prove they are disjoint from resolved local refs.
        if one_of_can_normalize_mixed_local_refs(&assertions.one_of) {
            normalize_mixed_ref_one_of_branches(&mut assertions.one_of);
        } else if one_of_can_defer_local_ref_disjoint_family_proof(&assertions.one_of) {
            // Lowering has the resolved local-ref target map needed to prove
            // this mixed local-ref disjoint-family subset safe.
        } else {
            return Err(SchemaImportError::at(
                location,
                "oneOf constraints with mixed $ref and inline branches are not supported",
            ));
        }
    }
    assertions.all_of = load_schema_array(object, "allOf", location)?;
    assertions.not = load_schema_member(object, "not", location)?;

    if should_load_object_assertion(object, assertions.types.as_deref()) {
        assertions.object = Some(load_object_keywords(object, location)?);
    }
    if should_load_array_assertion(object, assertions.types.as_deref()) {
        assertions.array = Some(load_array_keywords(object, location)?);
    }
    if should_load_string_assertion(object, assertions.types.as_deref()) {
        assertions.string = Some(load_string_keywords(object, location)?);
    }
    if should_load_number_assertion(object, assertions.types.as_deref()) {
        assertions.number = Some(load_number_keywords(object, location)?);
    }

    Ok(assertions)
}

fn validate_supported_keys(object: &Map<String, Value>, location: &str) -> ImportResult<()> {
    let unsupported = object
        .keys()
        .filter(|key| is_unsupported_validation_key(key))
        .cloned()
        .collect::<Vec<_>>();
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(SchemaImportError::at(location, format!("unsupported keywords: {unsupported:?}")))
    }
}

fn is_unsupported_validation_key(key: &str) -> bool {
    matches!(
        key,
        "contains"
            | "minContains"
            | "maxContains"
            | "dependentSchemas"
            | "unevaluatedProperties"
            | "unevaluatedItems"
    )
}

fn load_types(object: &Map<String, Value>, location: &str) -> ImportResult<Option<Vec<SchemaType>>> {
    let Some(value) = object.get("type") else {
        return Ok(None);
    };

    let mut types = Vec::new();
    match value {
        Value::String(name) => types.push(parse_type_name(name, location)?),
        Value::Array(values) => {
            for (index, item) in values.iter().enumerate() {
                let Some(name) = item.as_str() else {
                    return Err(SchemaImportError::at(location, format!("type[{index}] must be a string")));
                };
                let schema_type = parse_type_name(name, location)?;
                if !types.contains(&schema_type) {
                    types.push(schema_type);
                }
            }
        }
        _ => return Err(SchemaImportError::at(location, "type must be a string or string array")),
    }
    Ok(Some(types))
}

fn parse_type_name(name: &str, location: &str) -> ImportResult<SchemaType> {
    match name {
        "null" => Ok(SchemaType::Null),
        "boolean" => Ok(SchemaType::Boolean),
        "object" => Ok(SchemaType::Object),
        "array" => Ok(SchemaType::Array),
        "string" => Ok(SchemaType::String),
        "number" => Ok(SchemaType::Number),
        "integer" => Ok(SchemaType::Integer),
        _ => Err(SchemaImportError::at(location, format!("unsupported JSON Schema type {name:?}"))),
    }
}

fn load_enum_values(object: &Map<String, Value>, location: &str) -> ImportResult<Option<Vec<Value>>> {
    let Some(value) = object.get("enum") else {
        return Ok(None);
    };
    let Some(values) = value.as_array() else {
        return Err(SchemaImportError::at(location, "enum must be an array"));
    };
    Ok(Some(values.clone()))
}

fn load_schema_array(
    object: &Map<String, Value>,
    key: &str,
    location: &str,
) -> ImportResult<Vec<Schema>> {
    let Some(value) = object.get(key) else {
        return Ok(Vec::new());
    };
    let Some(values) = value.as_array() else {
        return Err(SchemaImportError::at(location, format!("{key} must be an array")));
    };
    // Loading a schema is a pure function of (value, location): no shared rule
    // naming or other order-dependent state. Large branch arrays (e.g. a 512-way
    // `anyOf` catalog) parallelize cleanly; `collect` preserves branch order so
    // the result is identical to the serial load.
    if values.len() >= 16 && crate::grammar::may_share_work_here() {
        values
            .par_iter()
            .enumerate()
            .map(|(index, child)| load_schema_at(child, &format!("{location}/{key}/{index}")))
            .collect()
    } else {
        values
            .iter()
            .enumerate()
            .map(|(index, child)| load_schema_at(child, &format!("{location}/{key}/{index}")))
            .collect()
    }
}

fn load_schema_member(
    object: &Map<String, Value>,
    key: &str,
    location: &str,
) -> ImportResult<Option<Schema>> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    load_schema_at(value, &format!("{location}/{key}")).map(Some)
}

fn should_load_object_assertion(object: &Map<String, Value>, types: Option<&[SchemaType]>) -> bool {
    type_mentions(types, SchemaType::Object)
        || [
            "properties",
            "required",
            "patternProperties",
            "propertyNames",
            "additionalProperties",
            "minProperties",
            "maxProperties",
            "dependencies",
            "dependentRequired",
        ]
            .iter()
            .any(|key| object.contains_key(*key))
}

fn should_load_array_assertion(object: &Map<String, Value>, types: Option<&[SchemaType]>) -> bool {
    type_mentions(types, SchemaType::Array)
        || ["items", "prefixItems", "minItems", "maxItems"]
            .iter()
            .any(|key| object.contains_key(*key))
}

fn should_load_string_assertion(object: &Map<String, Value>, types: Option<&[SchemaType]>) -> bool {
    type_mentions(types, SchemaType::String)
        || ["minLength", "maxLength", "pattern", "format"]
            .iter()
            .any(|key| object.contains_key(*key))
}

fn should_load_number_assertion(object: &Map<String, Value>, types: Option<&[SchemaType]>) -> bool {
    type_mentions(types, SchemaType::Number)
        || type_mentions(types, SchemaType::Integer)
        || ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"]
            .iter()
            .any(|key| object.contains_key(*key))
}

fn type_mentions(types: Option<&[SchemaType]>, wanted: SchemaType) -> bool {
    types.is_some_and(|types| types.contains(&wanted))
}

fn load_object_keywords(
    object: &Map<String, Value>,
    location: &str,
) -> ImportResult<ObjectSchema> {
    let mut schema = ObjectSchema::default();
    if let Some(properties_value) = object.get("properties") {
        let Some(properties) = properties_value.as_object() else {
            return Err(SchemaImportError::at(location, "properties must be an object"));
        };
        for (name, property_value) in properties {
            let child_location = format!("{location}/properties/{}", escape_pointer_segment(name));
            schema.properties.push(PropertySchema {
                name: name.clone(),
                schema: load_schema_at(property_value, &child_location)?,
            });
        }
    }

    if let Some(required) = object.get("required") {
        let Some(required) = required.as_array() else {
            return Err(SchemaImportError::at(location, "required must be an array"));
        };
        for (index, value) in required.iter().enumerate() {
            let Some(name) = value.as_str() else {
                return Err(SchemaImportError::at(location, format!("required[{index}] must be a string")));
            };
            schema.required_order.push(name.to_string());
            schema.required.insert(name.to_string());
        }
    }

    load_legacy_dependencies(object, location, &mut schema)?;
    load_dependent_required(object, location, &mut schema)?;

    if let Some(pattern_properties_value) = object.get("patternProperties") {
        let Some(pattern_properties) = pattern_properties_value.as_object() else {
            return Err(SchemaImportError::at(location, "patternProperties must be an object"));
        };
        let pattern_properties_location = format!("{location}/patternProperties");
        for (pattern, property_value) in pattern_properties {
            let child_location = format!(
                "{pattern_properties_location}/{}",
                escape_pointer_segment(pattern)
            );
            schema.pattern_properties.push(PatternPropertySchema {
                pattern: pattern.clone(),
                schema: load_schema_at(property_value, &child_location)?,
            });
        }
    }

    schema.property_names = load_schema_member(object, "propertyNames", location)?;

    if let Some(additional) = object.get("additionalProperties") {
        let additional_location = format!("{location}/additionalProperties");
        schema.additional_properties = match additional {
            Value::Bool(true) => AdditionalProperties::AllowAny,
            Value::Bool(false) => AdditionalProperties::Deny,
            _ => AdditionalProperties::Schema(Box::new(load_schema_at(
                additional,
                &additional_location,
            )?)),
        };
    }

    schema.min_properties = read_usize_keyword(object, "minProperties", location)?.unwrap_or(0);
    schema.max_properties = read_usize_keyword(object, "maxProperties", location)?;

    Ok(schema)
}

fn insert_property_dependency(
    schema: &mut ObjectSchema,
    trigger: &str,
    dependent: String,
) {
    schema
        .property_dependencies
        .entry(trigger.to_string())
        .or_default()
        .insert(dependent);
}

fn load_property_dependency_array(
    value: &Value,
    location: &str,
    schema: &mut ObjectSchema,
    trigger: &str,
) -> ImportResult<()> {
    let Some(dependents) = value.as_array() else {
        return Err(SchemaImportError::at(location, "property dependency must be an array"));
    };
    for (index, dependent) in dependents.iter().enumerate() {
        let Some(dependent) = dependent.as_str() else {
            return Err(SchemaImportError::at(
                location,
                format!("property dependency[{index}] must be a string"),
            ));
        };
        insert_property_dependency(schema, trigger, dependent.to_string());
    }
    Ok(())
}

fn load_legacy_dependencies(
    object: &Map<String, Value>,
    location: &str,
    schema: &mut ObjectSchema,
) -> ImportResult<()> {
    let Some(dependencies) = object.get("dependencies") else {
        return Ok(());
    };
    let Some(dependencies) = dependencies.as_object() else {
        return Err(SchemaImportError::at(location, "dependencies must be an object"));
    };
    for (trigger, dependency) in dependencies {
        let dependency_location =
            format!("{location}/dependencies/{}", escape_pointer_segment(trigger));
        if dependency.is_array() {
            load_property_dependency_array(dependency, &dependency_location, schema, trigger)?;
        } else if dependency.is_object() || dependency.is_boolean() {
            return Err(SchemaImportError::at(
                &dependency_location,
                "schema dependencies are not supported",
            ));
        } else {
            return Err(SchemaImportError::at(
                &dependency_location,
                "dependencies entries must be arrays or schemas",
            ));
        }
    }
    Ok(())
}

fn load_dependent_required(
    object: &Map<String, Value>,
    location: &str,
    schema: &mut ObjectSchema,
) -> ImportResult<()> {
    let Some(dependent_required) = object.get("dependentRequired") else {
        return Ok(());
    };
    let Some(dependent_required) = dependent_required.as_object() else {
        return Err(SchemaImportError::at(location, "dependentRequired must be an object"));
    };
    for (trigger, dependency) in dependent_required {
        let dependency_location =
            format!("{location}/dependentRequired/{}", escape_pointer_segment(trigger));
        load_property_dependency_array(dependency, &dependency_location, schema, trigger)?;
    }
    Ok(())
}

fn load_array_keywords(
    object: &Map<String, Value>,
    location: &str,
) -> ImportResult<ArraySchema> {
    let mut schema = ArraySchema::default();
    let mut tuple_items_loaded = false;

    if let Some(items) = object.get("items") {
        match items {
            Value::Array(values) => {
                tuple_items_loaded = true;
                for (index, item) in values.iter().enumerate() {
                    schema.prefix_items.push(load_schema_at(item, &format!("{location}/items/{index}"))?);
                }
            }
            _ => {
                schema.items = Box::new(load_schema_at(items, &format!("{location}/items"))?);
            }
        }
    }

    if let Some(prefix_items) = object.get("prefixItems") {
        if tuple_items_loaded {
            return Err(SchemaImportError::at(
                location,
                "cannot use tuple-form items together with prefixItems",
            ));
        }
        let Some(prefix_items) = prefix_items.as_array() else {
            return Err(SchemaImportError::at(location, "prefixItems must be an array"));
        };
        if !tuple_items_loaded {
            schema.prefix_items.clear();
        }
        for (index, item) in prefix_items.iter().enumerate() {
            schema.prefix_items.push(load_schema_at(item, &format!("{location}/prefixItems/{index}"))?);
        }
    }

    if let Some(additional_items) = object.get("additionalItems")
        && !schema.prefix_items.is_empty() {
            schema.items = Box::new(load_schema_at(
                additional_items,
                &format!("{location}/additionalItems"),
            )?);
        }

    schema.min_items = read_usize_keyword(object, "minItems", location)?.unwrap_or(0);
    schema.max_items = read_usize_keyword(object, "maxItems", location)?;
    Ok(schema)
}

fn load_string_keywords(object: &Map<String, Value>, location: &str) -> ImportResult<StringSchema> {
    Ok(StringSchema {
        min_length: read_usize_keyword(object, "minLength", location)?.unwrap_or(0),
        max_length: read_usize_keyword(object, "maxLength", location)?,
        pattern: read_string_keyword(object, "pattern", location)?,
        format: read_string_keyword(object, "format", location)?,
    })
}

fn load_number_keywords(
    object: &Map<String, Value>,
    location: &str,
) -> ImportResult<NumberSchema> {
    let mut number = NumberSchema {
        integer: false,
        minimum: read_f64_keyword(object, "minimum", location)?,
        maximum: read_f64_keyword(object, "maximum", location)?,
        exclusive_minimum: false,
        exclusive_maximum: false,
        multiple_of: read_f64_keyword(object, "multipleOf", location)?,
        format: read_string_keyword(object, "format", location)?,
    };

    if let Some(value) = object.get("exclusiveMinimum") {
        match value {
            Value::Bool(flag) => number.exclusive_minimum = *flag,
            Value::Number(_) => {
                let bound = read_f64_keyword(object, "exclusiveMinimum", location)?.unwrap();
                if number.minimum.is_none_or(|minimum| bound >= minimum) {
                    number.minimum = Some(bound);
                    number.exclusive_minimum = true;
                }
            }
            _ => return Err(SchemaImportError::at(location, "exclusiveMinimum must be a bool or number")),
        }
    }

    if let Some(value) = object.get("exclusiveMaximum") {
        match value {
            Value::Bool(flag) => number.exclusive_maximum = *flag,
            Value::Number(_) => {
                let bound = read_f64_keyword(object, "exclusiveMaximum", location)?.unwrap();
                if number.maximum.is_none_or(|maximum| bound <= maximum) {
                    number.maximum = Some(bound);
                    number.exclusive_maximum = true;
                }
            }
            _ => return Err(SchemaImportError::at(location, "exclusiveMaximum must be a bool or number")),
        }
    }

    if number.multiple_of.is_some_and(|value| value <= 0.0) {
        return Err(SchemaImportError::at(location, "multipleOf must be positive"));
    }

    Ok(number)
}

fn read_usize_keyword(object: &Map<String, Value>, key: &str, location: &str) -> ImportResult<Option<usize>> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    let Some(number) = value.as_u64() else {
        return Err(SchemaImportError::at(location, format!("{key} must be a non-negative integer")));
    };
    usize::try_from(number)
        .map(Some)
        .map_err(|_| SchemaImportError::at(location, format!("{key} is too large")))
}

fn read_f64_keyword(object: &Map<String, Value>, key: &str, location: &str) -> ImportResult<Option<f64>> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    value
        .as_f64()
        .ok_or_else(|| SchemaImportError::at(location, format!("{key} must be a number")))
        .map(Some)
}

fn read_string_keyword(object: &Map<String, Value>, key: &str, location: &str) -> ImportResult<Option<String>> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    value
        .as_str()
        .map(|value| Some(value.to_string()))
        .ok_or_else(|| SchemaImportError::at(location, format!("{key} must be a string")))
}

pub fn escape_pointer_segment(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::json;

    use super::scan_document_features;

    #[test]
    fn untyped_object_counts_and_dependencies_are_loaded() {
        use super::super::ast::SchemaKind;
        for (schema, count, dependency) in [
            (json!({"maxProperties":1}), Some(1), None),
            (json!({"dependencies":{"a":["b"]}}), None, Some(("a", "b"))),
            (json!({"dependentRequired":{"a":["b"]}}), None, Some(("a", "b"))),
        ] {
            let document = super::load_document(&schema).unwrap();
            let SchemaKind::Assertions(assertions) = document.root.kind else {
                panic!("expected assertions for {schema}");
            };
            assert!(assertions.types.is_none());
            let object = assertions.object.as_ref().expect("untyped object keywords must load");
            assert_eq!(object.max_properties, count);
            if let Some((trigger, required)) = dependency {
                assert!(object.property_dependencies[trigger].contains(required));
            }
        }
    }

    #[test]
    fn literal_payloads_do_not_create_schema_features_or_definitions() {
        let schema = json!({"const":{"oneOf": false,"$ref":42,"$defs":{"bad":42},"$id":"#fake"}});
        let features = scan_document_features(&schema);
        assert!(!features.has_one_of);
        assert!(!features.has_definitions);
        assert!(!features.has_local_id_alias);
        assert!(features.ref_pointers.is_empty());
        super::load_document(&schema).unwrap();
    }

    #[test]
    fn stronger_inclusive_numeric_bounds_survive_weaker_exclusive_bounds() {
        let number = super::load_number_keywords(json!({"minimum":10,"exclusiveMinimum":0,"maximum":20,"exclusiveMaximum":30}).as_object().unwrap(), "#").unwrap();
        assert_eq!(number.minimum, Some(10.0));
        assert_eq!(number.maximum, Some(20.0));
        assert!(!number.exclusive_minimum);
        assert!(!number.exclusive_maximum);
    }

    #[test]
    fn document_feature_scan_detects_nested_loading_shortcuts() {
        let schema = json!({
            "$defs": {
                "value": {"type": "string"}
            },
            "properties": {
                "payload": {
                    "oneOf": [
                        {"$ref": "#/$defs/value"},
                        {"$id": "#nested", "$ref": "#/properties/payload"}
                    ]
                }
            }
        });

        let features = scan_document_features(&schema);

        assert!(features.has_one_of);
        assert!(features.has_definitions);
        assert!(features.has_local_id_alias);
        assert_eq!(
            features.ref_pointers,
            BTreeSet::from([
                "#/$defs/value".to_owned(),
                "#/properties/payload".to_owned(),
            ]),
        );
    }
}
