//! Schemas that refer to themselves through `$ref` and `allOf` alone.
//!
//! The reference in `{"allOf": [{"$ref": "#"}, X]}` asks for nothing that the
//! schema doesn't ask for already, so the schema means X. Expanding such a
//! reference wherever it is used would never end. So the target gets its other
//! conditions here, once, before anything is lowered.

use std::collections::{BTreeMap, BTreeSet};

use super::ast::{Schema, SchemaAssertions, SchemaDocument, SchemaKind};

/// The references that a value must satisfy whenever it satisfies `schema`.
fn required_references(schema: &Schema) -> Vec<&str> {
    let mut references = Vec::new();
    let mut open = vec![schema];
    while let Some(schema) = open.pop() {
        match &schema.kind {
            SchemaKind::Ref(pointer) => references.push(pointer.as_str()),
            SchemaKind::Assertions(assertions) => open.extend(&assertions.all_of),
            SchemaKind::Any | SchemaKind::Never => {}
        }
    }
    references
}

/// The targets that require themselves, each with all the targets on its way
/// back to itself.
fn loops<'a>(required: &BTreeMap<&'a str, Vec<&'a str>>) -> BTreeMap<&'a str, BTreeSet<&'a str>> {
    // Take away what requires nothing, or only what is already gone. Only
    // loops, and what leads to them, are left.
    let mut requiring = BTreeMap::<&str, Vec<&str>>::new();
    let mut left = BTreeMap::new();
    let mut free = Vec::new();
    for (&target, references) in required {
        for &reference in references {
            requiring.entry(reference).or_default().push(target);
            if !required.contains_key(reference) {
                free.push(reference);
            }
        }
        left.insert(target, references.len());
    }
    free.sort_unstable();
    free.dedup();
    while let Some(target) = free.pop() {
        for &user in requiring.get(target).into_iter().flatten() {
            if let Some(count) = left.get_mut(user) {
                *count -= 1;
                if *count == 0 {
                    left.remove(user);
                    free.push(user);
                }
            }
        }
    }

    let reachable = |start: &'a str, edges: &BTreeMap<&'a str, Vec<&'a str>>| {
        let mut reached = BTreeSet::new();
        let mut open = vec![start];
        while let Some(target) = open.pop() {
            for &next in edges.get(target).into_iter().flatten() {
                if left.contains_key(next) && reached.insert(next) {
                    open.push(next);
                }
            }
        }
        reached
    };
    left.keys()
        .filter_map(|&target| {
            let ahead = reachable(target, required);
            ahead.contains(target).then(|| {
                let behind = reachable(target, &requiring);
                (target, ahead.intersection(&behind).copied().collect())
            })
        })
        .collect()
}

/// `target` without the references that lead back to it.
fn other_conditions(
    target: &str,
    loop_: &BTreeSet<&str>,
    targets: &BTreeMap<&str, &Schema>,
) -> Schema {
    enum Step<'a> {
        Read(&'a Schema),
        Keep(Schema),
    }
    let mut seen = BTreeSet::from([target]);
    let mut conditions = Vec::new();
    let mut open = vec![Step::Read(targets[target])];
    while let Some(step) = open.pop() {
        let schema = match step {
            Step::Read(schema) => schema,
            Step::Keep(schema) => {
                conditions.push(schema);
                continue;
            }
        };
        match &schema.kind {
            SchemaKind::Any => {}
            SchemaKind::Ref(pointer) if loop_.contains(pointer.as_str()) => {
                if seen.insert(pointer) {
                    open.push(Step::Read(targets[pointer.as_str()]));
                }
            }
            SchemaKind::Assertions(assertions) if !assertions.all_of.is_empty() => {
                let mut own = SchemaAssertions::clone(assertions);
                own.all_of = Vec::new();
                if !own.is_empty() {
                    open.push(Step::Keep(Schema::assertions(schema.location.clone(), own)));
                }
                open.extend(assertions.all_of.iter().rev().map(Step::Read));
            }
            _ => conditions.push(schema.clone()),
        }
    }
    let location = targets[target].location.clone();
    match conditions.len() {
        0 => Schema::any(location),
        1 => conditions.remove(0),
        _ => Schema::assertions(
            location,
            SchemaAssertions { all_of: conditions, ..SchemaAssertions::default() },
        ),
    }
}

/// Give every target that requires itself its other conditions.
pub(super) fn remove_self_references(document: &mut SchemaDocument) {
    // As in lowering, a later target takes the place of an earlier one.
    let targets = document
        .definitions
        .iter()
        .chain(&document.ref_targets)
        .map(|definition| (definition.pointer.as_str(), &definition.schema))
        .chain([("#", &document.root)])
        .collect::<BTreeMap<_, _>>();
    let required = targets
        .iter()
        .map(|(&pointer, schema)| (pointer, required_references(schema)))
        .filter(|(_, references)| !references.is_empty())
        .collect::<BTreeMap<_, _>>();
    if required.is_empty() {
        return;
    }
    let changed = loops(&required)
        .into_iter()
        .map(|(target, loop_)| (target.to_owned(), other_conditions(target, &loop_, &targets)))
        .collect::<BTreeMap<_, _>>();
    for definition in document.definitions.iter_mut().chain(&mut document.ref_targets) {
        if let Some(schema) = changed.get(&definition.pointer) {
            definition.schema = schema.clone();
        }
    }
    if let Some(schema) = changed.get("#") {
        document.root = schema.clone();
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::super::load::load_document;

    /// Both documents load to the same root, apart from where things stand.
    fn same_root(actual: Value, expected: Value) {
        let shape = |value: &Value| {
            let text = format!("{:?}", load_document(value).unwrap().root);
            regex::Regex::new("location: \"[^\"]*\", ").unwrap().replace_all(&text, "").into_owned()
        };
        assert_eq!(shape(&actual), shape(&expected), "{actual}");
    }

    #[test]
    fn a_reference_to_the_schema_itself_adds_nothing() {
        let short = json!({"type": "string", "maxLength": 3});
        same_root(json!({"allOf": [{"$ref": "#"}, short]}), short.clone());
        same_root(json!({"allOf": [short, {"allOf": [{"$ref": "#"}]}]}), short);
        same_root(json!({"$ref": "#"}), json!(true));
    }

    #[test]
    fn references_that_do_not_come_back_stay() {
        for schema in [
            json!({"allOf": [{"$ref": "#/$defs/a"}, {"type": "object"}], "$defs": {"a": {"minProperties": 1}}}),
            json!({"allOf": [{"properties": {"next": {"$ref": "#"}}}, {"type": "object"}]}),
            json!({"anyOf": [{"$ref": "#"}, {"type": "object"}]}),
        ] {
            let document = load_document(&schema).unwrap();
            assert!(format!("{:?}", document.root).contains("Ref(\"#"), "{schema}");
        }
    }

    #[test]
    fn every_schema_of_a_loop_gets_all_conditions() {
        let document = load_document(&json!({
            "$ref": "#/$defs/a",
            "$defs": {
                "a": {"allOf": [{"$ref": "#/$defs/b"}, {"type": "object"}]},
                "b": {"allOf": [{"$ref": "#/$defs/a"}, {"required": ["x"]}, {"$ref": "#/$defs/c"}]},
                "c": {"minProperties": 2},
            },
        }))
        .unwrap();
        let of = |pointer: &str| {
            let found = document.definitions.iter().find(|definition| definition.pointer == pointer);
            format!("{:?}", found.unwrap().schema)
        };
        for pointer in ["#/$defs/a", "#/$defs/b"] {
            let schema = of(pointer);
            assert!(schema.contains("required: {\"x\"}") && schema.contains("Object"), "{schema}");
            assert!(schema.contains("Ref(\"#/$defs/c\")"), "{schema}");
            assert!(!schema.contains("$defs/a\")") && !schema.contains("$defs/b\")"), "{schema}");
        }
    }
}
