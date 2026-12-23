//! Telling whether two schemas are the same apart from where they stand.
//!
//! A schema's location is compared relative to the schema the comparison
//! starts from, so a copy of a schema elsewhere in the document is the same,
//! while a schema put together from pieces of different places is not.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHasher};
use serde_json::Value;

use super::ast::{
    AdditionalProperties, ArraySchema, NumberSchema, ObjectSchema, PatternPropertySchema,
    PropertySchema, Schema, SchemaAssertions, SchemaKind, StringSchema,
};

/// Hashes of schemas that leave locations out.
///
/// The hash of every node is kept, so a schema is walked once however many
/// times it is asked about, alone or inside another. The nodes are kept too: a
/// node that is still shared can't change, so its address stands for it.
#[derive(Default)]
pub(super) struct ShapeHashes {
    known: FxHashMap<usize, (Arc<SchemaAssertions>, u64)>,
}

impl ShapeHashes {
    /// Equal for any two schemas that [`same_shape`] calls the same.
    pub(super) fn of(&mut self, schema: &Schema) -> u64 {
        let mut hasher = FxHasher::default();
        std::mem::discriminant(&schema.kind).hash(&mut hasher);
        match &schema.kind {
            SchemaKind::Any | SchemaKind::Never => {}
            SchemaKind::Ref(pointer) => pointer.hash(&mut hasher),
            SchemaKind::Assertions(assertions) => {
                let node = Arc::as_ptr(assertions) as usize;
                let hash = match self.known.get(&node) {
                    Some(&(_, hash)) => hash,
                    None => {
                        let hash = self.assertions(assertions);
                        self.known.insert(node, (Arc::clone(assertions), hash));
                        hash
                    }
                };
                hash.hash(&mut hasher);
            }
        }
        hasher.finish()
    }

    fn all<'a>(&mut self, schemas: impl ExactSizeIterator<Item = &'a Schema>, to: &mut FxHasher) {
        schemas.len().hash(to);
        for schema in schemas {
            self.of(schema).hash(to);
        }
    }

    fn assertions(&mut self, assertions: &SchemaAssertions) -> u64 {
        let SchemaAssertions {
            types,
            const_value,
            enum_values,
            object,
            array,
            string,
            number,
            any_of,
            one_of,
            all_of,
            not,
        } = assertions;
        let mut hasher = FxHasher::default();
        let to = &mut hasher;
        types.as_ref().map(Vec::len).hash(to);
        for kind in types.iter().flatten() {
            std::mem::discriminant(kind).hash(to);
        }
        const_value.is_some().hash(to);
        if let Some(value) = const_value {
            hash_value(value, to);
        }
        enum_values.as_ref().map(Vec::len).hash(to);
        for value in enum_values.iter().flatten() {
            hash_value(value, to);
        }
        object.is_some().hash(to);
        if let Some(object) = object {
            self.object(object, to);
        }
        array.is_some().hash(to);
        if let Some(ArraySchema { items, prefix_items, min_items, max_items }) = array {
            self.of(items).hash(to);
            self.all(prefix_items.iter(), to);
            (min_items, max_items).hash(to);
        }
        string.is_some().hash(to);
        if let Some(StringSchema { min_length, max_length, pattern, format }) = string {
            (min_length, max_length, pattern, format).hash(to);
        }
        number.is_some().hash(to);
        if let Some(number) = number {
            let NumberSchema {
                integer,
                minimum,
                maximum,
                exclusive_minimum,
                exclusive_maximum,
                multiple_of,
                format,
            } = number;
            let bits = |number: &Option<f64>| number.map(f64::to_bits);
            (integer, bits(minimum), bits(maximum), bits(multiple_of)).hash(to);
            (exclusive_minimum, exclusive_maximum, format).hash(to);
        }
        self.all(any_of.iter(), to);
        self.all(one_of.iter(), to);
        self.all(all_of.iter(), to);
        self.all(not.iter(), to);
        hasher.finish()
    }

    fn object(&mut self, object: &ObjectSchema, to: &mut FxHasher) {
        let ObjectSchema {
            properties,
            required,
            required_order,
            property_dependencies,
            min_properties,
            max_properties,
            pattern_properties,
            property_names,
            additional_properties,
        } = object;
        properties.len().hash(to);
        for PropertySchema { name, schema } in properties {
            name.hash(to);
            self.of(schema).hash(to);
        }
        (required, required_order, property_dependencies).hash(to);
        (min_properties, max_properties).hash(to);
        pattern_properties.len().hash(to);
        for PatternPropertySchema { pattern, schema } in pattern_properties {
            pattern.hash(to);
            self.of(schema).hash(to);
        }
        self.all(property_names.iter(), to);
        std::mem::discriminant(additional_properties).hash(to);
        if let AdditionalProperties::Schema(schema) = additional_properties {
            self.of(schema).hash(to);
        }
    }
}

fn hash_value(value: &Value, to: &mut FxHasher) {
    std::mem::discriminant(value).hash(to);
    match value {
        Value::Null => {}
        Value::Bool(value) => value.hash(to),
        Value::Number(number) => match (number.as_u64(), number.as_i64()) {
            (Some(number), _) => number.hash(to),
            (None, Some(number)) => number.hash(to),
            (None, None) => number.as_f64().map(f64::to_bits).hash(to),
        },
        Value::String(value) => value.hash(to),
        Value::Array(values) => {
            values.len().hash(to);
            for value in values {
                hash_value(value, to);
            }
        }
        Value::Object(values) => {
            values.len().hash(to);
            // Equal objects may list their keys in different orders.
            let mut sum = 0u64;
            for (key, value) in values {
                let mut hasher = FxHasher::default();
                key.hash(&mut hasher);
                hash_value(value, &mut hasher);
                sum = sum.wrapping_add(hasher.finish());
            }
            sum.hash(to);
        }
    }
}

/// Whether `left` and `right` are equal once the location of each is written
/// `#`, and every location below it relative to that.
pub(super) fn same_shape(left: &Schema, right: &Schema) -> bool {
    Pair { left: &left.location, right: &right.location }.schemas(left, right)
}

/// The locations two compared schemas start from.
struct Pair<'a> {
    left: &'a str,
    right: &'a str,
}

/// The part of `location` after `root`, or after `#` for one that isn't below
/// `root`, or else the whole location.
fn relative<'a>(location: &'a str, root: &str) -> (bool, &'a str) {
    for start in [root, "#"] {
        if let Some(rest) = location.strip_prefix(start)
            && (rest.is_empty() || rest.starts_with('/'))
        {
            return (true, rest);
        }
    }
    (false, location)
}

impl Pair<'_> {
    fn schemas(&self, left: &Schema, right: &Schema) -> bool {
        if relative(&left.location, self.left) != relative(&right.location, self.right) {
            return false;
        }
        match (&left.kind, &right.kind) {
            (SchemaKind::Any, SchemaKind::Any) | (SchemaKind::Never, SchemaKind::Never) => true,
            (SchemaKind::Ref(left), SchemaKind::Ref(right)) => left == right,
            (SchemaKind::Assertions(left), SchemaKind::Assertions(right)) => {
                self.left == self.right && Arc::ptr_eq(left, right) || self.assertions(left, right)
            }
            _ => false,
        }
    }

    fn all<'a>(
        &self,
        left: impl ExactSizeIterator<Item = &'a Schema>,
        right: impl ExactSizeIterator<Item = &'a Schema>,
    ) -> bool {
        left.len() == right.len() && left.zip(right).all(|(left, right)| self.schemas(left, right))
    }

    fn assertions(&self, left: &SchemaAssertions, right: &SchemaAssertions) -> bool {
        let SchemaAssertions {
            types,
            const_value,
            enum_values,
            object,
            array,
            string,
            number,
            any_of,
            one_of,
            all_of,
            not,
        } = left;
        *types == right.types
            && *const_value == right.const_value
            && *enum_values == right.enum_values
            && *string == right.string
            && *number == right.number
            && match (object, &right.object) {
                (None, None) => true,
                (Some(left), Some(right)) => self.objects(left, right),
                _ => false,
            }
            && match (array, &right.array) {
                (None, None) => true,
                (Some(left), Some(right)) => self.arrays(left, right),
                _ => false,
            }
            && self.all(any_of.iter(), right.any_of.iter())
            && self.all(one_of.iter(), right.one_of.iter())
            && self.all(all_of.iter(), right.all_of.iter())
            && self.all(not.iter(), right.not.iter())
    }

    fn arrays(&self, left: &ArraySchema, right: &ArraySchema) -> bool {
        let ArraySchema { items, prefix_items, min_items, max_items } = left;
        *min_items == right.min_items
            && *max_items == right.max_items
            && self.schemas(items, &right.items)
            && self.all(prefix_items.iter(), right.prefix_items.iter())
    }

    fn objects(&self, left: &ObjectSchema, right: &ObjectSchema) -> bool {
        let ObjectSchema {
            properties,
            required,
            required_order,
            property_dependencies,
            min_properties,
            max_properties,
            pattern_properties,
            property_names,
            additional_properties,
        } = left;
        *required == right.required
            && *required_order == right.required_order
            && *property_dependencies == right.property_dependencies
            && *min_properties == right.min_properties
            && *max_properties == right.max_properties
            && properties.len() == right.properties.len()
            && properties.iter().zip(&right.properties).all(|(left, right)| {
                left.name == right.name && self.schemas(&left.schema, &right.schema)
            })
            && pattern_properties.len() == right.pattern_properties.len()
            && pattern_properties.iter().zip(&right.pattern_properties).all(|(left, right)| {
                left.pattern == right.pattern && self.schemas(&left.schema, &right.schema)
            })
            && self.all(property_names.iter(), right.property_names.iter())
            && match (additional_properties, &right.additional_properties) {
                (AdditionalProperties::AllowAny, AdditionalProperties::AllowAny)
                | (AdditionalProperties::Deny, AdditionalProperties::Deny) => true,
                (AdditionalProperties::Schema(left), AdditionalProperties::Schema(right)) => {
                    self.schemas(left, right)
                }
                _ => false,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_schema::load::load_document;
    use serde_json::json;

    fn load(schema: Value) -> Schema {
        load_document(&schema).unwrap().root
    }

    fn property(schema: &Schema, name: &str) -> Schema {
        let SchemaKind::Assertions(assertions) = &schema.kind else { panic!("{schema:?}") };
        let object = assertions.object.as_ref().unwrap();
        object.properties.iter().find(|property| property.name == name).unwrap().schema.clone()
    }

    #[test]
    fn a_copy_elsewhere_is_the_same_and_any_change_is_not() {
        let part = json!({
            "type": "object",
            "properties": {
                "list": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 2},
                "word": {"type": "string", "pattern": "^a+$", "maxLength": 5},
                "one": {"enum": [1, "x", {"k": [null, true, 1.5], "l": 2}]},
                "ref": {"$ref": "#/properties/a"},
                "none": false
            },
            "required": ["word"],
            "patternProperties": {"^x": {"const": 3}},
            "additionalProperties": {"anyOf": [{"type": "null"}, {"type": "boolean"}]}
        });
        let mut changed = Vec::new();
        for (pointer, value) in [
            ("/type", json!(["object", "null"])),
            ("/properties/list/items/minimum", json!(2)),
            ("/properties/list/minItems", json!(1)),
            ("/properties/word/pattern", json!("^b+$")),
            ("/properties/word/maxLength", json!(6)),
            ("/properties/one/enum/2/k/1", json!(false)),
            ("/properties/one/enum/2/l", json!(3)),
            ("/properties/ref/$ref", json!("#/properties/b")),
            ("/properties/none", json!(true)),
            ("/required/0", json!("one")),
            ("/patternProperties/^x/const", json!(4)),
            ("/additionalProperties/anyOf/0/type", json!("string")),
        ] {
            let mut other = part.clone();
            *other.pointer_mut(pointer).unwrap() = value;
            changed.push(other);
        }
        let root = load(json!({"type": "object", "properties": {"a": part, "b": part}}));
        let (a, b) = (property(&root, "a"), property(&root, "b"));
        let mut hashes = ShapeHashes::default();
        assert_ne!(a, b, "their locations differ");
        assert!(same_shape(&a, &b));
        assert_eq!(hashes.of(&a), hashes.of(&b));
        for other in changed {
            let other = property(&load(json!({"type": "object", "properties": {"a": other}})), "a");
            assert!(!same_shape(&a, &other), "{other:?}");
            assert_ne!(hashes.of(&a), hashes.of(&other), "{other:?}");
        }
    }

    #[test]
    fn locations_count_relative_to_the_start() {
        let make = |outer: &str, inner: &str| {
            Schema::assertions(
                outer,
                SchemaAssertions { any_of: vec![Schema::any(inner)], ..Default::default() },
            )
        };
        assert!(same_shape(&make("#/a", "#/a/anyOf/0"), &make("#/b/c", "#/b/c/anyOf/0")));
        assert!(!same_shape(&make("#/a", "#/a/anyOf/0"), &make("#/b", "#/a/anyOf/0")));
        assert!(!same_shape(&make("#/a", "#/ab"), &make("#/b", "#/bb")));
        assert!(same_shape(&make("<merged>", "#/x"), &make("#/b", "#/x")));
        assert!(same_shape(&make("<merged>", "#/x"), &make("#/b", "#/b/x")));
    }

    #[test]
    fn a_changed_copy_gets_its_own_hash() {
        let schema = load(json!({"type": "string", "maxLength": 3}));
        let mut hashes = ShapeHashes::default();
        let before = hashes.of(&schema);
        let mut copy = schema.clone();
        let SchemaKind::Assertions(assertions) = &mut copy.kind else { panic!() };
        Arc::make_mut(assertions).types = None;
        assert_ne!(hashes.of(&copy), before);
        assert_eq!(hashes.of(&schema), before);
    }
}
