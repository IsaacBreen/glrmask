use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::import::ast::{GrammarExpr, NamedRule, Quantifier};
use serde_json::Value;

use super::ast::{
    json_number_is_integer, json_values_equal,
    AdditionalProperties, ArraySchema, ObjectSchema, PropertySchema, Schema, SchemaAssertions,
    SchemaKind, SchemaType,
};
use super::error::{ImportResult, SchemaImportError};
use super::lower::{
    choice, never, normalize_local_ref, r, with_other_types, Lowerer, JSON_ADDITIONAL_EXCLUDED_KEY_COLON_SHARED_RULE,
    JSON_ADDITIONAL_KEY_COLON_SHARED_RULE, JSON_BOOL_RULE, JSON_INTEGER_RULE,
    JSON_ITEM_SEPARATOR_RULE, JSON_KEY_SEPARATOR_RULE, JSON_KEY_STRING_RULE, JSON_NULL_RULE,
    JSON_NUMBER_RULE, JSON_OBJECT_RULE, JSON_STRING_CHAR_RULE, JSON_STRING_RULE,
    JSON_VALUE_RULE,
};
use super::string::{plain_fully_anchored_ascii_literal, string_value_satisfies_schema};

// Conservative supersets used only to prove oneOf branch separation. Number
// and integer share a bit because their JSON Schema domains overlap.
#[derive(Clone)]
struct OneOfValueBounds {
    types: u8,
    finite: Option<Vec<Value>>,
    required_properties: BTreeMap<String, OneOfValueBounds>,
}

impl OneOfValueBounds {
    fn any() -> Self {
        Self { types: 0x3f, finite: None, required_properties: BTreeMap::new() }
    }

    fn empty() -> Self {
        Self { types: 0, ..Self::any() }
    }

    fn finite(values: Vec<Value>) -> Self {
        Self {
            types: values.iter().fold(0, |mask, value| mask | one_of_value_type_mask(value)),
            finite: Some(values),
            required_properties: BTreeMap::new(),
        }
    }

    fn intersect(&mut self, other: Self) {
        self.types &= other.types;
        self.finite = match (self.finite.take(), other.finite) {
            (Some(left), Some(right)) => Some(left.into_iter().filter(|value| {
                right.iter().any(|candidate| one_of_values_may_equal(value, candidate))
            }).collect()),
            (left @ Some(_), None) => left,
            (None, right) => right,
        };
        if let Some(values) = &mut self.finite {
            values.retain(|value| one_of_value_type_mask(value) & self.types != 0);
            if values.is_empty() { self.types = 0; }
        }
        for (name, bound) in other.required_properties {
            if let Some(existing) = self.required_properties.get_mut(&name) {
                existing.intersect(bound);
            } else {
                self.required_properties.insert(name, bound);
            }
        }
    }

    fn union(&mut self, other: Self) {
        let was_empty = self.types == 0;
        self.types |= other.types;
        self.finite = match (self.finite.take(), other.finite) {
            (Some(mut left), Some(right)) => { left.extend(right); Some(left) }
            // The initial empty bound has no finite list.
            (None, right) if was_empty => right,
            _ => None,
        };
        // A union need not require a property required by just one alternative.
        self.required_properties.clear();
    }

    fn disjoint(&self, other: &Self) -> bool {
        if self.types & other.types == 0 { return true; }
        if let (Some(left), Some(right)) = (&self.finite, &other.finite)
            && !left.iter().any(|value| right.iter().any(|candidate| {
                one_of_values_may_equal(value, candidate)
            })) { return true; }
        // Required-property conflicts separate objects only. Both branches must
        // exclude every non-object value, where object keywords are inapplicable.
        self.types == one_of_type_mask(SchemaType::Object)
            && other.types == self.types
            && self.required_properties.iter().any(|(name, bound)| {
                other.required_properties.get(name).is_some_and(|other| bound.disjoint(other))
            })
    }
}

fn one_of_type_mask(ty: SchemaType) -> u8 {
    1 << match ty {
        SchemaType::Null => 0,
        SchemaType::Boolean => 1,
        SchemaType::Object => 2,
        SchemaType::Array => 3,
        SchemaType::String => 4,
        SchemaType::Number | SchemaType::Integer => 5,
    }
}

fn one_of_value_type_mask(value: &Value) -> u8 {
    one_of_type_mask(match value {
        Value::Null => SchemaType::Null,
        Value::Bool(_) => SchemaType::Boolean,
        Value::Object(_) => SchemaType::Object,
        Value::Array(_) => SchemaType::Array,
        Value::String(_) => SchemaType::String,
        Value::Number(_) => SchemaType::Number,
    })
}

fn one_of_values_may_equal(left: &Value, right: &Value) -> bool {
    json_values_equal(left, right)
}

fn discriminator_anyof_fastpath_disabled() -> bool {
    glrmask_invariant::env::var_os("GLRMASK_DISABLE_DISCRIMINATOR_ANYOF_FASTPATH").is_some()
}

impl<'a> Lowerer<'a> {
    /// Recognize an exact finite-string-union/singleton-pattern `allOf` before
    /// generic schema memoization or `allOf` normalization clones its operands.
    /// The returned schema is tiny, so lowering that result through the normal
    /// path retains all ordinary literal/value-merging behavior.
    pub(super) fn try_lower_early_finite_string_allof(
        &mut self,
        assertions: &SchemaAssertions,
    ) -> ImportResult<Option<GrammarExpr>> {
        let Some(merged) = simplify_finite_string_allof_assertions(assertions) else {
            return Ok(None);
        };
        self.lower_schema(&merged).map(Some)
    }

    pub fn lower_any_of(
        &mut self,
        schema: &Schema,
        assertions: &SchemaAssertions,
    ) -> ImportResult<GrammarExpr> {
        let profile_enabled = assertions.any_of.len() >= 32
            && (glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
                || glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE_SUMMARY").is_some());
        let profile_started_at = profile_enabled.then(glrmask_invariant::Instant::now);
        if schema.location.ends_with("/additionalProperties")
            && self.any_of_has_self_recursive_ref_branch(&assertions.any_of)?
        {
            return Err(SchemaImportError::at(
                &schema.location,
                "recursive additionalProperties anyOf schemas are unsupported",
            ));
        }
        // The two-field string-discriminator path checks its complete object
        // shape itself. With no enclosing sibling assertions it can run before
        // the generic branch cloning and subsumption work.
        if !discriminator_anyof_fastpath_disabled()
            && sibling_assertion_schema(assertions).is_none()
            && let Some(expr) = self
                .try_lower_ordered_string_discriminator_closed_anyof(&assertions.any_of)?
        {
            if let Some(profile_started_at) = profile_started_at {
                eprintln!(
                    "[glrmask/profile][json_schema_anyof] branches={} path=direct_ordered_discriminator elapsed_ms={:.3}",
                    assertions.any_of.len(),
                    profile_started_at.elapsed().as_secs_f64() * 1000.0,
                );
            }
            return Ok(expr);
        }
        if let Some((object, any_required_names)) = try_factor_required_property_any_of(assertions) {
            let expr = self.lower_object_requiring_any_property(&object, &any_required_names)?;
            return Ok(if assertions.types.is_none() { with_other_types(SchemaType::Object, expr) } else { expr });
        }
        if let Some(object) = self.try_merge_single_object_any_of_with_siblings(assertions)? {
            return self.lower_object(&object);
        }

        let siblings = sibling_assertion_schema(assertions);
        if siblings.as_ref().is_some_and(is_vacuous_object_schema)
            && self.any_of_has_resolved_unconstrained_open_object_branch(&assertions.any_of)?
        {
            return Ok(r(JSON_OBJECT_RULE));
        }
        let branches = assertions
            .any_of
            .iter()
            .cloned()
            .map(|branch| branch_with_siblings(branch, siblings.clone()))
            .collect::<Vec<_>>();
        let has_ref_branch = branches.iter().any(schema_contains_ref);
        let factoring_branches = if has_ref_branch {
            self.inline_all_of_refs_for_any_of_factoring(&branches)?
        } else {
            branches
        };
        let suppress_untyped_non_object_alts = has_ref_branch
            || assertions.types.as_ref().is_some_and(|types| {
                types.iter().all(|schema_type| *schema_type == SchemaType::Object)
            });
        if !self.llguidance_compat_enabled()
            && open_object_any_of_covers_json_object(&factoring_branches)
        {
            return Ok(r(JSON_OBJECT_RULE));
        }
        let factoring_branches = if self.llguidance_compat_enabled() {
            self.drop_llguidance_plain_subsumed_open_object_any_of_branches(factoring_branches)?
        } else {
            self.drop_subsumed_open_object_any_of_branches(factoring_branches)?
        };
        if let Some(expr) =
            self.try_lower_closed_object_any_of_variants(
                &factoring_branches,
                suppress_untyped_non_object_alts,
            )?
        {
            if let Some(profile_started_at) = profile_started_at {
                eprintln!(
                    "[glrmask/profile][json_schema_anyof] branches={} path=closed_object_variants elapsed_ms={:.3}",
                    assertions.any_of.len(),
                    profile_started_at.elapsed().as_secs_f64() * 1000.0,
                );
            }
            return Ok(expr);
        }
        if let Some(expr) = self.try_lower_mixed_closed_object_any_of_variants(
            &factoring_branches,
            suppress_untyped_non_object_alts,
        )? {
            return Ok(expr);
        }
        if let Some(expr) = self.try_lower_open_object_any_of_variants(&factoring_branches)? {
            if glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some() {
                eprintln!(
                    "[glrmask/profile][json_schema_open_anyof_site] location={:?} branches={}",
                    schema.location,
                    factoring_branches.len(),
                );
            }
            return Ok(expr);
        }

        if let Some((object, exclusive_names, require_one)) =
            try_factor_mutually_exclusive_property_not_any_of(assertions)
        {
            return self.lower_object_with_exclusive_properties(&object, &exclusive_names, require_one);
        }

        if let Some((object, exclusive_names, require_one)) =
            try_factor_closed_object_variant_any_of(assertions)
        {
            return self.lower_object_with_exclusive_properties(&object, &exclusive_names, require_one);
        }

        if let Some(expr) = self.try_lower_ref_string_path_object_any_of(schema, &factoring_branches)? {
            return Ok(expr);
        }

        let alternatives = factoring_branches
            .iter()
            .map(|branch| self.lower_schema(branch))
            .collect::<ImportResult<Vec<_>>>()?;
        if let Some(profile_started_at) = profile_started_at {
            eprintln!(
                "[glrmask/profile][json_schema_anyof] branches={} path=fallback elapsed_ms={:.3}",
                assertions.any_of.len(),
                profile_started_at.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(choice(alternatives))
    }

    fn any_of_has_self_recursive_ref_branch(&self, branches: &[Schema]) -> ImportResult<bool> {
        for branch in branches {
            let SchemaKind::Ref(pointer) = &branch.kind else {
                continue;
            };
            let normalized = normalize_local_ref(pointer)?;
            let target = self.resolve_ref_target(pointer)?;
            if self.schema_transitively_refs_pointer(target, &normalized, &mut BTreeSet::new())? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn try_merge_single_object_any_of_with_siblings(
        &self,
        assertions: &SchemaAssertions,
    ) -> ImportResult<Option<ObjectSchema>> {
        if assertions.any_of.len() != 1 {
            return Ok(None);
        }

        let siblings = assertions.clone_without_combinators();
        if siblings.is_empty() {
            return Ok(None);
        }

        let branch = match &assertions.any_of[0].kind {
            SchemaKind::Ref(pointer) => self.resolve_ref_target(pointer)?.clone(),
            _ => assertions.any_of[0].clone(),
        };
        if !schema_has_explicit_object_only_type(&branch) {
            return Ok(None);
        }
        let sibling_schema = Schema::assertions("<single-anyOf-siblings>", siblings);
        // The declared properties come first, as with several branches.
        Ok(try_merge_all_of_objects(&[sibling_schema, branch]))
    }

    fn try_lower_mixed_closed_object_any_of_variants(
        &mut self,
        branches: &[Schema],
        suppress_untyped_non_object_alts: bool,
    ) -> ImportResult<Option<GrammarExpr>> {
        let mut object_candidate_branches = Vec::new();
        let mut non_object_branches = Vec::new();

        for branch in branches {
            if schema_has_explicit_non_object_only_type(branch) {
                non_object_branches.push(branch.clone());
            } else {
                object_candidate_branches.push(branch.clone());
            }
        }

        if non_object_branches.is_empty()
            || object_candidate_branches.len() < 2
            || object_candidate_branches
                .iter()
                .any(|branch| !schema_has_explicit_object_only_type(branch))
        {
            return Ok(None);
        }

        let Some(object_expr) = self.try_lower_closed_object_any_of_variants(
            &object_candidate_branches,
            suppress_untyped_non_object_alts,
        )? else {
            return Ok(None);
        };

        let mut alternatives = Vec::with_capacity(1 + non_object_branches.len());
        alternatives.push(object_expr);
        for branch in &non_object_branches {
            alternatives.push(self.lower_schema(branch)?);
        }
        Ok(Some(choice(alternatives)))
    }

    pub fn lower_one_of(&mut self, assertions: &SchemaAssertions) -> ImportResult<GrammarExpr> {
        let siblings = sibling_assertion_schema(assertions);
        let branches = assertions
            .one_of
            .iter()
            .map(|branch| branch_with_siblings(branch.clone(), siblings.clone()))
            .collect::<Vec<_>>();
        // A union implements oneOf only when no value can satisfy two branches.
        // Prove separation from supersets of each branch's accepted values; an
        // unknown result must never be treated as an empty intersection.
        let bounds = branches
            .iter()
            .map(|branch| self.one_of_value_bounds(branch, &mut BTreeSet::new()))
            .collect::<ImportResult<Vec<_>>>()?;
        for (index, left) in bounds.iter().enumerate() {
            for (other_index, right) in bounds.iter().enumerate().skip(index + 1) {
                if !left.disjoint(right) {
                    return Err(SchemaImportError::at(
                        &assertions.one_of[other_index].location,
                        format!("unsupported oneOf: cannot prove branches {index} and {other_index} disjoint; exclusive validation of overlapping branches is unsupported"),
                    ));
                }
            }
        }
        // Lower the original branches rather than merging object shapes. This
        // preserves all sibling assertions, including bounds and nested not.
        let alternatives = branches
            .iter()
            .map(|branch| self.lower_schema(branch))
            .collect::<ImportResult<Vec<_>>>()?;
        Ok(choice(alternatives))
    }

    fn one_of_value_bounds(
        &self,
        schema: &Schema,
        visiting: &mut BTreeSet<String>,
    ) -> ImportResult<OneOfValueBounds> {
        match &schema.kind {
            SchemaKind::Any => Ok(OneOfValueBounds::any()),
            SchemaKind::Never => Ok(OneOfValueBounds::empty()),
            SchemaKind::Ref(pointer) => {
                let normalized = normalize_local_ref(pointer)?;
                if !visiting.insert(normalized.clone()) {
                    return Ok(OneOfValueBounds::any());
                }
                let result = self.one_of_value_bounds(self.resolve_ref_target(pointer)?, visiting);
                visiting.remove(&normalized);
                result
            }
            SchemaKind::Assertions(assertions) => {
                let mut bound = OneOfValueBounds::any();
                if let Some(types) = &assertions.types {
                    bound.types = types.iter().fold(0, |mask, ty| mask | one_of_type_mask(*ty));
                }
                if let Some(value) = &assertions.const_value {
                    bound.intersect(OneOfValueBounds::finite(vec![value.clone()]));
                }
                if let Some(values) = &assertions.enum_values {
                    bound.intersect(OneOfValueBounds::finite(values.clone()));
                }
                if let Some(object) = &assertions.object {
                    for property in &object.properties {
                        if object.required.contains(&property.name) {
                            bound.required_properties.insert(
                                property.name.clone(),
                                self.one_of_value_bounds(&property.schema, visiting)?,
                            );
                        }
                    }
                }
                for child in &assertions.all_of {
                    bound.intersect(self.one_of_value_bounds(child, visiting)?);
                }
                for children in [&assertions.any_of, &assertions.one_of] {
                    if !children.is_empty() {
                        let mut union = OneOfValueBounds::empty();
                        for child in children {
                            union.union(self.one_of_value_bounds(child, visiting)?);
                        }
                        bound.intersect(union);
                    }
                }
                // not and type-specific assertions can only narrow this bound.
                // In particular, object keywords never imply an object type.
                Ok(bound)
            }
        }
    }

    fn try_merge_singleton_string_discriminator_one_of_objects(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<ObjectSchema>> {
        if branches.len() < 2 {
            return Ok(None);
        }

        let inlined_branches = self.inline_all_of_refs(branches)?;
        let mut objects = Vec::with_capacity(inlined_branches.len());
        for branch in &inlined_branches {
            let Some(object) = self.resolve_singleton_string_discriminator_one_of_object(branch)? else {
                return Ok(None);
            };
            objects.push(object);
        }

        let Some((merged, discriminator_count)) =
            merge_singleton_string_discriminator_objects(&objects, true)
        else {
            return Ok(None);
        };
        if discriminator_count != 1 {
            return Ok(None);
        }

        Ok(Some(merged))
    }

    fn try_merge_distributed_singleton_string_discriminator_one_of(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<ObjectSchema>> {
        let branches = branches
            .iter()
            .map(|branch| {
                let SchemaKind::Assertions(assertions) = &branch.kind else {
                    return Ok(branch.clone());
                };
                if assertions.all_of.is_empty()
                    || assertions.has_value_assertions_without_combinators()
                {
                    return Ok(branch.clone());
                }
                Ok(merge_all_of_object_like_schema(&assertions.all_of)
                    .unwrap_or_else(|| branch.clone()))
            })
            .collect::<ImportResult<Vec<_>>>()?;
        if let Some(object) = try_merge_required_singleton_property_one_of_objects(&branches) {
            return Ok(Some(object));
        }
        self.try_merge_singleton_string_discriminator_one_of_objects(&branches)
    }

    fn try_lower_branch_internal_singleton_string_discriminator_one_of(
        &mut self,
        branches: &[Schema],
    ) -> ImportResult<Option<GrammarExpr>> {
        let Some(branches) =
            self.branch_internal_singleton_string_discriminator_one_of_branches(branches)?
        else {
            return Ok(None);
        };
        self.try_lower_open_object_any_of_variants(&branches)
    }

    fn branch_internal_singleton_string_discriminator_one_of_branches(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<Vec<Schema>>> {
        if branches.len() < 2 {
            return Ok(None);
        }

        let mut shared_schema = None;
        let mut discriminator_name = None;
        let mut discriminator_literals = Vec::with_capacity(branches.len());
        let mut lowered_branches = Vec::with_capacity(branches.len());

        for branch in branches {
            let Some(all_of) = self.resolve_pure_two_part_all_of(branch)? else {
                return Ok(None);
            };
            let Some(shared) = self.object_like_distribution_schema(&all_of[0])? else {
                return Ok(None);
            };
            let Some(variant) = self.object_like_distribution_schema(&all_of[1])? else {
                return Ok(None);
            };
            let Some(variant_object) = plain_object_schema(&variant) else {
                return Ok(None);
            };
            let Some((branch_discriminator_name, branch_discriminator_literal)) =
                required_singleton_string_discriminator_property(variant_object)
            else {
                return Ok(None);
            };

            if let Some(expected) = &shared_schema {
                if !schemas_shape_equivalent(expected, &shared) {
                    return Ok(None);
                }
            } else {
                shared_schema = Some(shared.clone());
            }

            if let Some(expected) = &discriminator_name {
                if expected != &branch_discriminator_name {
                    return Ok(None);
                }
            } else {
                discriminator_name = Some(branch_discriminator_name);
            }

            discriminator_literals.push(branch_discriminator_literal);
            if merge_all_of_object_like_schema(&[shared.clone(), variant.clone()]).is_none() {
                return Ok(None);
            }
            lowered_branches.push(Schema::assertions(
                "<branch-internal-oneOf-object-variant>",
                SchemaAssertions {
                    all_of: vec![shared, variant],
                    ..SchemaAssertions::default()
                },
            ));
        }

        if !singleton_string_literals_are_distinct(&discriminator_literals) {
            return Ok(None);
        }

        Ok(Some(lowered_branches))
    }

    fn resolve_pure_two_part_all_of(&self, schema: &Schema) -> ImportResult<Option<Vec<Schema>>> {
        self.resolve_pure_two_part_all_of_inner(schema, 0)
    }

    fn resolve_pure_two_part_all_of_inner(
        &self,
        schema: &Schema,
        ref_depth: usize,
    ) -> ImportResult<Option<Vec<Schema>>> {
        if let SchemaKind::Ref(pointer) = &schema.kind {
            if ref_depth >= 4 {
                return Ok(None);
            }
            return self.resolve_pure_two_part_all_of_inner(
                self.resolve_ref_target(pointer)?,
                ref_depth + 1,
            );
        }

        let SchemaKind::Assertions(assertions) = &schema.kind else {
            return Ok(None);
        };
        if assertions.const_value.is_some()
            || assertions.enum_values.is_some()
            || assertions.object.is_some()
            || assertions.array.is_some()
            || assertions.string.is_some()
            || assertions.number.is_some()
            || !assertions.any_of.is_empty()
            || !assertions.one_of.is_empty()
            || assertions.not.is_some()
        {
            return Ok(None);
        }
        if let Some(types) = &assertions.types
            && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
        {
            return Ok(None);
        }
        if assertions.all_of.len() == 2 {
            if is_vacuous_object_schema(&assertions.all_of[0]) {
                return self.resolve_pure_two_part_all_of_inner(&assertions.all_of[1], ref_depth);
            }
            if is_vacuous_object_schema(&assertions.all_of[1]) {
                return self.resolve_pure_two_part_all_of_inner(&assertions.all_of[0], ref_depth);
            }
        }
        if assertions.all_of.len() != 2 {
            return Ok(None);
        }
        Ok(Some(assertions.all_of.clone()))
    }

    fn resolve_singleton_string_discriminator_one_of_object(
        &self,
        branch: &Schema,
    ) -> ImportResult<Option<ObjectSchema>> {
        match &branch.kind {
            SchemaKind::Ref(pointer) => self
                .resolve_singleton_string_discriminator_one_of_object(self.resolve_ref_target(pointer)?),
            SchemaKind::Assertions(assertions) => {
                if assertions.const_value.is_some()
                    || assertions.enum_values.is_some()
                    || assertions.array.is_some()
                    || assertions.string.is_some()
                    || assertions.number.is_some()
                    || assertions.not.is_some()
                    || !assertions.any_of.is_empty()
                    || !assertions.one_of.is_empty()
                {
                    return Ok(None);
                }
                if let Some(types) = &assertions.types
                    && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
                {
                    return Ok(None);
                }
                let object = if !assertions.all_of.is_empty() {
                    if assertions.object.is_some() {
                        return Ok(None);
                    }
                    match try_merge_all_of_objects(&assertions.all_of) {
                        Some(object) => object,
                        None => return Ok(None),
                    }
                } else {
                    match &assertions.object {
                        Some(object) => object.clone(),
                        None => return Ok(None),
                    }
                };
                if !is_singleton_string_discriminator_object_candidate(&object) {
                    return Ok(None);
                }
                Ok(Some(object))
            }
            _ => Ok(None),
        }
    }

    fn validate_mixed_ref_disjoint_family_one_of(
        &self,
        assertions: &SchemaAssertions,
    ) -> ImportResult<()> {
        if assertions.one_of.len() <= 1 {
            return Ok(());
        }

        let has_ref = assertions
            .one_of
            .iter()
            .any(|branch| matches!(branch.kind, SchemaKind::Ref(_)));
        if !has_ref {
            return Ok(());
        }

        let mut primitive_types = Vec::new();
        let mut saw_primitive_inline = false;
        for branch in &assertions.one_of {
            if matches!(branch.kind, SchemaKind::Ref(_)) {
                continue;
            }
            match supported_inline_branch_family(branch) {
                Some(InlineBranchFamily::Primitive(schema_type)) => {
                    primitive_types.push(schema_type);
                    saw_primitive_inline = true;
                }
                Some(InlineBranchFamily::Array)
                | Some(InlineBranchFamily::Object)
                | Some(InlineBranchFamily::Null) => {}
                None => return Ok(()),
            }
        }
        if !saw_primitive_inline {
            return Ok(());
        }

        for branch in &assertions.one_of {
            let SchemaKind::Ref(pointer) = &branch.kind else {
                continue;
            };
            let target = self.resolve_ref_target(pointer)?;
            for primitive_type in &primitive_types {
                if !self.schema_definitely_excludes_primitive_type(
                    target,
                    *primitive_type,
                    &mut BTreeSet::new(),
                )? {
                    return Err(SchemaImportError::at(
                        &branch.location,
                        "oneOf primitive/ref support requires $ref targets to be disjoint from primitive inline branches",
                    ));
                }
            }
        }

        for idx in 0..primitive_types.len() {
            for other_idx in idx + 1..primitive_types.len() {
                if primitive_branch_types_overlap(primitive_types[idx], primitive_types[other_idx]) {
                    return Err(SchemaImportError::at(
                        &assertions.one_of[other_idx].location,
                        "oneOf primitive/ref support requires primitive inline branches to be pairwise disjoint",
                    ));
                }
            }
        }

        Ok(())
    }

    fn schema_definitely_excludes_primitive_type(
        &self,
        schema: &Schema,
        primitive_type: SchemaType,
        visiting_refs: &mut BTreeSet<String>,
    ) -> ImportResult<bool> {
        match &schema.kind {
            SchemaKind::Never => Ok(true),
            SchemaKind::Any => Ok(false),
            SchemaKind::Ref(pointer) => {
                if !visiting_refs.insert(pointer.clone()) {
                    return Ok(false);
                }
                let target = self.resolve_ref_target(pointer)?;
                let result = self.schema_definitely_excludes_primitive_type(
                    target,
                    primitive_type,
                    visiting_refs,
                );
                visiting_refs.remove(pointer);
                result
            }
            SchemaKind::Assertions(assertions) => {
                if let Some(value) = &assertions.const_value {
                    return Ok(!value_has_primitive_type(value, primitive_type));
                }
                if let Some(values) = &assertions.enum_values
                    && values
                        .iter()
                        .all(|value| !value_has_primitive_type(value, primitive_type))
                {
                    return Ok(true);
                }
                if let Some(types) = &assertions.types {
                    return Ok(!types_may_include_primitive(types, primitive_type));
                }
                if !assertions.all_of.is_empty() {
                    for branch in &assertions.all_of {
                        if self.schema_definitely_excludes_primitive_type(
                            branch,
                            primitive_type,
                            visiting_refs,
                        )? {
                            return Ok(true);
                        }
                    }
                }
                if !assertions.any_of.is_empty() {
                    return assertions
                        .any_of
                        .iter()
                        .map(|branch| {
                            self.schema_definitely_excludes_primitive_type(
                                branch,
                                primitive_type,
                                visiting_refs,
                            )
                        })
                        .try_fold(true, |acc, item| item.map(|value| acc && value));
                }
                if !assertions.one_of.is_empty() {
                    return assertions
                        .one_of
                        .iter()
                        .map(|branch| {
                            self.schema_definitely_excludes_primitive_type(
                                branch,
                                primitive_type,
                                visiting_refs,
                            )
                        })
                        .try_fold(true, |acc, item| item.map(|value| acc && value));
                }
                Ok(false)
            }
        }
    }

    fn ref_implies_types(&self, branch: &Schema, required: &[SchemaType]) -> ImportResult<bool> {
        let SchemaKind::Ref(pointer) = &branch.kind else { return Ok(false); };
        let SchemaKind::Assertions(target) = &self.resolve_ref_target(pointer)?.kind else { return Ok(false); };
        Ok(target.types.as_ref().is_some_and(|types| !types.is_empty()
            && types.iter().all(|ty| intersect_schema_types(&[*ty], required) == vec![*ty])))
    }

    pub fn lower_all_of(&mut self, assertions: &SchemaAssertions) -> ImportResult<GrammarExpr> {
        if let Some(expr) = self.try_lower_early_finite_string_allof(assertions)? {
            return Ok(expr);
        }
        if let Some(expr) = self.try_lower_single_ref_with_object_siblings(assertions)? {
            return Ok(expr);
        }

        let mut branches = assertions.all_of.clone();
        let siblings = assertions.clone_without_combinators();
        if siblings.has_value_assertions_without_combinators() {
            branches.push(Schema::assertions("<allOf-siblings>", siblings));
        }
        branches = self.inline_parts_of_all_of(&branches)?;
        if branches.iter().any(|branch| matches!(branch.kind, SchemaKind::Never)) {
            return Ok(never());
        }
        // true is the identity of intersection. Remove it before type pruning
        // and return a sole conjunct unchanged, preserving untyped/type unions.
        branches.retain(|branch| !matches!(branch.kind, SchemaKind::Any));
        if branches.is_empty() { return Ok(r(JSON_VALUE_RULE)); }
        if branches.len() == 1 { return self.lower_schema(&branches[0]); }
        validate_object_all_of_merge_bounds(&branches)?;
        if let [left, right] = branches.as_slice() {
            if is_vacuous_object_schema(left)
                && let Some(branch) = push_object_only_type_into_branch(right)
            {
                return self.lower_schema(&branch);
            }
            if is_vacuous_object_schema(right)
                && let Some(branch) = push_object_only_type_into_branch(left)
            {
                return self.lower_schema(&branch);
            }
        }
        let explicit_types_before_vacuous_prune = explicit_all_of_type_intersection(&branches);
        if branches.len() > 1 && branches.iter().any(schema_has_explicit_object_only_type) {
            branches.retain(|branch| !is_vacuous_object_schema(branch));
            if branches.is_empty() {
                return Ok(r(JSON_OBJECT_RULE));
            }
            if branches.len() == 1 {
                let mut branch = branches.pop().unwrap();
                if let Some(explicit_types) = explicit_types_before_vacuous_prune {
                    let explicit_types_vec = explicit_types.into_iter().collect::<Vec<_>>();
                    if let SchemaKind::Assertions(assertions) = &mut branch.kind {
                        let assertions = Arc::make_mut(assertions);
                        if assertions.types.is_none() {
                            assertions.types = Some(explicit_types_vec.clone());
                        } else if let Some(types) = &mut assertions.types {
                            *types = intersect_schema_types(types, &explicit_types_vec);
                        }
                        prune_assertion_families_to_types(assertions);
                    } else if !self.ref_implies_types(&branch, &explicit_types_vec)? {
                        // A recursive ref cannot inherit an object guard by
                        // mutating assertions. Never drop the removed guard.
                        return Err(SchemaImportError::at(&branch.location,
                            "unsupported allOf recursive schema constraint: cannot apply the object type intersection exactly"));
                    }
                }
                return self.lower_schema(&branch);
            }
        }
        branches = flatten_pure_all_of_branches(branches);
        branches = self.inline_parts_of_all_of(&branches)?;
        if branches.iter().any(|branch| matches!(branch.kind, SchemaKind::Never)) {
            return Ok(never());
        }
        branches.retain(|branch| !matches!(branch.kind, SchemaKind::Any));
        validate_object_all_of_merge_bounds(&branches)?;
        branches = collapse_pure_single_choice_branches(branches);
        branches = self.inline_parts_of_all_of(&branches)?;
        if branches.iter().any(|branch| matches!(branch.kind, SchemaKind::Never)) {
            return Ok(never());
        }
        branches.retain(|branch| !matches!(branch.kind, SchemaKind::Any));
        if let Some(filtered) = drop_vacuous_untyped_family_branches(branches) {
            branches = filtered;
        } else {
            return Ok(never());
        }
        // Preserve every explicit type guard before removing redundant family
        // branches; an untyped or union string branch does not imply string-only.
        let explicit_types = match (
            explicit_all_of_type_intersection(&branches),
            explicit_types_before_vacuous_prune.clone(),
        ) {
            (Some(current), Some(saved)) => Some(intersect_schema_types(
                &current.into_iter().collect::<Vec<_>>(),
                &saved.into_iter().collect::<Vec<_>>(),
            ).into_iter().collect::<BTreeSet<_>>()),
            (current, saved) => current.or(saved),
        };
        if let Some(explicit_types) = explicit_types {
            let explicit_types_vec = explicit_types.into_iter().collect::<Vec<_>>();
            for branch in &mut branches {
                if let SchemaKind::Assertions(assertions) = &mut branch.kind {
                    let assertions = Arc::make_mut(assertions);
                    if assertions.types.is_none() {
                        assertions.types = Some(explicit_types_vec.clone());
                    } else if let Some(types) = &mut assertions.types {
                        *types = intersect_schema_types(types, &explicit_types_vec);
                    }
                    prune_assertion_families_to_types(assertions);
                } else if matches!(branch.kind, SchemaKind::Ref(_))
                    && !self.ref_implies_types(branch, &explicit_types_vec)? {
                    return Err(SchemaImportError::at(&branch.location,
                        "unsupported allOf recursive schema constraint: cannot apply the type intersection exactly"));
                }
            }
            branches = drop_vacuous_string_branches(branches);
        }

        if branches.is_empty() {
            // Flattened true-only tails can outlive a pruned object guard.
            // The saved explicit intersection must still constrain the result.
            if let Some(types) = explicit_types_before_vacuous_prune {
                return self.lower_schema(&Schema::assertions("<allOf-type-intersection>",
                    SchemaAssertions { types: Some(types.into_iter().collect()), ..SchemaAssertions::default() }));
            }
            return Ok(r(JSON_VALUE_RULE));
        }
        if let Some(merged) = merge_all_of_finite_string_literals(&branches)? {
            return self.lower_schema(&merged);
        }
        if let Some(merged) = merge_all_of_string_like_schema(&branches) {
            return self.lower_schema(&merged);
        }
        if let Some(merged) = merge_all_of_object_like_schema(&branches) {
            return self.lower_schema(&merged);
        }
        if let Some(merged) = merge_all_of_array_like_schema(&branches) {
            return self.lower_schema(&merged);
        }
        if let Some(object) = try_merge_all_of_objects(&branches) {
            return self.lower_object(&object);
        }
        if let Some(object) = self.try_merge_all_of_single_ref_object_branches(&branches)? {
            return self.lower_object(&object);
        }
        if let Some((kind, distributed)) =
            self.distribute_all_of_over_nested_object_choice(&branches)?
        {
            match kind {
                ChoiceKind::AnyOf => {
                    if let Some(expr) = self.try_lower_closed_object_any_of_variants(&distributed, true)? {
                        return Ok(expr);
                    }
                    if let Some(expr) = self.try_lower_open_object_any_of_variants(&distributed)? {
                        return Ok(expr);
                    }
                }
                ChoiceKind::OneOf => {
                    return self.lower_one_of(&SchemaAssertions {
                        one_of: distributed,
                        ..SchemaAssertions::default()
                    });
                }
            }
        }
        if let Some((object, any_required_names)) =
            self.try_factor_all_of_required_property_any_of(&branches)?
        {
            return self.lower_object_requiring_any_property(&object, &any_required_names);
        }
        if let Some((kind, distributed)) = self.distribute_all_of_over_single_object_choice(&branches)? {
            return match kind {
                ChoiceKind::AnyOf => {
                    if let Some(expr) =
                        self.try_lower_closed_object_any_of_variants(&distributed, true)?
                    {
                        Ok(expr)
                    } else if let Some(expr) = self.try_lower_open_object_any_of_variants(&distributed)? {
                        Ok(expr)
                    } else {
                        let alternatives = distributed
                            .iter()
                            .map(|branch| self.lower_schema(branch))
                            .collect::<ImportResult<Vec<_>>>()?;
                        Ok(choice(alternatives))
                    }
                }
                ChoiceKind::OneOf => self.lower_one_of(&SchemaAssertions {
                    one_of: distributed,
                    ..SchemaAssertions::default()
                }),
            };
        }

        let mut lowered = branches
            .iter()
            .map(|branch| self.lower_schema(branch))
            .collect::<ImportResult<Vec<_>>>()?;
        if lowered.is_empty() {
            return Ok(r(JSON_VALUE_RULE));
        }
        // A singleton conjunction needs no byte-language intersection. Parser
        // operands (including type complements containing arrays/objects) are
        // already exact on their own.
        if lowered.len() == 1 {
            return Ok(lowered.remove(0));
        }
        if !lowered
            .iter()
            .all(|expr| all_of_intersection_terminal_safe(expr, &self.rules))
        {
            return Err(SchemaImportError::at(
                branches.first().map_or("#", |branch| &*branch.location),
                "unsupported allOf: exact intersection of these object/array grammar operands is unsupported",
            ));
        }
        let first = lowered.remove(0);
        Ok(lowered.into_iter().fold(first, |left, right| GrammarExpr::Intersect {
            expr: Box::new(left),
            intersect: Box::new(right),
        }))
    }

    fn try_lower_single_ref_with_object_siblings(
        &mut self,
        assertions: &SchemaAssertions,
    ) -> ImportResult<Option<GrammarExpr>> {
        if assertions.all_of.len() != 1 {
            return Ok(None);
        }

        let SchemaKind::Ref(pointer) = &assertions.all_of[0].kind else {
            return Ok(None);
        };

        let Ok(target) = self.resolve_ref_target(pointer) else {
            return Ok(None);
        };
        if plain_object_schema(target).is_none() {
            return Ok(None);
        }

        let siblings = assertions.clone_without_combinators();
        if siblings.const_value.is_some()
            || siblings.enum_values.is_some()
            || siblings.array.is_some()
            || siblings.string.is_some()
            || siblings.number.is_some()
        {
            return Ok(None);
        }
        if let Some(types) = &siblings.types
            && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
        {
            return Ok(None);
        }

        let sibling_object = siblings.object.unwrap_or_default();
        if !sibling_object.pattern_properties.is_empty()
            || !matches!(sibling_object.additional_properties, AdditionalProperties::AllowAny)
        {
            return Ok(None);
        }

        if sibling_object == ObjectSchema::default()
            && (siblings.types.is_none() || schema_has_explicit_object_only_type(target))
        {
            return self.lower_ref(pointer).map(Some);
        }

        Ok(None)
    }

    /// The parts of an `allOf` with the targets of its references in their place.
    fn inline_parts_of_all_of(&self, parts: &[Schema]) -> ImportResult<Vec<Schema>> {
        let mut parts = self.inline_all_of_refs(parts)?;
        let mut seen = SeenParts::default();
        let new = parts.iter().map(|part| seen.is_new(part)).collect::<Vec<_>>();
        let mut new = new.into_iter();
        parts.retain(|_| new.next().unwrap_or(true));
        Ok(parts)
    }

    /// The branches of any combinator, each with the references of its own `allOf` resolved.
    fn inline_all_of_refs(&self, branches: &[Schema]) -> ImportResult<Vec<Schema>> {
        branches
            .iter()
            .map(|branch| self.inline_refs_in_all_of_branch(branch))
            .collect()
    }

    fn inline_all_of_refs_for_any_of_factoring(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Vec<Schema>> {
        let profile = glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some();
        let started = profile.then(glrmask_invariant::Instant::now);
        // Object-anyOf factoring needs short alias chains such as
        // `$ref -> allOf([$ref -> allOf(...)])` to expose their object branches.
        // Keep this bounded and local to factoring so general ref lowering stays conservative.
        let mut current = branches.to_vec();
        for _ in 0..4 {
            current = self.inline_all_of_refs(&current)?;
        }
        if let Some(started) = started {
            eprintln!(
                "[glrmask/profile][json_schema_anyof_inline_refs] branches={} elapsed_ms={:.3}",
                branches.len(),
                started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(current)
    }

    pub fn schema_transitively_refs_pointer(
        &self,
        schema: &Schema,
        wanted: &str,
        seen_refs: &mut BTreeSet<String>,
    ) -> ImportResult<bool> {
        match &schema.kind {
            SchemaKind::Any | SchemaKind::Never => Ok(false),
            SchemaKind::Ref(pointer) => {
                let normalized = normalize_local_ref(pointer)?;
                if normalized == wanted {
                    return Ok(true);
                }
                if !seen_refs.insert(normalized.clone()) {
                    return Ok(false);
                }
                let target = self.resolve_ref_target(pointer)?;
                self.schema_transitively_refs_pointer(target, wanted, seen_refs)
            }
            SchemaKind::Assertions(assertions) => {
                if let Some(object) = &assertions.object {
                    for property in &object.properties {
                        if self.schema_transitively_refs_pointer(&property.schema, wanted, seen_refs)? {
                            return Ok(true);
                        }
                    }
                    for property in &object.pattern_properties {
                        if self.schema_transitively_refs_pointer(&property.schema, wanted, seen_refs)? {
                            return Ok(true);
                        }
                    }
                    if let AdditionalProperties::Schema(schema) = &object.additional_properties
                        && self.schema_transitively_refs_pointer(schema, wanted, seen_refs)?
                    {
                        return Ok(true);
                    }
                }

                if let Some(array) = &assertions.array {
                    if self.schema_transitively_refs_pointer(&array.items, wanted, seen_refs)? {
                        return Ok(true);
                    }
                    for item in &array.prefix_items {
                        if self.schema_transitively_refs_pointer(item, wanted, seen_refs)? {
                            return Ok(true);
                        }
                    }
                }

                for branch in assertions
                    .any_of
                    .iter()
                    .chain(assertions.one_of.iter())
                    .chain(assertions.all_of.iter())
                {
                    if self.schema_transitively_refs_pointer(branch, wanted, seen_refs)? {
                        return Ok(true);
                    }
                }
                if let Some(schema) = &assertions.not
                    && self.schema_transitively_refs_pointer(schema, wanted, seen_refs)? {
                        return Ok(true);
                    }

                Ok(false)
            }
        }
    }

    /// Reads each target once, however many ways lead to it.
    fn inline_all_of_ref_target(&self, pointer: &str, fallback: &Schema) -> ImportResult<Schema> {
        let normalized = normalize_local_ref(pointer)?;
        let known = || self.all_of_ref_targets.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(schema) = known().get(&normalized) {
            return Ok(schema.clone());
        }
        let schema = self.read_all_of_ref_target(pointer, &normalized, fallback)?;
        known().insert(normalized, schema.clone());
        Ok(schema)
    }

    fn read_all_of_ref_target(&self, pointer: &str, normalized: &str, fallback: &Schema) -> ImportResult<Schema> {
        let target = self.resolve_ref_target(pointer)?;
        if self.schema_transitively_refs_pointer(target, normalized, &mut BTreeSet::new())? {
            if let Some(rewritten) = self.try_rewrite_all_of_object_choice_target(target)? {
                Ok(rewritten)
            } else {
                Ok(fallback.clone())
            }
        } else if let SchemaKind::Assertions(assertions) = &target.kind
            && let Some(object) = self.try_merge_single_object_any_of_with_siblings(assertions)?
        {
            Ok(Schema::assertions(
                target.location.clone(),
                SchemaAssertions {
                    types: Some(vec![SchemaType::Object]),
                    object: Some(object),
                    ..SchemaAssertions::default()
                },
            ))
        } else if let Some(rewritten) = self.try_rewrite_all_of_object_choice_target(target)? {
            Ok(rewritten)
        } else if let Some(merged) = self.try_inline_object_like_all_of_target(target)? {
            Ok(merged)
        } else {
            Ok(target.clone())
        }
    }

    fn try_inline_object_like_all_of_target(&self, target: &Schema) -> ImportResult<Option<Schema>> {
        let SchemaKind::Assertions(assertions) = &target.kind else {
            return Ok(None);
        };
        if assertions.all_of.is_empty() || assertions.has_value_assertions_without_combinators() {
            return Ok(None);
        }

        let inlined = self.inline_refs_in_all_of_branch(target)?;
        let SchemaKind::Assertions(inlined_assertions) = &inlined.kind else {
            return Ok(None);
        };
        Ok(merge_all_of_object_like_schema(&inlined_assertions.all_of))
    }

    fn try_rewrite_all_of_object_choice_target(&self, target: &Schema) -> ImportResult<Option<Schema>> {
        let SchemaKind::Assertions(assertions) = &target.kind else {
            return Ok(None);
        };
        if assertions.all_of.is_empty() {
            return Ok(None);
        }

        let mut branches = assertions.all_of.clone();
        let siblings = assertions.clone_without_combinators();
        if siblings.has_value_assertions_without_combinators() {
            branches.push(Schema::assertions("<allOf-siblings>", siblings));
        }

        branches = self.inline_parts_of_all_of(&branches)?;
        branches = flatten_pure_all_of_branches(branches);
        branches = collapse_pure_single_choice_branches(branches);

        let Some((kind, distributed)) = self.distribute_all_of_over_single_object_choice(&branches)?
        else {
            return Ok(None);
        };
        let alternatives = distributed
            .into_iter()
            .map(|branch| {
                let SchemaKind::Assertions(assertions) = &branch.kind else {
                    return branch;
                };
                if assertions.all_of.is_empty() || assertions.has_value_assertions_without_combinators() {
                    return branch;
                }
                merge_all_of_object_like_schema(&assertions.all_of).unwrap_or(branch)
            })
            .collect::<Vec<_>>();

        Ok(Some(Schema::assertions(
            target.location.clone(),
            match kind {
                ChoiceKind::AnyOf => SchemaAssertions {
                    any_of: alternatives,
                    ..SchemaAssertions::default()
                },
                ChoiceKind::OneOf => SchemaAssertions {
                    one_of: alternatives,
                    ..SchemaAssertions::default()
                },
            },
        )))
    }

    fn inline_refs_in_all_of_branch(&self, branch: &Schema) -> ImportResult<Schema> {
        match &branch.kind {
            SchemaKind::Ref(pointer) => self.inline_all_of_ref_target(pointer, branch),
            SchemaKind::Assertions(assertions) if !assertions.all_of.is_empty() => {
                let mut inlined = assertions.as_ref().clone();
                inlined.all_of = assertions
                    .all_of
                    .iter()
                    .map(|part| match &part.kind {
                        SchemaKind::Ref(pointer) => self.inline_all_of_ref_target(pointer, part),
                        _ => Ok(part.clone()),
                    })
                    .collect::<ImportResult<Vec<_>>>()?;
                Ok(Schema::assertions(branch.location.clone(), inlined))
            }
            _ => Ok(branch.clone()),
        }
    }

    fn try_merge_all_of_single_ref_object_branches(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<ObjectSchema>> {
        let mut merged: Option<ObjectSchema> = None;
        let mut saw_ref_branch = false;

        for branch in branches {
            let object = match &branch.kind {
                SchemaKind::Ref(pointer) => {
                    if saw_ref_branch {
                        return Ok(None);
                    }
                    saw_ref_branch = true;
                    let target = self.resolve_ref_target(pointer)?;
                    let Some(object) = plain_object_schema(target) else {
                        return Ok(None);
                    };
                    object
                }
                _ => {
                    let Some(object) = plain_object_schema(branch) else {
                        return Ok(None);
                    };
                    object
                }
            };

            merged = Some(match merged {
                Some(current) => merge_two_objects(&current, object),
                None => object.clone(),
            });
        }

        Ok(saw_ref_branch.then_some(merged).flatten())
    }

    fn try_factor_all_of_required_property_any_of(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<(ObjectSchema, BTreeSet<String>)>> {
        let mut merged: Option<ObjectSchema> = None;
        let mut any_required_names: Option<BTreeSet<String>> = None;

        for branch in branches {
            if let Some(names) = required_property_any_of_names(branch) {
                if any_required_names.replace(names).is_some() {
                    return Ok(None);
                }
                continue;
            }

            let Some(object) = self.object_branch_resolved(branch)? else {
                return Ok(None);
            };
            merged = Some(match merged {
                Some(current) => merge_two_objects(&current, object),
                None => object.clone(),
            });
        }

        let (object, any_required_names) = match (merged, any_required_names) {
            (Some(object), Some(any_required_names)) => (object, any_required_names),
            _ => return Ok(None),
        };
        if !object.pattern_properties.is_empty() || object.properties.is_empty() {
            return Ok(None);
        }

        let fixed_property_names = object
            .properties
            .iter()
            .map(|property| property.name.clone())
            .collect::<BTreeSet<_>>();
        if any_required_names
            .iter()
            .any(|name| !fixed_property_names.contains(name))
        {
            return Ok(None);
        }

        Ok(Some((object, any_required_names)))
    }

    fn any_of_has_resolved_unconstrained_open_object_branch(
        &self,
        branches: &[Schema],
    ) -> ImportResult<bool> {
        if branches.len() < 2 {
            return Ok(false);
        }
        for branch in branches {
            if let Some(object) = self.object_branch_resolved(branch)?
                && object_schema_is_unconstrained_open(object)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn drop_llguidance_plain_subsumed_open_object_any_of_branches(
        &self,
        branches: Vec<Schema>,
    ) -> ImportResult<Vec<Schema>> {
        let keep = branches
            .iter()
            .enumerate()
            .map(|(index, branch)| {
                let Some(branch_object) = self.object_branch_resolved(branch)? else {
                    return Ok(true);
                };
                if !llguidance_plain_open_object_subsumption_candidate(branch_object) {
                    return Ok(true);
                }

                for (other_index, other_branch) in branches.iter().enumerate() {
                    if index == other_index {
                        continue;
                    }
                    let Some(other_object) = self.object_branch_resolved(other_branch)? else {
                        continue;
                    };
                    if !self.object_schema_subsumes(
                        other_object,
                        branch_object,
                        &mut BTreeSet::new(),
                    )? {
                        continue;
                    }
                    if !self.object_schema_subsumes(
                        branch_object,
                        other_object,
                        &mut BTreeSet::new(),
                    )? || other_index < index
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            })
            .collect::<ImportResult<Vec<_>>>()?;

        Ok(branches
            .into_iter()
            .zip(keep)
            .filter_map(|(branch, keep)| keep.then_some(branch))
            .collect())
    }

    fn drop_subsumed_open_object_any_of_branches(
        &self,
        branches: Vec<Schema>,
    ) -> ImportResult<Vec<Schema>> {
        let branch_count = branches.len();
        let profile_enabled = glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
            || (branches.len() >= 32
                && glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE_SUMMARY").is_some());
        let profile_started_at = profile_enabled.then(glrmask_invariant::Instant::now);
        let keep = branches
            .iter()
            .enumerate()
            .map(|(index, branch)| {
                let Some(branch_object) = self.object_branch_resolved(branch)? else {
                    return Ok(true);
                };

                for (other_index, other_branch) in branches.iter().enumerate() {
                    if index == other_index {
                        continue;
                    }

                    let Some(other_object) = self.object_branch_resolved(other_branch)? else {
                        continue;
                    };

                    if !self.object_schema_subsumes(
                        other_object,
                        branch_object,
                        &mut BTreeSet::new(),
                    )? {
                        continue;
                    }

                    if !self.object_schema_subsumes(
                        branch_object,
                        other_object,
                        &mut BTreeSet::new(),
                    )? || other_index < index
                    {
                        return Ok(false);
                    }
                }

                Ok(true)
            })
            .collect::<ImportResult<Vec<_>>>()?;

        let result = branches
            .into_iter()
            .zip(keep)
            .filter_map(|(branch, keep)| keep.then_some(branch))
            .collect::<Vec<_>>();
        if let Some(profile_started_at) = profile_started_at {
            eprintln!(
                "[glrmask/profile][json_schema_anyof_subsumption] branches_before={} branches_after={} elapsed_ms={:.3}",
                branch_count,
                result.len(),
                profile_started_at.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(result)
    }

    fn object_branch_resolved<'schema>(
        &'schema self,
        schema: &'schema Schema,
    ) -> ImportResult<Option<&'schema ObjectSchema>> {
        match &schema.kind {
            SchemaKind::Ref(pointer) => self.object_branch_resolved(self.resolve_ref_target(pointer)?),
            _ => Ok(object_branch(schema)),
        }
    }

    fn object_schema_subsumes(
        &self,
        superset: &ObjectSchema,
        subset: &ObjectSchema,
        seen_pairs: &mut BTreeSet<(String, String)>,
    ) -> ImportResult<bool> {
        if !matches!(superset.additional_properties, AdditionalProperties::AllowAny)
            || !superset.pattern_properties.is_empty()
        {
            return Ok(false);
        }

        if !superset
            .required
            .iter()
            .all(|required| subset.required.contains(required))
        {
            return Ok(false);
        }

        if superset.min_properties > subset.min_properties {
            return Ok(false);
        }

        if let Some(superset_max) = superset.max_properties {
            let Some(subset_max) = subset.max_properties else {
                return Ok(false);
            };
            if subset_max > superset_max {
                return Ok(false);
            }
        }

        for property in &superset.properties {
            let Some(actual) = property_schema_by_name(subset, &property.name) else {
                return Ok(false);
            };
            if !self.schema_subsumes(&property.schema, actual, seen_pairs)? {
                return Ok(false);
            }
        }

        Ok(true)
    }

    fn schema_subsumes(
        &self,
        superset: &Schema,
        subset: &Schema,
        seen_pairs: &mut BTreeSet<(String, String)>,
    ) -> ImportResult<bool> {
        if schemas_shape_equivalent(superset, subset) {
            return Ok(true);
        }
        if matches!(superset.kind, SchemaKind::Any) || matches!(subset.kind, SchemaKind::Never) {
            return Ok(true);
        }
        if matches!(superset.kind, SchemaKind::Never) {
            return Ok(false);
        }

        let pair = (
            schema_subsumption_key(superset)?,
            schema_subsumption_key(subset)?,
        );
        if !seen_pairs.insert(pair.clone()) {
            return Ok(true);
        }

        let result = match (&superset.kind, &subset.kind) {
            (SchemaKind::Ref(pointer), _) => {
                self.schema_subsumes(self.resolve_ref_target(pointer)?, subset, seen_pairs)?
            }
            (_, SchemaKind::Ref(pointer)) => {
                self.schema_subsumes(superset, self.resolve_ref_target(pointer)?, seen_pairs)?
            }
            (SchemaKind::Assertions(superset_assertions), _)
                if pure_any_of_assertions(superset_assertions) =>
            {
                let mut subsumes = false;
                for branch in &superset_assertions.any_of {
                    if self.schema_subsumes(branch, subset, seen_pairs)? {
                        subsumes = true;
                        break;
                    }
                }
                subsumes
            }
            (_, SchemaKind::Assertions(subset_assertions))
                if pure_any_of_assertions(subset_assertions) =>
            {
                let mut all_subsumed = true;
                for branch in &subset_assertions.any_of {
                    if !self.schema_subsumes(superset, branch, seen_pairs)? {
                        all_subsumed = false;
                        break;
                    }
                }
                all_subsumed
            }
            (SchemaKind::Assertions(superset_assertions), SchemaKind::Assertions(subset_assertions)) => {
                if let (Some(string_schema), Some(values)) = (
                    broad_string_assertions(superset_assertions),
                    string_literal_values(subset_assertions),
                ) {
                    values
                        .iter()
                        .all(|value| string_value_satisfies_schema(value, string_schema).unwrap_or(false))
                } else if let (Some(superset_object), Some(subset_object)) =
                    (object_branch(superset), object_branch(subset))
                {
                    self.object_schema_subsumes(superset_object, subset_object, seen_pairs)?
                } else {
                    false
                }
            }
            _ => false,
        };

        seen_pairs.remove(&pair);
        Ok(result)
    }
}

fn llguidance_plain_open_object_subsumption_candidate(object: &ObjectSchema) -> bool {
    object.required.is_empty()
        && object.required_order.is_empty()
        && object.property_dependencies.is_empty()
        && object.min_properties == 0
        && object.max_properties.is_none()
        && object.pattern_properties.is_empty()
        && object.property_names.is_none()
        && matches!(object.additional_properties, AdditionalProperties::AllowAny)
}

fn all_of_intersection_terminal_safe(expr: &GrammarExpr, rules: &[NamedRule]) -> bool {
    let mut visiting = BTreeSet::new();
    all_of_intersection_terminal_safe_inner(expr, rules, &mut visiting)
}

fn all_of_intersection_terminal_safe_inner(
    expr: &GrammarExpr,
    rules: &[NamedRule],
    visiting: &mut BTreeSet<String>,
) -> bool {
    match expr {
        GrammarExpr::Literal(_)
        | GrammarExpr::CharClass { .. }
        | GrammarExpr::RawRegex(_)
        | GrammarExpr::LexerDfa(_)
        | GrammarExpr::AnyByte
        | GrammarExpr::Epsilon => true,
        // Special LLM tokens are parser-controlled terminals, not byte-language
        // expressions. The common terminal resolver rejects them inside
        // Intersect/Exclude, so they must not pass this byte-terminal gate.
        GrammarExpr::SpecialToken(_) | GrammarExpr::SpecialTokenRange(_, _) | GrammarExpr::MarkerProbe(_) => false,
        GrammarExpr::Ref(name) => {
            if matches!(
                name.as_str(),
                JSON_ADDITIONAL_EXCLUDED_KEY_COLON_SHARED_RULE
                    | JSON_ADDITIONAL_KEY_COLON_SHARED_RULE
                    | JSON_BOOL_RULE
                    | JSON_INTEGER_RULE
                    | JSON_ITEM_SEPARATOR_RULE
                    | JSON_KEY_SEPARATOR_RULE
                    | JSON_KEY_STRING_RULE
                    | JSON_NULL_RULE
                    | JSON_NUMBER_RULE
                    | JSON_STRING_CHAR_RULE
                    | JSON_STRING_RULE
            ) {
                return true;
            }
            let Some(rule) = rules
                .iter()
                .find(|rule| rule.is_terminal && rule.name == *name)
            else {
                return false;
            };
            if !visiting.insert(name.clone()) {
                return false;
            }
            let safe = all_of_intersection_terminal_safe_inner(&rule.expr, rules, visiting);
            visiting.remove(name);
            safe
        }
        GrammarExpr::Grouped(inner)
        | GrammarExpr::Shortest(inner)
        | GrammarExpr::Quantified(inner, Quantifier::Optional)
        | GrammarExpr::Quantified(inner, Quantifier::ZeroPlus)
        | GrammarExpr::Quantified(inner, Quantifier::OnePlus) => {
            all_of_intersection_terminal_safe_inner(inner, rules, visiting)
        }
        GrammarExpr::Quantified(expr, Quantifier::Range(_, _)) => {
            all_of_intersection_terminal_safe_inner(expr, rules, visiting)
        }
        GrammarExpr::Sequence(parts) | GrammarExpr::Choice(parts) => parts
            .iter()
            .all(|part| all_of_intersection_terminal_safe_inner(part, rules, visiting)),
        GrammarExpr::Intersect { expr, intersect }
        | GrammarExpr::Exclude {
            expr,
            exclude: intersect,
        } => {
            all_of_intersection_terminal_safe_inner(expr, rules, visiting)
                && all_of_intersection_terminal_safe_inner(intersect, rules, visiting)
        }
        GrammarExpr::SeparatedSequence { .. } | GrammarExpr::ExprNFA(_) => false,
    }
}

fn prune_assertion_families_to_types(assertions: &mut SchemaAssertions) {
    let Some(types) = &assertions.types else {
        return;
    };
    if !types.contains(&SchemaType::Object) {
        assertions.object = None;
    }
    if !types.contains(&SchemaType::Array) {
        assertions.array = None;
    }
    if !types.contains(&SchemaType::String) {
        assertions.string = None;
    }
    if !types
        .iter()
        .any(|schema_type| matches!(schema_type, SchemaType::Number | SchemaType::Integer))
    {
        assertions.number = None;
    }
}

fn merge_all_of_string_like_schema(branches: &[Schema]) -> Option<Schema> {
    let mut saw_string_family = false;
    let mut string = super::ast::StringSchema::default();
    let mut pattern: Option<String> = None;
    let mut format: Option<String> = None;

    for branch in branches {
        let SchemaKind::Assertions(assertions) = &branch.kind else {
            return None;
        };
        if assertions.const_value.is_some()
            || assertions.enum_values.is_some()
            || assertions.object.is_some()
            || assertions.array.is_some()
            || assertions.number.is_some()
            || !assertions.any_of.is_empty()
            || !assertions.one_of.is_empty()
            || !assertions.all_of.is_empty()
            || assertions.not.is_some()
        {
            return None;
        }
        // This merger emits a string-only result. Untyped and union schemas
        // also admit nonstrings, where string assertions are vacuous.
        if assertions.types.as_ref().is_none_or(|types| {
            types.is_empty() || types.iter().any(|ty| *ty != SchemaType::String)
        }) {
            return None;
        }
        if let Some(branch_string) = &assertions.string {
            saw_string_family = true;
            string.min_length = string.min_length.max(branch_string.min_length);
            string.max_length = match (string.max_length, branch_string.max_length) {
                (Some(left), Some(right)) => Some(left.min(right)),
                (Some(left), None) => Some(left),
                (None, Some(right)) => Some(right),
                (None, None) => None,
            };
            if let Some(branch_pattern) = &branch_string.pattern {
                match &pattern {
                    Some(existing) if existing != branch_pattern => return None,
                    Some(_) => {}
                    None => pattern = Some(branch_pattern.clone()),
                }
            }
            if let Some(branch_format) = &branch_string.format {
                match &format {
                    Some(existing) if existing != branch_format => return None,
                    Some(_) => {}
                    None => format = Some(branch_format.clone()),
                }
            }
        } else if assertions.types.as_ref()?.contains(&SchemaType::String) {
            saw_string_family = true;
        }
    }

    if !saw_string_family {
        return None;
    }
    if string.max_length.is_some_and(|max| max < string.min_length) {
        return Some(Schema::never("<merged-allOf-string-like:empty-length>"));
    }
    string.pattern = pattern;
    string.format = format;
    Some(Schema::assertions(
        "<merged-allOf-string-like>",
        SchemaAssertions {
            types: Some(vec![SchemaType::String]),
            string: Some(string),
            ..SchemaAssertions::default()
        },
    ))
}

/// Collapse a finite string literal language intersected with simple string
/// constraints by evaluating those constraints at import time.
///
/// This is particularly important for discriminator-like schemas such as
///
///   enum["atomic", "compound", ...] ∩ pattern("atomic")
///
/// which otherwise lower as an `allOf` parser intersection and keep multiple
/// equivalent parser histories alive long after the discriminator value has
/// been consumed.  The finite side gives us an exact, cheap decision procedure:
/// test each literal and retain only the survivors.
fn merge_all_of_finite_string_literals(branches: &[Schema]) -> ImportResult<Option<Schema>> {
    if let Some(merged) = merge_finite_string_union_with_exact_pattern(branches) {
        return Ok(Some(merged));
    }

    let mut finite_index = None;
    let mut finite_values = Vec::<Value>::new();

    for (index, branch) in branches.iter().enumerate() {
        let SchemaKind::Assertions(assertions) = &branch.kind else {
            return Ok(None);
        };
        let values = if let Some(values) = string_literal_values(assertions) {
            Some(values.into_iter().cloned().collect::<Vec<_>>())
        } else {
            pure_any_of_string_literal_values(assertions)
        };
        let Some(values) = values else {
            continue;
        };
        // Keep this first version deliberately narrow: exactly one finite
        // branch, containing string literals only. A pure anyOf of finite
        // string branches is equally finite and is common after object-choice
        // distribution of discriminator schemas.
        if finite_index.is_some() {
            return Ok(None);
        }
        finite_index = Some(index);
        finite_values.extend(values);
    }

    let Some(finite_index) = finite_index else {
        return Ok(None);
    };

    for (index, branch) in branches.iter().enumerate() {
        let SchemaKind::Assertions(assertions) = &branch.kind else {
            return Ok(None);
        };

        let string_schema = if index == finite_index {
            // `string_literal_values` already rejected other assertion
            // families, but the finite branch itself may also carry a string
            // constraint.
            assertions.string.as_ref()
        } else {
            // The finite branch already proves every survivor is a string, so
            // an untyped string assertion is safe to use purely as a filter:
            // JSON Schema ignores string keywords on non-strings, but those
            // values cannot survive the finite conjunct anyway.
            let Some(string_schema) = finite_string_filter_assertions(assertions) else {
                return Ok(None);
            };
            Some(string_schema)
        };

        let Some(string_schema) = string_schema else {
            continue;
        };
        // `string_value_satisfies_schema` currently treats pattern as an
        // early-return check, so only use it when pattern is the sole string
        // restriction.  Pattern-free length/format schemas are also exact.
        if string_schema.pattern.is_some()
            && (string_schema.min_length != 0
                || string_schema.max_length.is_some()
                || string_schema.format.is_some())
        {
            return Ok(None);
        }

        let mut survivors = Vec::with_capacity(finite_values.len());
        if string_schema.min_length == 0
            && string_schema.max_length.is_none()
            && string_schema.format.is_none()
            && let Some(pattern) = string_schema.pattern.as_deref()
            && let Some(literal) = plain_fully_anchored_ascii_literal(pattern)
        {
            for value in finite_values {
                if value.as_str() == Some(literal) {
                    survivors.push(value);
                }
            }
        } else {
            for value in finite_values {
                if string_value_satisfies_schema(&value, string_schema)? {
                    survivors.push(value);
                }
            }
        }
        finite_values = survivors;
        if finite_values.is_empty() {
            return Ok(Some(Schema::never("<merged-allOf-finite-string-literals:empty>")));
        }
    }

    Ok(Some(Schema::assertions(
        "<merged-allOf-finite-string-literals>",
        SchemaAssertions {
            types: Some(vec![SchemaType::String]),
            enum_values: Some(finite_values),
            ..SchemaAssertions::default()
        },
    )))
}

/// Fast exact case for the common intersection
///
/// ```text
/// ("a" | "b" | ... | "z") ∩ /^k$/
/// ```
///
/// where the finite side may be represented as a pure `anyOf` of singleton
/// const/enum schemas. The generic finite merge below materializes every value;
/// doing that once per discriminator branch turns a linear membership question
/// into repeated allocation of the whole union. Here we only inspect the one
/// candidate proved by the exact pattern.
fn merge_finite_string_union_with_exact_pattern(branches: &[Schema]) -> Option<Schema> {
    if branches.len() != 2 {
        return None;
    }

    for pattern_index in 0..2 {
        let finite_index = 1 - pattern_index;
        let SchemaKind::Assertions(pattern_assertions) = &branches[pattern_index].kind else {
            continue;
        };
        let Some(string) = finite_string_filter_assertions(pattern_assertions) else {
            continue;
        };
        if string.min_length != 0 || string.max_length.is_some() || string.format.is_some() {
            continue;
        }
        let Some(pattern) = string.pattern.as_deref() else {
            continue;
        };
        let Some(literal) = plain_fully_anchored_ascii_literal(pattern) else {
            continue;
        };
        let Some(contains) =
            finite_string_literal_language_contains(&branches[finite_index], literal)
        else {
            continue;
        };
        if !contains {
            return Some(Schema::never(
                "<merged-allOf-finite-string-literals:empty-singleton>",
            ));
        }
        return Some(Schema::assertions(
            "<merged-allOf-finite-string-literals:singleton>",
            SchemaAssertions {
                types: Some(vec![SchemaType::String]),
                enum_values: Some(vec![Value::String(literal.to_string())]),
                ..SchemaAssertions::default()
            },
        ));
    }
    None
}

pub(super) fn simplify_finite_string_allof_schema(schema: &Schema) -> Option<Schema> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    simplify_finite_string_allof_assertions(assertions)
}

fn simplify_finite_string_allof_assertions(assertions: &SchemaAssertions) -> Option<Schema> {
    if assertions.types.is_some()
        || assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }
    merge_finite_string_union_with_exact_pattern(&assertions.all_of)
}

fn finite_string_literal_language_contains(schema: &Schema, wanted: &str) -> Option<bool> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };

    if assertions.const_value.is_some() || assertions.enum_values.is_some() {
        if assertions.const_value.is_some() && assertions.enum_values.is_some() {
            return None;
        }
        let values = string_literal_values(assertions)?;
        return Some(values.into_iter().any(|value| value.as_str() == Some(wanted)));
    }

    if assertions.any_of.is_empty()
        || assertions.types.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }

    let mut found = false;
    for branch in &assertions.any_of {
        let SchemaKind::Assertions(branch_assertions) = &branch.kind else {
            return None;
        };
        if branch_assertions.string.is_some()
            || (branch_assertions.const_value.is_some()
                && branch_assertions.enum_values.is_some())
        {
            return None;
        }
        let values = string_literal_values(branch_assertions)?;
        found |= values
            .into_iter()
            .any(|value| value.as_str() == Some(wanted));
    }
    Some(found)
}

/// Exact finite string language for a pure `anyOf` whose branches are direct
/// string const/enum schemas. No sibling assertions are allowed here: this is
/// used as a set-valued operand of an `allOf` simplification, so fail closed
/// rather than trying to reason about mixed-family unions.
fn pure_any_of_string_literal_values(assertions: &SchemaAssertions) -> Option<Vec<Value>> {
    if assertions.any_of.is_empty()
        || assertions.types.is_some()
        || assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }

    let mut values = Vec::new();
    for branch in &assertions.any_of {
        let SchemaKind::Assertions(branch_assertions) = &branch.kind else {
            return None;
        };
        if branch_assertions.string.is_some() {
            return None;
        }
        let branch_values = string_literal_values(branch_assertions)?;
        values.extend(branch_values.into_iter().cloned());
    }
    Some(values)
}

fn finite_string_filter_assertions(
    assertions: &SchemaAssertions,
) -> Option<&super::ast::StringSchema> {
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::String)
    {
        return None;
    }
    assertions.string.as_ref()
}

fn intersect_schema_types(left: &[SchemaType], right: &[SchemaType]) -> Vec<SchemaType> {
    let mut result = BTreeSet::new();
    for left in left {
        for right in right {
            if left == right {
                result.insert(*left);
            } else if matches!((left, right),
                (SchemaType::Number, SchemaType::Integer) | (SchemaType::Integer, SchemaType::Number))
            {
                result.insert(SchemaType::Integer);
            }
        }
    }
    if result.contains(&SchemaType::Number) { result.remove(&SchemaType::Integer); }
    result.into_iter().collect()
}

fn explicit_all_of_type_intersection(branches: &[Schema]) -> Option<BTreeSet<SchemaType>> {
    let mut intersection: Option<BTreeSet<SchemaType>> = None;

    for branch in branches {
        let SchemaKind::Assertions(assertions) = &branch.kind else {
            continue;
        };
        let Some(types) = &assertions.types else {
            continue;
        };

        let branch_types = types.iter().cloned().collect::<BTreeSet<_>>();
        intersection = Some(match intersection {
            Some(existing) => intersect_schema_types(
                &existing.into_iter().collect::<Vec<_>>(), types,
            ).into_iter().collect(),
            None => branch_types,
        });
    }

    intersection
}

fn untyped_single_family_assertion(schema: &Schema) -> Option<SchemaType> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.types.is_some()
        || assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }

    let mut family = None;
    for candidate in [
        (assertions.object.is_some(), SchemaType::Object),
        (assertions.array.is_some(), SchemaType::Array),
        (assertions.string.is_some(), SchemaType::String),
        (assertions.number.is_some(), SchemaType::Number),
    ] {
        if !candidate.0 {
            continue;
        }
        if family.is_some() {
            return None;
        }
        family = Some(candidate.1);
    }

    family
}

fn family_overlaps_types(family: SchemaType, types: &BTreeSet<SchemaType>) -> bool {
    match family {
        SchemaType::Number => {
            types.contains(&SchemaType::Number) || types.contains(&SchemaType::Integer)
        }
        other => types.contains(&other),
    }
}

fn drop_vacuous_untyped_family_branches(branches: Vec<Schema>) -> Option<Vec<Schema>> {
    let Some(explicit_types) = explicit_all_of_type_intersection(&branches) else {
        return Some(branches);
    };
    if explicit_types.is_empty() {
        return None;
    }

    Some(
        branches
            .into_iter()
            .filter(|branch| {
                untyped_single_family_assertion(branch)
                    .is_none_or(|family| family_overlaps_types(family, &explicit_types))
            })
            .collect(),
    )
}

/// The parts of nested `allOf`s in one list, each part once.
fn flatten_pure_all_of_branches(branches: Vec<Schema>) -> Vec<Schema> {
    fn flatten(branches: &[Schema], seen: &mut SeenParts, out: &mut Vec<Schema>) {
        for branch in branches {
            if !seen.is_new(branch) {
                continue;
            }
            match &branch.kind {
                SchemaKind::Assertions(assertions)
                    if !assertions.all_of.is_empty()
                        && !assertions.has_value_assertions_without_combinators() =>
                {
                    flatten(&assertions.all_of, seen, out);
                }
                _ => out.push(branch.clone()),
            }
        }
    }
    let mut out = Vec::new();
    flatten(&branches, &mut SeenParts::default(), &mut out);
    out
}

fn is_same_part(left: &Schema, right: &Schema) -> bool {
    match (&left.kind, &right.kind) {
        (SchemaKind::Ref(left), SchemaKind::Ref(right)) => left == right,
        (SchemaKind::Assertions(left), SchemaKind::Assertions(right)) => Arc::ptr_eq(left, right),
        _ => false,
    }
}

/// The parts of an `allOf` so far. A part that comes back asks for nothing new.
#[derive(Default)]
struct SeenParts {
    nodes: BTreeSet<usize>,
    references: BTreeSet<String>,
}

impl SeenParts {
    /// Only the same reference or the very same node counts as the same part. The caller keeps
    /// the nodes alive, so an address stands for one node.
    fn is_new(&mut self, part: &Schema) -> bool {
        match &part.kind {
            SchemaKind::Any | SchemaKind::Never => true,
            SchemaKind::Ref(pointer) => self.references.insert(pointer.clone()),
            SchemaKind::Assertions(assertions) => self.nodes.insert(Arc::as_ptr(assertions) as usize),
        }
    }
}

fn collapse_pure_single_choice_branches(branches: Vec<Schema>) -> Vec<Schema> {
    branches
        .into_iter()
        .map(|branch| {
            if let Some((_, [single])) = pure_choice_branch(&branch) {
                single.clone()
            } else {
                branch
            }
        })
        .collect()
}

fn try_factor_required_property_any_of(
    assertions: &SchemaAssertions,
) -> Option<(ObjectSchema, BTreeSet<String>)> {
    if assertions.any_of.len() < 2 {
        return None;
    }

    let siblings = assertions.clone_without_combinators();
    if siblings.const_value.is_some()
        || siblings.enum_values.is_some()
        || siblings.array.is_some()
        || siblings.string.is_some()
        || siblings.number.is_some()
    {
        return None;
    }
    if let Some(types) = &siblings.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }

    let object = siblings.object.clone()?;
    if !object.pattern_properties.is_empty() || object.properties.is_empty() {
        return None;
    }

    let fixed_property_names = object
        .properties
        .iter()
        .map(|property| property.name.clone())
        .collect::<BTreeSet<_>>();
    let mut any_required_names = BTreeSet::new();
    for branch in &assertions.any_of {
        let required_name = single_required_object_branch_name(branch)?;
        if !fixed_property_names.contains(required_name) {
            return None;
        }
        if !any_required_names.insert(required_name.to_string()) {
            return None;
        }
    }

    Some((object, any_required_names))
}

fn required_property_any_of_names(schema: &Schema) -> Option<BTreeSet<String>> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if !pure_any_of_assertions(assertions) {
        return None;
    }

    let mut names = BTreeSet::new();
    for branch in &assertions.any_of {
        let required_name = single_required_object_branch_name(branch)?;
        if !names.insert(required_name.to_string()) {
            return None;
        }
    }
    Some(names)
}

fn try_factor_closed_object_variant_any_of(
    assertions: &SchemaAssertions,
) -> Option<(ObjectSchema, BTreeSet<String>, bool)> {
    if assertions.any_of.len() < 2 {
        return None;
    }

    let siblings = assertions.clone_without_combinators();
    if siblings.object.is_some()
        || siblings.const_value.is_some()
        || siblings.enum_values.is_some()
        || siblings.array.is_some()
        || siblings.string.is_some()
        || siblings.number.is_some()
    {
        return None;
    }
    if let Some(types) = &siblings.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }

    let branch_objects = assertions
        .any_of
        .iter()
        .map(closed_object_variant_branch)
        .collect::<Option<Vec<_>>>()?;

    let mut common_names = branch_objects[0]
        .properties
        .iter()
        .map(|property| property.name.clone())
        .collect::<BTreeSet<_>>();
    for object in branch_objects.iter().skip(1) {
        let names = object
            .properties
            .iter()
            .map(|property| property.name.clone())
            .collect::<BTreeSet<_>>();
        common_names = common_names
            .intersection(&names)
            .cloned()
            .collect::<BTreeSet<_>>();
    }

    for common_name in &common_names {
        let expected = property_schema_by_name(branch_objects[0], common_name)?;
        if !branch_objects.iter().skip(1).all(|object| {
            property_schema_by_name(object, common_name)
                .is_some_and(|actual| schemas_shape_equivalent(expected, actual))
        }) {
            return None;
        }
    }

    let mut merged_properties = branch_objects[0]
        .properties
        .iter()
        .filter(|property| common_names.contains(&property.name))
        .cloned()
        .collect::<Vec<_>>();
    let mut exclusive_names = BTreeSet::new();
    let mut require_one = true;
    let mut saw_variant = false;

    for object in &branch_objects {
        let variant_properties = object
            .properties
            .iter()
            .filter(|property| !common_names.contains(&property.name))
            .cloned()
            .collect::<Vec<_>>();
        if variant_properties.len() > 1 {
            return None;
        }
        if let Some(variant) = variant_properties.into_iter().next() {
            if !exclusive_names.insert(variant.name.clone()) {
                return None;
            }
            merged_properties.push(variant);
            saw_variant = true;
        } else {
            require_one = false;
        }
    }

    if !saw_variant {
        return None;
    }

    Some((
        ObjectSchema {
            properties: merged_properties,
            required: BTreeSet::new(),
            required_order: Vec::new(),
            property_dependencies: BTreeMap::new(),
            min_properties: 0,
            max_properties: None,
            pattern_properties: Vec::new(),
            property_names: None,
            additional_properties: AdditionalProperties::Deny,
        },
        exclusive_names,
        require_one,
    ))
}

fn try_factor_mutually_exclusive_property_not_any_of(
    assertions: &SchemaAssertions,
) -> Option<(ObjectSchema, BTreeSet<String>, bool)> {
    if assertions.any_of.len() != 2 {
        return None;
    }

    let siblings = assertions.clone_without_combinators();
    if siblings.const_value.is_some()
        || siblings.enum_values.is_some()
        || siblings.array.is_some()
        || siblings.string.is_some()
        || siblings.number.is_some()
        || siblings.object.is_some()
        || siblings.types.as_ref().is_some_and(|types| {
            !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
        })
    {
        return None;
    }

    let mut properties = Vec::<PropertySchema>::new();
    let mut property_names = BTreeSet::<String>::new();
    let mut forbidden_names = BTreeSet::<String>::new();

    for branch in &assertions.any_of {
        let (property, forbidden_name) = mutually_exclusive_property_not_branch(branch)?;
        if !property_names.insert(property.name.clone()) {
            return None;
        }
        forbidden_names.insert(forbidden_name);
        properties.push(property.clone());
    }

    if property_names != forbidden_names {
        return None;
    }

    Some((
        ObjectSchema {
            properties,
            required: BTreeSet::new(),
            required_order: Vec::new(),
            property_dependencies: BTreeMap::new(),
            min_properties: 0,
            max_properties: None,
            pattern_properties: Vec::new(),
            property_names: None,
            additional_properties: AdditionalProperties::AllowAny,
        },
        property_names,
        false,
    ))
}

fn mutually_exclusive_property_not_branch(schema: &Schema) -> Option<(&PropertySchema, String)> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }

    let object = assertions.object.as_ref()?;
    if object.properties.len() != 1
        || !object.required.is_empty()
        || !object.pattern_properties.is_empty()
        || !matches!(object.additional_properties, AdditionalProperties::AllowAny)
    {
        return None;
    }
    let property = &object.properties[0];
    let forbidden_name = single_required_object_not_name(assertions.not.as_ref()?)?;
    if forbidden_name == property.name {
        return None;
    }
    Some((property, forbidden_name.to_string()))
}

fn single_required_object_not_name(schema: &Schema) -> Option<&str> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }

    let object = assertions.object.as_ref()?;
    if object.required.len() != 1
        || !object.pattern_properties.is_empty()
        || !matches!(object.additional_properties, AdditionalProperties::AllowAny)
    {
        return None;
    }
    object.required.iter().next().map(String::as_str)
}

fn single_required_object_branch_name(schema: &Schema) -> Option<&str> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }

    let object = assertions.object.as_ref()?;
    if !object.properties.is_empty()
        || !object.pattern_properties.is_empty()
        || !matches!(object.additional_properties, AdditionalProperties::AllowAny)
        || object.required.len() != 1
    {
        return None;
    }

    object.required.iter().next().map(String::as_str)
}

fn closed_object_variant_branch(schema: &Schema) -> Option<&ObjectSchema> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }

    let object = assertions.object.as_ref()?;
    if !matches!(object.additional_properties, AdditionalProperties::Deny)
        || !object.required.is_empty()
        || !object.pattern_properties.is_empty()
        || object.properties.is_empty()
    {
        return None;
    }

    Some(object)
}

pub(super) fn open_object_any_of_covers_json_object(branches: &[Schema]) -> bool {
    if branches.len() < 2 {
        return false;
    }

    let Some(objects) = branches
        .iter()
        .map(object_branch)
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };

    if objects.iter().any(|object| {
        !matches!(object.additional_properties, AdditionalProperties::AllowAny)
            || !object.required.is_empty()
            || !object.property_dependencies.is_empty()
            || object.property_names.is_some()
            || object.min_properties != 0
            || object.max_properties.is_some()
            || !object.pattern_properties.is_empty()
    }) {
        return false;
    }

    let property_names = objects
        .iter()
        .flat_map(|object| object.properties.iter().map(|property| property.name.as_str()))
        .collect::<BTreeSet<_>>();

    property_names.into_iter().all(|name| {
        objects
            .iter()
            .any(|object| property_schema_by_name(object, name).is_none())
    })
}

fn object_schema_is_unconstrained_open(object: &ObjectSchema) -> bool {
    matches!(object.additional_properties, AdditionalProperties::AllowAny)
        && object.properties.is_empty()
        && object.required.is_empty()
        && object.property_dependencies.is_empty()
        && object.min_properties == 0
        && object.max_properties.is_none()
        && object.pattern_properties.is_empty()
        && object.property_names.is_none()
}

fn object_branch(schema: &Schema) -> Option<&ObjectSchema> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || assertions.not.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
    {
        return None;
    }

    assertions.object.as_ref()
}

fn property_schema_by_name<'a>(object: &'a ObjectSchema, name: &str) -> Option<&'a Schema> {
    object
        .properties
        .iter()
        .find(|property| property.name == name)
        .map(|property| &property.schema)
}

fn schema_subsumption_key(schema: &Schema) -> ImportResult<String> {
    match &schema.kind {
        SchemaKind::Ref(pointer) => normalize_local_ref(pointer).map(|pointer| format!("ref:{pointer}")),
        _ => Ok(format!("loc:{}", schema.location)),
    }
}

fn pure_any_of_assertions(assertions: &SchemaAssertions) -> bool {
    !assertions.any_of.is_empty()
        && assertions.types.is_none()
        && assertions.const_value.is_none()
        && assertions.enum_values.is_none()
        && assertions.object.is_none()
        && assertions.array.is_none()
        && assertions.string.is_none()
        && assertions.number.is_none()
        && assertions.one_of.is_empty()
        && assertions.all_of.is_empty()
        && assertions.not.is_none()
}

fn broad_string_assertions(assertions: &SchemaAssertions) -> Option<&super::ast::StringSchema> {
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }
    if !assertions
        .types
        .as_ref()
        .is_some_and(|types| types.iter().all(|schema_type| *schema_type == SchemaType::String))
    {
        return None;
    }
    assertions.string.as_ref()
}

fn string_literal_values(assertions: &SchemaAssertions) -> Option<Vec<&serde_json::Value>> {
    if assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::String)
    {
        return None;
    }
    if let Some(value) = &assertions.const_value {
        return value.is_string().then_some(vec![value]);
    }
    let values = assertions.enum_values.as_ref()?;
    values.iter().all(|value| value.is_string()).then_some(values.iter().collect())
}

fn schemas_shape_equivalent(left: &Schema, right: &Schema) -> bool {
    match (&left.kind, &right.kind) {
        (SchemaKind::Any, SchemaKind::Any) | (SchemaKind::Never, SchemaKind::Never) => true,
        (SchemaKind::Ref(left), SchemaKind::Ref(right)) => left == right,
        (SchemaKind::Assertions(left), SchemaKind::Assertions(right)) => {
            left.types == right.types
                && left.const_value == right.const_value
                && left.enum_values == right.enum_values
                && option_objects_shape_equivalent(left.object.as_ref(), right.object.as_ref())
                && option_arrays_shape_equivalent(left.array.as_ref(), right.array.as_ref())
                && option_strings_shape_equivalent(left.string.as_ref(), right.string.as_ref())
                && option_numbers_shape_equivalent(left.number.as_ref(), right.number.as_ref())
                && schema_slices_shape_equivalent(&left.any_of, &right.any_of)
                && schema_slices_shape_equivalent(&left.one_of, &right.one_of)
                && schema_slices_shape_equivalent(&left.all_of, &right.all_of)
                && option_schemas_shape_equivalent(left.not.as_ref(), right.not.as_ref())
        }
        _ => false,
    }
}

fn option_schemas_shape_equivalent(left: Option<&Schema>, right: Option<&Schema>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => schemas_shape_equivalent(left, right),
        _ => false,
    }
}

fn option_objects_shape_equivalent(left: Option<&ObjectSchema>, right: Option<&ObjectSchema>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => object_schemas_shape_equivalent(left, right),
        _ => false,
    }
}

fn object_schemas_shape_equivalent(left: &ObjectSchema, right: &ObjectSchema) -> bool {
    additional_properties_shape_equivalent(&left.additional_properties, &right.additional_properties)
        && left.required == right.required
        && left.property_dependencies == right.property_dependencies
        && left.min_properties == right.min_properties
        && left.max_properties == right.max_properties
        && left.pattern_properties.len() == right.pattern_properties.len()
        && left
            .pattern_properties
            .iter()
            .zip(&right.pattern_properties)
            .all(|(left, right)| {
                left.pattern == right.pattern && schemas_shape_equivalent(&left.schema, &right.schema)
            })
        && left.properties.len() == right.properties.len()
        && left
            .properties
            .iter()
            .zip(&right.properties)
            .all(|(left, right)| {
                left.name == right.name && schemas_shape_equivalent(&left.schema, &right.schema)
            })
}

fn is_singleton_string_discriminator_object_candidate(object: &ObjectSchema) -> bool {
    object.pattern_properties.is_empty()
        && object.property_dependencies.is_empty()
        && object.property_names.is_none()
        && object.min_properties == 0
        && object.max_properties.is_none()
        && object.required.iter().all(|name| object.properties.iter().any(|property| property.name == *name))
}

fn singleton_string_discriminator_object_metadata_matches(
    left: &ObjectSchema,
    right: &ObjectSchema,
) -> bool {
    additional_properties_shape_equivalent(&left.additional_properties, &right.additional_properties)
        && left.required == right.required
        && left.property_dependencies == right.property_dependencies
        && left.min_properties == right.min_properties
        && left.max_properties == right.max_properties
        && left.pattern_properties.is_empty()
        && right.pattern_properties.is_empty()
        && left.property_names.is_none()
        && right.property_names.is_none()
        && left.properties.len() == right.properties.len()
        && left
            .properties
            .iter()
            .zip(&right.properties)
            .all(|(left, right)| left.name == right.name)
}

fn merge_singleton_string_discriminator_objects(
    objects: &[ObjectSchema],
    required_path: bool,
) -> Option<(ObjectSchema, usize)> {
    let first = objects.first()?;
    if !is_singleton_string_discriminator_object_candidate(first)
        || objects.iter().skip(1).any(|object| {
            !is_singleton_string_discriminator_object_candidate(object)
                || !singleton_string_discriminator_object_metadata_matches(first, object)
        })
    {
        return None;
    }

    let mut merged = (*first).clone();
    merged.properties.clear();
    let mut discriminator_count = 0usize;

    for property_idx in 0..first.properties.len() {
        let property_name = first.properties[property_idx].name.clone();
        let property_schemas = objects
            .iter()
            .map(|object| &object.properties[property_idx].schema)
            .collect::<Vec<_>>();
        let (merged_schema, property_discriminator_count) =
            merge_singleton_string_discriminator_schemas(
                &property_schemas,
                required_path && first.required.contains(&property_name),
            )?;
        discriminator_count += property_discriminator_count;
        if discriminator_count > 1 {
            return None;
        }
        merged.properties.push(PropertySchema {
            name: property_name,
            schema: merged_schema,
        });
    }

    Some((merged, discriminator_count))
}

fn try_merge_required_singleton_property_one_of_objects(branches: &[Schema]) -> Option<ObjectSchema> {
    let objects = branches
        .iter()
        .map(plain_object_schema)
        .collect::<Option<Vec<_>>>()?;
    let first = objects.first()?;
    if !is_singleton_string_discriminator_object_candidate(first)
        || objects.iter().skip(1).any(|object| {
            !is_singleton_string_discriminator_object_candidate(object)
                || !singleton_string_discriminator_object_metadata_matches(first, object)
        })
    {
        return None;
    }

    let mut merged = (*first).clone();
    let mut discriminator_idx = None;
    let mut discriminator_literals = Vec::new();
    for property_idx in 0..first.properties.len() {
        let property_name = &first.properties[property_idx].name;
        let property_schemas = objects
            .iter()
            .map(|object| &object.properties[property_idx].schema)
            .collect::<Vec<_>>();
        if first.required.contains(property_name)
            && let Some(literals) = property_schemas
                .iter()
                .map(|schema| extract_unconstrained_singleton_string_literal(schema))
                .collect::<Option<Vec<_>>>()
                && singleton_string_literals_are_distinct(&literals) {
                    if discriminator_idx.replace(property_idx).is_some() {
                        return None;
                    }
                    discriminator_literals = literals;
                    continue;
                }
        let first_schema = property_schemas.first()?;
        if !property_schemas
            .iter()
            .skip(1)
            .all(|schema| schemas_shape_equivalent(first_schema, schema))
        {
            return None;
        }
    }

    let discriminator_idx = discriminator_idx?;
    let discriminator_property = &mut merged.properties[discriminator_idx];
    discriminator_property.schema = Schema::assertions(
        discriminator_property.schema.location.clone(),
        SchemaAssertions {
            types: Some(vec![SchemaType::String]),
            enum_values: Some(discriminator_literals.into_iter().map(Value::String).collect()),
            ..SchemaAssertions::default()
        },
    );
    Some(merged)
}

fn required_singleton_string_discriminator_property(object: &ObjectSchema) -> Option<(String, String)> {
    if !is_singleton_string_discriminator_object_candidate(object) {
        return None;
    }

    let mut discriminator = None;
    for property in &object.properties {
        if !object.required.contains(&property.name) {
            continue;
        }
        let Some(literal) = extract_unconstrained_singleton_string_literal(&property.schema) else {
            continue;
        };
        if discriminator
            .replace((property.name.clone(), literal))
            .is_some()
        {
            return None;
        }
    }
    discriminator
}

fn extract_unconstrained_singleton_string_literal(schema: &Schema) -> Option<String> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || assertions.not.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::String)
    {
        return None;
    }
    if let Some(Value::String(value)) = &assertions.const_value {
        return Some(value.clone());
    }
    match assertions.enum_values.as_deref() {
        Some([Value::String(value)]) => Some(value.clone()),
        _ => None,
    }
}

fn merge_singleton_string_discriminator_schemas(
    schemas: &[&Schema],
    required_path: bool,
) -> Option<(Schema, usize)> {
    let first = schemas.first()?;
    if schemas
        .iter()
        .skip(1)
        .all(|schema| schemas_shape_equivalent(first, schema))
    {
        return Some(((*first).clone(), 0));
    }

    if required_path {
        let literals = schemas
            .iter()
            .map(|schema| extract_singleton_string_literal(schema))
            .collect::<Option<Vec<_>>>();
        if let Some(literals) = literals
            && singleton_string_literals_are_distinct(&literals)
        {
            return Some((
                Schema::assertions(
                    first.location.clone(),
                    SchemaAssertions {
                        types: Some(vec![SchemaType::String]),
                        enum_values: Some(literals.into_iter().map(Value::String).collect()),
                        ..SchemaAssertions::default()
                    },
                ),
                1,
            ));
        }
    }

    let child_objects = schemas
        .iter()
        .map(|schema| singleton_string_discriminator_child_object(schema))
        .collect::<Option<Vec<_>>>();
    let child_objects = child_objects?;
    let (merged_object, discriminator_count) =
        merge_singleton_string_discriminator_objects(&child_objects, required_path)?;
    Some((
        Schema::assertions(
            first.location.clone(),
            SchemaAssertions {
                types: Some(vec![SchemaType::Object]),
                object: Some(merged_object),
                ..SchemaAssertions::default()
            },
        ),
        discriminator_count,
    ))
}

fn extract_singleton_string_literal(schema: &Schema) -> Option<String> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if !assertions.all_of.is_empty() {
        let mut literal = None;
        for branch in &assertions.all_of {
            if let Some(branch_literal) = extract_singleton_string_literal(branch) {
                match &literal {
                    Some(existing) if existing != &branch_literal => return None,
                    Some(_) => {}
                    None => literal = Some(branch_literal),
                }
                continue;
            }
            if !is_vacuous_string_schema(branch) {
                return None;
            }
        }
        return literal;
    }
    if assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.number.is_some()
        || assertions.not.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::String)
    {
        return None;
    }
    if !option_strings_shape_equivalent(
        assertions.string.as_ref(),
        Some(&super::ast::StringSchema::default()),
    ) {
        return None;
    }
    if let Some(Value::String(value)) = &assertions.const_value {
        return Some(value.clone());
    }
    match assertions.enum_values.as_deref() {
        Some([Value::String(value)]) => Some(value.clone()),
        _ => None,
    }
}

fn singleton_string_literals_are_distinct(literals: &[String]) -> bool {
    let mut seen = BTreeSet::new();
    literals.iter().all(|literal| seen.insert(literal.clone()))
}

fn singleton_string_discriminator_child_object(schema: &Schema) -> Option<ObjectSchema> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if !assertions.all_of.is_empty() {
        if assertions.const_value.is_some()
            || assertions.enum_values.is_some()
            || assertions.array.is_some()
            || assertions.string.is_some()
            || assertions.number.is_some()
            || assertions.not.is_some()
            || !assertions.any_of.is_empty()
            || !assertions.one_of.is_empty()
            || assertions.object.is_some()
        {
            return None;
        }
        let object = try_merge_all_of_objects(&assertions.all_of)?;
        return is_singleton_string_discriminator_object_candidate(&object).then_some(object);
    }
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || assertions.not.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
    {
        return None;
    }
    let object = assertions.object.as_ref()?;
    is_singleton_string_discriminator_object_candidate(object).then(|| object.clone())
}

fn additional_properties_shape_equivalent(
    left: &AdditionalProperties,
    right: &AdditionalProperties,
) -> bool {
    match (left, right) {
        (AdditionalProperties::AllowAny, AdditionalProperties::AllowAny)
        | (AdditionalProperties::Deny, AdditionalProperties::Deny) => true,
        (AdditionalProperties::Schema(left), AdditionalProperties::Schema(right)) => {
            schemas_shape_equivalent(left, right)
        }
        _ => false,
    }
}

fn option_arrays_shape_equivalent(
    left: Option<&super::ast::ArraySchema>,
    right: Option<&super::ast::ArraySchema>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.min_items == right.min_items
                && left.max_items == right.max_items
                && schemas_shape_equivalent(&left.items, &right.items)
                && schema_slices_shape_equivalent(&left.prefix_items, &right.prefix_items)
        }
        _ => false,
    }
}

fn option_strings_shape_equivalent(
    left: Option<&super::ast::StringSchema>,
    right: Option<&super::ast::StringSchema>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.min_length == right.min_length
                && left.max_length == right.max_length
                && left.pattern == right.pattern
                && left.format == right.format
        }
        _ => false,
    }
}

fn option_numbers_shape_equivalent(
    left: Option<&super::ast::NumberSchema>,
    right: Option<&super::ast::NumberSchema>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.integer == right.integer
                && left.minimum == right.minimum
                && left.maximum == right.maximum
                && left.exclusive_minimum == right.exclusive_minimum
                && left.exclusive_maximum == right.exclusive_maximum
                && left.multiple_of == right.multiple_of
        }
        _ => false,
    }
}

fn schema_slices_shape_equivalent(left: &[Schema], right: &[Schema]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| schemas_shape_equivalent(left, right))
}

fn sibling_assertion_schema(assertions: &SchemaAssertions) -> Option<Schema> {
    let siblings = assertions.clone_without_combinators();
    if siblings.is_empty() {
        None
    } else {
        Some(Schema::assertions("<combinator-siblings>", siblings))
    }
}

fn branch_with_siblings(branch: Schema, siblings: Option<Schema>) -> Schema {
    let Some(siblings) = siblings else {
        return branch;
    };
    if is_vacuous_object_schema(&siblings)
        && let Some(branch) = push_object_only_type_into_branch(&branch)
    {
        return branch;
    }
    all_of_schema(siblings, branch)
}

fn push_object_only_type_into_branch(branch: &Schema) -> Option<Schema> {
    let SchemaKind::Assertions(assertions) = &branch.kind else {
        return None;
    };
    if assertions.const_value.is_some() || assertions.enum_values.is_some() {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
    {
        return None;
    }
    if assertions.object.is_none()
        && assertions.all_of.is_empty()
        && assertions.any_of.is_empty()
        && assertions.one_of.is_empty()
    {
        return None;
    }

    let mut updated = assertions.as_ref().clone();
    updated.types = Some(vec![SchemaType::Object]);
    Some(Schema::assertions(branch.location.clone(), updated))
}

fn schema_contains_ref(schema: &Schema) -> bool {
    match &schema.kind {
        SchemaKind::Ref(_) => true,
        SchemaKind::Assertions(assertions) => {
            assertions.all_of.iter().any(schema_contains_ref)
                || assertions.any_of.iter().any(schema_contains_ref)
                || assertions.one_of.iter().any(schema_contains_ref)
                || assertions.not.as_ref().is_some_and(schema_contains_ref)
        }
        _ => false,
    }
}

fn schema_has_explicit_object_only_type(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    assertions
        .types
        .as_ref()
        .is_some_and(|types| types.iter().all(|schema_type| *schema_type == SchemaType::Object))
}

fn schema_has_explicit_non_object_only_type(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    assertions.types.as_ref().is_some_and(|types| {
        !types.is_empty() && types.iter().all(|schema_type| *schema_type != SchemaType::Object)
    })
}

fn primitive_inline_branch_type(schema: &Schema) -> Option<SchemaType> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };

    if assertions.object.is_some()
        || assertions.array.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }

    match assertions.types.as_deref() {
        Some([schema_type @ SchemaType::String])
        | Some([schema_type @ SchemaType::Number])
        | Some([schema_type @ SchemaType::Integer])
        | Some([schema_type @ SchemaType::Boolean]) => Some(*schema_type),
        _ => assertions.const_value.as_ref().and_then(value_primitive_type),
    }
}

fn value_primitive_type(value: &Value) -> Option<SchemaType> {
    if value.is_string() {
        Some(SchemaType::String)
    } else if value.as_number().is_some_and(json_number_is_integer) {
        Some(SchemaType::Integer)
    } else if value.is_number() {
        Some(SchemaType::Number)
    } else if value.is_boolean() {
        Some(SchemaType::Boolean)
    } else {
        None
    }
}

fn value_has_primitive_type(value: &Value, schema_type: SchemaType) -> bool {
    match schema_type {
        SchemaType::String => value.is_string(),
        SchemaType::Boolean => value.is_boolean(),
        SchemaType::Integer => value.as_number().is_some_and(json_number_is_integer),
        SchemaType::Number => value.is_number(),
        SchemaType::Null | SchemaType::Object | SchemaType::Array => false,
    }
}

fn types_may_include_primitive(types: &[SchemaType], primitive_type: SchemaType) -> bool {
    types.iter().any(|schema_type| {
        *schema_type == primitive_type
            || matches!((*schema_type, primitive_type), (SchemaType::Number, SchemaType::Integer))
    })
}

enum InlineBranchFamily {
    Primitive(SchemaType),
    Array,
    Object,
    Null,
}

fn supported_inline_branch_family(schema: &Schema) -> Option<InlineBranchFamily> {
    if let Some(schema_type) = primitive_inline_branch_type(schema) {
        return Some(InlineBranchFamily::Primitive(schema_type));
    }
    if schema_has_explicit_object_only_type(schema) {
        return Some(InlineBranchFamily::Object);
    }
    if schema_has_explicit_array_only_type(schema) {
        return Some(InlineBranchFamily::Array);
    }
    if schema_has_explicit_null_only_type(schema) {
        return Some(InlineBranchFamily::Null);
    }
    None
}

fn schema_has_explicit_array_only_type(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    assertions
        .types
        .as_ref()
        .is_some_and(|types| types.iter().all(|schema_type| *schema_type == SchemaType::Array))
}

fn schema_has_explicit_null_only_type(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    assertions
        .types
        .as_ref()
        .is_some_and(|types| types.iter().all(|schema_type| *schema_type == SchemaType::Null))
}

fn primitive_branch_types_overlap(left: SchemaType, right: SchemaType) -> bool {
    left == right
        || matches!((left, right), (SchemaType::Number, SchemaType::Integer))
        || matches!((left, right), (SchemaType::Integer, SchemaType::Number))
}

// The object merger unions property declarations. A closed operand, however,
// forbids names declared only by another operand; preserving that intersection
// requires more than combining the additionalProperties flags.
pub(super) fn validate_object_all_of_merge_bounds(branches: &[Schema]) -> ImportResult<()> {
    let objects = branches.iter().filter_map(|schema| {
        let SchemaKind::Assertions(assertions) = &schema.kind else { return None; };
        assertions.object.as_ref().map(|object| (schema, object))
    }).collect::<Vec<_>>();
    for (index, (left_schema, left)) in objects.iter().enumerate() {
        for (right_schema, right) in objects.iter().skip(index + 1) {
            if !option_schemas_shape_equivalent(left.property_names.as_ref(), right.property_names.as_ref()) {
                return Err(SchemaImportError::at(
                    &right_schema.location,
                    "unsupported allOf: merging distinct propertyNames constraints is unsupported",
                ));
            }
            for (closed_schema, closed, other) in [(*left_schema, *left, *right), (*right_schema, *right, *left)] {
                if !matches!(closed.additional_properties, AdditionalProperties::AllowAny)
                    && (!closed.pattern_properties.is_empty()
                        || !other.pattern_properties.is_empty()
                        || other.properties.iter().any(|property| {
                            !closed.properties.iter().any(|allowed| allowed.name == property.name)
                        }))
                {
                    return Err(SchemaImportError::at(
                        &closed_schema.location,
                        "unsupported allOf: exact merging of additionalProperties with differing property sets is unsupported",
                    ));
                }
            }
        }
    }
    Ok(())
}

pub fn try_merge_all_of_objects(branches: &[Schema]) -> Option<ObjectSchema> {
    if validate_object_all_of_merge_bounds(branches).is_err() { return None; }
    let mut objects = branches.iter().map(plain_object_schema).collect::<Option<Vec<_>>>()?;
    let mut merged = objects.remove(0).clone();
    for object in objects {
        merged = merge_two_objects(&merged, object);
    }
    Some(merged)
}

fn plain_object_schema(schema: &Schema) -> Option<&ObjectSchema> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || assertions.not.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
            return None;
        }
    assertions.object.as_ref()
}

#[derive(Clone, Copy)]
enum ChoiceKind {
    AnyOf,
    OneOf,
}

fn pure_choice_branch(schema: &Schema) -> Option<(ChoiceKind, &[Schema])> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions
        .types
        .as_ref()
        .is_some_and(|types| !types.iter().all(|schema_type| *schema_type == SchemaType::Object))
        || assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.all_of.is_empty()
    {
        return None;
    }

    match (assertions.any_of.is_empty(), assertions.one_of.is_empty()) {
        (false, true) => Some((ChoiceKind::AnyOf, &assertions.any_of)),
        (true, false) => Some((ChoiceKind::OneOf, &assertions.one_of)),
        _ => None,
    }
}

fn object_branch_with_single_choice(schema: &Schema) -> Option<(ChoiceKind, Schema, &[Schema])> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
    {
        return None;
    }
    let object = assertions.object.clone()?;
    if !object.pattern_properties.is_empty()
        || !object.property_dependencies.is_empty()
        || object.property_names.is_some()
    {
        return None;
    }
    let kind_and_alternatives = match (assertions.any_of.is_empty(), assertions.one_of.is_empty()) {
        (false, true) => (ChoiceKind::AnyOf, assertions.any_of.as_slice()),
        (true, false) => (ChoiceKind::OneOf, assertions.one_of.as_slice()),
        _ => return None,
    };
    let sibling = Schema::assertions(
        "<nested-object-choice-sibling>",
        SchemaAssertions {
            types: assertions.types.clone(),
            object: Some(object),
            ..SchemaAssertions::default()
        },
    );
    Some((kind_and_alternatives.0, sibling, kind_and_alternatives.1))
}

impl<'a> Lowerer<'a> {
    fn distribute_all_of_over_nested_object_choice(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<(ChoiceKind, Vec<Schema>)>> {
        let mut choice_branch = None;
        for branch in branches {
            if let Some((kind, object_sibling, alternatives)) = object_branch_with_single_choice(branch)
            {
                if choice_branch.is_some() {
                    return Ok(None);
                }
                choice_branch = Some((kind, object_sibling, alternatives.to_vec()));
            } else if !self.schema_is_object_like_resolved(branch)? {
                return Ok(None);
            }
        }

        let Some((kind, object_sibling, alternatives)) = choice_branch else {
            return Ok(None);
        };
        let mut object_siblings = Vec::new();
        for branch in branches
            .iter()
            .filter(|branch| object_branch_with_single_choice(branch).is_none())
        {
            let Some(sibling) = self.object_like_distribution_schema(branch)? else {
                return Ok(None);
            };
            object_siblings.push(sibling);
        }

        let mut distributed = Vec::with_capacity(alternatives.len());
        for alternative in alternatives {
            let Some(alternative) = self.object_like_distribution_schema(&alternative)? else {
                return Ok(None);
            };
            let mut all_of = Vec::with_capacity(object_siblings.len() + 2);
            all_of.extend(object_siblings.iter().cloned());
            all_of.push(object_sibling.clone());
            all_of.push(alternative);
            if !object_like_all_of_properties_are_compatible(&all_of)
                || merge_all_of_object_like_schema(&all_of).is_none()
            {
                return Ok(None);
            }
            distributed.push(Schema::assertions(
                "<distributed-allOf-nested-object-choice>",
                SchemaAssertions {
                    all_of,
                    ..SchemaAssertions::default()
                },
            ));
        }

        Ok(Some((kind, distributed)))
    }

    fn distribute_all_of_over_single_object_choice(
        &self,
        branches: &[Schema],
    ) -> ImportResult<Option<(ChoiceKind, Vec<Schema>)>> {
        let mut choice_branch = None;
        for (branch_idx, branch) in branches.iter().enumerate() {
            if let Some((kind, alternatives)) = pure_choice_branch(branch) {
                if choice_branch.is_some() {
                    return Ok(None);
                }
                let mut distributed_alternatives = Vec::with_capacity(alternatives.len());
                for alternative in alternatives {
                    let Some(distributed) = self.object_like_distribution_schema(alternative)? else {
                        return Ok(None);
                    };
                    distributed_alternatives.push(distributed);
                }
                choice_branch = Some((branch_idx, kind, distributed_alternatives));
            } else if !self.schema_is_object_like_resolved(branch)? {
                return Ok(None);
            }
        }

        let Some((choice_branch_idx, kind, alternatives)) = choice_branch else {
            return Ok(None);
        };

        Ok(Some((
            kind,
            alternatives
                .into_iter()
                .map(|alternative| {
                    // Distribution substitutes the selected alternative at the
                    // choice's original position.  Object property order is
                    // observable in llguidance-compatible lowering, so moving
                    // the choice after all siblings can incorrectly place its
                    // properties after properties from later allOf conjuncts.
                    let mut all_of = Vec::with_capacity(branches.len());
                    for (branch_idx, branch) in branches.iter().enumerate() {
                        if branch_idx == choice_branch_idx {
                            all_of.push(alternative.clone());
                        } else {
                            all_of.push(branch.clone());
                        }
                    }
                    Schema::assertions(
                        "<distributed-allOf-anyOf>",
                        SchemaAssertions { all_of, ..SchemaAssertions::default() },
                    )
                })
                .collect(),
        )))
    }

    fn object_like_distribution_schema(&self, schema: &Schema) -> ImportResult<Option<Schema>> {
        self.object_like_distribution_schema_inner(schema, 0)
    }

    fn object_like_distribution_schema_inner(
        &self,
        schema: &Schema,
        ref_depth: usize,
    ) -> ImportResult<Option<Schema>> {
        if object_like_schema(schema).is_some() {
            return Ok(Some(schema.clone()));
        }
        let SchemaKind::Ref(pointer) = &schema.kind else {
            return Ok(None);
        };
        if ref_depth >= 4 {
            return Ok(None);
        }
        self.object_like_distribution_schema_inner(self.resolve_ref_target(pointer)?, ref_depth + 1)
    }

    fn schema_is_object_like_resolved(&self, schema: &Schema) -> ImportResult<bool> {
        self.schema_is_object_like_resolved_inner(schema, 0)
    }

    fn schema_is_object_like_resolved_inner(
        &self,
        schema: &Schema,
        ref_depth: usize,
    ) -> ImportResult<bool> {
        if object_like_schema(schema).is_some() {
            return Ok(true);
        }
        let SchemaKind::Ref(pointer) = &schema.kind else {
            return Ok(false);
        };
        if ref_depth >= 4 {
            return Ok(false);
        }
        self.schema_is_object_like_resolved_inner(self.resolve_ref_target(pointer)?, ref_depth + 1)
    }
}

fn merge_all_of_object_like_schema(branches: &[Schema]) -> Option<Schema> {
    if validate_object_all_of_merge_bounds(branches).is_err() { return None; }
    let mut objects = Vec::new();
    let has_explicit_object_only_type = branches.iter().any(schema_has_explicit_object_only_type);

    for branch in branches {
        let object_like = object_like_schema(branch)?;
        let SchemaKind::Assertions(assertions) = object_like.kind else {
            return None;
        };
        if assertions.const_value.is_some()
            || assertions.enum_values.is_some()
            || assertions.array.is_some()
            || assertions.string.is_some()
            || assertions.number.is_some()
            || !assertions.any_of.is_empty()
            || !assertions.one_of.is_empty()
            || !assertions.all_of.is_empty()
            || assertions.not.is_some()
        {
            return None;
        }
        if let Some(types) = &assertions.types
            && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
        {
            return None;
        }
        objects.extend(Arc::unwrap_or_clone(assertions).object);
    }

    for i in 0..objects.len() {
        for j in (i + 1)..objects.len() {
            if closed_object_required_conflict(&objects[i], &objects[j]) {
                return Some(Schema::never("<merged-allOf-object-like:closed-required-conflict>"));
            }
        }
    }

    if objects.is_empty() {
        return has_explicit_object_only_type.then(|| {
            Schema::assertions(
                "<merged-allOf-object-like>",
                SchemaAssertions {
                    types: Some(vec![SchemaType::Object]),
                    ..SchemaAssertions::default()
                },
            )
        });
    }

    let mut merged = objects.remove(0);
    for object in objects {
        merged = merge_two_objects(&merged, &object);
    }

    Some(Schema::assertions(
        "<merged-allOf-object-like>",
        SchemaAssertions {
            types: has_explicit_object_only_type.then_some(vec![SchemaType::Object]),
            object: Some(merged),
            ..SchemaAssertions::default()
        },
    ))
}

fn object_like_all_of_properties_are_compatible(branches: &[Schema]) -> bool {
    let mut properties: BTreeMap<String, Schema> = BTreeMap::new();
    let mut additional_properties = None;

    for branch in branches {
        let Some(object_like) = object_like_schema(branch) else {
            return false;
        };
        let SchemaKind::Assertions(assertions) = &object_like.kind else {
            return false;
        };
        let Some(object) = &assertions.object else {
            continue;
        };
        if !object.pattern_properties.is_empty()
            || !object.property_dependencies.is_empty()
            || object.property_names.is_some()
        {
            return false;
        }
        if let Some(existing) = &additional_properties {
            if !additional_properties_shape_equivalent(existing, &object.additional_properties) {
                return false;
            }
        } else {
            additional_properties = Some(object.additional_properties.clone());
        }
        for property in &object.properties {
            if let Some(existing) = properties.get(&property.name) {
                if !schemas_shape_equivalent(existing, &property.schema) {
                    return false;
                }
            } else {
                properties.insert(property.name.clone(), property.schema.clone());
            }
        }
    }

    true
}

fn object_choice_branches_have_singleton_discriminator(branches: &[Schema]) -> bool {
    let mut discriminator_name = None;
    let mut discriminator_literals = Vec::with_capacity(branches.len());

    for branch in branches {
        let Some(object) = choice_branch_singleton_discriminator_object(branch) else {
            return false;
        };
        let Some((name, literal)) = required_singleton_string_discriminator_property(&object) else {
            return false;
        };
        if let Some(expected) = &discriminator_name {
            if expected != &name {
                return false;
            }
        } else {
            discriminator_name = Some(name);
        }
        discriminator_literals.push(literal);
    }

    discriminator_name.is_some() && singleton_string_literals_are_distinct(&discriminator_literals)
}

fn choice_branch_singleton_discriminator_object(branch: &Schema) -> Option<ObjectSchema> {
    if let Some(object) = plain_object_schema(branch) {
        return Some(object.clone());
    }

    let SchemaKind::Assertions(assertions) = &branch.kind else {
        return None;
    };
    if assertions.has_value_assertions_without_combinators() {
        return None;
    }
    let merged = merge_all_of_object_like_schema(&assertions.all_of)?;
    plain_object_schema(&merged).cloned()
}

fn object_like_schema(schema: &Schema) -> Option<Schema> {
    if let Some(object) = plain_object_schema(schema) {
        return Some(Schema::assertions(
            schema.location.clone(),
            SchemaAssertions {
                types: schema_has_explicit_object_only_type(schema).then_some(vec![SchemaType::Object]),
                object: Some(object.clone()),
                ..SchemaAssertions::default()
            },
        ));
    }
    if is_vacuous_object_schema(schema) {
        return Some(Schema::assertions(
            schema.location.clone(),
            SchemaAssertions {
                types: Some(vec![SchemaType::Object]),
                ..SchemaAssertions::default()
            },
        ));
    }

    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.array.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || assertions.all_of.is_empty()
    {
        return None;
    }
    if let Some(types) = &assertions.types
        && !types.iter().all(|schema_type| *schema_type == SchemaType::Object)
    {
        return None;
    }

    merge_all_of_object_like_schema(&assertions.all_of)
}

fn merge_all_of_array_like_schema(branches: &[Schema]) -> Option<Schema> {
    let mut merged = None;
    let mut pending_bounds = None;
    let mut saw_array_shape = false;

    for branch in branches {
        let (array, constrains_to_array) = plain_array_schema(branch)?;
        if array_is_bounds_only(array) {
            if let Some(existing) = &mut pending_bounds {
                merge_array_bounds(existing, array);
            } else {
                pending_bounds = Some(array.clone());
            }
            continue;
        }

        if !constrains_to_array || saw_array_shape {
            return None;
        }
        merged = Some(array.clone());
        saw_array_shape = true;
    }

    if let (Some(array), Some(bounds)) = (&mut merged, &pending_bounds) {
        merge_array_bounds(array, bounds);
    }

    saw_array_shape.then(|| {
        Schema::assertions(
            "<merged-allOf-array-like>",
            SchemaAssertions {
                types: Some(vec![SchemaType::Array]),
                array: merged,
                ..SchemaAssertions::default()
            },
        )
    })
}

fn plain_array_schema(schema: &Schema) -> Option<(&ArraySchema, bool)> {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return None;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || assertions.object.is_some()
        || assertions.string.is_some()
        || assertions.number.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return None;
    }
    let constrains_to_array = match &assertions.types {
        Some(types) if types.iter().all(|schema_type| *schema_type == SchemaType::Array) => true,
        Some(_) => return None,
        None => false,
    };
    Some((assertions.array.as_ref()?, constrains_to_array))
}

fn array_is_bounds_only(array: &ArraySchema) -> bool {
    schemas_shape_equivalent(&array.items, &Schema::any("<implicit-array-items>"))
        && array.prefix_items.is_empty()
}

fn merge_array_bounds(left: &mut ArraySchema, right: &ArraySchema) {
    left.min_items = left.min_items.max(right.min_items);
    left.max_items = match (left.max_items, right.max_items) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(max), None) | (None, Some(max)) => Some(max),
        (None, None) => None,
    };
}


pub 
fn closed_object_required_conflict(left: &ObjectSchema, right: &ObjectSchema) -> bool {
    let Some(left_allowed) = closed_object_allowed_properties(left) else {
        return false;
    };
    let Some(right_allowed) = closed_object_allowed_properties(right) else {
        return false;
    };
    left.required.iter().any(|name| !right_allowed.contains(name))
        || right.required.iter().any(|name| !left_allowed.contains(name))
}

fn closed_object_allowed_properties(object: &ObjectSchema) -> Option<BTreeSet<String>> {
    if !matches!(object.additional_properties, AdditionalProperties::Deny)
        || !object.pattern_properties.is_empty()
        || object.property_names.is_some()
    {
        return None;
    }
    Some(object.properties.iter().map(|property| property.name.clone()).collect())
}

pub fn merge_two_objects(left: &ObjectSchema, right: &ObjectSchema) -> ObjectSchema {
    let mut merged = left.clone();
    merged.min_properties = merged.min_properties.max(right.min_properties);
    merged.max_properties = match (merged.max_properties, right.max_properties) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(max), None) | (None, Some(max)) => Some(max),
        (None, None) => None,
    };

    for required in &right.required_order {
        if !merged.required_order.contains(required) {
            merged.required_order.push(required.clone());
        }
        merged.required.insert(required.clone());
    }
    for required in &right.required {
        if !merged.required_order.contains(required) {
            merged.required_order.push(required.clone());
        }
        merged.required.insert(required.clone());
    }
    for (trigger, dependents) in &right.property_dependencies {
        merged
            .property_dependencies
            .entry(trigger.clone())
            .or_default()
            .extend(dependents.iter().cloned());
    }

    for property in &right.properties {
        if let Some(existing) = merged.properties.iter_mut().find(|candidate| candidate.name == property.name) {
            // `merged` already owns the left schema. Move it into the combined
            // property instead of cloning it, which matters when the shared
            // base property is itself a large finite union.
            let left_schema = std::mem::replace(
                &mut existing.schema,
                Schema::any("<merge-property-placeholder>"),
            );
            existing.schema = merge_property_schemas(left_schema, property.schema.clone());
        } else {
            merged.properties.push(property.clone());
        }
    }

    merged.pattern_properties.extend(right.pattern_properties.clone());
    let additional_properties = merge_additional_properties(
        &merged.additional_properties,
        &right.additional_properties,
    );
    merged.additional_properties = additional_properties;
    merged
}

fn merge_property_schemas(left: Schema, right: Schema) -> Schema {
    if is_same_part(&left, &right) {
        // Two parents have it from the same ancestor.
        left
    } else if is_vacuous_json_value_schema(&left) || is_vacuous_object_schema(&left) {
        right
    } else if is_vacuous_json_value_schema(&right) || is_vacuous_object_schema(&right) {
        left
    } else {
        all_of_schema(left, right)
    }
}

fn is_vacuous_json_value_schema(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return matches!(schema.kind, SchemaKind::Any);
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return false;
    }
    if !option_objects_shape_equivalent(assertions.object.as_ref(), Some(&ObjectSchema::default()))
        || !option_arrays_shape_equivalent(assertions.array.as_ref(), Some(&super::ast::ArraySchema::default()))
        || !option_strings_shape_equivalent(assertions.string.as_ref(), Some(&super::ast::StringSchema::default()))
        || !option_numbers_shape_equivalent(assertions.number.as_ref(), Some(&super::ast::NumberSchema::default()))
    {
        return false;
    }
    let Some(types) = &assertions.types else {
        return true;
    };
    types.contains(&SchemaType::Null)
        && types.contains(&SchemaType::Boolean)
        && types.contains(&SchemaType::Object)
        && types.contains(&SchemaType::Array)
        && types.contains(&SchemaType::String)
        && types.contains(&SchemaType::Number)
}

fn is_vacuous_object_schema(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
    {
        return false;
    }
    let Some(types) = &assertions.types else {
        return false;
    };
    if !types.iter().all(|schema_type| *schema_type == SchemaType::Object) {
        return false;
    }
    (assertions.object.is_none()
        || option_objects_shape_equivalent(assertions.object.as_ref(), Some(&ObjectSchema::default())))
        && assertions.array.is_none()
        && assertions.string.is_none()
        && assertions.number.is_none()
}

fn drop_vacuous_string_branches(branches: Vec<Schema>) -> Vec<Schema> {
    let has_non_vacuous_string_branch = branches
        .iter()
        .any(|branch| !is_vacuous_string_schema(branch) && schema_has_string_family(branch));
    if !has_non_vacuous_string_branch {
        return branches;
    }
    branches
        .into_iter()
        .filter(|branch| !is_vacuous_string_schema(branch))
        .collect()
}

fn is_vacuous_string_schema(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    if assertions.const_value.is_some()
        || assertions.enum_values.is_some()
        || !assertions.any_of.is_empty()
        || !assertions.one_of.is_empty()
        || !assertions.all_of.is_empty()
        || assertions.not.is_some()
    {
        return false;
    }
    let Some(types) = &assertions.types else {
        return false;
    };
    if !types.iter().all(|schema_type| *schema_type == SchemaType::String) {
        return false;
    }
    assertions.object.is_none()
        && assertions.array.is_none()
        && (assertions.string.is_none()
            || option_strings_shape_equivalent(
                assertions.string.as_ref(),
                Some(&super::ast::StringSchema::default()),
            ))
        && assertions.number.is_none()
}

fn schema_has_string_family(schema: &Schema) -> bool {
    let SchemaKind::Assertions(assertions) = &schema.kind else {
        return false;
    };
    assertions.string.is_some()
        || assertions
            .types
            .as_ref()
            .is_some_and(|types| types.contains(&SchemaType::String))
}

fn merge_additional_properties(
    left: &AdditionalProperties,
    right: &AdditionalProperties,
) -> AdditionalProperties {
    match (left, right) {
        (AdditionalProperties::Deny, _) | (_, AdditionalProperties::Deny) => AdditionalProperties::Deny,
        (AdditionalProperties::AllowAny, AdditionalProperties::AllowAny) => AdditionalProperties::AllowAny,
        (AdditionalProperties::Schema(schema), AdditionalProperties::AllowAny)
        | (AdditionalProperties::AllowAny, AdditionalProperties::Schema(schema)) => {
            AdditionalProperties::Schema(schema.clone())
        }
        (AdditionalProperties::Schema(left), AdditionalProperties::Schema(right)) => {
            AdditionalProperties::Schema(Box::new(all_of_schema(
                left.as_ref().clone(),
                right.as_ref().clone(),
            )))
        }
    }
}

pub fn all_of_schema(left: Schema, right: Schema) -> Schema {
    Schema::assertions(
        "<merged-allOf-property>",
        SchemaAssertions {
            all_of: vec![left, right],
            ..SchemaAssertions::default()
        },
    )
}

#[cfg(test)]
mod all_of_terminal_safety_tests {
    use super::*;

    fn rule(name: &str, expr: GrammarExpr, is_terminal: bool) -> NamedRule {
        NamedRule {
            name: name.to_string(),
            expr,
            is_terminal,
            is_internal: false,
        }
    }

    #[test]
    fn generated_terminal_refs_are_checked_through_their_bodies() {
        let rules = vec![
            rule("bytes", GrammarExpr::RawRegex("a+".to_string()), true),
            rule("parser", GrammarExpr::RawRegex("b+".to_string()), false),
        ];
        assert!(all_of_intersection_terminal_safe(
            &GrammarExpr::Ref("bytes".to_string()),
            &rules,
        ));
        assert!(!all_of_intersection_terminal_safe(
            &GrammarExpr::Ref("parser".to_string()),
            &rules,
        ));
    }

    #[test]
    fn special_token_terminal_refs_are_not_byte_intersection_safe() {
        let rules = vec![rule("special", GrammarExpr::SpecialToken(17), true)];
        assert!(!all_of_intersection_terminal_safe(
            &GrammarExpr::Ref("special".to_string()),
            &rules,
        ));
        assert!(!all_of_intersection_terminal_safe(
            &GrammarExpr::SpecialToken(17),
            &rules,
        ));
    }

    #[test]
    fn finite_string_anyof_intersection_with_singleton_pattern_collapses_exactly() {
        let finite = Schema::assertions(
            "finite",
            SchemaAssertions {
                any_of: ["alpha", "beta", "gamma"]
                    .into_iter()
                    .map(|value| {
                        Schema::assertions(
                            value,
                            SchemaAssertions {
                                enum_values: Some(vec![Value::String(value.to_string())]),
                                ..SchemaAssertions::default()
                            },
                        )
                    })
                    .collect(),
                ..SchemaAssertions::default()
            },
        );
        let pattern = Schema::assertions(
            "pattern",
            SchemaAssertions {
                string: Some(super::super::ast::StringSchema {
                    pattern: Some("^beta$".to_string()),
                    ..super::super::ast::StringSchema::default()
                }),
                ..SchemaAssertions::default()
            },
        );

        let merged = merge_all_of_finite_string_literals(&[finite.clone(), pattern])
            .unwrap()
            .expect("finite anyOf should be recognized");
        let SchemaKind::Assertions(assertions) = merged.kind else {
            panic!("expected assertions");
        };
        assert_eq!(assertions.enum_values, Some(vec![Value::String("beta".to_string())]));

        let miss = Schema::assertions(
            "miss",
            SchemaAssertions {
                string: Some(super::super::ast::StringSchema {
                    pattern: Some("^delta$".to_string()),
                    ..super::super::ast::StringSchema::default()
                }),
                ..SchemaAssertions::default()
            },
        );
        let merged = merge_all_of_finite_string_literals(&[finite, miss])
            .unwrap()
            .expect("empty finite intersection should be recognized");
        assert!(matches!(merged.kind, SchemaKind::Never));
    }
}

#[cfg(test)]
mod exact_one_of_policy_tests {
    use super::*;
    use serde_json::json;
    use super::super::{config::JsonSchemaConfig, load::load_document, lower::lower_document};

    fn compile(value: Value) -> ImportResult<crate::import::ast::NamedGrammar> {
        let document = load_document(&value)?;
        let config = JsonSchemaConfig {
            coerce_one_of_to_any_of: false,
            ..Default::default()
        };
        lower_document(&document, config)
    }

    #[test]
    fn disjoint_types_false_and_single_branches_compile_exactly() {
        for schema in [
            json!({"oneOf":[{"type":"string"},{"type":"number"}]}),
            json!({"oneOf":[false,{"type":"string"}]}),
            json!({"oneOf":[{"type":"integer","minimum":2}]}),
            json!({"$defs":{"s":{"type":"string"}},"oneOf":[{"$ref":"#/$defs/s"},{"type":"boolean"}]}),
            json!({"oneOf":[{"enum":["x","y"]},{"const":"z"}]}),
        ] {
            compile(schema.clone()).unwrap_or_else(|error| panic!("{schema}: {}", error.message()));
        }
    }

    #[test]
    fn overlap_and_unproven_exclusivity_report_branch_locations() {
        for schema in [
            json!({"oneOf":[{"type":"number"},{"type":"integer"}]}),
            json!({"oneOf":[{"enum":["x","y"]},{"const":"y"}]}),
            json!({"oneOf":[{"const":1},{"const":1.0}]}),
            json!({"oneOf":[{"const":{"a":1}},{"const":{"a":1.0}}]}),
            json!({"oneOf":[{"minimum":1},{"maximum":3}]}),
            json!({"oneOf":[true,{"type":"null"}]}),
            // Object keywords do not exclude strings/numbers/etc.
            json!({"oneOf":[{"properties":{"tag":{"const":"a"}},"required":["tag"]},{"properties":{"tag":{"const":"b"}},"required":["tag"]}]}),
        ] {
            let error = compile(schema).unwrap_err();
            assert!(error.message().contains("oneOf/1"), "{}", error.message());
            assert!(error.message().contains("unsupported oneOf"), "{}", error.message());
        }
    }

    #[test]
    fn required_discriminators_compile_without_merging_branch_constraints() {
        compile(json!({"oneOf":[
            {"type":"object","properties":{"tag":{"const":"a"},"n":{"type":"integer"}},"required":["tag"],"additionalProperties":false,"maxProperties":1},
            {"type":"object","properties":{"tag":{"const":"b"},"n":{"type":"string"}},"required":["tag"],"additionalProperties":false,"maxProperties":2}
        ]})).unwrap();
    }

    #[test]
    fn recursive_aliases_do_not_prove_disjointness() {
        let error = compile(json!({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"oneOf":[{"$ref":"#/$defs/a"},{"type":"string"}]})).unwrap_err();
        assert!(error.message().contains("unsupported oneOf"));
    }

    #[test]
    fn closed_all_of_merges_reject_different_property_sets() {
        let error = compile(json!({"allOf":[
            {"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":false},
            {"type":"object","properties":{"b":{"type":"string"}}}
        ]})).unwrap_err();
        assert!(error.message().contains("unsupported allOf"), "{}", error.message());
        assert!(error.message().contains("additionalProperties"), "{}", error.message());
    }

    #[test]
    fn singleton_parser_all_of_and_false_conjunction_compile_exactly() {
        compile(json!({"allOf":[{"type":["null","boolean","object","array","number"]}]})).unwrap();
        compile(json!({"allOf":[false,{"type":"object","properties":{"x":{"type":"string"}}}]})).unwrap();
    }

    #[test]
    fn number_integer_intersection_is_integer_not_false() {
        assert_eq!(intersect_schema_types(&[SchemaType::Number], &[SchemaType::Integer]), vec![SchemaType::Integer]);
        let branches = [
            Schema::assertions("#/a", SchemaAssertions { types: Some(vec![SchemaType::Number]), ..SchemaAssertions::default() }),
            Schema::assertions("#/b", SchemaAssertions { types: Some(vec![SchemaType::Integer]), ..SchemaAssertions::default() }),
        ];
        assert_eq!(explicit_all_of_type_intersection(&branches), Some([SchemaType::Integer].into()));
    }

    #[test]
    fn required_conflicts_do_not_exclude_nonobject_domains() {
        let object = OneOfValueBounds {
            required_properties: [("tag".to_owned(), OneOfValueBounds::finite(vec![json!("a")]))].into(),
            ..OneOfValueBounds::any()
        };
        let other = OneOfValueBounds {
            required_properties: [("tag".to_owned(), OneOfValueBounds::finite(vec![json!("b")]))].into(),
            ..OneOfValueBounds::any()
        };
        assert!(!object.disjoint(&other));
    }

    #[test]
    fn union_bounds_never_retain_a_partial_finite_set() {
        let mut union = OneOfValueBounds::finite(vec![json!("a")]);
        union.union(OneOfValueBounds { types: one_of_type_mask(SchemaType::String), ..OneOfValueBounds::any() });
        assert!(!union.disjoint(&OneOfValueBounds::finite(vec![json!("b")])));
    }
}
