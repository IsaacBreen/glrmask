pub(crate) mod acceptance;
mod anchors;
pub(crate) mod dialect;
pub(crate) mod array;
pub(crate) mod ast;
pub(crate) mod combinators;
pub(crate) mod config;
pub(crate) mod error;
mod format;
pub(crate) mod load;
pub(crate) mod lower;
pub(crate) mod number;
pub(crate) mod object;
pub(crate) mod pattern_splitting;
pub(crate) mod preflight;
mod place;
mod regex_check;
mod self_reference;
mod shape;
pub(crate) mod string;


use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use crate::automata::lexer::ast::Expr;
use crate::GlrMaskError;
use crate::grammar::ast::resolved_named_terminal_exprs;
use crate::grammar::exact_subtraction_lowering::lower_exact_subtractions;
use crate::grammar::named_simplify::simplify_named_grammar;
use crate::grammar::terminal_choice_promotion::promote_choice_terminals_exact;
use crate::import::ast::NamedGrammar;

use self::config::JsonSchemaConfig;
use self::load::{load_document_with_features, scan_document_features};


#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[allow(clippy::enum_variant_names)]
pub enum JsonNameDomain {
    /// Canonical JSON spelling emitted for an exact fixed property name.
    KeyCanonical,
    /// Strict quoted-key codec used by non-empty patternProperties predicates.
    KeyStrict,
    /// Generic unknown/additional-key codec.
    KeyAdditional,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JsonNamePredicateProvenance {
    ExactName {
        domain: JsonNameDomain,
        name: String,
    },
    Pattern {
        domain: JsonNameDomain,
        /// Exact original JSON-Schema regex. This remains the authoritative
        /// match semantics; the booleans below are only cheap common-anchor summaries.
        source_pattern: String,
        common_anchored_start: bool,
        common_anchored_end: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonNameSuffix {
    KeyColonSeparator,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonNameRuleProvenance {
    Predicate {
        predicate_id: u32,
        suffix: JsonNameSuffix,
    },
    Difference {
        base_domain: JsonNameDomain,
        excluded_predicate_ids: Vec<u32>,
        suffix: JsonNameSuffix,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JsonNameProvenanceSidecar {
    pub predicates: Vec<JsonNamePredicateProvenance>,
    pub named_rules: BTreeMap<String, JsonNameRuleProvenance>,
}

impl JsonNameProvenanceSidecar {
    /// Keep only provenance entries whose named terminal rules survive in this
    /// `NamedGrammar`. Predicate IDs remain stable because rule metadata refers
    /// into the immutable predicate table by ID. This is intended for dynamic
    /// import paths that split/prune one source grammar into multiple reachable
    /// alternatives before AST lowering.
    pub fn projected_to_named_grammar(&self, grammar: &NamedGrammar) -> Self {
        let terminal_names = grammar.terminal_names_set();
        Self {
            predicates: self.predicates.clone(),
            named_rules: self
                .named_rules
                .iter()
                .filter(|(name, _)| terminal_names.contains(name.as_str()))
                .map(|(name, provenance)| (name.clone(), provenance.clone()))
                .collect(),
        }
    }

    /// Resolve named-rule provenance after AST lowering, when concrete terminal
    /// IDs exist. Fails rather than guessing if a transform removed/renamed a
    /// provenance-bearing terminal or if two entries collapse incompatibly.
    pub fn resolve_terminal_ids(
        &self,
        grammar: &crate::grammar::flat::GrammarDef,
    ) -> Result<BTreeMap<crate::grammar::flat::TerminalID, JsonNameRuleProvenance>, String> {
        let ids_by_name = grammar
            .terminal_names
            .iter()
            .map(|(&id, name)| (name.as_str(), id))
            .collect::<BTreeMap<_, _>>();
        let mut resolved = BTreeMap::new();
        for (name, provenance) in &self.named_rules {
            let Some(&terminal_id) = ids_by_name.get(name.as_str()) else {
                return Err(format!(
                    "JSON name provenance rule {name:?} has no lowered terminal ID"
                ));
            };
            if let Some(existing) = resolved.insert(terminal_id, provenance.clone())
                && existing != *provenance
            {
                return Err(format!(
                    "JSON name provenance rules collapse to terminal {terminal_id} with conflicting metadata"
                ));
            }
        }
        Ok(resolved)
    }
}

#[derive(Debug, Clone)]
pub struct JsonSchemaNamedGrammar {
    pub grammar: NamedGrammar,
    pub name_provenance: JsonNameProvenanceSidecar,
}

const JSON_PATTERN_SINGLETONS_DEFAULT: bool = true;

fn json_pattern_singletons_enabled() -> bool {
    match glrmask_invariant::env::var("GLRMASK_JSON_PATTERN_SINGLETONS") {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!(
                "invalid GLRMASK_JSON_PATTERN_SINGLETONS={other:?}; expected one of 1/0, true/false, yes/no, or on/off"
            ),
        },
        Err(_) => JSON_PATTERN_SINGLETONS_DEFAULT,
    }
}

fn is_pattern_partition(partition: &str) -> bool {
    partition == lower::JSON_PATTERN_LEXER_PARTITION
        || partition.starts_with("json_pattern_")
}

fn is_pattern_family_partition(partition: &str) -> bool {
    partition.starts_with(lower::JSON_PATTERN_FAMILY_LEXER_PARTITION_PREFIX)
}

fn partition_class(partition: Option<&str>) -> lower::JsonTerminalPartitionClass {
    match partition {
        Some(lower::JSON_LITERAL_LEXER_PARTITION) => {
            lower::JsonTerminalPartitionClass::Literal
        }
        Some(partition) if is_pattern_partition(partition) => {
            lower::JsonTerminalPartitionClass::Pattern
        }
        _ => lower::JsonTerminalPartitionClass::Other,
    }
}

fn finalize_lexer_partitions_with_options(
    grammar: &mut NamedGrammar,
    pattern_singletons: bool,
) -> crate::Result<BTreeMap<String, Expr>> {
    let previous_partitions = std::mem::take(&mut grammar.lexer_partitions);
    let resolved_terminals = resolved_named_terminal_exprs(grammar)?;
    let mut pattern_partitions = HashMap::new();
    let mut class_by_terminal_expr = HashMap::new();
    let mut declared_pattern_family_by_terminal_expr = HashMap::new();

    // Named terminal rules are deduplicated to `TerminalID` by resolved lexer
    // expression, not by rule name. Combine provenance on that exact identity
    // before assigning physical partitions, otherwise two names for the same
    // terminal language can assign one eventual TerminalID to two groups.
    // Pattern provenance dominates because singleton isolation is specifically
    // intended to protect pattern languages from cross-language interference;
    // literal provenance dominates the ordinary catch-all class.
    for rule in grammar
        .rules
        .iter()
        .filter(|rule| rule.is_terminal && !rule.is_internal)
    {
        let terminal_expr = resolved_terminals
            .get(&rule.name)
            .expect("resolved emitting JSON terminal expression");
        let class = partition_class(previous_partitions.get(&rule.name).map(String::as_str));
        class_by_terminal_expr
            .entry(terminal_expr)
            .and_modify(|existing: &mut lower::JsonTerminalPartitionClass| {
                *existing = existing.merge(class);
            })
            .or_insert(class);
        if let Some(partition) = previous_partitions
            .get(&rule.name)
            .filter(|partition| is_pattern_family_partition(partition))
        {
            declared_pattern_family_by_terminal_expr
                .entry(terminal_expr)
                .and_modify(|existing: &mut String| {
                    if partition < existing {
                        *existing = partition.clone();
                    }
                })
                .or_insert_with(|| partition.clone());
        }
    }

    grammar.default_lexer_partition = None;
    for rule in grammar
        .rules
        .iter()
        .filter(|rule| rule.is_terminal && !rule.is_internal)
    {
        let terminal_expr = resolved_terminals
            .get(&rule.name)
            .expect("resolved emitting JSON terminal expression");
        let class = class_by_terminal_expr[&terminal_expr];
        let partition = match class {
            lower::JsonTerminalPartitionClass::Literal => {
                lower::JSON_LITERAL_LEXER_PARTITION.to_string()
            }
            lower::JsonTerminalPartitionClass::Pattern if pattern_singletons => {
                if let Some(partition) =
                    declared_pattern_family_by_terminal_expr.get(&terminal_expr)
                {
                    partition.clone()
                } else {
                    pattern_partitions
                        .entry(terminal_expr)
                        .or_insert_with(|| format!("json_pattern_{}", rule.name))
                        .clone()
                }
            }
            lower::JsonTerminalPartitionClass::Pattern => {
                lower::JSON_PATTERN_LEXER_PARTITION.to_string()
            }
            lower::JsonTerminalPartitionClass::Other => {
                lower::JSON_OTHER_LEXER_PARTITION.to_string()
            }
        };
        grammar.lexer_partitions.insert(rule.name.clone(), partition);
    }
    let literals = grammar.emitted_anonymous_literals();
    grammar.set_literal_lexer_partition(lower::JSON_LITERAL_LEXER_PARTITION, literals);
    drop(pattern_partitions);
    drop(class_by_terminal_expr);
    drop(declared_pattern_family_by_terminal_expr);
    Ok(resolved_terminals)
}

pub fn finalize_lexer_partitions(grammar: &mut NamedGrammar) -> crate::Result<()> {
    finalize_lexer_partitions_with_options(grammar, json_pattern_singletons_enabled()).map(drop)
}

fn prepare_named_grammar_impl(
    grammar: &mut NamedGrammar,
) -> crate::Result<BTreeMap<String, Expr>> {
    let profile = glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
        || glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE_SUMMARY").is_some();
    let total_started = profile.then(glrmask_invariant::Instant::now);
    let mut simplify_ms = 0.0;
    let mut exact_subtractions_ms = 0.0;
    let mut promote_literals_ms = 0.0;
    if simplify_grammar_enabled() {
        let started = profile.then(glrmask_invariant::Instant::now);
        simplify_named_grammar(grammar);
        simplify_ms = started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
    }
    if lower_exact_subtractions_enabled() {
        let started = profile.then(glrmask_invariant::Instant::now);
        lower_exact_subtractions(grammar)?;
        exact_subtractions_ms = started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
    }
    if promote_literal_choices_enabled() {
        let started = profile.then(glrmask_invariant::Instant::now);
        promote_choice_terminals_exact(grammar, false);
        promote_literals_ms = started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
    }
    let finalize_started = profile.then(glrmask_invariant::Instant::now);
    let resolved_terminals =
        finalize_lexer_partitions_with_options(grammar, json_pattern_singletons_enabled())?;
    let finalize_partitions_ms = finalize_started
        .map(|started| started.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    if let Some(total_started) = total_started {
        eprintln!(
            "[glrmask/profile][json_schema_prepare_named] simplify_ms={simplify_ms:.3} exact_subtractions_ms={exact_subtractions_ms:.3} promote_literals_ms={promote_literals_ms:.3} finalize_partitions_ms={finalize_partitions_ms:.3} total_ms={:.3}",
            total_started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(resolved_terminals)
}

pub fn prepare_named_grammar(grammar: &mut NamedGrammar) -> crate::Result<()> {
    let reuse_imported_partitions = glrmask_invariant::env::var("GLRMASK_JSON_SCHEMA_REUSE_IMPORTED_PARTITIONS")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(true);
    if simplify_grammar_enabled() {
        simplify_named_grammar(grammar);
    }
    if lower_exact_subtractions_enabled() {
        lower_exact_subtractions(grammar)?;
    }
    if promote_literal_choices_enabled() {
        promote_choice_terminals_exact(grammar, false);
    }
    if reuse_imported_partitions
        && !simplify_grammar_enabled()
        && !lower_exact_subtractions_enabled()
        && !promote_literal_choices_enabled()
        && json_pattern_singletons_enabled()
        && !grammar.lexer_partitions.is_empty()
        && grammar
            .lexer_partitions
            .values()
            .all(|partition| partition != lower::JSON_PATTERN_LEXER_PARTITION)
    {
        // The JSON importer already assigned partitions from exact resolved
        // terminal identity. The generic named-grammar factorer only rewrites
        // nonterminal rules, so under the no-transform/default-singleton path
        // above the named-terminal definitions and their partition provenance
        // are unchanged. Anonymous parser literals *can* change when factoring
        // rewrites nonterminal expressions, however, so refresh only that cheap
        // literal partition while avoiding regex resolution and named-partition
        // reconstruction.
        grammar.lexer_literal_partitions.clear();
        let literals = grammar.emitted_anonymous_literals();
        grammar.set_literal_lexer_partition(lower::JSON_LITERAL_LEXER_PARTITION, literals);
        return Ok(());
    }
    prepare_named_grammar_impl(grammar).map(drop)
}

/// Prepare JSON-schema grammar metadata for an immediate lowering pass and
/// return the exact terminal expressions already resolved while assigning
/// lexer partitions. The caller can seed AST lowering with this map instead
/// of resolving/parsing the same terminal bodies a second time.
#[doc(hidden)]
pub fn prepare_named_grammar_for_lowering(
    grammar: &mut NamedGrammar,
) -> crate::Result<BTreeMap<String, Expr>> {
    prepare_named_grammar_impl(grammar)
}
pub fn prepare_named_grammar_for_dump(grammar: &mut NamedGrammar) -> crate::Result<()> {
    if simplify_grammar_enabled() {
        simplify_named_grammar(grammar);
    }
    if promote_literal_choices_enabled() {
        promote_choice_terminals_exact(grammar, false);
    }
    finalize_lexer_partitions(grammar)?;
    Ok(())
}

#[cfg(test)]
mod lexer_partition_policy_tests {
    use super::{
        finalize_lexer_partitions_with_options,
        lower,
        JSON_PATTERN_SINGLETONS_DEFAULT,
    };
    use crate::grammar::ast::{GrammarExpr, NamedGrammar, NamedRule};

    fn terminal(name: &str, expr: GrammarExpr) -> NamedRule {
        NamedRule {
            name: name.to_string(),
            expr,
            is_terminal: true,
            is_internal: false,
        }
    }

    #[test]
    fn final_pattern_singletons_follow_resolved_terminal_identity() {
        let default_pattern_singletons = JSON_PATTERN_SINGLETONS_DEFAULT;
        assert!(default_pattern_singletons);
        let mut grammar = NamedGrammar {
            rules: vec![
                terminal("A", GrammarExpr::RawRegex("[a-z]+".to_string())),
                terminal(
                    "B",
                    GrammarExpr::Grouped(Box::new(GrammarExpr::RawRegex(
                        "[a-z]+".to_string(),
                    ))),
                ),
                terminal("C", GrammarExpr::RawRegex("[0-9]+".to_string())),
                terminal("L", GrammarExpr::Literal(b"literal".to_vec())),
                terminal("O", GrammarExpr::RawRegex("-?[0-9]+".to_string())),
            ],
            start: "A".to_string(),
            ignore: None,
            lexer_partitions: [
                ("A".to_string(), lower::JSON_PATTERN_LEXER_PARTITION.to_string()),
                ("B".to_string(), lower::JSON_PATTERN_LEXER_PARTITION.to_string()),
                ("C".to_string(), lower::JSON_PATTERN_LEXER_PARTITION.to_string()),
                ("L".to_string(), lower::JSON_LITERAL_LEXER_PARTITION.to_string()),
                ("O".to_string(), lower::JSON_OTHER_LEXER_PARTITION.to_string()),
            ]
            .into_iter()
            .collect(),
            lexer_literal_partitions: Default::default(),
            default_lexer_partition: None,
        };

        finalize_lexer_partitions_with_options(&mut grammar, true).unwrap();
        assert_eq!(grammar.lexer_partitions["A"], grammar.lexer_partitions["B"]);
        assert_ne!(grammar.lexer_partitions["A"], grammar.lexer_partitions["C"]);
        assert_eq!(
            grammar.lexer_partitions["L"],
            lower::JSON_LITERAL_LEXER_PARTITION
        );
        assert_eq!(grammar.lexer_partitions["O"], lower::JSON_OTHER_LEXER_PARTITION);

        let singleton_partitions = grammar.lexer_partitions.clone();
        finalize_lexer_partitions_with_options(&mut grammar, true).unwrap();
        assert_eq!(grammar.lexer_partitions, singleton_partitions);

        finalize_lexer_partitions_with_options(&mut grammar, false).unwrap();
        assert_eq!(grammar.lexer_partitions["A"], lower::JSON_PATTERN_LEXER_PARTITION);
        assert_eq!(grammar.lexer_partitions["B"], lower::JSON_PATTERN_LEXER_PARTITION);
        assert_eq!(grammar.lexer_partitions["C"], lower::JSON_PATTERN_LEXER_PARTITION);
    }

    #[test]
    fn declared_pattern_family_groups_distinct_terminal_languages() {
        let family = format!("{}0", lower::JSON_PATTERN_FAMILY_LEXER_PARTITION_PREFIX);
        let mut grammar = NamedGrammar {
            rules: vec![
                terminal("A", GrammarExpr::RawRegex("a+".to_string())),
                terminal("B", GrammarExpr::RawRegex("b+".to_string())),
                terminal("C", GrammarExpr::RawRegex("c+".to_string())),
            ],
            start: "A".to_string(),
            ignore: None,
            lexer_partitions: [
                ("A".to_string(), family.clone()),
                ("B".to_string(), family.clone()),
                ("C".to_string(), lower::JSON_PATTERN_LEXER_PARTITION.to_string()),
            ]
            .into_iter()
            .collect(),
            lexer_literal_partitions: Default::default(),
            default_lexer_partition: None,
        };

        finalize_lexer_partitions_with_options(&mut grammar, true).unwrap();
        assert_eq!(grammar.lexer_partitions["A"], family);
        assert_eq!(grammar.lexer_partitions["B"], family);
        assert_ne!(grammar.lexer_partitions["C"], family);

        let finalized = grammar.lexer_partitions.clone();
        finalize_lexer_partitions_with_options(&mut grammar, true).unwrap();
        assert_eq!(grammar.lexer_partitions, finalized);
    }
}

/// Convert a JSON Schema value into the project's named grammar AST.
///
/// The implementation intentionally has two phases:
///
/// 1. `load::load_document` parses serde_json data into a typed schema AST.
/// 2. `lower_document` lowers that schema AST into `GrammarExpr` rules.
///
/// Unsupported schema keywords are rejected while loading so the lowering phase
/// is not forced to carry partially-understood JSON values.
pub fn schema_to_named_grammar(schema: &Value) -> Result<NamedGrammar, GlrMaskError> {
    schema_to_named_grammar_with_config(schema, JsonSchemaConfig::from_env())
}

/// Convert JSON Schema for the dynamic compiler. Ordinary bounded strings stay
/// as one quoted terminal so the lazy lexer, rather than parser-level chunks,
/// owns the bounded-repeat residual. Pattern/format lowering is unchanged.
pub fn schema_to_named_grammar_for_dynamic(
    schema: &Value,
) -> Result<NamedGrammar, GlrMaskError> {
    let mut config = JsonSchemaConfig::from_env();
    config.lazy_ordinary_bounded_strings = true;
    config.split_pattern_property_prefix = true;
    config.sparse_large_optional_objects = true;
    schema_to_named_grammar_with_config(schema, config)
}

#[doc(hidden)]
pub fn schema_to_named_grammar_for_dynamic_with_name_provenance(
    schema: &Value,
) -> Result<JsonSchemaNamedGrammar, GlrMaskError> {
    let mut config = JsonSchemaConfig::from_env();
    config.lazy_ordinary_bounded_strings = true;
    config.split_pattern_property_prefix = true;
    config.sparse_large_optional_objects = true;
    schema_to_named_grammar_with_config_and_name_provenance(schema, config)
}

/// Compiler-only entry point. Named-grammar inspection keeps all definitions;
/// an actual Dynamic build may remove unreachable generated rules before their
/// regex processing, because its next stage already discards those same rules.
#[doc(hidden)]
pub fn schema_to_named_grammar_for_runtime_dynamic(
    schema: &Value,
    vocab_partition: bool,
) -> Result<NamedGrammar, GlrMaskError> {
    let (config, prune) = runtime_dynamic_config(vocab_partition);
    Ok(schema_to_named_grammar_with_config_runtime_impl(schema, config, false, prune)?.grammar)
}

fn runtime_dynamic_config(vocab_partition: bool) -> (JsonSchemaConfig, bool) {
    let mut config = JsonSchemaConfig::from_env();
    config.lazy_ordinary_bounded_strings = true;
    config.split_pattern_property_prefix = true;
    config.sparse_large_optional_objects = !vocab_partition;
    let prune = glrmask_invariant::env::var_os("GLRMASK_DISABLE_EARLY_JSON_RULE_PRUNE").is_none();
    (config, prune)
}

/// A schema that passed every config-free import check, ready to lower.
#[doc(hidden)]
#[derive(Debug)]
pub struct LoadedSchema {
    document: ast::SchemaDocument,
    preflight_ms: f64,
    load_ms: f64,
}

/// Runs the import checks and typed load that every lowering config shares.
#[doc(hidden)]
pub fn load_schema(schema: &Value) -> Result<LoadedSchema, GlrMaskError> {
    load_schema_with_config(schema, &JsonSchemaConfig::from_env())
}

/// A schema lowered with the options of static compilation. Most schemas have
/// nothing that dynamic lowering treats differently; then this serves both.
#[doc(hidden)]
#[derive(Debug)]
pub struct LoweredSchema(lower::LoweredDocument);

impl LoweredSchema {
    /// Same result as [`schema_to_named_grammar`] on the schema.
    pub fn into_static(self) -> NamedGrammar {
        self.0.grammar
    }

    /// Whether [`Self::into_runtime_dynamic`] may be called.
    pub fn serves_runtime_dynamic(&self) -> bool {
        self.0.serves_runtime_dynamic()
    }

    /// Same result as [`lower_loaded_schema_for_runtime_dynamic`] on the schema.
    pub fn into_runtime_dynamic(self) -> NamedGrammar {
        self.0.into_runtime_dynamic(runtime_dynamic_config(false).1)
    }
}

/// Lowers the schema `loaded` came from with the options of static compilation.
#[doc(hidden)]
pub fn lower_loaded_schema(loaded: &LoadedSchema) -> Result<LoweredSchema, GlrMaskError> {
    let config = JsonSchemaConfig::from_env();
    if config.coerce_one_of_to_any_of {
        return Err(one_of_policy_error());
    }
    lower::lower_document_for_either(&loaded.document, config)
        .map(LoweredSchema)
        .map_err(GlrMaskError::from)
}

/// Same result as [`schema_to_named_grammar_for_runtime_dynamic`] on the schema `loaded` came from.
#[doc(hidden)]
pub fn lower_loaded_schema_for_runtime_dynamic(
    loaded: &LoadedSchema,
    vocab_partition: bool,
) -> Result<NamedGrammar, GlrMaskError> {
    let (config, prune) = runtime_dynamic_config(vocab_partition);
    Ok(lower_loaded_schema_profiled(loaded, config, false, prune, None)?.grammar)
}

/// Convert JSON Schema for the vocabulary-partitioned dynamic compiler.
///
/// O2 deliberately keeps large optional objects on the ordinary dynamic
/// lowering path. The sparse parser representation reduces O1 build work, but
/// destroys the compact parser/lexer shape that the vocabulary quotient relies
/// on for fast masks on large all-optional objects.
pub fn schema_to_named_grammar_for_dynamic_vocab_partition(
    schema: &Value,
) -> Result<NamedGrammar, GlrMaskError> {
    let mut config = JsonSchemaConfig::from_env();
    config.lazy_ordinary_bounded_strings = true;
    config.split_pattern_property_prefix = true;
    config.sparse_large_optional_objects = false;
    schema_to_named_grammar_with_config(schema, config)
}

#[cfg(test)]
mod dynamic_fixed_object_policy_tests {
    use super::{
        schema_to_named_grammar, schema_to_named_grammar_for_dynamic,
        schema_to_named_grammar_for_dynamic_vocab_partition,
    };
    use crate::grammar::ast::GrammarExpr;
    use serde_json::{Map, Value, json};

    fn object_schema(property_count: usize, required_count: usize) -> Value {
        let mut properties = Map::new();
        let mut required = Vec::new();
        for index in 0..property_count {
            let name = format!("p{index:03}");
            properties.insert(name.clone(), json!({"type": "boolean"}));
            if index < required_count {
                required.push(Value::String(name));
            }
        }
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
        })
    }

    fn sparse_object_rules(grammar: &crate::import::ast::NamedGrammar) -> usize {
        grammar
            .rules
            .iter()
            .filter(|rule| {
                rule.name.starts_with("json_closed_object_body")
                    && matches!(
                        &rule.expr,
                        GrammarExpr::ExprNFA(expr_nfa)
                            if expr_nfa.prefer_direct_nfa_emission
                    )
            })
            .count()
    }

    #[test]
    fn dynamic_sparse_fixed_object_policy_uses_optional_count_threshold() {
        let below = schema_to_named_grammar_for_dynamic(&object_schema(63, 0)).unwrap();
        assert_eq!(sparse_object_rules(&below), 0);

        let at_threshold = schema_to_named_grammar_for_dynamic(&object_schema(64, 0)).unwrap();
        assert_eq!(sparse_object_rules(&at_threshold), 1);

        let mostly_required = schema_to_named_grammar_for_dynamic(&object_schema(127, 64)).unwrap();
        assert_eq!(sparse_object_rules(&mostly_required), 0);

        let enough_optional = schema_to_named_grammar_for_dynamic(&object_schema(128, 64)).unwrap();
        assert_eq!(sparse_object_rules(&enough_optional), 1);
    }

    #[test]
    fn vocab_partition_dynamic_does_not_use_sparse_large_optional_objects() {
        let grammar =
            schema_to_named_grammar_for_dynamic_vocab_partition(&object_schema(128, 0)).unwrap();
        assert_eq!(sparse_object_rules(&grammar), 0);
    }

    #[test]
    fn static_json_lowering_keeps_existing_fixed_object_representation() {
        let grammar = schema_to_named_grammar(&object_schema(128, 0)).unwrap();
        assert_eq!(sparse_object_rules(&grammar), 0);
    }


    #[test]
    fn compiler_only_pruning_preserves_inspection_and_reachable_grammar() {
        for schema in [json!({"type":"boolean"}),
            json!({"type":"integer","minimum":0,"maximum":99}),
            json!({"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":false})] {
            let inspected = schema_to_named_grammar_for_dynamic(&schema).unwrap();
            let runtime = super::schema_to_named_grammar_for_runtime_dynamic(&schema, false).unwrap();
            assert!(inspected.rules.len() > runtime.rules.len());
            let a = inspected.prune_unreachable();
            let b = runtime.prune_unreachable();
            assert_eq!(a.rules, b.rules);
            assert_eq!(a.lexer_partitions, b.lexer_partitions);
            let literals = a.emitted_anonymous_literals();
            assert_eq!(literals, b.emitted_anonymous_literals());
            for literal in literals {
                assert_eq!(a.lexer_literal_partitions.get(&literal), b.lexer_literal_partitions.get(&literal));
            }
        }
    }

    #[test]
    fn one_lowering_serves_static_and_dynamic_unless_their_options_matter() {
        for (schema, shared) in [
            (json!({"type": "boolean"}), true),
            (json!({"type": "object", "properties": {"a": {"type": "string"}, "b": {"enum": ["x", 1]}}}), true),
            // Simplification cuts off a rule here that dynamic lowering keeps.
            (json!({"type": "object", "patternProperties": {".*": {"type": "number"}}}), true),
            (json!({"type": "array", "items": {"type": "integer"}, "maxItems": 4}), true),
            (json!({"type": "array", "items": {"type": "string"}, "maxItems": 4}), false),
            (json!({"type": "string", "maxLength": 20}), false),
            (object_schema(63, 0), true),
            (object_schema(64, 0), false),
        ] {
            let loaded = super::load_schema(&schema).unwrap();
            let lowered = super::lower_loaded_schema(&loaded).unwrap();
            assert_eq!(lowered.serves_runtime_dynamic(), shared, "{schema}");
            if shared {
                let dynamic = super::lower_loaded_schema_for_runtime_dynamic(&loaded, false).unwrap();
                assert_eq!(format!("{:?}", lowered.into_runtime_dynamic()), format!("{dynamic:?}"));
            }
            assert_eq!(
                format!("{:?}", super::lower_loaded_schema(&loaded).unwrap().into_static()),
                format!("{:?}", schema_to_named_grammar(&schema).unwrap()),
            );
        }
    }

    #[test]
    fn property_name_provenance_preserves_domains_predicate_kind_and_anchors() {
        use super::{
            lower, schema_to_named_grammar_for_dynamic_with_name_provenance, JsonNameDomain,
            JsonNamePredicateProvenance, JsonNameRuleProvenance,
        };
        use std::collections::BTreeMap;

        let schema = json!({
            "type": "object",
            "properties": {"fixed": {"type": "boolean"}},
            "patternProperties": {
                "plain": {"type": "string"},
                "^start": {"type": "string"},
                "end$": {"type": "string"},
                "^both$": {"type": "string"}
            }
        });
        let baseline = schema_to_named_grammar_for_dynamic(&schema).unwrap();
        let lowered = schema_to_named_grammar_for_dynamic_with_name_provenance(&schema).unwrap();
        assert_eq!(baseline.rules, lowered.grammar.rules);
        assert_eq!(baseline.start, lowered.grammar.start);
        assert_eq!(baseline.ignore, lowered.grammar.ignore);
        assert_eq!(baseline.lexer_partitions, lowered.grammar.lexer_partitions);
        assert_eq!(baseline.lexer_literal_partitions, lowered.grammar.lexer_literal_partitions);
        assert_eq!(baseline.default_lexer_partition, lowered.grammar.default_lexer_partition);
        let mut patterns = BTreeMap::new();
        let mut exact_names = Vec::new();
        for (id, predicate) in lowered.name_provenance.predicates.iter().enumerate() {
            match predicate {
                JsonNamePredicateProvenance::ExactName { domain, name } => {
                    assert_eq!(*domain, JsonNameDomain::KeyCanonical);
                    exact_names.push((id as u32, name.clone()));
                }
                JsonNamePredicateProvenance::Pattern {
                    domain,
                    source_pattern,
                    common_anchored_start,
                    common_anchored_end,
                } => {
                    assert_eq!(*domain, JsonNameDomain::KeyStrict);
                    patterns.insert(source_pattern.as_str(), (*common_anchored_start, *common_anchored_end));
                }
            }
        }
        assert!(exact_names.iter().any(|(_, name)| name == "fixed"));
        assert_eq!(patterns["plain"], (false, false));
        assert_eq!(patterns["^start"], (true, false));
        assert_eq!(patterns["end$"], (false, true));
        assert_eq!(patterns["^both$"], (true, true));

        let shared = lowered
            .name_provenance
            .named_rules
            .get(lower::JSON_ADDITIONAL_KEY_COLON_SHARED_RULE)
            .expect("shared additional-key provenance");
        let JsonNameRuleProvenance::Difference {
            base_domain,
            excluded_predicate_ids,
            ..
        } = shared
        else {
            panic!("expected shared additional-key difference provenance");
        };
        assert_eq!(*base_domain, JsonNameDomain::KeyAdditional);
        assert!(excluded_predicate_ids.len() >= 5);

        let sidecar = lowered.name_provenance.clone();

        // Dynamic import may prune source rules when it splits one grammar into
        // alternatives. Projection must drop only the missing rule metadata;
        // predicate IDs and the predicate table stay stable for the surviving
        // rules.
        let dropped_rule = sidecar
            .named_rules
            .keys()
            .find(|name| name.starts_with("json_pattern_key_colon_"))
            .expect("pattern provenance rule")
            .clone();
        let mut pruned_named = lowered.grammar.clone();
        pruned_named.rules.retain(|rule| rule.name != dropped_rule);
        let projected = sidecar.projected_to_named_grammar(&pruned_named);
        assert_eq!(projected.predicates, sidecar.predicates);
        assert_eq!(projected.named_rules.len() + 1, sidecar.named_rules.len());
        assert!(!projected.named_rules.contains_key(&dropped_rule));

        // Match the ordinary O1 path exactly: factor, take the fast
        // prepare_named_grammar path when eligible, then perform ordinary AST
        // lowering. Provenance-bearing terminal names must survive this path too.
        let mut ordinary_prepared =
            crate::grammar::factoring::factor_named_grammar(lowered.grammar.clone());
        super::prepare_named_grammar(&mut ordinary_prepared).unwrap();
        let ordinary_flat = crate::grammar::ast::lower(&ordinary_prepared).unwrap();
        let ordinary_by_terminal_id = sidecar.resolve_terminal_ids(&ordinary_flat).unwrap();
        assert_eq!(ordinary_by_terminal_id.len(), sidecar.named_rules.len());

        // Also verify the seeded lowering path used where prepare returns the
        // already-resolved terminal expressions.
        let mut prepared = crate::grammar::factoring::factor_named_grammar(lowered.grammar);
        let resolved_terminal_exprs = super::prepare_named_grammar_for_lowering(&mut prepared).unwrap();
        let flat = crate::grammar::ast::lower_with_resolved_terminal_exprs(
            &prepared,
            resolved_terminal_exprs,
        )
        .unwrap();
        let by_terminal_id = sidecar.resolve_terminal_ids(&flat).unwrap();
        assert_eq!(by_terminal_id.len(), sidecar.named_rules.len());
        assert_eq!(ordinary_by_terminal_id, by_terminal_id);
    }
}

/// Convert JSON Schema while allowing a caller-supplied dynamic-value
/// subgrammar sentinel at nested property/array value positions. The root
/// schema remains static and cannot be replaced by the sentinel.
pub fn schema_to_named_grammar_with_dynamic_value_token(
    schema: &Value,
    token_id: u32,
) -> Result<NamedGrammar, GlrMaskError> {
    let mut config = JsonSchemaConfig::from_env();
    config.dynamic_value_token_id = Some(token_id);
    schema_to_named_grammar_with_config(schema, config)
}

/// Convert JSON Schema for programmatic JavaScript values. `value_token_id`
/// supplies opaque runtime values; `condition_token_id` supplies ordinary JS
/// conditional tests. Conditional result arms remain recursively schema-aware.
pub fn schema_to_named_grammar_with_programmatic_value_tokens(
    schema: &Value,
    value_token_id: u32,
    condition_token_id: u32,
) -> Result<NamedGrammar, GlrMaskError> {
    let mut config = JsonSchemaConfig::from_env();
    config.dynamic_value_token_id = Some(value_token_id);
    config.dynamic_condition_token_id = Some(condition_token_id);
    schema_to_named_grammar_with_config(schema, config)
}

fn schema_to_named_grammar_with_config(
    schema: &Value,
    config: JsonSchemaConfig,
) -> Result<NamedGrammar, GlrMaskError> {
    Ok(schema_to_named_grammar_with_config_impl(schema, config, false)?.grammar)
}

fn schema_to_named_grammar_with_config_and_name_provenance(
    schema: &Value,
    config: JsonSchemaConfig,
) -> Result<JsonSchemaNamedGrammar, GlrMaskError> {
    schema_to_named_grammar_with_config_impl(schema, config, true)
}

fn schema_to_named_grammar_with_config_impl(
    schema: &Value,
    config: JsonSchemaConfig,
    collect_name_provenance: bool,
) -> Result<JsonSchemaNamedGrammar, GlrMaskError> {
    schema_to_named_grammar_with_config_runtime_impl(schema, config, collect_name_provenance, false)
}

fn schema_to_named_grammar_with_config_runtime_impl(
    schema: &Value,
    config: JsonSchemaConfig,
    collect_name_provenance: bool,
    early_prune: bool,
) -> Result<JsonSchemaNamedGrammar, GlrMaskError> {
    let total_started_at = json_schema_import_profile_enabled().then(glrmask_invariant::Instant::now);
    let loaded = load_schema_with_config(schema, &config)?;
    lower_loaded_schema_profiled(&loaded, config, collect_name_provenance, early_prune, total_started_at)
}

fn json_schema_import_profile_enabled() -> bool {
    glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
        || glrmask_invariant::env::var_os("GLRMASK_PROFILE_DYNAMIC_TOP").is_some()
}

fn one_of_policy_error() -> GlrMaskError {
    error::SchemaImportError::at("#/oneOf",
        "unsupported policy: oneOf approximation has been removed; use exact disjoint branches").into()
}

fn load_schema_with_config(
    schema: &Value,
    config: &JsonSchemaConfig,
) -> Result<LoadedSchema, GlrMaskError> {
    let profile_enabled = json_schema_import_profile_enabled();
    // Enforce policy before typed loading and optimizer shortcuts. Never rewrite
    // assertions inside annotation/instance payloads.
    if config.coerce_one_of_to_any_of {
        return Err(one_of_policy_error());
    }
    preflight::check_schema_size(schema).map_err(GlrMaskError::from)?;
    let dialect_schema = dialect::prepare_document(schema).map_err(GlrMaskError::from)?;
    let imported_schema = acceptance::prepare_document(dialect_schema).map_err(GlrMaskError::from)?;
    let document_features = scan_document_features(&imported_schema);
    let preflight_started_at = profile_enabled.then(glrmask_invariant::Instant::now);
    preflight::check_schema_preflight(&imported_schema).map_err(GlrMaskError::from)?;
    let preflight_ms = preflight_started_at
        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let load_started_at = profile_enabled.then(glrmask_invariant::Instant::now);
    let document = load_document_with_features(&imported_schema, &document_features)
        .map_err(GlrMaskError::from)?;
    let load_ms = load_started_at
        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    Ok(LoadedSchema { document, preflight_ms, load_ms })
}

/// `total_started_at` is set when `loaded` was produced by this same call;
/// a reused load reports zero preflight and load time.
fn lower_loaded_schema_profiled(
    loaded: &LoadedSchema,
    config: JsonSchemaConfig,
    collect_name_provenance: bool,
    early_prune: bool,
    total_started_at: Option<glrmask_invariant::Instant>,
) -> Result<JsonSchemaNamedGrammar, GlrMaskError> {
    if config.coerce_one_of_to_any_of {
        return Err(one_of_policy_error());
    }
    let loaded_now = total_started_at.is_some();
    let total_started_at = total_started_at
        .or_else(|| json_schema_import_profile_enabled().then(glrmask_invariant::Instant::now));
    let lower_started_at = total_started_at.map(|_| glrmask_invariant::Instant::now());
    let lowered = lower::lower_document_with_runtime_pruning(
        &loaded.document, config, collect_name_provenance, early_prune,
    ).map_err(GlrMaskError::from)?;
    if let Some(total_started_at) = total_started_at {
        let (preflight_ms, load_ms) = if loaded_now {
            (loaded.preflight_ms, loaded.load_ms)
        } else {
            (0.0, 0.0)
        };
        eprintln!(
            "[glrmask/profile][json_schema_import] preflight_ms={:.3} load_ms={:.3} lower_ms={:.3} total_ms={:.3}",
            preflight_ms,
            load_ms,
            lower_started_at
                .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0),
            total_started_at.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(lowered)
}


/// The new importer deliberately does not depend on the old post-import grammar
/// simplification pass.
pub fn simplify_grammar_enabled() -> bool {
    false
}

/// Exact terminal subtraction lowering is disabled by default.
///
/// Set `GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS=1` (or any non-empty,
/// non-falsey value) to enable exact-subtraction lowering in downstream import
/// and compile paths.
///
/// Note: JSON Schema GLRM dumps preserve exact subtraction syntax and do not
/// apply this lowering pass.
pub fn lower_exact_subtractions_enabled() -> bool {
    match glrmask_invariant::env::var("GLRMASK_JSON_SCHEMA_LOWER_EXACT_SUBTRACTIONS") {
        Ok(value) => {
            let trimmed = value.trim();
            !trimmed.is_empty()
                && !matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
        }
        Err(_) => false,
    }
}

/// Split fixed JSON literal terminals at shared structural boundaries. Default OFF.
///
/// Set `GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS=1` (or any non-empty,
/// non-falsey value) to enable the split key and string-literal terminals.
pub const GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_ENV: &str =
    "GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS";

std::thread_local! {
    static SPLIT_LITERAL_TERMINALS_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

pub fn swap_split_literal_terminals_test_override(
    value: Option<bool>,
) -> Option<bool> {
    SPLIT_LITERAL_TERMINALS_TEST_OVERRIDE.with(|override_value| override_value.replace(value))
}

pub fn split_literal_terminals_enabled() -> bool {
    if let Some(value) =
        SPLIT_LITERAL_TERMINALS_TEST_OVERRIDE.with(std::cell::Cell::get)
    {
        return value;
    }

    // Process-fixed knob (the toggle test exercises it via child processes, like
    // `unanchored_pattern_split_mode`). Cache it so the per-string-terminal call
    // sites in object/string/lower do not re-read the environment.
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| match glrmask_invariant::env::var(GLRMASK_JSON_SCHEMA_SPLIT_LITERAL_TERMINALS_ENV) {
        Ok(value) => {
            let trimmed = value.trim();
            !trimmed.is_empty()
                && !matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
        }
        Err(_) => false,
    })
}

/// Fold additional-property excluded-key add-backs into the shared terminal
/// instead of emitting one parser alternative per excluded key. Default ON.
/// Disable with GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK=0 (or false/no/off/empty).
pub fn share_additional_addback_choices_enabled() -> bool {
    match glrmask_invariant::env::var("GLRMASK_JSON_SCHEMA_SHARE_AP_ADDBACK") {
        Ok(value) => {
            let trimmed = value.trim();
            !trimmed.is_empty()
                && !matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
        }
        Err(_) => true,
    }
}

/// Literal-choice promotion was an optimization knob in the old importer.  The
/// simple importer leaves choices as written.
pub fn promote_literal_choices_enabled() -> bool {
    false
}
