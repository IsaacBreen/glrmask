use crate::import::ast::{GrammarExpr, Quantifier};

use super::ast::{ArraySchema, SchemaKind};
use super::error::ImportResult;
use super::lower::{
    choice, lit, never, seq, JsonTerminalPartitionClass, Lowerer, JSON_SEPARATOR_WS_REGEX,
};

impl<'a> Lowerer<'a> {
    pub fn lower_array(&mut self, schema: &ArraySchema) -> ImportResult<GrammarExpr> {
        if schema.max_items.is_some_and(|max| max < schema.min_items) {
            return Ok(never());
        }

        // A patterned or recognized-format string item is most useful as one
        // lexical unit with its enclosing array punctuation. This path is
        // deliberately restricted to explicit string-only items: an untyped
        // `pattern` or `format` schema still permits non-string JSON values.
        if !self.dynamic_value_enabled() && schema.prefix_items.is_empty() {
            let isolated = self.with_terminal_partition_class(
                JsonTerminalPartitionClass::Pattern,
                |lowerer| -> ImportResult<Option<GrammarExpr>> {
                    let Some((item, repeat_complexity, prefer_grammar_level_repetition)) =
                        lowerer.lower_isolated_array_string_item_expr(&schema.items)?
                    else {
                        return Ok(None);
                    };
                    if prefer_grammar_level_repetition {
                        return Ok(None);
                    }
                    if lowerer.should_terminalize_whole_isolated_array(
                        repeat_complexity,
                        schema.max_items,
                    ) {
                        Ok(Some(lowerer.isolated_homogeneous_array_terminal(
                            item,
                            schema.min_items,
                            schema.max_items,
                        )))
                    } else if glrmask_invariant::env::var_os(
                        "GLRMASK_DISABLE_CONTEXTUAL_ARRAY_TERMINALS",
                    )
                    .is_some()
                        || !lowerer
                            .should_contextualize_isolated_array_item(repeat_complexity)
                    {
                        Ok(None)
                    } else {
                        Ok(Some(lowerer.contextualized_homogeneous_array_terminals(
                            item,
                            schema.min_items,
                            schema.max_items,
                        )))
                    }
                },
            )?;
            if let Some(expr) = isolated {
                return Ok(expr);
            }
        }

        if !self.dynamic_value_enabled()
            && schema.prefix_items.is_empty()
            && let Some(max) = schema.max_items
            && max >= 2
            && Self::plain_string_array_item(&schema.items).is_some()
            && self.should_terminalize_bounded_scalar_array(max)
                && let Some((item, partition_class)) =
                    self.lower_inline_bounded_array_string_item_expr(&schema.items)?
            {
                return Ok(self.with_terminal_partition_class(partition_class, |lowerer| {
                    lowerer.bounded_homogeneous_array_terminal(item, schema.min_items, max)
                }));
            }
        if !self.dynamic_value_enabled()
            && schema.prefix_items.is_empty()
            && schema.min_items == 0
            && schema.max_items.is_none()
            && let Some((item, partition_class)) =
                self.lower_inline_bounded_array_string_item_expr(&schema.items)?
        {
            return Ok(self.with_terminal_partition_class(partition_class, |lowerer| {
                lowerer.unbounded_homogeneous_array_terminal(item, 0)
            }));
        }

        let body = if schema.prefix_items.is_empty() {
            let item = self.lower_value_schema(&schema.items)?;
            self.array_body(item, schema.min_items, schema.max_items)
        } else {
            self.lower_tuple_array_body(schema)?
        };
        Ok(seq(vec![lit("["), body, lit("]")]))
    }

    fn should_terminalize_bounded_scalar_array(&self, max_items: usize) -> bool {
        // The dynamic/lazy-string frontend deliberately keeps bounded string
        // residuals symbolic. Folding a bounded array of those items back into
        // one terminal defeats that representation: the lexer has to multiply
        // the item residual by every array position (for example a 25-item
        // array of maxLength=1024 strings). Keep the exact item-count bound in
        // the grammar instead.
        max_items <= self.config.repeat_chunk_size.max(2)
            && !self.lazy_ordinary_bounded_strings()
    }

    fn isolated_homogeneous_array_terminal(
        &mut self,
        item: GrammarExpr,
        min: usize,
        max: Option<usize>,
    ) -> GrammarExpr {
        match max {
            Some(0) => seq(vec![lit("["), lit("]")]),
            Some(max) => self.bounded_homogeneous_array_terminal(item, min, max),
            None => self.unbounded_homogeneous_array_terminal(item, min),
        }
    }

    fn should_terminalize_whole_isolated_array(
        &self,
        repeat_complexity: Option<usize>,
        max_items: Option<usize>,
    ) -> bool {
        let Some(item_complexity) = repeat_complexity else {
            // Unknown-cost bounded repetition must not silently become one
            // enormous terminal.  Small bounded arrays retain the compact
            // whole-array path; unbounded arrays retain their loop-shaped
            // terminal, which does not unroll a finite count.
            return max_items
                .is_none_or(|max| max <= self.config.repeat_chunk_size.max(2));
        };
        let repetitions = max_items.unwrap_or(1).max(1);
        item_complexity.saturating_mul(repetitions)
            <= self.config.pattern_max_length_complexity_limit
    }

    /// Contextual first/next terminals avoid multiplying a moderately costly
    /// item by every bounded array position, but they still duplicate the item
    /// expression once. When one item already exceeds the importer product
    /// budget, keep one ordinary item terminal and enforce the array count at
    /// grammar level instead. This is both smaller and more reusable by bounded
    /// terminal synthesis.
    fn should_contextualize_isolated_array_item(
        &self,
        repeat_complexity: Option<usize>,
    ) -> bool {
        repeat_complexity
            .is_none_or(|item_complexity| {
                item_complexity <= self.config.pattern_max_length_complexity_limit
            })
    }

    /// Keep a costly constrained item contextual without constructing one
    /// whole-array terminal that repeats its DFA at every bounded position.
    /// The first terminal consumes `[` plus the first item; the second consumes
    /// the comma/whitespace separator plus each later item. The item count is
    /// then enforced by grammar-level repetition of the second terminal.
    fn contextualized_homogeneous_array_terminals(
        &mut self,
        item: GrammarExpr,
        min: usize,
        max: Option<usize>,
    ) -> GrammarExpr {
        if max == Some(0) {
            return lit("[]");
        }

        let first_name = self.fresh_rule_name("contextual_array_first_item");
        self.add_terminal_rule(&first_name, seq(vec![lit("["), item.clone()]));

        let next_name = self.fresh_rule_name("contextual_array_next_item");
        self.add_terminal_rule(
            &next_name,
            seq(vec![
                GrammarExpr::RawRegex(format!(r#",{JSON_SEPARATOR_WS_REGEX}"#)),
                item,
            ]),
        );

        let first = super::lower::r(&first_name);
        let next = super::lower::r(&next_name);
        let nonempty = match max {
            Some(max) => seq(vec![
                first,
                GrammarExpr::Quantified(
                    Box::new(next),
                    Quantifier::Range(min.saturating_sub(1), Some(max - 1)),
                ),
                lit("]"),
            ]),
            None => {
                let required = min.saturating_sub(1);
                let mut parts = vec![first];
                if required > 0 {
                    parts.push(GrammarExpr::Quantified(
                        Box::new(next.clone()),
                        Quantifier::Range(required, Some(required)),
                    ));
                }
                parts.push(GrammarExpr::Quantified(Box::new(next), Quantifier::ZeroPlus));
                parts.push(lit("]"));
                seq(parts)
            }
        };

        if min == 0 {
            choice(vec![lit("[]"), nonempty])
        } else {
            nonempty
        }
    }

    fn array_body(&self, item: GrammarExpr, min: usize, max: Option<usize>) -> GrammarExpr {
        match max {
            Some(0) => GrammarExpr::Epsilon,
            Some(max) => GrammarExpr::SeparatedSequence {
                items: vec![(
                    item,
                    Some(Quantifier::Range(min, Some(max))),
                )],
                separator: Box::new(self.item_separator_expr()),
                allow_empty: min == 0,
            },
            None if min == 0 => GrammarExpr::SeparatedSequence {
                items: vec![(item, Some(Quantifier::ZeroPlus))],
                separator: Box::new(self.item_separator_expr()),
                allow_empty: true,
            },
            None => {
                let mut items = (0..min)
                    .map(|_| (item.clone(), None))
                    .collect::<Vec<_>>();
                items.push((item, Some(Quantifier::ZeroPlus)));
                GrammarExpr::SeparatedSequence {
                    items,
                    separator: Box::new(self.item_separator_expr()),
                    allow_empty: false,
                }
            }
        }
    }

    fn bounded_homogeneous_array_terminal(
        &mut self,
        item: GrammarExpr,
        min: usize,
        max: usize,
    ) -> GrammarExpr {
        let separator_item = seq(vec![self.item_separator_expr(), item.clone()]);
        let body = if min == 0 {
            GrammarExpr::Quantified(Box::new(seq(vec![
                item,
                GrammarExpr::Quantified(Box::new(separator_item), Quantifier::Range(0, Some(max - 1))),
            ])), Quantifier::Optional)
        } else {
            seq(vec![
                item,
                GrammarExpr::Quantified(Box::new(separator_item), Quantifier::Range(min - 1, Some(max - 1))),
            ])
        };

        let rule_name = self.fresh_rule_name("bounded_scalar_array");
        self.add_terminal_rule(&rule_name, seq(vec![lit("["), body, lit("]")]));
        super::lower::r(&rule_name)
    }

    fn unbounded_homogeneous_array_terminal(
        &mut self,
        item: GrammarExpr,
        min: usize,
    ) -> GrammarExpr {
        let separator_item = seq(vec![self.item_separator_expr(), item.clone()]);
        // Keep the unbounded tail in the already-established `(+)?` form.
        // An open `{n,}` range over a composite constrained item is not lowered
        // reliably by the terminal grammar path.  Spell the finite required
        // prefix directly, then append zero or more additional items as an
        // optional nonempty tail.
        let mut required_nonempty = vec![item];
        required_nonempty.extend((1..min).map(|_| separator_item.clone()));
        required_nonempty.push(GrammarExpr::Quantified(
            Box::new(GrammarExpr::Quantified(
                Box::new(separator_item),
                Quantifier::OnePlus,
            )),
            Quantifier::Optional,
        ));
        let nonempty = seq(required_nonempty);
        let body = if min == 0 {
            GrammarExpr::Quantified(Box::new(nonempty), Quantifier::Optional)
        } else {
            nonempty
        };

        let rule_name = self.fresh_rule_name("unbounded_scalar_array");
        self.add_terminal_rule(&rule_name, seq(vec![lit("["), body, lit("]")]));
        super::lower::r(&rule_name)
    }

    fn lower_tuple_array_body(&mut self, schema: &ArraySchema) -> ImportResult<GrammarExpr> {
        let tail_allowed = !matches!(schema.items.kind, SchemaKind::Never)
            && schema.max_items.is_none_or(|max| max > schema.prefix_items.len());

        let effective_max = if tail_allowed {
            schema.max_items
        } else {
            Some(schema.max_items.unwrap_or(schema.prefix_items.len()).min(schema.prefix_items.len()))
        };
        if effective_max.is_some_and(|max| max < schema.min_items) {
            return Ok(never());
        }

        let prefix_len = schema.prefix_items.len();
        let finite_prefix_max = effective_max.unwrap_or(prefix_len).min(prefix_len);
        let finite_prefix_min = schema.min_items.min(finite_prefix_max);
        let mut alternatives = Vec::new();

        for len in finite_prefix_min..=finite_prefix_max {
            if len >= schema.min_items {
                alternatives.push(self.fixed_array_items(&schema.prefix_items[..len])?);
            }
        }

        if tail_allowed {
            let tail_max = schema.max_items.map(|max| max.saturating_sub(prefix_len));
            let tail_min = schema.min_items.saturating_sub(prefix_len).max(1);
            let tail = self.lower_value_schema(&schema.items)?;
            if tail_max != Some(0) {
                let mut items = Vec::new();
                for prefix in &schema.prefix_items {
                    items.push((self.lower_value_schema(prefix)?, None));
                }
                items.extend(self.tuple_tail_items(tail, tail_min, tail_max));
                alternatives.push(GrammarExpr::SeparatedSequence {
                    items,
                    separator: Box::new(self.item_separator_expr()),
                    allow_empty: false,
                });
            }
        }

        if alternatives.is_empty() {
            Ok(GrammarExpr::Epsilon)
        } else {
            Ok(choice(alternatives))
        }
    }

    fn fixed_array_items(&mut self, items: &[super::ast::Schema]) -> ImportResult<GrammarExpr> {
        if items.is_empty() {
            return Ok(GrammarExpr::Epsilon);
        }
        Ok(GrammarExpr::SeparatedSequence {
            items: items
                .iter()
                .map(|schema| self.lower_value_schema(schema).map(|expr| (expr, None)))
                .collect::<ImportResult<Vec<_>>>()?,
            separator: Box::new(self.item_separator_expr()),
            allow_empty: false,
        })
    }

    fn tuple_tail_items(
        &self,
        item: GrammarExpr,
        required_min: usize,
        max: Option<usize>,
    ) -> Vec<(GrammarExpr, Option<Quantifier>)> {
        match max {
            Some(0) => Vec::new(),
            Some(max) => vec![(
                item,
                Some(Quantifier::Range(required_min, Some(max))),
            )],
            None if required_min == 0 => vec![(item, Some(Quantifier::ZeroPlus))],
            None => vec![(item, Some(Quantifier::Range(required_min, None)))],
        }
    }
}
