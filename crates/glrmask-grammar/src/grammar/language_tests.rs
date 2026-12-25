//! Lowering must keep the language of every expression.
//!
//! Small random expressions are lowered to flat rules, and every string of up
//! to [`LONGEST`] letters is compared: the strings the expression describes
//! (worked out here straight from what each operator means) against the strings
//! the rules derive.

use std::collections::{BTreeMap, BTreeSet};

use crate::grammar::ast::{lower, GrammarExpr, NamedGrammar, NamedRule, Quantifier};
use crate::grammar::factoring::factor_named_grammar;
use crate::grammar::flat::{GrammarDef, Symbol, Terminal};
use crate::grammar::glrm::to_glrm_v1;
use crate::grammar::named_simplify::simplify_named_grammar_expressions;

const LONGEST: usize = 4;

type Language = BTreeSet<Vec<u8>>;

fn epsilon() -> Language {
    Language::from([Vec::new()])
}

fn joined(left: &Language, right: &Language) -> Language {
    let mut out = Language::new();
    for a in left {
        for b in right {
            if a.len() + b.len() <= LONGEST {
                out.insert([a.as_slice(), b].concat());
            }
        }
    }
    out
}

/// Between `min` and `max` copies.
fn repeated(one: &Language, min: usize, max: Option<usize>) -> Language {
    let mut copies = epsilon();
    for _ in 0..min {
        copies = joined(&copies, one);
    }
    let mut out = copies.clone();
    // Copies that add no letters add no strings, so LONGEST more are enough.
    for _ in min..max.unwrap_or(min + LONGEST).min(min + LONGEST) {
        copies = joined(&copies, one);
        out.extend(copies.iter().cloned());
    }
    out
}

fn bounds(quantifier: &Quantifier) -> (usize, Option<usize>) {
    match quantifier {
        Quantifier::Optional => (0, Some(1)),
        Quantifier::ZeroPlus => (0, None),
        Quantifier::OnePlus => (1, None),
        Quantifier::Range(min, max) => (*min, *max),
    }
}

/// The strings an expression describes.
fn described(expr: &GrammarExpr, rules: &BTreeMap<&str, &GrammarExpr>) -> Language {
    match expr {
        GrammarExpr::Epsilon => epsilon(),
        GrammarExpr::Literal(bytes) => Language::from([bytes.clone()]),
        GrammarExpr::Ref(name) => described(rules[name.as_str()], rules),
        GrammarExpr::Grouped(inner) => described(inner, rules),
        GrammarExpr::Sequence(parts) => parts
            .iter()
            .fold(epsilon(), |left, part| joined(&left, &described(part, rules))),
        GrammarExpr::Choice(options) => {
            options.iter().flat_map(|option| described(option, rules)).collect()
        }
        GrammarExpr::Quantified(inner, quantifier) => {
            let (min, max) = bounds(quantifier);
            repeated(&described(inner, rules), min, max)
        }
        GrammarExpr::SeparatedSequence { items, separator, allow_empty } => {
            let separator = described(separator, rules);
            // The strings so far, and whether every item so far can be left out.
            let mut present = Language::new();
            let mut absent = true;
            for (item, quantifier) in items {
                let (min, max) = quantifier.as_ref().map_or((1, Some(1)), bounds);
                let mut one = described(item, rules);
                let can_be_absent = one.remove(&Vec::new()) || min == 0;
                let pair = joined(&separator, &one);
                let min = min.max(1);
                let item = joined(&one, &repeated(&pair, min - 1, max.map(|max| max - 1)));
                let mut next = joined(&joined(&present, &separator), &item);
                if absent {
                    next.extend(item);
                }
                if can_be_absent {
                    next.extend(present);
                }
                present = next;
                absent &= can_be_absent;
            }
            if absent && *allow_empty {
                present.insert(Vec::new());
            }
            present
        }
        other => unreachable!("not generated here: {other:?}"),
    }
}

/// The strings the flat rules derive from the start symbol.
fn derived(grammar: &GrammarDef) -> Language {
    let terminals = grammar
        .terminals
        .iter()
        .map(|terminal| match terminal {
            Terminal::Literal { id, bytes } => (*id, Language::from([bytes.clone()])),
            other => unreachable!("only literals are generated here: {other:?}"),
        })
        .collect::<BTreeMap<_, _>>();
    let mut languages = BTreeMap::<u32, Language>::new();
    loop {
        let mut grew = false;
        for rule in &grammar.rules {
            let strings = rule.rhs.iter().fold(epsilon(), |left, symbol| match symbol {
                Symbol::Terminal(id) => joined(&left, &terminals[id]),
                Symbol::Nonterminal(id) => {
                    languages.get(id).map_or_else(Language::new, |right| joined(&left, right))
                }
            });
            let known = languages.entry(rule.lhs).or_default();
            let before = known.len();
            known.extend(strings);
            grew |= known.len() > before;
        }
        if !grew {
            return languages.remove(&grammar.start).unwrap_or_default();
        }
    }
}

fn grammar(rules: Vec<(&str, GrammarExpr)>) -> NamedGrammar {
    NamedGrammar {
        rules: rules
            .into_iter()
            .map(|(name, expr)| NamedRule {
                name: name.to_string(),
                expr,
                is_terminal: false,
                is_internal: false,
            })
            .collect(),
        start: "start".to_string(),
        ignore: None,
        lexer_partitions: Default::default(),
        lexer_literal_partitions: Default::default(),
        default_lexer_partition: None,
    }
}

fn shown(language: &Language) -> Vec<String> {
    language.iter().map(|string| String::from_utf8_lossy(string).into_owned()).collect()
}

/// What lowering got wrong, or nothing.
fn mistake(grammar: &NamedGrammar) -> Option<String> {
    let rules = grammar.rules.iter().map(|rule| (rule.name.as_str(), &rule.expr)).collect();
    let right = described(&GrammarExpr::Ref("start".to_string()), &rules);
    let mut simplified = grammar.clone();
    simplify_named_grammar_expressions(&mut simplified);
    for (how, lowered) in [
        ("lowered", lower(grammar)),
        ("factored and lowered", lower(&factor_named_grammar(grammar.clone()))),
        ("simplified and lowered", lower(&simplified)),
    ] {
        let got = derived(&lowered.expect("small grammars lower"));
        if got != right {
            return Some(format!(
                "{how}: too many {:?}, missing {:?}, in\n{}",
                shown(&got.difference(&right).cloned().collect()),
                shown(&right.difference(&got).cloned().collect()),
                to_glrm_v1(grammar).unwrap_or_else(|_| format!("{:?}", grammar.rules)),
            ));
        }
    }
    None
}

fn check(rules: Vec<(&str, GrammarExpr)>) {
    if let Some(mistake) = mistake(&grammar(rules)) {
        panic!("{mistake}");
    }
}

fn letter(text: &str) -> GrammarExpr {
    GrammarExpr::Literal(text.as_bytes().to_vec())
}

fn times(expr: GrammarExpr, quantifier: Quantifier) -> GrammarExpr {
    GrammarExpr::Quantified(Box::new(expr), quantifier)
}

/// `"a" ("b" | "c"*)` once accepted `abcc`: the choice and the repeat shared one
/// nonterminal, so the repeat could go on after any of the choice's options.
#[test]
fn a_repeat_inside_a_choice_repeats_only_itself() {
    for quantifier in [
        Quantifier::ZeroPlus,
        Quantifier::OnePlus,
        Quantifier::Range(2, None),
        Quantifier::Range(0, Some(3)),
    ] {
        let repeat = times(letter("c"), quantifier);
        let choices = [
            GrammarExpr::Choice(vec![letter("b"), repeat.clone()]),
            GrammarExpr::Choice(vec![repeat.clone(), letter("b")]),
            GrammarExpr::Choice(vec![
                letter("b"),
                GrammarExpr::Grouped(Box::new(GrammarExpr::Choice(vec![repeat.clone()]))),
            ]),
            GrammarExpr::Choice(vec![letter("b"), times(repeat.clone(), Quantifier::Optional)]),
            times(
                GrammarExpr::Choice(vec![letter("b"), repeat.clone()]),
                Quantifier::Optional,
            ),
            GrammarExpr::Choice(vec![times(letter("b"), Quantifier::OnePlus), repeat]),
        ];
        for choice in choices {
            check(vec![("start", GrammarExpr::Sequence(vec![letter("a"), choice.clone()]))]);
            check(vec![("start", choice.clone())]);
            check(vec![
                ("start", GrammarExpr::Sequence(vec![letter("a"), GrammarExpr::Ref("x".into())])),
                ("x", choice.clone()),
            ]);
            // Items of a separated list are lowered without their empty string.
            for allow_empty in [false, true] {
                check(vec![(
                    "start",
                    GrammarExpr::SeparatedSequence {
                        items: vec![(choice.clone(), None), (letter("a"), Some(Quantifier::Optional))],
                        separator: Box::new(letter(",")),
                        allow_empty,
                    },
                )]);
            }
        }
    }
}

/// `"a"{2,}` once turned the shared rule for "`a` or nothing" into "any number
/// of `a`", for every other bounded repeat of `a` in the grammar.
#[test]
fn an_open_repeat_leaves_bounded_repeats_alone() {
    for most in 1..=3 {
        for least in 0..=2 {
            let open = times(letter("a"), Quantifier::Range(least, None));
            let bounded = times(letter("a"), Quantifier::Range(0, Some(most)));
            check(vec![(
                "start",
                GrammarExpr::Choice(vec![
                    GrammarExpr::Sequence(vec![letter("b"), open.clone()]),
                    GrammarExpr::Sequence(vec![letter("c"), bounded.clone()]),
                ]),
            )]);
            check(vec![(
                "start",
                GrammarExpr::Choice(vec![
                    GrammarExpr::Sequence(vec![letter("c"), bounded]),
                    GrammarExpr::Sequence(vec![letter("b"), open]),
                ]),
            )]);
        }
    }
}

struct Random(u64);

impl Random {
    /// A number below `limit` (splitmix64).
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((mixed ^ (mixed >> 31)) % limit as u64) as usize
    }

    fn quantifier(&mut self) -> Quantifier {
        match self.below(6) {
            0 => Quantifier::Optional,
            1 | 2 => Quantifier::ZeroPlus,
            3 => Quantifier::OnePlus,
            _ => {
                let min = self.below(3);
                let max = (self.below(3) > 0).then(|| (min + self.below(3)).max(1));
                Quantifier::Range(min, max)
            }
        }
    }

    fn expr(&mut self, depth: usize, names: &[&str]) -> GrammarExpr {
        if depth == 0 || self.below(5) == 0 {
            return match self.below(12) {
                0 => GrammarExpr::Epsilon,
                1..=3 if !names.is_empty() => {
                    GrammarExpr::Ref(names[self.below(names.len())].to_string())
                }
                _ => letter(["a", "b", "c"][self.below(3)]),
            };
        }
        let many = 1 + self.below(3);
        match self.below(9) {
            0..=2 => {
                GrammarExpr::Choice((0..many).map(|_| self.expr(depth - 1, names)).collect())
            }
            3 | 4 => {
                GrammarExpr::Sequence((0..many).map(|_| self.expr(depth - 1, names)).collect())
            }
            5 => GrammarExpr::Grouped(Box::new(self.expr(depth - 1, names))),
            6 => {
                let items = (0..many).map(|_| self.item(depth - 1, names)).collect();
                GrammarExpr::SeparatedSequence {
                    items,
                    separator: Box::new(letter(",")),
                    allow_empty: self.below(2) == 0,
                }
            }
            _ => {
                let quantifier = self.quantifier();
                times(self.expr(depth - 1, names), quantifier)
            }
        }
    }

    /// An item of a separated list: never one that is always empty, and counted
    /// only when it can't be empty (an empty copy has no agreed meaning there).
    fn item(&mut self, depth: usize, names: &[&str]) -> (GrammarExpr, Option<Quantifier>) {
        let expr = GrammarExpr::Choice(vec![letter("a"), self.expr(depth, names)]);
        let quantifier = match self.below(3) {
            0 => None,
            1 => Some(Quantifier::Optional),
            _ => Some(Quantifier::ZeroPlus),
        };
        (expr, quantifier)
    }
}

/// Whether an item of a separated list counts copies that may be empty, in a way
/// that their number matters. Whether such a copy counts is not settled, so the
/// random test leaves these grammars out.
fn counts_empty_copies(
    expr: &GrammarExpr,
    rules: &BTreeMap<&str, &GrammarExpr>,
    in_item: bool,
) -> bool {
    match expr {
        GrammarExpr::Ref(name) => counts_empty_copies(rules[name.as_str()], rules, in_item),
        GrammarExpr::Grouped(inner) => counts_empty_copies(inner, rules, in_item),
        GrammarExpr::Sequence(parts) | GrammarExpr::Choice(parts) => {
            parts.iter().any(|part| counts_empty_copies(part, rules, in_item))
        }
        GrammarExpr::Quantified(inner, quantifier) => {
            let counted = matches!(quantifier, Quantifier::Range(2.., _) | Quantifier::Range(_, None));
            in_item && counted && described(inner, rules).contains(&Vec::new())
                || counts_empty_copies(inner, rules, in_item)
        }
        GrammarExpr::SeparatedSequence { items, .. } => {
            items.iter().any(|(item, _)| counts_empty_copies(item, rules, true))
        }
        _ => false,
    }
}

#[test]
fn random_expressions_keep_their_language() {
    let mut random = Random(6);
    let mut checked = 0;
    for _ in 0..3000 {
        let inner = random.expr(2, &[]);
        let outer = random.expr(3, &["inner"]);
        let start = random.expr(3, &["inner", "outer"]);
        let rules = BTreeMap::from([("inner", &inner), ("outer", &outer)]);
        if !counts_empty_copies(&start, &rules, false) {
            check(vec![("start", start), ("inner", inner), ("outer", outer)]);
            checked += 1;
        }
    }
    assert!(checked > 2500, "only {checked}");
}
