//! Numbers for the lexer expressions of terminal rules.
//!
//! A grammar made from a schema can hold tens of thousands of terminals built
//! from a few distinct parts. Some passes only ask which of them have equal
//! expressions. Numbering every distinct part once answers that without making,
//! copying or hashing whole expression trees.

use super::*;

/// For every rule of `grammar`, in order, a number for its lexer expression.
/// Two rules have the same number exactly when [`resolved_named_terminal_exprs`]
/// gives them equal expressions; rules it leaves out have none. Fails where it
/// fails, with the same error. Rule names must be unique.
pub fn number_terminal_exprs(grammar: &NamedGrammar) -> Result<Vec<Option<u32>>, GlrMaskError> {
    let mut numbers = ExprNumbers::new(grammar);
    grammar
        .rules
        .iter()
        .map(|rule| {
            if !rule.is_terminal
                || rule.is_internal
                || matches!(
                    rule.expr,
                    GrammarExpr::SpecialToken(_)
                        | GrammarExpr::SpecialTokenRange(_, _)
                        | GrammarExpr::MarkerProbe(_)
                )
            {
                return Ok(None);
            }
            numbers.terminal(&rule.name).map(Some)
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Progress {
    Waiting,
    Open,
    Done(u32),
}

/// First word of a composite part. The words after it are the numbers of its
/// parts, or its repeat counts, so equal words mean equal expressions.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Tag {
    Sequence,
    Choice,
    Exclude,
    Intersect,
    Repeat,
    Shared,
}

const EPSILON: u32 = 0;

struct ExprNumbers<'a> {
    terminals: FxHashMap<&'a str, (&'a GrammarExpr, Progress)>,
    patterns: FxHashMap<&'a str, u32>,
    strings: FxHashMap<Box<[u8]>, u32>,
    classes: FxHashMap<U8Set, u32>,
    automata: FxHashMap<Arc<LexerDFA>, u32>,
    composites: FxHashMap<Box<[u32]>, u32>,
    /// Words of the composites being numbered, innermost last.
    words: Vec<u32>,
    count: u32,
    /// Terminals being numbered, innermost last.
    open: Vec<&'a str>,
    /// What `converted` needs, made at its first call.
    bodies: FxHashMap<String, &'a GrammarExpr>,
    resolved: FxHashMap<String, Arc<Expr>>,
}

impl<'a> ExprNumbers<'a> {
    fn new(grammar: &'a NamedGrammar) -> Self {
        Self {
            terminals: grammar
                .rules
                .iter()
                .filter(|rule| rule.is_terminal)
                .map(|rule| (rule.name.as_str(), (&rule.expr, Progress::Waiting)))
                .collect(),
            patterns: FxHashMap::default(),
            strings: FxHashMap::default(),
            classes: FxHashMap::default(),
            automata: FxHashMap::default(),
            composites: FxHashMap::default(),
            words: Vec::new(),
            count: EPSILON + 1,
            open: Vec::new(),
            bodies: FxHashMap::default(),
            resolved: FxHashMap::default(),
        }
    }

    fn terminal(&mut self, name: &'a str) -> Result<u32, GlrMaskError> {
        let Some((body, progress)) = self.terminals.get_mut(name) else {
            return Err(GlrMaskError::GrammarParse(format!(
                "terminal refers to {name}, which is not a terminal rule"
            )));
        };
        match progress {
            Progress::Done(number) => return Ok(*number),
            Progress::Open => {
                return Err(GlrMaskError::GrammarParse(format!(
                    "cycle detected in terminal rule references: {name}"
                )));
            }
            Progress::Waiting => {}
        }
        *progress = Progress::Open;
        let body = *body;
        self.open.push(name);
        let number = self.source(body)?;
        self.open.pop();
        self.terminals.get_mut(name).expect("found above").1 = Progress::Done(number);
        Ok(number)
    }

    /// The number of the expression that `grammar_expr_to_expr` makes of `source`.
    fn source(&mut self, source: &'a GrammarExpr) -> Result<u32, GlrMaskError> {
        Ok(match source {
            GrammarExpr::Epsilon => EPSILON,
            GrammarExpr::Grouped(inner) => self.source(inner)?,
            GrammarExpr::Literal(bytes) => self.string(bytes),
            GrammarExpr::LexerDfa(dfa) => self.automaton(dfa),
            GrammarExpr::AnyByte => self.class(U8Set::from_range(0, 255)),
            GrammarExpr::RawRegex(pattern) => {
                if let Some(&number) = self.patterns.get(pattern.as_str()) {
                    return Ok(number);
                }
                let number = self.expr(&parse_regex(pattern, true));
                self.patterns.insert(pattern, number);
                number
            }
            GrammarExpr::Ref(name) => {
                let terminal = self.terminal(name)?;
                self.composite(Tag::Shared, [terminal])
            }
            GrammarExpr::Sequence(parts) | GrammarExpr::Choice(parts) if parts.len() == 1 => {
                self.source(&parts[0])?
            }
            GrammarExpr::Sequence(parts) => self.sources(Tag::Sequence, parts)?,
            GrammarExpr::Choice(parts) => self.sources(Tag::Choice, parts)?,
            GrammarExpr::Exclude { expr, exclude } => {
                let parts = [self.source(expr)?, self.source(exclude)?];
                self.composite(Tag::Exclude, parts)
            }
            GrammarExpr::Intersect { expr, intersect } => {
                let parts = [self.source(expr)?, self.source(intersect)?];
                self.composite(Tag::Intersect, parts)
            }
            GrammarExpr::Quantified(inner, quantifier) => {
                let inner = self.source(inner)?;
                self.repeat(inner, quantifier.min(), quantifier.max())
            }
            GrammarExpr::CharClass { def, negate, utf8 } => {
                self.expr(&parse_regex(&char_class_pattern(def, *negate), *utf8))
            }
            GrammarExpr::Shortest(_)
            | GrammarExpr::ExprNFA(_)
            | GrammarExpr::SeparatedSequence { .. }
            | GrammarExpr::SpecialToken(_)
            | GrammarExpr::SpecialTokenRange(_, _)
            | GrammarExpr::MarkerProbe(_) => self.converted(source)?,
        })
    }

    /// The rare sources whose expression is not simply made of their parts'.
    fn converted(&mut self, source: &'a GrammarExpr) -> Result<u32, GlrMaskError> {
        if self.bodies.is_empty() {
            let bodies = self.terminals.iter().map(|(name, (body, _))| ((*name).to_owned(), *body));
            self.bodies = bodies.collect();
        }
        let mut open = self.open.iter().map(|name| (*name).to_owned()).collect::<HashSet<_>>();
        let expr = grammar_expr_to_expr(source, &self.bodies, &mut self.resolved, &mut open)?;
        Ok(self.expr(&expr))
    }

    fn expr(&mut self, expr: &Expr) -> u32 {
        match expr {
            Expr::Epsilon => EPSILON,
            Expr::U8Seq(bytes) => self.string(bytes),
            Expr::U8Class(class) => self.class(*class),
            Expr::Dfa(dfa) => self.automaton(dfa),
            Expr::Shared(shared) => {
                let shared = self.expr(shared);
                self.composite(Tag::Shared, [shared])
            }
            Expr::Seq(parts) => self.exprs(Tag::Sequence, parts),
            Expr::Choice(parts) => self.exprs(Tag::Choice, parts),
            Expr::Exclude { expr, exclude } => {
                let parts = [self.expr(expr), self.expr(exclude)];
                self.composite(Tag::Exclude, parts)
            }
            Expr::Intersect { expr, intersect } => {
                let parts = [self.expr(expr), self.expr(intersect)];
                self.composite(Tag::Intersect, parts)
            }
            Expr::Repeat { expr, min, max } => {
                let inner = self.expr(expr);
                self.repeat(inner, *min, *max)
            }
        }
    }

    fn sources(&mut self, tag: Tag, parts: &'a [GrammarExpr]) -> Result<u32, GlrMaskError> {
        let start = self.words.len();
        self.words.push(tag as u32);
        for part in parts {
            let number = self.source(part)?;
            self.words.push(number);
        }
        Ok(self.last_words(start))
    }

    fn exprs(&mut self, tag: Tag, parts: &[Expr]) -> u32 {
        let start = self.words.len();
        self.words.push(tag as u32);
        for part in parts {
            let number = self.expr(part);
            self.words.push(number);
        }
        self.last_words(start)
    }

    fn repeat(&mut self, inner: u32, min: usize, max: Option<usize>) -> u32 {
        let halves = |count: usize| [count as u32, (count as u64 >> 32) as u32];
        let ([min, min_high], [max_low, max_high]) = (halves(min), halves(max.unwrap_or(0)));
        self.composite(Tag::Repeat, [inner, min, min_high, max.is_some() as u32, max_low, max_high])
    }

    fn composite<const N: usize>(&mut self, tag: Tag, words: [u32; N]) -> u32 {
        let start = self.words.len();
        self.words.push(tag as u32);
        self.words.extend(words);
        self.last_words(start)
    }

    fn last_words(&mut self, start: usize) -> u32 {
        let words = &self.words[start..];
        let number = number(&mut self.composites, words, || words.into(), &mut self.count);
        self.words.truncate(start);
        number
    }

    fn string(&mut self, bytes: &[u8]) -> u32 {
        number(&mut self.strings, bytes, || bytes.into(), &mut self.count)
    }

    fn class(&mut self, class: U8Set) -> u32 {
        number(&mut self.classes, &class, || class, &mut self.count)
    }

    fn automaton(&mut self, dfa: &Arc<LexerDFA>) -> u32 {
        number(&mut self.automata, dfa, || dfa.clone(), &mut self.count)
    }
}

/// The number `key` has in `numbers`, or the next free one for a new key.
fn number<K, Q>(
    numbers: &mut FxHashMap<K, u32>,
    key: &Q,
    owned: impl FnOnce() -> K,
    count: &mut u32,
) -> u32
where
    K: std::borrow::Borrow<Q> + Eq + Hash,
    Q: Eq + Hash + ?Sized,
{
    if let Some(&number) = numbers.get(key) {
        return number;
    }
    let number = *count;
    *count += 1;
    numbers.insert(owned(), number);
    number
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grammar(terminals: Vec<(&str, GrammarExpr, bool)>) -> NamedGrammar {
        NamedGrammar {
            rules: terminals
                .into_iter()
                .map(|(name, expr, is_internal)| NamedRule {
                    name: name.to_owned(),
                    expr,
                    is_terminal: true,
                    is_internal,
                })
                .collect(),
            start: "start".to_owned(),
            ignore: None,
            lexer_partitions: Default::default(),
            lexer_literal_partitions: Default::default(),
            default_lexer_partition: None,
        }
    }

    fn assert_numbers_mean_equal_exprs(grammar: &NamedGrammar) {
        let numbers = number_terminal_exprs(grammar).unwrap();
        let exprs = resolved_named_terminal_exprs(grammar).unwrap();
        let exprs = grammar.rules.iter().map(|rule| exprs.get(&rule.name)).collect::<Vec<_>>();
        for (i, a) in exprs.iter().enumerate() {
            assert_eq!(a.is_some(), numbers[i].is_some(), "{}", grammar.rules[i].name);
            for (j, b) in exprs.iter().enumerate() {
                let names = (&grammar.rules[i].name, &grammar.rules[j].name);
                assert_eq!(a == b, numbers[i] == numbers[j], "{names:?}");
            }
        }
    }

    #[test]
    fn numbers_are_equal_exactly_when_expressions_are() {
        let lit = |text: &str| GrammarExpr::Literal(text.as_bytes().to_vec());
        let regex = |text: &str| GrammarExpr::RawRegex(text.to_owned());
        let r = |name: &str| GrammarExpr::Ref(name.to_owned());
        let times = |expr: GrammarExpr, min, max| {
            GrammarExpr::Quantified(Box::new(expr), Quantifier::Range(min, max))
        };
        let many = |expr: GrammarExpr, quantifier| {
            GrammarExpr::Quantified(Box::new(expr), quantifier)
        };
        let class = |def: &str, negate, utf8| GrammarExpr::CharClass {
            def: def.to_owned(),
            negate,
            utf8,
        };
        let less = |a: GrammarExpr, b: GrammarExpr| GrammarExpr::Exclude {
            expr: Box::new(a),
            exclude: Box::new(b),
        };
        let both = |a: GrammarExpr, b: GrammarExpr| GrammarExpr::Intersect {
            expr: Box::new(a),
            intersect: Box::new(b),
        };
        let sources = vec![
            GrammarExpr::Epsilon,
            GrammarExpr::AnyByte,
            regex(r"[\x00-\xff]"),
            lit(""),
            lit("a"),
            regex("a"),
            regex("ab"),
            lit("ab"),
            regex("[ab]"),
            regex("a|b"),
            class("ab", false, true),
            class("ab", false, false),
            class("ab", true, true),
            GrammarExpr::Grouped(Box::new(lit("ab"))),
            GrammarExpr::Sequence(vec![lit("ab")]),
            GrammarExpr::Sequence(vec![lit("a"), lit("b")]),
            GrammarExpr::Sequence(vec![lit("b"), lit("a")]),
            GrammarExpr::Sequence(vec![]),
            GrammarExpr::Choice(vec![]),
            GrammarExpr::Choice(vec![lit("ab")]),
            GrammarExpr::Choice(vec![lit("a"), lit("b")]),
            GrammarExpr::Sequence(vec![GrammarExpr::Sequence(vec![lit("a"), lit("b")]), lit("c")]),
            GrammarExpr::Sequence(vec![lit("a"), GrammarExpr::Sequence(vec![lit("b"), lit("c")])]),
            GrammarExpr::Sequence(vec![lit("a"), lit("b"), lit("c")]),
            r("part"),
            r("same_part"),
            r("other_part"),
            GrammarExpr::Sequence(vec![r("part"), lit("b")]),
            GrammarExpr::Sequence(vec![r("same_part"), lit("b")]),
            GrammarExpr::Sequence(vec![r("other_part"), lit("b")]),
            many(lit("a"), Quantifier::Optional),
            times(lit("a"), 0, Some(1)),
            many(lit("a"), Quantifier::ZeroPlus),
            times(lit("a"), 0, None),
            many(lit("a"), Quantifier::OnePlus),
            times(lit("a"), 1, None),
            times(lit("a"), 1, Some(1)),
            times(lit("a"), 0, Some(0)),
            times(lit("a"), 2, Some(3)),
            times(lit("a"), 3, Some(2)),
            times(lit("a"), 1 << 33, None),
            times(lit("a"), 2, None),
            regex("a*"),
            regex("a{2,3}"),
            less(regex("[a-z]+"), lit("ab")),
            less(lit("ab"), regex("[a-z]+")),
            both(regex("[a-z]+"), lit("ab")),
            both(lit("ab"), regex("[a-z]+")),
            GrammarExpr::Shortest(Box::new(regex("a+"))),
            GrammarExpr::Shortest(Box::new(many(lit("a"), Quantifier::OnePlus))),
            GrammarExpr::Shortest(Box::new(r("part"))),
        ];
        let names = (0..sources.len()).map(|index| format!("T{index}")).collect::<Vec<_>>();
        let mut rules = vec![
            ("part", regex("[a-c]"), true),
            ("same_part", regex("[a-c]"), true),
            ("other_part", regex("[a-d]"), true),
        ];
        rules.extend(names.iter().zip(sources).map(|(name, expr)| (name.as_str(), expr, false)));
        assert_numbers_mean_equal_exprs(&grammar(rules));
    }

    #[test]
    fn failures_are_the_same_as_when_resolving() {
        let r = |name: &str| GrammarExpr::Ref(name.to_owned());
        let cases = [
            vec![("A", r("missing"), false)],
            vec![("A", r("B"), false), ("B", r("A"), true)],
            vec![("A", GrammarExpr::Shortest(Box::new(r("A"))), false)],
            vec![("A", GrammarExpr::Sequence(vec![GrammarExpr::SpecialToken(3), r("x")]), false)],
            vec![("A", r("B"), false), ("B", GrammarExpr::SpecialToken(3), false)],
        ];
        for rules in cases {
            let grammar = grammar(rules);
            let expected = resolved_named_terminal_exprs(&grammar).unwrap_err().to_string();
            assert_eq!(number_terminal_exprs(&grammar).unwrap_err().to_string(), expected);
        }
    }
}
