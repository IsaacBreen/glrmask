use super::reference;
use super::{build_lalr_table, follow_is_enough, Rules, States};
use crate::glr::analysis::AnalyzedGrammar;
use crate::glr::table::GLRTable;
use crate::grammar::flat::{GrammarDef, Rule, Symbol, Terminal};

pub(in super::super) fn assert_same_table(grammar: &AnalyzedGrammar) -> bool {
    let (expected, enough) = reference::build(grammar, true);
    let rules = Rules::new(grammar);
    assert_eq!(follow_is_enough(&rules, &States::new(&rules)), enough);
    let table = build_lalr_table(grammar);
    assert_same(&table, &expected, grammar);
    enough
}

fn assert_same(table: &GLRTable, expected: &GLRTable, grammar: &AnalyzedGrammar) {
    assert_eq!(table.num_states, expected.num_states, "{:?}", grammar.rules);
    assert_eq!(table.action, expected.action, "{:?}", grammar.rules);
    assert_eq!(table.goto, expected.goto, "{:?}", grammar.rules);
    assert_eq!(table.advance, expected.advance, "{:?}", grammar.rules);
    assert_eq!(table.rules, expected.rules);
    assert_eq!(table.num_rules, expected.num_rules);
    assert_eq!(table.num_terminals, expected.num_terminals);
    assert_eq!(table.construction, expected.construction);
    assert_eq!(table.admission_policy, expected.admission_policy);
    assert_eq!(table.forwarded_shifts, expected.forwarded_shifts);
    assert_eq!(table.guarded_shift_index.len(), expected.guarded_shift_index.len());
}

fn grammar(rules: Vec<Rule>, num_terminals: u32) -> AnalyzedGrammar {
    AnalyzedGrammar::from_grammar_def(&GrammarDef {
        rules,
        start: 0,
        terminals: (0..num_terminals)
            .map(|id| Terminal::Literal { id, bytes: id.to_be_bytes().to_vec() })
            .collect(),
        ..GrammarDef::default()
    })
}

struct Random(u64);

impl Random {
    fn below(&mut self, limit: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32 % limit
    }
}

/// Loops, empty rules, repeated rules, rules nothing reaches or that never end: all allowed.
#[test]
fn random_grammars_give_the_same_table() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut enough = 0;
    for round in 0..3000 {
        let nonterminals = 1 + random.below(6);
        // More than one word of terminals now and then.
        let num_terminals = if round % 10 == 0 { 63 + random.below(4) } else { 1 + random.below(6) };
        let empty = random.below(3) == 0;
        let mut rules = Vec::new();
        for lhs in 0..nonterminals {
            for _ in 0..1 + random.below(3) {
                let len = if empty { random.below(4) } else { 1 + random.below(3) };
                let rhs = (0..len)
                    .map(|_| {
                        if random.below(5) < 2 {
                            Symbol::Nonterminal(random.below(nonterminals))
                        } else {
                            Symbol::Terminal(random.below(num_terminals))
                        }
                    })
                    .collect();
                rules.push(Rule { lhs, rhs });
            }
        }
        enough += u32::from(assert_same_table(&grammar(rules, num_terminals)));
    }
    // Both ways of filling the table were used.
    assert!(enough > 300 && enough < 2700, "{enough}");
}

/// Long chains of states that only turn out equal from the end backwards.
#[test]
fn equal_tails_are_merged() {
    let mut rules = Vec::new();
    for branch in 0..8 {
        let mut rhs = vec![Symbol::Terminal(1 + branch)];
        rhs.extend((0..40).map(|_| Symbol::Terminal(0)));
        rules.push(Rule { lhs: 0, rhs });
    }
    let grammar = grammar(rules, 9);
    assert_same_table(&grammar);
    // Start, the shared tail with its end, and the accepting state.
    assert_eq!(build_lalr_table(&grammar).num_states, 43);
}
