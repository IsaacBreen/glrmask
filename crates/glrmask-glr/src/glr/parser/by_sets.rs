//! Parser steps for many top states at once, on numbered sets of stacks.
//!
//! After a comma in a big JSON object the parser can be in a hundred states, one
//! for each key that may follow. Taking such a graph apart state by state and
//! merging the results costs far more than the step itself. As [`Stacks`] every
//! part of the graph is a number, so what the branches share is stepped once.
use std::cell::RefCell;

use super::*;
use crate::ds::leveled_gss::{KNOBS, Nodes, within};
use crate::glr::stacks::{Set, Stacks};

/// With fewer top states the steps on the graph itself are as fast.
const MANY_TOPS: usize = 8;

/// Whether these steps are worth it for `gss`.
pub(super) fn pays(gss: &ParserGSS) -> bool {
    gss.top_value_count() >= MANY_TOPS
}

/// With fewer top states, a step that branches is still faster on sets if the
/// stacks have no more states than this. On deeper ones the graph can be far
/// better: the sets are made from all of it, and forget what its parts know of
/// each other. But where the parts know little, it can also be far worse.
const SHALLOW: u32 = 8;

/// So on deep stacks the graph goes first, for this many steps of its joins and
/// comparisons. With HTML tags that may stay open, 40 aren't always enough. More
/// than needed only delay the sets where the graph is the worse one.
#[allow(dead_code)]
const TRY: usize = 64;

pub fn tidied(gss: ParserGSS) -> ParserGSS {
    if crate::ds::leveled_gss::untidy() { gss.tidied() } else { gss }
}

/// A step that branches.
pub(super) fn advance_where_it_branches(table: &GLRTable, gss: ParserGSS, token: TerminalID) -> ParserGSS {
    let deep = KNOBS.tries > 0 && gss.max_depth() > SHALLOW && gss.max_depth() <= MAX_DEPTH;
    if deep
        && !pays(&gss)
        && let Some(shifted) = within(KNOBS.tries, || advance_nondeterministically(table, gss.clone(), token))
    {
        return tidied(shifted);
    }
    advance(table, &gss, token).unwrap_or_else(|| tidied(advance_nondeterministically(table, gss, token)))
}

/// With more sets than this the steps on the graph itself take over.
const MAX_SETS: usize = 1 << 16;

/// So they do for stacks with more states than this. They only touch the top of
/// a stack, while the sets are made from all of it, in every step.
const MAX_DEPTH: u32 = 1_000;

struct Work {
    stacks: Stacks,
    nodes: Nodes<u32, Set>,
}

thread_local! {
    /// The memory of these steps. It is empty between them. Only a pointer is
    /// kept here: a library that is loaded late, as Python does it, gets little
    /// more than a kilobyte for all its thread-locals on some systems.
    static WORK: RefCell<Option<Box<Work>>> = const { RefCell::new(None) };
}

/// Call `f` with the set of `gss`. `None` if it has several accumulators, is too
/// deep or becomes too many sets.
fn with_set<R>(
    table: &GLRTable, gss: &ParserGSS,
    f: impl FnOnce(&mut Work, TerminalsDisallowed, Set) -> R,
) -> Option<R> {
    if gss.max_depth() > MAX_DEPTH {
        return None;
    }
    WORK.with_borrow_mut(|work| {
        let work: &mut Work = work.get_or_insert_with(|| {
            Box::new(Work { stacks: Stacks::new(), nodes: Nodes::default() })
        });
        work.stacks.clear(table, MAX_SETS);
        // Nodes are still here if the last step panicked.
        work.nodes.clear();
        let result = work
            .stacks
            .import_keeping(gss, &mut work.nodes)
            .map(|(accumulator, set)| f(work, accumulator, set));
        work.nodes.clear();
        result.filter(|_| !work.stacks.full())
    })
}

/// The stacks after `token`.
pub(super) fn advance(table: &GLRTable, gss: &ParserGSS, token: TerminalID) -> Option<ParserGSS> {
    with_set(table, gss, |Work { stacks, nodes }, accumulator, set| {
        let after = stacks.advance(table, set, token);
        stacks.export(after, accumulator, nodes)
    })
}

/// The ones of `terminals` that some stack advances on.
pub(super) fn admissible(table: &GLRTable, gss: &ParserGSS, terminals: &BitSet) -> Option<BitSet> {
    let end = table.num_terminals as usize;
    if table.advance.len() != table.num_states as usize || terminals.contains(end) {
        return None;
    }
    with_set(table, gss, |Work { stacks, .. }, _, set| {
        let takes = stacks.takes(table, set, terminals.words());
        let mut admitted = BitSet::new(terminals.len());
        for (admitted, takes) in admitted.words_mut().iter_mut().zip(&takes) {
            *admitted = *takes;
        }
        admitted
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glr::analysis::AnalyzedGrammar;
    use crate::grammar::flat::{GrammarDef, Rule, Symbol, Terminal};

    /// A grammar of `lhs -> rhs` rules. Capitals are nonterminals, `S` the start,
    /// and small letters are terminals.
    fn table(rules: &[&str], construction: GlrTableConstruction) -> GLRTable {
        let mut names = vec!['S'];
        let mut last = 0;
        let mut parsed = Vec::new();
        for rule in rules {
            let (lhs, rhs) = rule.split_once("->").unwrap();
            let mut symbol = |name: char| {
                if name.is_ascii_lowercase() {
                    let terminal = u32::from(name) - u32::from('a');
                    last = last.max(terminal);
                    return Symbol::Terminal(terminal);
                }
                let known = names.iter().position(|&known| known == name);
                Symbol::Nonterminal(known.unwrap_or_else(|| {
                    names.push(name);
                    names.len() - 1
                }) as u32)
            };
            let Symbol::Nonterminal(lhs) = symbol(lhs.trim().chars().next().unwrap()) else {
                panic!("{rule}")
            };
            parsed.push(Rule { lhs, rhs: rhs.trim().chars().map(symbol).collect() });
        }
        let terminals = (0..=last)
            .map(|id| Terminal::Literal { id, bytes: vec![b'a' + id as u8] })
            .collect();
        let grammar = GrammarDef {
            rules: parsed,
            start: 0,
            terminals,
            ..Default::default()
        };
        let analyzed = AnalyzedGrammar::from_grammar_def(&grammar);
        GLRTable::build_with_default_construction(&analyzed, construction)
    }

    fn stacks(gss: &ParserGSS) -> Option<Vec<Vec<u32>>> {
        let mut stacks: Vec<_> =
            gss.to_stacks(5_000)?.into_iter().map(|(stack, _)| stack).collect();
        stacks.sort();
        stacks.dedup();
        Some(stacks)
    }

    #[test]
    fn steps_on_sets_are_steps_on_the_graph() {
        // Ten readings that differ only two symbols later, sums that can be read
        // in many ways, and lists of things that are the same text.
        let readings = ('A'..='J').zip('c'..='l').flat_map(|(reading, last)| {
            [format!("{reading}->a"), format!("T->{reading}b{last}"), format!("T->{reading}bT{last}")]
        });
        let readings = ["S->T", "S->ST"].map(String::from).into_iter().chain(readings);
        let readings = readings.collect::<Vec<_>>();
        let readings = readings.iter().map(String::as_str).collect::<Vec<_>>();
        let sums = ["S->E", "E->EbE", "E->EcE", "E->dEe", "E->a", "E->Ef"];
        let same = ["S->IS", "S->", "I->a", "I->A", "A->aA", "A->a", "I->Ib", "I->cSd"];
        let mut compared = 0;
        let mut given_up = 0;
        let mut most_tops = 0;
        for rules in [&readings[..], &sums, &same] {
            for construction in [
                GlrTableConstruction::Lalr,
                GlrTableConstruction::LegacyRowBisim,
                GlrTableConstruction::ExperimentalCoreMerged,
            ] {
                let mut table = table(rules, construction);
                table.admission_policy = AdmissionPolicy::ExactSimulation;
                if compared % 2 == 0 {
                    table.rebuild_unconditional_advance_rows();
                }
                let start = ParserGSS::from_single_stack(vec![0], TerminalsDisallowed::new());
                let mut known = vec![start];
                let mut next = 0;
                while next < known.len() && next < 60 {
                    let gss = known[next].clone();
                    next += 1;
                    most_tops = most_tops.max(gss.top_value_count());
                    let mut takes = BitSet::new(table.num_terminals as usize);
                    for token in 0..table.num_terminals {
                        let expected = advance_nondeterministically(&table, gss.clone(), token);
                        let after = advance(&table, &gss, token).unwrap();
                        assert_eq!(after.is_empty(), expected.is_empty());
                        assert_eq!(after.max_depth(), expected.max_depth());
                        if after.is_empty() {
                            continue;
                        }
                        takes.set(token as usize);
                        if let Some(expected) = stacks(&expected) {
                            assert_eq!(stacks(&after).as_ref(), Some(&expected));
                            compared += 1;
                            let either = advance_where_it_branches(&table, gss.clone(), token);
                            assert_eq!(stacks(&either).as_ref(), Some(&expected));
                            // A step that is given up says so, wherever it is.
                            for steps in [1, 2, 3, 5, 8, 13, 21, 34, 55] {
                                let step = || advance_nondeterministically(&table, gss.clone(), token);
                                match within(steps, step) {
                                    Some(after) => assert_eq!(stacks(&after).as_ref(), Some(&expected)),
                                    None => given_up += 1,
                                }
                            }
                        }
                        // Alternately, so that later steps start from either.
                        known.push(if token % 2 == 0 { after } else { expected });
                    }
                    let all = BitSet::all(table.num_terminals as usize);
                    let admitted = admissible(&table, &gss, &all).unwrap();
                    assert!(admitted.iter_ones().eq(takes.iter_ones()));
                }
            }
        }
        assert!(compared > 300, "{compared}");
        assert!(given_up > 300, "{given_up}");
        assert!(most_tops >= MANY_TOPS, "{most_tops}");
    }

    #[test]
    fn deep_stacks_stay_on_the_graph() {
        // Brackets around a sum that can be read in many ways.
        let table = table(&["S->bSc", "S->E", "E->EE", "E->a"], GlrTableConstruction::Lalr);
        let all = BitSet::all(table.num_terminals as usize);
        let [a, open] = [0, 1];
        let mut gss = ParserGSS::from_single_stack(vec![0], TerminalsDisallowed::new());
        let mut opened = 0;
        while gss.max_depth() <= MAX_DEPTH {
            assert!(advance(&table, &gss, open).is_some());
            assert!(admissible(&table, &gss, &all).is_some());
            gss = advance_stacks_core(&table, gss, open);
            opened += 1;
            assert!(opened <= 2 * MAX_DEPTH);
        }
        for _ in 0..5 {
            assert!(advance(&table, &gss, a).is_none());
            assert!(admissible(&table, &gss, &all).is_none());
            let expected = advance_nondeterministically(&table, gss.clone(), a);
            gss = advance_stacks_core(&table, gss, a);
            assert_eq!(stacks(&gss), stacks(&expected));
        }
    }
}
