//! The same table built the plain way: one set per item, passed on until nothing changes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::super::build::{finish_table, initialize_pending_and_goto, Item, PendingAction};
use super::super::{AdmissionPolicy, GLRTable, GlrTableConstruction};
use crate::glr::analysis::{AnalyzedGrammar, EOF};
use crate::grammar::flat::{NonterminalID, Symbol, TerminalID};

type Transitions = Vec<BTreeMap<Symbol, (u32, bool, bool)>>;
type Lookaheads = BTreeMap<(usize, Item), BTreeSet<TerminalID>>;

fn next_symbol<'a>(grammar: &'a AnalyzedGrammar, item: &Item) -> Option<&'a Symbol> {
    grammar.rules[item.rule as usize].rhs.get(item.dot as usize)
}

fn opened(grammar: &AnalyzedGrammar, nonterminal: NonterminalID) -> impl Iterator<Item = Item> {
    grammar.rules_by_lhs[nonterminal as usize]
        .iter()
        .map(|&rule| Item::new(rule, 0, grammar.rules[rule as usize].rhs.len() as u32))
}

fn read(item: &Item, replace: bool) -> Item {
    Item::new(item.rule, item.dot + 1, item.stack_depth.saturating_sub(u32::from(replace)))
}

fn closure(grammar: &AnalyzedGrammar, kernel: &BTreeSet<Item>) -> BTreeSet<Item> {
    let mut items = kernel.clone();
    let mut queue = kernel.iter().copied().collect::<Vec<_>>();
    while let Some(item) = queue.pop() {
        if let Some(Symbol::Nonterminal(nonterminal)) = next_symbol(grammar, &item) {
            queue.extend(opened(grammar, *nonterminal).filter(|&next| items.insert(next)));
        }
    }
    items
}

fn states(grammar: &AnalyzedGrammar) -> (Vec<BTreeSet<Item>>, Transitions) {
    let start = BTreeSet::from([Item::new(0, 0, grammar.rules[0].rhs.len() as u32)]);
    let mut states = vec![closure(grammar, &start)];
    let mut transitions = vec![BTreeMap::new()];
    let mut numbers = BTreeMap::from([(start, 0)]);
    let mut queue = VecDeque::from([0]);
    while let Some(source) = queue.pop_front() {
        let mut by_symbol = BTreeMap::<Symbol, Vec<Item>>::new();
        for item in &states[source] {
            if let Some(symbol) = next_symbol(grammar, item) {
                by_symbol.entry(symbol.clone()).or_default().push(*item);
            }
        }
        for (symbol, items) in by_symbol {
            let replace = items.iter().all(|item| item.dot > 0);
            let kernel = items.iter().map(|item| read(item, replace)).collect::<BTreeSet<_>>();
            let target = *numbers.entry(kernel).or_insert_with_key(|kernel| {
                states.push(closure(grammar, kernel));
                transitions.push(BTreeMap::new());
                queue.push_back(states.len() - 1);
                states.len() - 1
            });
            transitions[source].insert(symbol, (target as u32, replace, false));
        }
    }
    (states, transitions)
}

fn lookaheads(
    grammar: &AnalyzedGrammar,
    states: &[BTreeSet<Item>],
    transitions: &Transitions,
) -> Lookaheads {
    let mut known = Lookaheads::new();
    let start = Item::new(0, 0, grammar.rules[0].rhs.len() as u32);
    known.entry((0, start)).or_default().insert(EOF);
    loop {
        let mut changed = false;
        for (state, items) in states.iter().enumerate() {
            for item in items {
                let Some(symbol) = next_symbol(grammar, item) else { continue };
                let own = known.get(&(state, *item)).cloned().unwrap_or_default();
                let (target, replace, _) = transitions[state][symbol];
                let mut give = |state: usize, item: Item, terminals: &BTreeSet<TerminalID>| {
                    let set = known.entry((state, item)).or_default();
                    let before = set.len();
                    set.extend(terminals);
                    changed |= set.len() != before;
                };
                give(target as usize, read(item, replace), &own);
                let Symbol::Nonterminal(nonterminal) = symbol else { continue };
                let mut after = BTreeSet::new();
                let mut can_end = true;
                for symbol in &grammar.rules[item.rule as usize].rhs[item.dot as usize + 1..] {
                    match symbol {
                        Symbol::Terminal(terminal) => {
                            after.insert(*terminal);
                            can_end = false;
                        }
                        Symbol::Nonterminal(next) => {
                            let first = &grammar.first[*next as usize];
                            after.extend(first.iter_ones().map(|bit| bit as TerminalID));
                            can_end = grammar.nullable.contains(next);
                        }
                    }
                    if !can_end {
                        break;
                    }
                }
                if can_end {
                    after.extend(&own);
                }
                for next in opened(grammar, *nonterminal) {
                    give(state, next, &after);
                }
            }
        }
        if !changed {
            return known;
        }
    }
}

fn has_conflict(action: &PendingAction) -> bool {
    let reduces = action.reduces.iter().collect::<BTreeSet<_>>();
    usize::from(action.shift.is_some()) + usize::from(action.accept) + reduces.len() > 1
}

/// The table, and whether ending a rule on its FOLLOW set alone was enough.
pub(crate) fn build(grammar: &AnalyzedGrammar, may_use_follow: bool) -> (GLRTable, bool) {
    let (states, transitions) = states(grammar);
    let fill = |lookaheads: Option<&Lookaheads>| {
        let (mut pending, goto, forwarded) = initialize_pending_and_goto(&transitions);
        for (state, items) in states.iter().enumerate() {
            for item in items.iter().filter(|item| next_symbol(grammar, item).is_none()) {
                let lhs = grammar.rules[item.rule as usize].lhs;
                let terminals = match lookaheads {
                    Some(known) => known.get(&(state, *item)).cloned().unwrap_or_default(),
                    None => grammar.follow[lhs as usize]
                        .iter_ones()
                        .map(|bit| if bit as u32 == grammar.num_terminals { EOF } else { bit as u32 })
                        .collect(),
                };
                for terminal in terminals {
                    let action = pending[state].entry(terminal).or_default();
                    if item.rule == 0 {
                        action.push_accept();
                    } else {
                        action.push_reduce(lhs, item.stack_depth);
                    }
                }
            }
        }
        (pending, goto, forwarded)
    };
    let mut filled = fill(None);
    let follow_is_enough = !filled.0.iter().flat_map(|row| row.values()).any(has_conflict);
    if !follow_is_enough || !may_use_follow {
        filled = fill(Some(&lookaheads(grammar, &states, &transitions)));
    }
    let (pending, goto, forwarded) = filled;
    let mut table = finish_table(
        grammar,
        pending,
        goto,
        forwarded,
        GlrTableConstruction::Lalr,
        AdmissionPolicy::ExactSimulation,
    );
    table.merge_identical_rows();
    table.rebuild_advance_rows_from_actions();
    table.prune_unreachable_states();
    table.rebuild_guarded_shift_index();
    (table, follow_is_enough)
}
