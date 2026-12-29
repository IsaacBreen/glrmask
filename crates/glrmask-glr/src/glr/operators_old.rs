//! Rules that leave the grouping of operators open, like `s = s "+" s | "a"`.
//!
//! A text of such a rule has as many parses as it can take brackets. All of them
//! can go on in the same way, but the parser keeps every one, and so a step would
//! take longer the longer the text is. Masks only depend on the texts a grammar
//! allows. So the grouping is settled before the table is built: what stands
//! before an operand binds tightest, and everything else groups to the left.
//!
//! ```text
//! s = p s | s q | s o s | a     becomes     s = t | s q | s o t
//!                                           t = p t | a
//! ```
//!
//! Both allow the same texts: any number of `p` and an `a`, and then any number
//! of `q`, or of `o` with again any number of `p` and an `a`.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::grammar::flat::{NonterminalID, Rule, Symbol};

/// Whether a rule begins and ends with `symbol`, and has more than that.
fn sides(rule: &Rule, symbol: NonterminalID) -> (bool, bool) {
    let is = |at: Option<&Symbol>| at == Some(&Symbol::Nonterminal(symbol));
    let more = rule.rhs.len() > 1;
    (more && is(rule.rhs.first()), more && is(rule.rhs.last()))
}

/// The other symbol of a rule that only passes on to it.
fn passes_on(rule: &Rule) -> Option<NonterminalID> {
    match rule.rhs[..] {
        [Symbol::Nonterminal(to)] => Some(to),
        _ => None,
    }
}

/// Settles the grouping wherever a symbol has rules that begin with it and rules
/// that end with it. Each of its texts can then be grouped in several ways, so an
/// unambiguous grammar is left as it is. The texts of a symbol stay the same.
///
/// Where other symbols lead back to it at an end, as in `s = s s | "a" m | "a"`
/// and `m = "b" s`, the grouping would stay open. Such rules are left alone: with
/// one symbol more, some of them take far longer to build.
pub fn settle_operators(rules: &mut Vec<Rule>, start: NonterminalID) {
    let end = |at: Option<&Symbol>| match at {
        Some(&Symbol::Nonterminal(symbol)) => Some(symbol),
        _ => None,
    };
    let long = || rules.iter().filter(|rule| rule.rhs.len() > 1);
    let first: FxHashSet<_> = long().filter_map(|rule| end(rule.rhs.first())).collect();
    let last: FxHashSet<_> = long().filter_map(|rule| end(rule.rhs.last())).collect();
    let mut symbols: Vec<_> = first.intersection(&last).copied().collect();
    if symbols.is_empty() {
        return;
    }
    symbols.sort_unstable();

    let mut of = rules_of(rules);
    let mut uses = uses_of(rules, start);
    for symbol in symbols {
        let Some((own, taken)) = rules_with_operators(rules, &of, &uses, symbol) else { continue };
        let ids = rules.iter().flat_map(|rule| {
            let inside = rule.rhs.iter().filter_map(|symbol| end(Some(symbol)));
            inside.chain([rule.lhs])
        });
        let operand = ids.max().unwrap_or(start).max(start) + 1;
        let operand_symbol = Symbol::Nonterminal(operand);

        let mut settled = vec![Rule { lhs: symbol, rhs: vec![operand_symbol.clone()] }];
        let mut operands = Vec::new();
        for mut rule in own {
            let (begins, ends) = sides(&rule, symbol);
            if ends {
                *rule.rhs.last_mut().expect("a long rule") = operand_symbol.clone();
            }
            if begins {
                settled.push(Rule { lhs: symbol, rhs: rule.rhs });
            } else {
                operands.push(Rule { lhs: operand, rhs: rule.rhs });
            }
        }
        settled.append(&mut operands);

        // They go where the first of the old rules was.
        let before = &rules[..of[&symbol][0]];
        let place = before.iter().filter(|rule| !taken.contains(&rule.lhs)).count();
        rules.retain(|rule| !taken.contains(&rule.lhs));
        rules.splice(place..place, settled);
        of = rules_of(rules);
        uses = uses_of(rules, start);
    }
}

fn rules_of(rules: &[Rule]) -> FxHashMap<NonterminalID, Vec<usize>> {
    let mut of = FxHashMap::<_, Vec<usize>>::default();
    for (at, rule) in rules.iter().enumerate() {
        of.entry(rule.lhs).or_default().push(at);
    }
    of
}

/// How often each symbol stands in a rule. The start has one use more.
fn uses_of(rules: &[Rule], start: NonterminalID) -> FxHashMap<NonterminalID, usize> {
    let mut uses = FxHashMap::from_iter([(start, 1)]);
    for symbol in rules.iter().flat_map(|rule| &rule.rhs) {
        if let &Symbol::Nonterminal(symbol) = symbol {
            *uses.entry(symbol).or_default() += 1;
        }
    }
    uses
}

/// All rules of `symbol`, if its operators leave the grouping open. An operator
/// can have a symbol of its own, as in `s = sum | "a"` and `sum = s "+" s`. Then
/// the rules of that symbol take the place of the rule that passes on to it. If
/// it is used elsewhere too, it stays as it is, so that no rule is copied. Also
/// gives the symbols whose rules these were.
fn rules_with_operators(
    rules: &[Rule],
    of: &FxHashMap<NonterminalID, Vec<usize>>,
    uses: &FxHashMap<NonterminalID, usize>,
    symbol: NonterminalID,
) -> Option<(Vec<Rule>, FxHashSet<NonterminalID>)> {
    let rules_of = |symbol| of.get(&symbol).into_iter().flatten().map(|&at| &rules[at]);

    // The symbols that only `symbol` passes on to, and from where.
    let mut reached = vec![symbol];
    let mut from = FxHashMap::<_, Vec<NonterminalID>>::default();
    let mut next = 0;
    while let Some(&here) = reached.get(next) {
        next += 1;
        for to in rules_of(here).filter_map(passes_on).filter(|&to| to != symbol) {
            let from = from.entry(to).or_default();
            from.push(here);
            if from.len() == uses[&to] {
                reached.push(to);
            }
        }
    }

    // Those with operators of `symbol`, and all on the way to them.
    let (mut begins, mut ends) = (false, false);
    let mut way: Vec<_> = reached
        .into_iter()
        .filter(|&here| {
            let sides = rules_of(here).map(|rule| sides(rule, symbol));
            let (first, last) = sides.fold((false, false), |a, b| (a.0 || b.0, a.1 || b.1));
            begins |= first;
            ends |= last;
            first || last
        })
        .collect();
    if !begins || !ends {
        return None;
    }
    let mut on_way: FxHashSet<_> = way.iter().copied().collect();
    while let Some(here) = way.pop() {
        for &before in from.get(&here).into_iter().flatten() {
            if on_way.insert(before) {
                way.push(before);
            }
        }
    }

    let mut own = Vec::new();
    let mut taken = FxHashSet::from_iter([symbol]);
    let mut open = vec![rules_of(symbol)];
    while let Some(here) = open.last_mut() {
        let Some(rule) = here.next() else {
            open.pop();
            continue;
        };
        match passes_on(rule) {
            Some(to) if on_way.contains(&to) || to == symbol => {
                if taken.insert(to) {
                    open.push(rules_of(to));
                }
            }
            _ => own.push(rule.clone()),
        }
    }
    // Without a plain operand there is no text at all.
    let operand = own.iter().any(|rule| sides(rule, symbol) == (false, false));
    (operand && !leads_back(rules, of, &own, symbol)).then_some((own, taken))
}

/// Whether a text of `symbol` can begin or end with another, other than by the
/// rules in `own` that begin or end with `symbol` themselves.
fn leads_back(
    rules: &[Rule],
    of: &FxHashMap<NonterminalID, Vec<usize>>,
    own: &[Rule],
    symbol: NonterminalID,
) -> bool {
    let mut nullable = None;
    [false, true].into_iter().any(|at_end| {
        let direct = |rule: &&Rule| if at_end { sides(rule, symbol).1 } else { sides(rule, symbol).0 };
        let mut open: Vec<&Rule> = own.iter().filter(|rule| !direct(rule)).collect();
        let mut met = FxHashSet::default();
        while let Some(rule) = open.pop() {
            let mut rhs = rule.rhs.iter();
            let mut next = || if at_end { rhs.next_back() } else { rhs.next() };
            while let Some(&Symbol::Nonterminal(at)) = next() {
                if at == symbol {
                    return true;
                }
                if met.insert(at) {
                    open.extend(of.get(&at).into_iter().flatten().map(|&at| &rules[at]));
                }
                if !nullable.get_or_insert_with(|| nullable_symbols(rules)).contains(&at) {
                    break;
                }
            }
        }
        false
    })
}

fn nullable_symbols(rules: &[Rule]) -> FxHashSet<NonterminalID> {
    let mut nullable = FxHashSet::default();
    loop {
        let before = nullable.len();
        for rule in rules {
            let empty = |symbol: &Symbol| matches!(symbol, Symbol::Nonterminal(symbol) if nullable.contains(symbol));
            if rule.rhs.iter().all(empty) {
                nullable.insert(rule.lhs);
            }
        }
        if nullable.len() == before {
            return nullable;
        }
    }
}
