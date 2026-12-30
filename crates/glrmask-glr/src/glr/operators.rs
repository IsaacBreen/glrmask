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

    let mut all = Rules::of(rules, start);
    for symbol in symbols {
        let Some((own, taken)) = rules_with_operators(&mut all, symbol) else { continue };
        let operand = all.next;
        all.next += 1;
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
        all.replace(symbol, &taken, settled);
    }
    *rules = all.places.into_iter().flatten().collect();
}

/// The rules, and what is asked of them for each symbol. Grammars can have
/// thousands of symbols to settle, so this is changed and not made anew.
struct Rules {
    /// The rules in order. What a symbol becomes goes where its first rule was.
    places: Vec<Vec<Rule>>,
    /// Where the rules of a symbol are.
    of: FxHashMap<NonterminalID, Vec<usize>>,
    /// How often each symbol stands in a rule. The start has one use more.
    uses: FxHashMap<NonterminalID, usize>,
    /// The symbols with an empty text, once somebody asked.
    nullable: Option<FxHashSet<NonterminalID>>,
    /// The first number that no symbol has.
    next: NonterminalID,
}

fn symbols_in(rule: &Rule) -> impl DoubleEndedIterator<Item = NonterminalID> {
    rule.rhs.iter().filter_map(|symbol| match symbol {
        &Symbol::Nonterminal(symbol) => Some(symbol),
        _ => None,
    })
}

impl Rules {
    fn of(rules: &mut Vec<Rule>, start: NonterminalID) -> Self {
        let last = rules.iter().flat_map(|rule| symbols_in(rule).chain([rule.lhs])).max();
        let mut all = Self {
            places: std::mem::take(rules).into_iter().map(|rule| vec![rule]).collect(),
            of: FxHashMap::default(),
            uses: FxHashMap::from_iter([(start, 1)]),
            nullable: None,
            next: last.unwrap_or(start).max(start) + 1,
        };
        for (place, rule) in all.places.iter().enumerate() {
            all.of.entry(rule[0].lhs).or_default().push(place);
            symbols_in(&rule[0]).for_each(|symbol| *all.uses.entry(symbol).or_default() += 1);
        }
        all
    }

    fn rules_of(&self, symbol: NonterminalID) -> impl Iterator<Item = &Rule> {
        let places = self.of.get(&symbol).into_iter().flatten();
        places.flat_map(|&place| &self.places[place]).filter(move |rule| rule.lhs == symbol)
    }

    /// Puts `settled` in the place of all rules of the symbols in `taken`.
    fn replace(&mut self, symbol: NonterminalID, taken: &FxHashSet<NonterminalID>, settled: Vec<Rule>) {
        let place = self.of[&symbol][0];
        let ahead = self.places[place].iter().take_while(|rule| rule.lhs != symbol);
        let ahead = ahead.filter(|rule| !taken.contains(&rule.lhs)).count();
        for place in taken.iter().filter_map(|symbol| self.of.remove(symbol)).flatten() {
            let old = self.places[place].extract_if(.., |rule| taken.contains(&rule.lhs));
            for symbol in old.flat_map(|rule| symbols_in(&rule).collect::<Vec<_>>()) {
                *self.uses.get_mut(&symbol).expect("a symbol in use") -= 1;
            }
        }
        for rule in &settled {
            symbols_in(rule).for_each(|symbol| *self.uses.entry(symbol).or_default() += 1);
            let places = self.of.entry(rule.lhs).or_default();
            if places.is_empty() {
                places.push(place);
            }
            // The texts of all the other symbols stay the same.
            if let Some(nullable) = &mut self.nullable
                && is_empty(rule, nullable)
            {
                nullable.insert(rule.lhs);
            }
        }
        self.places[place].splice(ahead..ahead, settled);
    }
}

/// All rules of `symbol`, if its operators leave the grouping open. An operator
/// can have a symbol of its own, as in `s = sum | "a"` and `sum = s "+" s`. Then
/// the rules of that symbol take the place of the rule that passes on to it. If
/// it is used elsewhere too, it stays as it is, so that no rule is copied. Also
/// gives the symbols whose rules these were.
fn rules_with_operators(
    all: &mut Rules,
    symbol: NonterminalID,
) -> Option<(Vec<Rule>, FxHashSet<NonterminalID>)> {
    let rules_of = |symbol| all.rules_of(symbol);

    // The symbols that only `symbol` passes on to, and from where.
    let mut reached = vec![symbol];
    let mut from = FxHashMap::<_, Vec<NonterminalID>>::default();
    let mut next = 0;
    while let Some(&here) = reached.get(next) {
        next += 1;
        for to in rules_of(here).filter_map(passes_on).filter(|&to| to != symbol) {
            let from = from.entry(to).or_default();
            from.push(here);
            if from.len() == all.uses[&to] {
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
    drop(open);
    // Without a plain operand there is no text at all.
    let operand = own.iter().any(|rule| sides(rule, symbol) == (false, false));
    (operand && !leads_back(all, &own, symbol)).then_some((own, taken))
}

/// Whether a text of `symbol` can begin or end with another, other than by the
/// rules in `own` that begin or end with `symbol` themselves. Also whether what
/// stands next to an operand there can, as in `s = s m "c" s | "a"` and `m = s`.
/// That doesn't count where a rule has `symbol` twice in a row: then a text can be
/// cut in so many ways that settling most of them is worth it.
fn leads_back(all: &mut Rules, own: &[Rule], symbol: NonterminalID) -> bool {
    all.nullable.get_or_insert_with(|| nullable_symbols(&all.places));
    let all = &*all;
    let nullable = all.nullable.as_ref().expect("just made");
    let is = |other: &Symbol| *other == Symbol::Nonterminal(symbol);
    let in_a_row = own.iter().any(|rule| rule.rhs.windows(2).any(|two| two.iter().all(is)));
    [false, true].into_iter().any(|at_end| {
        let mut open: Vec<&[Symbol]> = Vec::new();
        for rule in own {
            let (begins, ends) = sides(rule, symbol);
            if (at_end && !ends) || (!at_end && !begins) {
                open.push(&rule.rhs);
            } else if !in_a_row {
                open.push(&rule.rhs[usize::from(begins)..rule.rhs.len() - usize::from(ends)]);
            }
        }
        let mut met = FxHashSet::default();
        while let Some(part) = open.pop() {
            let mut part = part.iter();
            let mut next = || if at_end { part.next_back() } else { part.next() };
            while let Some(&Symbol::Nonterminal(at)) = next() {
                if at == symbol {
                    return true;
                }
                if met.insert(at) {
                    open.extend(all.rules_of(at).map(|rule| &rule.rhs[..]));
                }
                if !nullable.contains(&at) {
                    break;
                }
            }
        }
        false
    })
}

/// Whether every symbol of a rule can be empty.
fn is_empty(rule: &Rule, nullable: &FxHashSet<NonterminalID>) -> bool {
    rule.rhs.iter().all(|symbol| matches!(symbol, Symbol::Nonterminal(symbol) if nullable.contains(symbol)))
}

fn nullable_symbols(rules: &[Vec<Rule>]) -> FxHashSet<NonterminalID> {
    let mut nullable = FxHashSet::default();
    loop {
        let before = nullable.len();
        for rule in rules.iter().flatten() {
            if is_empty(rule, &nullable) {
                nullable.insert(rule.lhs);
            }
        }
        if nullable.len() == before {
            return nullable;
        }
    }
}
