//! Words and sets taken out of a set and put straight back.
//!
//! A JSON object that allows other keys needs a terminal for "any key except my
//! own". The objects of one schema share the part "any key except every key and
//! every pattern the schema names", so each of them writes its terminal as that
//! shared part plus the names and patterns that are not its own:
//!
//! ```text
//! ((S - {a, b, c, P, Q}) | b | c | (Q - {a} - P)) - P
//! ```
//!
//! Built as written, every object pays for all names of the schema twice. This
//! module writes the same language the short way, `S - {a} - P`.

use rustc_hash::FxHashMap;

use super::ast::Expr;
use super::compile::build_regex;
use super::dfa::DFA;

/// Positions in a word, one bit each. Bit `n` is "after `n` bytes".
type Positions = u128;
/// States of a small automaton, one bit each.
type States = u128;

/// Longer words are not listed one by one.
const MAX_WORD_BYTES: usize = 127;
/// Nor are more words than this.
const MAX_WORDS: usize = 4096;
/// Stands for "no way to go on" among the states of a small automaton.
const DEAD: usize = 127;

/// For each expression that takes something out and puts it back: its place, and
/// the same language written without that.
///
/// Do this before anything else rewrites the expressions, because a pattern is
/// only recognised where it comes back while it is still written the same way.
pub fn without_added_back<'a>(exprs: impl IntoIterator<Item = &'a Expr>) -> Vec<(usize, Expr)> {
    let mut differences = Differences::default();
    exprs
        .into_iter()
        .enumerate()
        .filter_map(|(index, expr)| {
            Some((index, shorten(expr, &mut Vec::new(), &mut differences)?))
        })
        .collect()
}

fn unshared(expr: &Expr) -> &Expr {
    match expr {
        Expr::Shared(inner) => unshared(inner),
        other => other,
    }
}

/// The parts of a union.
fn parts<'a>(expr: &'a Expr, into: &mut Vec<&'a Expr>) {
    match unshared(expr) {
        Expr::Choice(options) => options.iter().for_each(|option| parts(option, into)),
        other => into.push(other),
    }
}

/// Looks through the exclusions and intersections around a set. `never` holds
/// what is taken out of the result in any case.
fn shorten<'a>(
    expr: &'a Expr,
    never: &mut Vec<&'a Expr>,
    differences: &mut Differences<'a>,
) -> Option<Expr> {
    match unshared(expr) {
        Expr::Exclude { expr, exclude } => {
            parts(exclude, never);
            Some(Expr::Exclude {
                expr: Box::new(shorten(expr, never, differences)?),
                exclude: exclude.clone(),
            })
        }
        Expr::Intersect { expr, intersect } => Some(Expr::Intersect {
            expr: Box::new(shorten(expr, never, differences)?),
            intersect: intersect.clone(),
        }),
        Expr::Choice(options) => shorten_choice(options, never, differences),
        _ => None,
    }
}

fn shorten_choice<'a>(
    options: &'a [Expr],
    never: &[&'a Expr],
    differences: &mut Differences<'a>,
) -> Option<Expr> {
    if options.len() < 2 {
        return None;
    }
    // Which option is "S without some things"? One whose own words can be
    // listed is a word that is put back, however it is written.
    let at = options.iter().position(|option| {
        matches!(unshared(option), Expr::Exclude { expr, .. } if !starts_from_words(expr))
    })?;
    let difference = differences.get(&options[at])?;

    let mut words = Vec::new();
    let mut sets = Vec::new();
    let mut others = Vec::new();
    for (index, option) in options.iter().enumerate() {
        if index == at || words_of(option, &mut words).is_some() {
            continue;
        }
        match difference.set_put_back(option, never) {
            Some(set) => sets.push((set, option)),
            None => others.push(option.clone()),
        }
    }
    // A set that is never in the result needn't be taken out here. If another
    // one stays out, a set put back could hold some of its words: leave those.
    let covered = difference
        .removed_sets
        .iter()
        .enumerate()
        .filter(|(_, removed)| never.contains(&removed.expr))
        .fold(0u64, |covered, (index, _)| covered | 1 << index);
    let every = (0..difference.removed_sets.len()).fold(0u64, |every, index| every | 1 << index);
    let mut stays_out = sets
        .iter()
        .fold(every & !covered, |out, (set, _): &(SetPutBack, _)| out & !(1 << set.index));
    if stays_out != 0 {
        others.extend(sets.drain(..).map(|(_, option)| option.clone()));
        stays_out = every & !covered;
    }

    // A set can come back without words that the shared part doesn't list.
    let listed = difference.removed.len();
    let mut more = Vec::<Word>::new();
    for word in sets.iter().flat_map(|(set, _)| &set.without) {
        if !difference.index.contains_key(word) && more.iter().all(|more| more.bytes != *word) {
            more.push(difference.facts(word.clone())?);
        }
    }
    let mut put_back = vec![false; listed];
    let mut dropped = !sets.is_empty();
    for word in words {
        match difference.index.get(&word) {
            Some(&at)
                if difference.removed[at].in_set
                    && difference.removed[at].in_removed & stays_out == 0 =>
            {
                put_back[at] = true;
                dropped = true;
            }
            _ => others.push(Expr::U8Seq(word)),
        }
    }
    if !dropped {
        return None;
    }

    let mut excluded = Vec::new();
    for (at, word) in difference.removed.iter().chain(&more).enumerate() {
        let mut holders = sets
            .iter()
            .filter(|(set, _)| word.in_removed & 1 << set.index != 0)
            .peekable();
        let taken_out = at < listed || holders.peek().is_some();
        let put_back = put_back.get(at) == Some(&true)
            || holders.any(|(set, _)| !set.without.contains(&word.bytes));
        if word.in_set && word.in_removed & covered == 0 && taken_out && !put_back {
            excluded.push(Expr::U8Seq(word.bytes.clone()));
        }
    }
    for (index, removed) in difference.removed_sets.iter().enumerate() {
        if stays_out & 1 << index != 0 {
            excluded.push(removed.expr.clone());
        }
    }
    let set = match excluded.len() {
        0 => difference.set.clone(),
        _ => Expr::Exclude {
            expr: Box::new(difference.set.clone()),
            exclude: Box::new(one_of(excluded)),
        },
    };
    others.insert(0, set);
    Some(one_of(others))
}

fn one_of(mut options: Vec<Expr>) -> Expr {
    if options.len() == 1 {
        options.pop().expect("one option")
    } else {
        Expr::Choice(options)
    }
}

/// `set` without the words in `removed` and without `removed_sets`.
struct Difference<'a> {
    set: &'a Expr,
    /// The automaton of `set`, once somebody asked for it. Only a small one.
    automaton: Option<Option<Small>>,
    removed: Vec<Word>,
    index: FxHashMap<Vec<u8>, usize>,
    removed_sets: Vec<RemovedSet<'a>>,
}

struct Word {
    bytes: Vec<u8>,
    in_set: bool,
    /// Which of the removed sets have it, one bit each.
    in_removed: u64,
}

struct RemovedSet<'a> {
    expr: &'a Expr,
    /// Whether all of it is in the set it is taken out of, once somebody asked.
    inside: Option<bool>,
}

/// One removed set that comes back, except for some words.
struct SetPutBack {
    index: usize,
    without: Vec<Vec<u8>>,
}

impl<'a> Difference<'a> {
    fn of(expr: &'a Expr) -> Option<Self> {
        let Expr::Exclude { expr: set, exclude } = unshared(expr) else {
            return None;
        };
        let mut options = Vec::new();
        parts(exclude, &mut options);
        let mut words = Vec::new();
        let mut removed_sets = Vec::new();
        for option in options {
            if words_of(option, &mut words).is_none() {
                removed_sets.push(RemovedSet { expr: option, inside: None });
            }
        }
        if removed_sets.len() > u64::BITS as usize {
            return None;
        }
        let mut difference = Self {
            set,
            automaton: None,
            removed: Vec::with_capacity(words.len()),
            index: FxHashMap::default(),
            removed_sets,
        };
        for word in words {
            if !difference.index.contains_key(&word) {
                let facts = difference.facts(word.clone())?;
                difference.index.insert(word, difference.removed.len());
                difference.removed.push(facts);
            }
        }
        Some(difference)
    }

    fn facts(&self, bytes: Vec<u8>) -> Option<Word> {
        let in_set = has_word(self.set, &bytes)?;
        let mut in_removed = 0;
        for (index, removed) in self.removed_sets.iter().enumerate() {
            in_removed |= u64::from(has_word(removed.expr, &bytes)?) << index;
        }
        Some(Word { bytes, in_set, in_removed })
    }

    /// Reads `option` as a removed set without some words, and without sets that
    /// are never in the result.
    fn set_put_back(&mut self, option: &Expr, never: &[&Expr]) -> Option<SetPutBack> {
        let mut base = unshared(option);
        let mut without = Vec::new();
        while let Expr::Exclude { expr, exclude } = base {
            let mut options = Vec::new();
            parts(exclude, &mut options);
            for option in options {
                if words_of(option, &mut without).is_none() && !never.contains(&option) {
                    return None;
                }
            }
            base = unshared(expr);
        }
        let index = self.removed_sets.iter().position(|removed| removed.expr == base)?;
        if self.removed_sets[index].inside.is_none() {
            let automaton = self.automaton.get_or_insert_with(|| Small::of(self.set));
            self.removed_sets[index].inside =
                Some(automaton.as_ref().is_some_and(|set| set.has_all_of(base)));
        }
        (self.removed_sets[index].inside == Some(true)).then_some(SetPutBack { index, without })
    }
}

/// The objects of a schema share one difference: read it once.
#[derive(Default)]
struct Differences<'a> {
    by_address: FxHashMap<*const Expr, Option<Difference<'a>>>,
}

impl<'a> Differences<'a> {
    fn get(&mut self, expr: &'a Expr) -> Option<&mut Difference<'a>> {
        let expr = unshared(expr);
        self.by_address
            .entry(std::ptr::from_ref(expr))
            .or_insert_with(|| Difference::of(expr))
            .as_mut()
    }
}

/// An automaton of at most 127 states, as a table. Asking whether a set lies
/// inside its language needs no automaton for that set: follow all its words at
/// once and see which states they can end in.
struct Small {
    accepting: States,
    next: Vec<[u8; 256]>,
}

impl Small {
    fn of(expr: &Expr) -> Option<Self> {
        let dfa = build_regex(std::slice::from_ref(expr)).dfa;
        if dfa.num_states() > DEAD || dfa.num_groups() != 1 || dfa.has_epsilon_transitions() {
            return None;
        }
        let mut accepting = 0;
        let mut next = Vec::with_capacity(dfa.num_states());
        for state in 0..dfa.num_states() as u32 {
            accepting |= States::from(dfa.finalizers(state).contains(0)) << state;
            let mut row = [DEAD as u8; 256];
            for (byte, target) in dfa.transitions(state) {
                row[usize::from(byte)] = target as u8;
            }
            next.push(row);
        }
        Some(Self { accepting, next })
    }

    fn has_all_of(&self, expr: &Expr) -> bool {
        self.ends(expr, 1).is_some_and(|ends| ends & !self.accepting == 0)
    }

    fn step(&self, state: usize, byte: u8) -> usize {
        self.next.get(state).map_or(DEAD, |row| usize::from(row[usize::from(byte)]))
    }

    /// Every state a word of `expr` can lead to from `starts`, or more than that.
    fn ends(&self, expr: &Expr, starts: States) -> Option<States> {
        if starts == 0 {
            return Some(0);
        }
        Some(match expr {
            Expr::Epsilon => starts,
            Expr::Shared(inner) => self.ends(inner, starts)?,
            Expr::U8Seq(bytes) => each(starts).fold(0, |ends, start| {
                ends | 1 << bytes.iter().fold(start, |state, &byte| self.step(state, byte))
            }),
            Expr::U8Class(class) => {
                let mut ends = 0;
                for start in each(starts) {
                    for byte in (0..=u8::MAX).filter(|&byte| class.contains(byte)) {
                        ends |= 1 << self.step(start, byte);
                    }
                }
                ends
            }
            Expr::Seq(parts) => {
                let mut at = starts;
                for part in parts {
                    at = self.ends(part, at)?;
                }
                at
            }
            Expr::Choice(options) => {
                let mut ends = 0;
                for option in options {
                    ends |= self.ends(option, starts)?;
                }
                ends
            }
            Expr::Repeat { expr, min, max } => {
                let mut at = starts;
                for round in 0..*min {
                    let next = self.ends(expr, at)?;
                    if next == at {
                        break;
                    }
                    // States can take turns for ever. Don't wait for that.
                    if round == 2 * DEAD {
                        return None;
                    }
                    at = next;
                }
                let mut all = at;
                for _ in *min..max.unwrap_or(usize::MAX) {
                    at = self.ends(expr, at)?;
                    if at & !all == 0 {
                        break;
                    }
                    all |= at;
                }
                all
            }
            // Taking less into account only makes the answer more careful.
            Expr::Exclude { expr, .. } | Expr::Intersect { expr, .. } => self.ends(expr, starts)?,
            Expr::Dfa(dfa) => self.ends_of_automaton(dfa, starts)?,
        })
    }

    fn ends_of_automaton(&self, dfa: &DFA, starts: States) -> Option<States> {
        if dfa.num_groups() != 1 || dfa.has_epsilon_transitions() {
            return None;
        }
        let mut seen = vec![0; dfa.num_states()];
        seen[0] = starts;
        let mut pending = vec![(0u32, starts)];
        let mut ends = 0;
        while let Some((state, at)) = pending.pop() {
            if dfa.finalizers(state).contains(0) {
                ends |= at;
            }
            for (byte, target) in dfa.transitions(state) {
                let next = each(at).fold(0, |next, at| next | 1 << self.step(at, byte));
                let new = next & !seen[target as usize];
                if new != 0 {
                    seen[target as usize] |= new;
                    pending.push((target, new));
                }
            }
        }
        Some(ends)
    }
}

/// Whether the first set of a chain of exclusions is a list of words.
fn starts_from_words(expr: &Expr) -> bool {
    match unshared(expr) {
        Expr::Exclude { expr, .. } | Expr::Intersect { expr, .. } => starts_from_words(expr),
        other => words_of(other, &mut Vec::new()).is_some(),
    }
}

/// Adds every word of `expr` to `words`. `None`, with `words` as it was, when
/// they can't be listed.
fn words_of(expr: &Expr, words: &mut Vec<Vec<u8>>) -> Option<()> {
    let before = words.len();
    let listed = list_words(expr, words);
    if listed.is_none() {
        words.truncate(before);
    }
    listed
}

fn list_words(expr: &Expr, words: &mut Vec<Vec<u8>>) -> Option<()> {
    let before = words.len();
    match unshared(expr) {
        Expr::U8Seq(bytes) => words.push(bytes.clone()),
        Expr::Epsilon => words.push(Vec::new()),
        Expr::Choice(options) => {
            for option in options {
                list_words(option, words)?;
            }
        }
        Expr::Seq(parts) => {
            let mut starts = vec![Vec::new()];
            for part in parts {
                let mut ends = Vec::new();
                list_words(part, &mut ends)?;
                if starts.len().checked_mul(ends.len())? > MAX_WORDS {
                    return None;
                }
                starts = starts
                    .iter()
                    .flat_map(|start| ends.iter().map(move |end| [start.as_slice(), end].concat()))
                    .collect();
            }
            words.append(&mut starts);
        }
        Expr::Exclude { expr, exclude } => {
            let mut kept = Vec::new();
            list_words(expr, &mut kept)?;
            for word in kept {
                if !has_word(exclude, &word)? {
                    words.push(word);
                }
            }
        }
        Expr::U8Class(_)
        | Expr::Dfa(_)
        | Expr::Intersect { .. }
        | Expr::Repeat { .. }
        | Expr::Shared(_) => return None,
    }
    let short = words[before..].iter().all(|word| word.len() <= MAX_WORD_BYTES);
    (short && words.len() <= MAX_WORDS).then_some(())
}

/// Whether `word` is in the language of `expr`. `None` when that isn't known.
fn has_word(expr: &Expr, word: &[u8]) -> Option<bool> {
    if word.len() > MAX_WORD_BYTES {
        return None;
    }
    Some(ends(expr, word, 1)? & (1 << word.len()) != 0)
}

/// Where `expr` can end in `word` when it starts at one of `starts`.
fn ends(expr: &Expr, word: &[u8], starts: Positions) -> Option<Positions> {
    if starts == 0 {
        return Some(0);
    }
    Some(match expr {
        Expr::Epsilon => starts,
        Expr::Shared(inner) => ends(inner, word, starts)?,
        Expr::U8Seq(bytes) => each(starts)
            .filter(|&start| word[start..].starts_with(bytes))
            .fold(0, |ends, start| ends | 1 << (start + bytes.len())),
        Expr::U8Class(class) => each(starts)
            .filter(|&start| word.get(start).is_some_and(|&byte| class.contains(byte)))
            .fold(0, |ends, start| ends | 1 << (start + 1)),
        Expr::Seq(parts) => {
            let mut at = starts;
            for part in parts {
                at = ends(part, word, at)?;
            }
            at
        }
        Expr::Choice(options) => {
            let mut at = 0;
            for option in options {
                at |= ends(option, word, starts)?;
            }
            at
        }
        Expr::Repeat { expr, min, max } => {
            let mut at = starts;
            for _ in 0..*min {
                let next = ends(expr, word, at)?;
                if next == at {
                    break;
                }
                at = next;
            }
            let mut all = at;
            for _ in *min..max.unwrap_or(usize::MAX) {
                at = ends(expr, word, at)?;
                if at & !all == 0 {
                    break;
                }
                all |= at;
            }
            all
        }
        // What is taken out depends on where the word starts.
        Expr::Exclude { expr, exclude } => {
            let mut at = 0;
            for start in each(starts) {
                at |= ends(expr, word, 1 << start)? & !ends(exclude, word, 1 << start)?;
            }
            at
        }
        Expr::Intersect { expr, intersect } => {
            let mut at = 0;
            for start in each(starts) {
                at |= ends(expr, word, 1 << start)? & ends(intersect, word, 1 << start)?;
            }
            at
        }
        Expr::Dfa(dfa) => {
            if dfa.num_groups() != 1 || dfa.has_epsilon_transitions() {
                return None;
            }
            let mut at = 0;
            for start in each(starts) {
                let mut state = 0;
                for position in start..=word.len() {
                    if dfa.finalizers(state).contains(0) {
                        at |= 1 << position;
                    }
                    let Some(next) = word.get(position).and_then(|&byte| dfa.step(state, byte))
                    else {
                        break;
                    };
                    state = next;
                }
            }
            at
        }
    })
}

fn each(mut positions: Positions) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (positions != 0).then(|| {
            let position = positions.trailing_zeros() as usize;
            positions &= positions - 1;
            position
        })
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::ds::u8set::U8Set;

    fn word(text: &str) -> Expr {
        Expr::U8Seq(text.as_bytes().to_vec())
    }

    fn words(texts: &[&str]) -> Vec<Expr> {
        texts.iter().map(|text| word(text)).collect()
    }

    fn any(min: usize, max: Option<usize>, of: &str) -> Expr {
        Expr::Repeat {
            expr: Box::new(Expr::U8Class(U8Set::from_bytes(of.as_bytes()))),
            min,
            max,
        }
    }

    fn without(expr: Expr, exclude: Expr) -> Expr {
        Expr::Exclude { expr: Box::new(expr), exclude: Box::new(exclude) }
    }

    fn within(expr: Expr, intersect: Expr) -> Expr {
        Expr::Intersect { expr: Box::new(expr), intersect: Box::new(intersect) }
    }

    fn shared(expr: Expr) -> Expr {
        Expr::Shared(Arc::new(expr))
    }

    /// Every word over `abc` of at most five letters.
    fn all_words() -> Vec<Vec<u8>> {
        let mut words = vec![Vec::new()];
        let mut from = 0;
        for _ in 0..5 {
            let to = words.len();
            for index in from..to {
                for byte in *b"abc" {
                    let mut word = words[index].clone();
                    word.push(byte);
                    words.push(word);
                }
            }
            from = to;
        }
        words
    }

    fn language(expr: &Expr) -> Vec<bool> {
        let regex = build_regex(std::slice::from_ref(expr));
        let dfa = &regex.dfa;
        all_words()
            .iter()
            .map(|word| {
                word.iter()
                    .try_fold(0, |state, &byte| dfa.step(state, byte))
                    .is_some_and(|state| dfa.finalizers(state).contains(0))
            })
            .collect()
    }

    fn sample() -> Vec<Expr> {
        let long = || any(1, None, "abc");
        let known = || shared(without(long(), Expr::Choice(words(&["a", "ab", "abc", "ca"]))));
        let with = |mut options: Vec<Expr>, more: Vec<Expr>| {
            options.extend(more);
            Expr::Choice(options)
        };
        vec![
            // Some, all and none of the words come back.
            with(vec![known()], words(&["ab", "ca"])),
            with(vec![known()], words(&["a", "ab", "abc", "ca"])),
            with(vec![known()], words(&["bb"])),
            // The set isn't the first option, and one word is written another way.
            Expr::Choice(vec![
                word("abc"),
                known(),
                Expr::Seq(vec![word("c"), Expr::Choice(vec![word("a"), word("b")])]),
                without(word("ab"), word("b")),
                without(word("a"), word("a")),
            ]),
            // Words the set never had: only b's, and never the empty word.
            Expr::Choice(vec![
                without(any(1, Some(3), "b"), Expr::Choice(words(&["", "a", "b", "bbbb"]))),
                word("a"),
                word("b"),
                word("bbbb"),
                Expr::Epsilon,
            ]),
            // A word that something else takes out as well has to stay added.
            Expr::Choice(vec![
                without(
                    long(),
                    Expr::Choice(vec![
                        word("ab"),
                        word("cc"),
                        Expr::Seq(vec![word("a"), any(0, None, "bc")]),
                    ]),
                ),
                word("ab"),
                word("cc"),
            ]),
            // Exclusions and intersections around it, and another large option.
            without(
                without(with(vec![known()], words(&["ab", "abc"])), any(2, Some(2), "ab")),
                word("abc"),
            ),
            within(with(vec![known()], words(&["ab", "abc"])), any(0, Some(3), "ab")),
            Expr::Choice(vec![known(), word("ab"), any(4, Some(4), "a")]),
            // Automata on either side.
            Expr::Choice(vec![
                without(
                    Expr::Dfa(Arc::new(build_regex(&[long()]).dfa)),
                    Expr::Choice(vec![
                        word("a"),
                        word("cab"),
                        Expr::Dfa(Arc::new(build_regex(&[word("b")]).dfa)),
                    ]),
                ),
                word("a"),
                word("b"),
            ]),
            // Nothing to do.
            long(),
            Expr::Choice(words(&["a", "b"])),
            without(long(), word("a")),
        ]
    }

    #[test]
    fn dropping_words_on_both_sides_keeps_the_language() {
        let exprs = sample();
        let shorter = without_added_back(&exprs);
        for (index, shorter) in &shorter {
            let expr = &exprs[*index];
            assert_eq!(language(expr), language(shorter), "{expr:?} became {shorter:?}");
        }
        let changed = shorter.iter().map(|&(index, _)| index).collect::<Vec<_>>();
        assert_eq!(changed, [0, 1, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            shorter[0].1,
            without(any(1, None, "abc"), Expr::Choice(words(&["a", "abc"]))),
        );
        assert_eq!(shorter[1].1, any(1, None, "abc"));
    }

    /// Objects with patterns: each takes out its own words and patterns, and puts
    /// back all others.
    #[test]
    fn patterns_put_back_are_dropped_too() {
        let starts_with_a = || Expr::Seq(vec![word("a"), any(0, None, "abc")]);
        let twice_b = || Expr::Repeat { expr: Box::new(word("bb")), min: 1, max: None };
        let long = || any(1, None, "abc");
        let base = shared(without(
            long(),
            Expr::Choice(vec![word("a"), word("ab"), word("c"), starts_with_a(), twice_b()]),
        ));
        // An object with the words a and c and the pattern bb.
        let object = without(
            Expr::Choice(vec![base.clone(), word("ab"), without(starts_with_a(), word("a"))]),
            twice_b(),
        );
        let shorter = without_added_back([&object]);
        assert_eq!(
            shorter,
            [(0, without(without(long(), Expr::Choice(words(&["a", "c"]))), twice_b()))],
        );
        assert_eq!(language(&object), language(&shorter[0].1));

        // Without the outer exclusion one pattern stays out: the other one can't
        // be put back by leaving it alone, because the two could share words.
        let open = Expr::Choice(vec![base, without(starts_with_a(), word("a"))]);
        assert_eq!(without_added_back([&open]), []);
    }

    #[test]
    fn random_mixtures_keep_their_language() {
        let mut seed = 1u64;
        let mut random = move |below: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % below
        };
        let sets = [
            Expr::Seq(vec![word("a"), any(0, None, "abc")]),
            Expr::Seq(vec![any(0, None, "abc"), word("b")]),
            any(2, Some(3), "bc"),
            Expr::Repeat { expr: Box::new(word("ca")), min: 1, max: None },
        ];
        let all = [
            any(1, None, "abc"),
            any(0, Some(4), "abc"),
            Expr::Seq(vec![any(0, None, "ab"), any(0, None, "bc")]),
        ];
        let vocabulary = ["", "a", "b", "ab", "bc", "ca", "bcb", "caca", "abab", "cccc"];
        let (mut shortened, mut with_sets) = (0, 0);
        for _ in 0..1500 {
            let mut some_words = |one_in: usize| {
                vocabulary
                    .iter()
                    .filter(|_| random(one_in) == 0)
                    .map(|text| word(text))
                    .collect::<Vec<_>>()
            };
            let mut removed = some_words(2);
            let mut options = some_words(2);
            let own = some_words(4);
            let mut never = Vec::new();
            let mut put_back = false;
            for set in &sets {
                if random(3) == 0 {
                    continue;
                }
                removed.push(set.clone());
                match random(5) {
                    0 => {}
                    1 | 2 => never.push(set.clone()),
                    _ => {
                        let mut back = set.clone();
                        for word in &own {
                            back = without(back, word.clone());
                        }
                        if random(2) == 0 {
                            back = without(back, sets[random(sets.len())].clone());
                        }
                        options.push(back);
                        put_back = true;
                    }
                }
            }
            if removed.is_empty() || options.is_empty() {
                continue;
            }
            let base = shared(without(all[random(all.len())].clone(), Expr::Choice(removed)));
            options.insert(random(options.len() + 1), base);
            let expr = never.into_iter().fold(Expr::Choice(options), without);
            for (_, shorter) in without_added_back([&expr]) {
                assert_eq!(language(&expr), language(&shorter), "{expr:?} became {shorter:?}");
                shortened += 1;
                with_sets += usize::from(put_back);
            }
        }
        assert!(shortened > 500 && with_sets > 300, "{shortened} shortened, {with_sets} with sets");
    }

    #[test]
    fn a_set_inside_another_is_seen() {
        let string = Expr::Seq(vec![word("a"), any(0, None, "bc"), word("a")]);
        let small = Small::of(&string).expect("a small automaton");
        let inside = [
            word("aba"),
            Expr::Seq(vec![word("a"), any(3, Some(40), "b"), word("ca")]),
            Expr::Seq(vec![word("ab"), any(0, None, "c"), Expr::Choice(words(&["a", "ba"]))]),
            without(string.clone(), word("aa")),
            Expr::Dfa(Arc::new(build_regex(std::slice::from_ref(&string)).dfa)),
        ];
        let outside = [
            word("ab"),
            Expr::Epsilon,
            Expr::Seq(vec![word("a"), any(0, None, "ab"), word("a")]),
            Expr::Seq(vec![any(1, Some(2), "a"), word("ba")]),
            Expr::Dfa(Arc::new(build_regex(&[any(1, None, "abc")]).dfa)),
        ];
        assert!(inside.iter().all(|expr| small.has_all_of(expr)));
        assert!(!outside.iter().any(|expr| small.has_all_of(expr)));
    }

    #[test]
    fn membership_agrees_with_the_automaton() {
        let mut exprs = sample();
        exprs.extend([
            any(0, None, "ab"),
            any(2, Some(4), "bc"),
            Expr::Repeat {
                expr: Box::new(Expr::Choice(vec![Expr::Epsilon, word("ab"), word("c")])),
                min: 2,
                max: Some(3),
            },
            Expr::Repeat {
                expr: Box::new(without(any(1, Some(2), "abc"), word("ab"))),
                min: 1,
                max: None,
            },
            Expr::Seq(vec![any(0, None, "a"), within(any(1, None, "ab"), any(2, Some(2), "bc"))]),
        ]);
        for expr in &exprs {
            let found = all_words()
                .iter()
                .map(|word| has_word(expr, word).expect("short words are always known"))
                .collect::<Vec<_>>();
            assert_eq!(found, language(expr), "{expr:?}");
        }
    }
}
