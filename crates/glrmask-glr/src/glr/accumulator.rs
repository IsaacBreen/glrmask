use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::ds::leveled_gss::Merge;

const INLINE_PAIR_CAPACITY: usize = 4;
type InlinePairs = SmallVec<[(u32, u32); INLINE_PAIR_CAPACITY]>;
type RowPairs = SmallVec<[(u32, u32); 16]>;

/// Terminal exclusions carried by one parser path.
///
/// A path can stand for several readings of the committed bytes, and then it is
/// possible while one of them is. Each reading has a set of exclusions; readers go
/// through [`Self::alternatives`]. Almost always there is one set.
///
/// Up to four `(tokenizer_state, terminal)` pairs are stored directly. These
/// small correlated exclusion sets dominate runtime decoding. Larger values use
/// the persistent `Arc<BTreeMap<...>>` representation.
#[derive(Clone, Debug)]
pub struct TerminalsDisallowed(Repr);

#[derive(Clone, Debug)]
enum Repr {
    Empty,
    One { state: u32, terminal: u32 },
    Few(InlinePairs),
    Many(Arc<BTreeMap<u32, BTreeSet<u32>>>),
    /// The same as `Many` in one sorted block. There can be thousands of readings,
    /// and a map for each takes much more memory.
    Row(Arc<[(u32, u32)]>),
    Either(Arc<Alternatives>),
}

/// Two or more sets, none of which includes another, the smallest first.
#[derive(Debug)]
struct Alternatives {
    sets: Vec<TerminalsDisallowed>,
    /// The exclusions of all sets together. A reader that doesn't know about
    /// alternatives sees these: it can refuse too much, never allow too much.
    all: TerminalsDisallowed,
}

/// Up to this many sets are compared each with each. More go through a [`Tree`].
const FEW: usize = 16;

/// Sets as paths of exclusions in rising order, to find those that another set
/// includes without looking at each of them.
struct Tree {
    /// From a place and an exclusion to the next place. The first place is 0.
    next: FxHashMap<(u32, (u32, u32)), u32>,
    /// Whether a set ends at a place.
    ends: Vec<bool>,
}

impl Tree {
    fn new() -> Self {
        Self { next: FxHashMap::default(), ends: vec![false] }
    }

    fn insert(&mut self, set: impl IntoIterator<Item = (u32, u32)>) {
        let mut place = 0;
        for pair in set {
            let new = self.ends.len() as u32;
            place = *self.next.entry((place, pair)).or_insert(new);
            if place == new {
                self.ends.push(false);
            }
        }
        self.ends[place as usize] = true;
    }

    /// Whether `set`, in rising order, includes a set of the tree.
    fn has_subset_of(&self, set: &[(u32, u32)]) -> bool {
        let mut open = SmallVec::<[(u32, usize); 32]>::from_slice(&[(0, 0)]);
        while let Some((place, from)) = open.pop() {
            if self.ends[place as usize] {
                return true;
            }
            for (at, &pair) in set.iter().enumerate().skip(from) {
                if let Some(&next) = self.next.get(&(place, pair)) {
                    open.push((next, at + 1));
                }
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
pub enum TerminalSetRef<'a> {
    One(&'a u32),
    Few(&'a [(u32, u32)]),
    Many(&'a BTreeSet<u32>),
}

impl TerminalSetRef<'_> {
    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Few(values) => values.len(),
            Self::Many(values) => values.len(),
        }
    }

    pub fn contains(&self, terminal: &u32) -> bool {
        match self {
            Self::One(value) => *value == terminal,
            Self::Few(values) => values.iter().any(|(_, value)| value == terminal),
            Self::Many(values) => values.contains(terminal),
        }
    }

    pub fn to_btree_set(self) -> BTreeSet<u32> {
        self.iter().copied().collect()
    }

    pub fn iter(&self) -> TerminalSetIter<'_> {
        match self {
            Self::One(value) => TerminalSetIter::One(Some(value)),
            Self::Few(values) => TerminalSetIter::Few(values.iter()),
            Self::Many(values) => TerminalSetIter::Many(values.iter()),
        }
    }
}

impl<'a> IntoIterator for TerminalSetRef<'a> {
    type Item = &'a u32;
    type IntoIter = TerminalSetIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::One(value) => TerminalSetIter::One(Some(value)),
            Self::Few(values) => TerminalSetIter::Few(values.iter()),
            Self::Many(values) => TerminalSetIter::Many(values.iter()),
        }
    }
}

pub enum TerminalSetIter<'a> {
    One(Option<&'a u32>),
    Few(std::slice::Iter<'a, (u32, u32)>),
    Many(std::collections::btree_set::Iter<'a, u32>),
}

impl<'a> Iterator for TerminalSetIter<'a> {
    type Item = &'a u32;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::One(value) => value.take(),
            Self::Few(values) => values.next().map(|(_, terminal)| terminal),
            Self::Many(values) => values.next(),
        }
    }
}

pub enum TerminalsDisallowedIter<'a> {
    Empty,
    One {
        state: Option<&'a u32>,
        terminal: &'a u32,
    },
    Few {
        pairs: &'a [(u32, u32)],
        index: usize,
    },
    Many(std::collections::btree_map::Iter<'a, u32, BTreeSet<u32>>),
}

impl<'a> Iterator for TerminalsDisallowedIter<'a> {
    type Item = (&'a u32, TerminalSetRef<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::One { state, terminal } => state
                .take()
                .map(|state| (state, TerminalSetRef::One(terminal))),
            Self::Few { pairs, index } => {
                let start = *index;
                let (state, _) = pairs.get(start)?;
                let mut end = start + 1;
                while end < pairs.len() && pairs[end].0 == *state {
                    end += 1;
                }
                *index = end;
                Some((&pairs[start].0, TerminalSetRef::Few(&pairs[start..end])))
            }
            Self::Many(values) => values
                .next()
                .map(|(state, terminals)| (state, TerminalSetRef::Many(terminals))),
        }
    }
}

impl TerminalsDisallowed {
    pub fn new() -> Self {
        Self(Repr::Empty)
    }

    fn from_inline_pairs(mut pairs: InlinePairs) -> Self {
        pairs.sort_unstable();
        pairs.dedup();
        match pairs.as_slice() {
            [] => Self::new(),
            [(state, terminal)] => Self(Repr::One {
                state: *state,
                terminal: *terminal,
            }),
            _ => Self(Repr::Few(pairs)),
        }
    }

    fn inline_pairs(&self) -> Option<InlinePairs> {
        match &self.0 {
            Repr::Empty => Some(InlinePairs::new()),
            Repr::One { state, terminal } => {
                let mut pairs = InlinePairs::new();
                pairs.push((*state, *terminal));
                Some(pairs)
            }
            Repr::Few(pairs) => Some(pairs.clone()),
            Repr::Many(_) | Repr::Row(_) | Repr::Either(_) => None,
        }
    }

    /// The set of one of several readings.
    fn from_row(mut pairs: RowPairs) -> Self {
        pairs.sort_unstable();
        pairs.dedup();
        if pairs.len() <= INLINE_PAIR_CAPACITY {
            return Self::from_inline_pairs(InlinePairs::from_slice(&pairs));
        }
        Self(Repr::Row(Arc::from(&pairs[..])))
    }

    pub fn from_map(map: BTreeMap<u32, BTreeSet<u32>>) -> Self {
        let pair_count = map.values().map(BTreeSet::len).sum::<usize>();
        if pair_count <= INLINE_PAIR_CAPACITY {
            let mut pairs = InlinePairs::new();
            for (state, terminals) in &map {
                for terminal in terminals {
                    pairs.push((*state, *terminal));
                }
            }
            return Self::from_inline_pairs(pairs);
        }
        Self(Repr::Many(Arc::new(map)))
    }

    pub fn is_empty(&self) -> bool {
        matches!(self.0, Repr::Empty)
    }

    pub fn is_inline(&self) -> bool {
        !matches!(self.0, Repr::Many(_) | Repr::Row(_) | Repr::Either(_))
    }

    /// The sets of exclusions, one for each reading. The path stays possible while
    /// one of them allows the next bytes.
    pub fn alternatives(&self) -> &[Self] {
        match &self.0 {
            Repr::Either(either) => &either.sets,
            _ => std::slice::from_ref(self),
        }
    }

    pub fn has_alternatives(&self) -> bool {
        matches!(self.0, Repr::Either(_))
    }

    /// The readings with these sets; `None` if there are none.
    pub fn any_of(sets: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut kept = Vec::<Self>::new();
        for value in sets {
            for set in value.alternatives() {
                if kept.len() >= FEW {
                    kept.push(set.clone());
                } else if !kept.iter().any(|other| other.is_subset_of(set)) {
                    kept.retain(|other| !set.is_subset_of(other));
                    kept.push(set.clone());
                }
            }
        }
        if kept.len() < 2 {
            return kept.pop();
        }
        let mut all = BTreeMap::<u32, BTreeSet<u32>>::new();
        let mut add = |(state, terminal)| {
            all.entry(state).or_default().insert(terminal);
        };
        if kept.len() > FEW {
            kept = Self::without_supersets(kept);
            if kept.len() < 2 {
                return kept.pop();
            }
            kept.iter().flat_map(Self::pairs).collect::<FxHashSet<_>>().into_iter().for_each(&mut add);
        } else {
            kept.sort_by(|left, right| {
                let by_size = left.pairs().count().cmp(&right.pairs().count());
                by_size.then_with(|| left.pairs().cmp(right.pairs()))
            });
            kept.iter().flat_map(Self::pairs).for_each(&mut add);
        }
        let all = Self::from_map(all);
        Some(Self(Repr::Either(Arc::new(Alternatives { sets: kept, all }))))
    }

    /// The sets that include no other, each once, the smallest first.
    fn without_supersets(sets: Vec<Self>) -> Vec<Self> {
        let mut pairs = Vec::<(u32, u32)>::new();
        let mut rows = Vec::with_capacity(sets.len());
        for set in sets {
            let start = pairs.len();
            pairs.extend(set.pairs());
            rows.push((start..pairs.len(), set));
        }
        rows.sort_unstable_by(|(left, _), (right, _)| {
            left.len().cmp(&right.len()).then_with(|| pairs[left.clone()].cmp(&pairs[right.clone()]))
        });
        rows.dedup_by(|(left, _), (right, _)| pairs[left.clone()] == pairs[right.clone()]);
        // Different sets of one size don't include each other, so the tree only
        // needs the smaller ones.
        let mut smaller = Tree::new();
        let mut size = 0;
        let mut same_size = Vec::<&[(u32, u32)]>::new();
        let mut kept = Vec::with_capacity(rows.len());
        for (row, set) in rows {
            let row = &pairs[row];
            if row.len() > size {
                size = row.len();
                for row in same_size.drain(..) {
                    smaller.insert(row.iter().copied());
                }
            }
            if !smaller.has_subset_of(row) {
                same_size.push(row);
                kept.push(set);
            }
        }
        kept
    }

    /// Change the exclusions of every reading. `change` gets one set and says what
    /// becomes of it; `None` ends the reading. It must treat every exclusion for
    /// itself: of many readings it only sees the exclusions, each once and alone.
    /// The answer is `None` when no reading is left.
    pub fn change_each(&self, mut change: impl FnMut(&Self) -> Option<Self>) -> Option<Self> {
        let Repr::Either(either) = &self.0 else {
            return change(self);
        };
        // The work is mostly to follow each tokenizer state of a set over some bytes.
        let states = either.sets.iter().map(Self::len).sum::<usize>();
        if states <= either.all.pairs().count() {
            return Self::any_of(either.sets.iter().filter_map(change));
        }
        // In rising order, as `pairs` gives them.
        let changed = either
            .all
            .pairs()
            .map(|(state, terminal)| ((state, terminal), change(&Self(Repr::One { state, terminal }))))
            .collect::<Vec<_>>();
        Self::any_of(either.sets.iter().filter_map(|set| {
            let mut pairs = RowPairs::new();
            for pair in set.pairs() {
                let at = changed.partition_point(|(other, _)| *other < pair);
                pairs.extend(changed[at].1.as_ref()?.pairs());
            }
            Some(Self::from_row(pairs))
        }))
    }

    /// The exclusions, by tokenizer state and terminal. Of several readings, those
    /// of all together.
    pub fn pairs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.iter().flat_map(|(&state, terminals)| {
            terminals.into_iter().map(move |&terminal| (state, terminal))
        })
    }

    pub fn try_with_insert_inline(&self, state: u32, terminal: u32) -> Option<Self> {
        let mut pairs = self.inline_pairs()?;
        let pair = (state, terminal);
        match pairs.binary_search(&pair) {
            Ok(_) => Some(self.clone()),
            Err(index) if pairs.len() < INLINE_PAIR_CAPACITY => {
                pairs.insert(index, pair);
                Some(Self::from_inline_pairs(pairs))
            }
            Err(_) => None,
        }
    }

    /// [`Merge::merge`], if the result is one inline set.
    pub fn try_merge_inline(&self, other: &Self) -> Option<Self> {
        if !self.is_inline() && !other.is_inline() {
            return None;
        }
        let kept = if self.subsumes(other) { self } else { other };
        (kept.is_inline() && kept.subsumes(self) && kept.subsumes(other)).then(|| kept.clone())
    }

    pub fn try_remap_single_state_inline(
        &self,
        source_state: u32,
        end_states: &[u32],
    ) -> Option<Self> {
        let pairs = self.inline_pairs()?;
        let terminals = pairs
            .iter()
            .filter_map(|(state, terminal)| (*state == source_state).then_some(*terminal))
            .collect::<SmallVec<[u32; INLINE_PAIR_CAPACITY]>>();
        if terminals.is_empty() || end_states.is_empty() {
            return Some(Self::new());
        }
        let mut remapped = InlinePairs::new();
        for &end_state in end_states {
            for &terminal in &terminals {
                let pair = (end_state, terminal);
                if remapped.binary_search(&pair).is_err() {
                    if remapped.len() == INLINE_PAIR_CAPACITY {
                        return None;
                    }
                    let index = remapped.binary_search(&pair).unwrap_err();
                    remapped.insert(index, pair);
                }
            }
        }
        Some(Self::from_inline_pairs(remapped))
    }

    /// Number of tokenizer-state keys, matching `BTreeMap::len`.
    pub fn len(&self) -> usize {
        match &self.0 {
            Repr::Empty => 0,
            Repr::One { .. } => 1,
            Repr::Few(pairs) => {
                let mut count = 0usize;
                let mut prior = None;
                for &(state, _) in pairs {
                    if prior != Some(state) {
                        count += 1;
                        prior = Some(state);
                    }
                }
                count
            }
            Repr::Many(values) => values.len(),
            Repr::Row(pairs) => pairs.chunk_by(|left, right| left.0 == right.0).count(),
            Repr::Either(either) => either.all.len(),
        }
    }

    pub fn get(&self, state: &u32) -> Option<TerminalSetRef<'_>> {
        match &self.0 {
            Repr::Empty => None,
            Repr::One {
                state: existing,
                terminal,
            } => (*existing == *state).then_some(TerminalSetRef::One(terminal)),
            Repr::Few(pairs) => {
                let start = pairs.iter().position(|(candidate, _)| candidate == state)?;
                let mut end = start + 1;
                while end < pairs.len() && pairs[end].0 == *state {
                    end += 1;
                }
                Some(TerminalSetRef::Few(&pairs[start..end]))
            }
            Repr::Many(values) => values.get(state).map(TerminalSetRef::Many),
            Repr::Row(pairs) => {
                let start = pairs.partition_point(|(candidate, _)| candidate < state);
                let count = pairs[start..].iter().take_while(|(candidate, _)| candidate == state).count();
                (count > 0).then(|| TerminalSetRef::Few(&pairs[start..start + count]))
            }
            Repr::Either(either) => either.all.get(state),
        }
    }

    pub fn iter(&self) -> TerminalsDisallowedIter<'_> {
        match &self.0 {
            Repr::Empty => TerminalsDisallowedIter::Empty,
            Repr::One { state, terminal } => TerminalsDisallowedIter::One {
                state: Some(state),
                terminal,
            },
            Repr::Few(pairs) => TerminalsDisallowedIter::Few {
                pairs,
                index: 0,
            },
            Repr::Many(values) => TerminalsDisallowedIter::Many(values.iter()),
            Repr::Row(pairs) => TerminalsDisallowedIter::Few { pairs, index: 0 },
            Repr::Either(either) => either.all.iter(),
        }
    }

    /// Whether `other`, one set, has all exclusions of this set.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        if self.is_empty() {
            return true;
        }
        self.iter().all(|(state, terminals)| {
            let Some(other_terminals) = other.get(state) else {
                return false;
            };
            terminals
                .iter()
                .all(|terminal| other_terminals.contains(terminal))
        })
    }

    /// Return a new value with an additional exclusion inserted.
    pub fn with_insert(&self, state: u32, terminal: u32) -> Self {
        if let Repr::Either(either) = &self.0 {
            return Self::any_of(either.sets.iter().map(|set| {
                Self::from_row(set.pairs().chain([(state, terminal)]).collect())
            }))
            .unwrap_or_default();
        }
        if let Some(updated) = self.try_with_insert_inline(state, terminal) {
            return updated;
        }
        let mut map = self.to_map();
        map.entry(state).or_default().insert(terminal);
        Self::from_map(map)
    }

    fn to_map(&self) -> BTreeMap<u32, BTreeSet<u32>> {
        match &self.0 {
            Repr::Empty => BTreeMap::new(),
            Repr::One { state, terminal } => {
                BTreeMap::from([(*state, BTreeSet::from([*terminal]))])
            }
            Repr::Few(_) | Repr::Row(_) => {
                let mut map = BTreeMap::<u32, BTreeSet<u32>>::new();
                for (state, terminal) in self.pairs() {
                    map.entry(state).or_default().insert(terminal);
                }
                map
            }
            Repr::Many(values) => (**values).clone(),
            Repr::Either(either) => either.all.to_map(),
        }
    }
}

impl Default for TerminalsDisallowed {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for TerminalsDisallowed {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::Many(left), Repr::Many(right)) if Arc::ptr_eq(left, right) => return true,
            (Repr::Either(left), Repr::Either(right)) => {
                let (ours, theirs) = (&left.sets, &right.sets);
                return Arc::ptr_eq(left, right)
                    || ours.len() == theirs.len()
                        && ours.iter().zip(theirs).all(|(left, right)| left.pairs().eq(right.pairs()));
            }
            _ => {}
        }
        let (ours, theirs) = (self.alternatives(), other.alternatives());
        ours.len() == theirs.len()
            && ours.iter().zip(theirs).all(|(left, right)| {
                left.is_subset_of(right) && right.is_subset_of(left)
            })
    }
}

impl Eq for TerminalsDisallowed {}

impl Hash for TerminalsDisallowed {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for (tokenizer_state, terminals) in self.iter() {
            tokenizer_state.hash(state);
            let mut terminal_count = 0usize;
            for terminal in terminals.iter() {
                terminal.hash(state);
                terminal_count += 1;
            }
            terminal_count.hash(state);
        }
        self.len().hash(state);
    }
}

/// Two readings of the committed bytes that leave the same parser stack.
///
/// The text stays possible while either reading does, so a reading whose
/// exclusions include all of the other's is redundant. With `t T = /[^a]b?/`,
/// `t W = / /`, `ignore W` and `nt s = T "b" T`, two spaces are T and a gap, or a
/// gap and a T that a "b" would still make longer. Only the second one excludes a
/// "b" here.
///
/// Where each has an exclusion of its own, both stay, side by side. So the result
/// doesn't depend on the order in which readings are joined.
impl Merge for TerminalsDisallowed {
    fn merge(&self, other: &Self) -> Self {
        if self.subsumes(other) {
            return self.clone();
        }
        if other.subsumes(self) {
            return other.clone();
        }
        Self::any_of(self.alternatives().iter().chain(other.alternatives()).cloned())
            .unwrap_or_default()
    }

    fn subsumes(&self, other: &Self) -> bool {
        let (ours, theirs) = (self.alternatives(), other.alternatives());
        let has_subset_of = |theirs: &Self| ours.iter().any(|ours| ours.is_subset_of(theirs));
        if ours.len().min(theirs.len()) <= FEW {
            return theirs.iter().all(has_subset_of);
        }
        // If the answer is no, the first set mostly says so.
        if self == other || !has_subset_of(&theirs[0]) {
            return self == other;
        }
        let mut tree = Tree::new();
        ours.iter().for_each(|set| tree.insert(set.pairs()));
        theirs.iter().all(|set| tree.has_subset_of(&set.pairs().collect::<RowPairs>()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(pairs: &[(u32, u32)]) -> TerminalsDisallowed {
        pairs.iter().fold(TerminalsDisallowed::new(), |set, &(state, terminal)| {
            set.with_insert(state, terminal)
        })
    }

    /// Every way to join three readings gives the same value, and it stands for
    /// each of them.
    #[test]
    fn joining_readings_does_not_depend_on_the_order() {
        let sets = [
            set(&[]),
            set(&[(1, 1)]),
            set(&[(2, 1)]),
            set(&[(1, 1), (2, 1)]),
            set(&[(1, 2), (3, 1)]),
            set(&[(1, 1), (1, 2), (1, 3), (2, 1), (3, 1)]),
        ];
        for a in &sets {
            for b in &sets {
                assert_eq!(a.merge(b), b.merge(a));
                for c in &sets {
                    let joined = a.merge(b).merge(c);
                    assert_eq!(joined, a.merge(&b.merge(c)));
                    assert_eq!(joined, c.merge(a).merge(b));
                    for reading in [a, b, c] {
                        assert!(joined.subsumes(reading));
                        assert_eq!(joined.merge(reading), joined);
                    }
                    assert_eq!(joined.is_empty(), [a, b, c].iter().any(|set| set.is_empty()));
                }
            }
        }
    }

    /// 256 readings: each of eight parts excludes one thing, or two others.
    #[test]
    fn many_readings_are_all_kept() {
        let sets = (0..256u32)
            .map(|choices| {
                let parts = (0..8).flat_map(|part| match choices >> part & 1 {
                    0 => vec![(part, 1)],
                    _ => vec![(part, 2), (part, 3)],
                });
                set(&parts.collect::<Vec<_>>())
            })
            .collect::<Vec<_>>();
        let any_of = |sets: &[TerminalsDisallowed]| TerminalsDisallowed::any_of(sets.iter().cloned()).unwrap();
        let joined = any_of(&sets);
        assert_eq!(joined.alternatives().len(), 256);
        assert_eq!(sets.iter().rev().fold(sets[7].clone(), |joined, set| joined.merge(set)), joined);
        assert_eq!(any_of(&sets[..100]).merge(&any_of(&sets[90..])), joined);
        assert_eq!(joined.merge(&joined), joined);
        for set in &sets {
            assert!(joined.subsumes(set) && !set.subsumes(&joined));
            assert_eq!(joined.merge(set), joined);
            assert_eq!(set.merge(&joined), joined);
        }
        // One exclusion more in every set adds nothing.
        let larger = joined.with_insert(9, 9);
        assert_eq!(larger.alternatives().len(), 256);
        assert!(joined.subsumes(&larger) && !larger.subsumes(&joined));
        assert_eq!(joined.merge(&larger), joined);
        assert_eq!(larger.merge(&joined), joined);
        // Fewer exclusions replace the 64 sets that include them.
        let fewer = set(&[(0, 1), (1, 1)]);
        let replaced = joined.merge(&fewer);
        assert_eq!(replaced.alternatives().len(), 256 - 64 + 1);
        assert_eq!(replaced.alternatives()[0], fewer);
        assert_eq!(joined.merge(&TerminalsDisallowed::new()), TerminalsDisallowed::new());
    }

    /// Few and many sets, against comparing each with each.
    #[test]
    fn the_search_for_included_sets_misses_none() {
        let mut random = 7u64;
        let mut below = |limit: u64| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random % limit
        };
        for round in 0..400 {
            let mut some = || {
                let count = below(60);
                (0..count)
                    .map(|_| {
                        let size = 1 + below(7);
                        let pairs = (0..size).map(|_| (below(3) as u32, below(5) as u32));
                        set(&pairs.collect::<Vec<_>>())
                    })
                    .collect::<Vec<_>>()
            };
            let (ours, theirs) = (some(), some());
            let included = |left: &TerminalsDisallowed, right: &TerminalsDisallowed| {
                left.pairs().all(|pair| right.pairs().any(|other| other == pair))
            };
            let mut expected = ours
                .iter()
                .filter(|set| !ours.iter().any(|other| included(other, set) && !included(set, other)))
                .map(|set| set.pairs().collect::<Vec<_>>())
                .collect::<Vec<_>>();
            expected.sort_by_key(|pairs| (pairs.len(), pairs.clone()));
            expected.dedup();
            let joined = TerminalsDisallowed::any_of(ours.iter().cloned());
            let kept = joined.iter().flat_map(|joined| joined.alternatives());
            assert_eq!(kept.map(|set| set.pairs().collect::<Vec<_>>()).collect::<Vec<_>>(), expected, "{round}");

            let (Some(joined), Some(other)) = (joined, TerminalsDisallowed::any_of(theirs.iter().cloned())) else {
                continue;
            };
            let subsumed = theirs.iter().all(|theirs| ours.iter().any(|ours| included(ours, theirs)));
            assert_eq!(joined.subsumes(&other), subsumed, "{round}");
            let both = TerminalsDisallowed::any_of(ours.iter().chain(&theirs).cloned()).unwrap();
            assert_eq!(joined.merge(&other), both, "{round}");
            assert!(both.subsumes(&joined) && both.subsumes(&other), "{round}");

            // Terminal 0 is forgotten, 1 goes on in two states, 2 ends the reading in
            // state 1, and the others stay.
            let change = |set: &TerminalsDisallowed| {
                let mut changed = TerminalsDisallowed::new();
                for (state, terminal) in set.pairs() {
                    match terminal {
                        0 => {}
                        1 => changed = changed.with_insert(state, 1).with_insert(state + 1, 1),
                        2 if state == 1 => return None,
                        _ => changed = changed.with_insert(state, terminal),
                    }
                }
                Some(changed)
            };
            let one_by_one = TerminalsDisallowed::any_of(ours.iter().filter_map(change));
            assert_eq!(joined.change_each(change), one_by_one, "{round}");
        }
    }

    #[test]
    fn a_reading_with_fewer_exclusions_replaces_the_others() {
        let (left, right) = (set(&[(1, 1)]), set(&[(2, 1)]));
        let both = left.merge(&right);
        assert_eq!(both.alternatives(), [left.clone(), right.clone()]);
        assert_eq!(both.merge(&set(&[(1, 1), (2, 1)])), both);
        assert_eq!(both.merge(&TerminalsDisallowed::new()), TerminalsDisallowed::new());
        assert_ne!(both, set(&[(1, 1), (2, 1)]));
        assert_eq!(both.with_insert(1, 1), left);
        assert_eq!(both.change_each(|set| (set == &right).then(|| set.clone())), Some(right));
        assert_eq!(both.change_each(|_| None), None);
    }
}
