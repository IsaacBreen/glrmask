//! What a lexer is without its counts.
//!
//! A string of at most a hundred characters has a hundred states that differ
//! only in how many characters are left. While a walk is far from the limit
//! they all do the same, but every one of them makes the walk's branches, and so
//! its frontiers, different.
//!
//! States are of one kind when they split the bytes alike, have the same
//! terminals, and lead to the same kinds. A state that breaks the last rule in a
//! kind that many states keep it in is an exception: it is close to a limit. A
//! state's slack is how many bytes can be read before one of them leaves an
//! exception. Until then the state does what its kind does.

use rustc_hash::FxHashMap;

use super::super::table::list_key;
use super::{NO_LIMIT, NONE, Plan, RESET, Stored};

/// So many states that lead to the same kinds make that their kind's way.
const MANY: u32 = 8;
/// How often kinds are split by where their states lead.
const ROUNDS: usize = 4;

/// States of one kind that lead to the same kinds.
struct Group {
    kind: u32,
    states: u32,
    first: u32,
}

impl Plan {
    /// Give each state its slack, and add to the lexer the states that its kinds
    /// with exceptions settle to.
    pub(super) fn settle(&mut self) {
        let mut kinds = Vec::<u32>::with_capacity(self.states.len());
        let mut sizes = Vec::<u32>::new();
        let mut known = FxHashMap::default();
        for (state, number) in self.states.iter().zip(0u32..) {
            let &Stored { shape, ended, ahead, ends_ignored, ignored_ahead, .. } = state;
            // The reset state is like no other.
            let key = (shape, ended, ahead, ends_ignored, ignored_ahead, number == RESET);
            let kind = *known.entry(key).or_insert_with(|| {
                sizes.push(0);
                sizes.len() as u32 - 1
            });
            sizes[kind as usize] += 1;
            kinds.push(kind);
        }
        if sizes.iter().all(|&states| states < MANY) {
            return;
        }
        let ways = self.split_kinds(&mut kinds, sizes.len());
        let slack = self.slack(&kinds, &ways);
        if slack.iter().all(|&slack| slack == NO_LIMIT || slack < 2) {
            return;
        }
        self.add_settled(&kinds, &ways, &slack);
    }

    /// The targets of a state, by class. Only before states were added.
    fn row_of(&self, state: u32) -> &[u32] {
        let end = self.states.get(state as usize + 1).map(|next| next.targets as usize);
        &self.targets[self.states[state as usize].targets as usize..end.unwrap_or(self.targets.len())]
    }

    /// Split kinds that lead to different kinds, a few levels deep. Returns a
    /// state of each kind that goes the kind's way.
    fn split_kinds(&self, kinds: &mut [u32], mut count: usize) -> Vec<u32> {
        let kind_of = |kinds: &[u32], state: u32| {
            if state == NONE { u64::from(NONE) } else { u64::from(kinds[state as usize]) }
        };
        let mut group_of = vec![0u32; kinds.len()];
        for round in 0.. {
            let mut groups = Vec::<Group>::new();
            let mut known = FxHashMap::<(u32, u64), u32>::default();
            for (state, number) in (0..kinds.len() as u32).zip(&mut group_of) {
                let kind = kinds[state as usize];
                let row = list_key(self.row_of(state).iter().map(|&to| kind_of(kinds, to)));
                *number = *known.entry((kind, row)).or_insert_with(|| {
                    groups.push(Group { kind, states: 0, first: state });
                    groups.len() as u32 - 1
                });
                groups[*number as usize].states += 1;
            }
            // The largest group of each kind.
            let mut main = vec![NONE; count];
            for (group, number) in groups.iter().zip(0..) {
                let main = &mut main[group.kind as usize];
                if *main == NONE || group.states > groups[*main as usize].states {
                    *main = number;
                }
            }
            let before = count;
            let split = groups.iter().zip(0..).map(|(group, number)| {
                let main = main[group.kind as usize];
                let exception = group.states < MANY && groups[main as usize].states >= MANY;
                if number == main || exception {
                    return group.kind;
                }
                count += 1;
                count as u32 - 1
            });
            let split = split.collect::<Vec<_>>();
            if round == ROUNDS || count == before {
                return main.iter().map(|&group| groups[group as usize].first).collect();
            }
            for (kind, &group) in kinds.iter_mut().zip(&group_of) {
                *kind = split[group as usize];
            }
        }
        unreachable!("the last round returns")
    }

    /// How many bytes can be read from each state before one leaves an
    /// exception.
    fn slack(&self, kinds: &[u32], ways: &[u32]) -> Vec<u8> {
        let mut slack = vec![NO_LIMIT; kinds.len()];
        let mut found = Vec::new();
        for (&kind, state) in kinds.iter().zip(0u32..) {
            let way = self.row_of(ways[kind as usize]);
            let regular = self.row_of(state).iter().zip(way).all(|(&to, &way)| {
                to == way || to != NONE && way != NONE && kinds[to as usize] == kinds[way as usize]
            });
            if !regular {
                slack[state as usize] = 0;
                found.push(state);
            }
        }
        if found.is_empty() {
            return slack;
        }
        // The states that lead to each state.
        let mut starts = vec![0u32; kinds.len() + 1];
        for &to in self.targets.iter().filter(|&&to| to != NONE) {
            starts[to as usize + 1] += 1;
        }
        for at in 1..starts.len() {
            starts[at] += starts[at - 1];
        }
        let mut next = starts.clone();
        let mut sources = vec![0u32; starts[kinds.len()] as usize];
        for state in 0..kinds.len() as u32 {
            for &to in self.row_of(state).iter().filter(|&&to| to != NONE) {
                sources[next[to as usize] as usize] = state;
                next[to as usize] += 1;
            }
        }
        let mut at = 0;
        while let Some(&state) = found.get(at) {
            at += 1;
            let more = (slack[state as usize] + 1).min(NO_LIMIT - 1);
            let (start, end) = (starts[state as usize], starts[state as usize + 1]);
            for &source in &sources[start as usize..end as usize] {
                if slack[source as usize] == NO_LIMIT {
                    slack[source as usize] = more;
                    found.push(source);
                }
            }
        }
        slack
    }

    /// Add a state for each kind that has none without a limit.
    fn add_settled(&mut self, kinds: &[u32], ways: &[u32], slack: &[u8]) {
        let mut settled = vec![NONE; ways.len()];
        for ((&kind, &slack), state) in kinds.iter().zip(slack).zip(0u32..) {
            if slack == NO_LIMIT && settled[kind as usize] == NONE {
                settled[kind as usize] = state;
            }
        }
        let mut count = kinds.len() as u32;
        let mut added = Vec::new();
        for (settled, &way) in settled.iter_mut().zip(ways) {
            if *settled == NONE {
                *settled = count;
                added.push(way);
                count += 1;
            }
        }
        let mut states = Vec::with_capacity(added.len());
        let mut targets = Vec::new();
        for (way, number) in added.into_iter().zip(kinds.len() as u32..) {
            let start = (self.targets.len() + targets.len()) as u32;
            targets.extend(self.row_of(way).iter().map(|&to| {
                if to == NONE { NONE } else { settled[kinds[to as usize] as usize] }
            }));
            let state = self.states[way as usize];
            states.push(Stored { targets: start, settled: number, slack: NO_LIMIT, ..state });
        }
        // No token gets from these states to an exception.
        let reach = self.reach;
        for to in self.targets.iter_mut().filter(|to| **to != NONE) {
            let slack = slack[*to as usize];
            if slack != NO_LIMIT && usize::from(slack) >= reach {
                *to = settled[kinds[*to as usize] as usize];
            }
        }
        for ((state, &slack), &kind) in self.states.iter_mut().zip(slack).zip(kinds) {
            if slack != NO_LIMIT {
                state.slack = slack;
                state.settled = settled[kind as usize];
            }
        }
        self.states.append(&mut states);
        self.targets.append(&mut targets);
    }
}
