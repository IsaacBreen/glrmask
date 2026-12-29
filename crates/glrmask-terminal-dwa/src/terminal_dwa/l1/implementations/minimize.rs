//! The least machine of a projected residual automaton, whose every state accepts.
//!
//! States are classed in the order in which Tarjan's algorithm closes their components. All that
//! a component leads to is classed by then, so a state on no cycle but its own loops is the class
//! with its row, found by hash. A component of several states is either all known, state for
//! state, which walking it beside one with the same shape shows, or all new, and then refined on
//! its own.

use glrmask_invariant::build_limits::{check_build_time, count_build_bytes, stage};
use std::collections::VecDeque;
use std::hash::Hasher;
use std::ops::Range;

use rustc_hash::{FxHashMap, FxHasher};

use super::support::DEAD;

/// In a row of classes: the class whose row it is.
const SELF: u32 = u32::MAX;

/// How many steps the shape of a component looks ahead from each state.
const SHAPE_STEPS: usize = 3;

/// How many known components of its shape, and how many classes of a component that it leads to, a
/// component is compared with. More only leave states apart that could be one, which is correct.
const MOST_OF_A_SHAPE: usize = 32;
const MOST_LED_TO: usize = 1_000;

pub(super) struct Minimized {
    pub(super) classes: Vec<u32>,
    /// Exact byte-equivalence columns, stored target-contiguously for reverse
    /// preimage scans.
    pub(super) columns: Vec<Box<[u32]>>,
    pub(super) byte_class: [u8; 256],
    pub(super) state_count: usize,
}

/// The input alphabet is already quotiented by exact raw tokenizer columns. That equality is
/// preserved by epsilon closure and terminal projection, so each byte of it keeps its column.
pub(super) fn minimize(transitions: &[Vec<(u8, u32)>], alphabet: &[u8]) -> Minimized {
    let mut byte_class = [0u8; 256];
    for (symbol, &byte) in alphabet.iter().enumerate() {
        byte_class[byte as usize] = symbol as u8;
    }
    let mut known = Known::new(transitions, alphabet.len());
    known.class_all();
    let Known { class, representatives, .. } = known;
    let mut columns = vec![vec![DEAD; representatives.len()].into_boxed_slice(); alphabet.len()];
    for (new, &representative) in representatives.iter().enumerate() {
        for &(symbol, target) in &transitions[representative as usize] {
            columns[symbol as usize][new] = class[target as usize];
        }
    }
    Minimized { classes: class, columns, byte_class, state_count: representatives.len() }
}

impl Minimized {
    /// Take the states together that none of `texts` tells apart, nor the end of one. What the
    /// machine says of any other text from such a state is no longer right.
    pub(super) fn only_for<'a>(&mut self, texts: impl Iterator<Item = &'a [u8]>) {
        let mut farthest = [0usize; 256];
        for text in texts {
            for (place, &byte) in text.iter().rev().enumerate() {
                farthest[usize::from(byte)] = farthest[usize::from(byte)].max(place + 1);
            }
        }
        let mut symbols = vec![[0u64; 4]; farthest.iter().copied().max().unwrap_or(0)];
        for (byte, &farthest) in farthest.iter().enumerate() {
            let symbol = self.byte_class[byte];
            for set in &mut symbols[..farthest] {
                set[usize::from(symbol) / 64] |= 1 << (symbol % 64);
            }
        }
        let mut rows = vec![Vec::new(); self.state_count];
        for (symbol, column) in self.columns.iter().enumerate() {
            for (row, &target) in rows.iter_mut().zip(column).filter(|&(_, &target)| target != DEAD) {
                row.push((symbol as u8, target));
            }
        }
        let class = classes_of_texts(&rows, &symbols);
        let classes = class.iter().max().map_or(0, |&last| last as usize + 1);
        if classes == self.state_count {
            return;
        }
        let mut representative = vec![0; classes];
        for (state, &class) in class.iter().enumerate() {
            representative[class as usize] = state;
        }
        for column in &mut self.columns {
            *column = representative
                .iter()
                .map(|&state| class.get(column[state] as usize).copied().unwrap_or(DEAD))
                .collect();
        }
        for of in &mut self.classes {
            *of = class[*of as usize];
        }
        self.state_count = classes;
    }
}

fn entry(symbol: u8, class: u32) -> u64 {
    u64::from(symbol) << 32 | u64::from(class)
}

fn hash(entries: impl Iterator<Item = u64>) -> u64 {
    let mut hasher = FxHasher::default();
    // It doesn't see zeros that come first.
    hasher.write_u64(1);
    entries.for_each(|entry| hasher.write_u64(entry));
    hasher.finish()
}

struct Known<'a> {
    transitions: &'a [Vec<(u8, u32)>],
    symbols: usize,
    /// The class of each state, `DEAD` until its component is closed.
    class: Vec<u32>,
    /// One state of each class.
    representatives: Vec<u32>,
    /// The rows of the classes, one after the other: symbols with classes, or with `SELF`.
    rows: Vec<u64>,
    row_ends: Vec<usize>,
    /// Classes by the hash of their row; `older` is the one before with the same hash.
    by_row: FxHashMap<u64, u32>,
    older: Vec<u32>,
    /// The state that a class was last compared with.
    compared: Vec<u32>,
    /// The component of each class that is on a cycle, `DEAD` for the others.
    component: Vec<u32>,
    components: Vec<Range<u32>>,
    /// The component that a known one was last compared with, by a member of it.
    component_compared: Vec<u32>,
    /// One class of every component, by the component's shape.
    by_shape: FxHashMap<u64, Vec<u32>>,
    /// Classes that are a component of their own and that `by_shape` doesn't hold yet.
    unshaped: Vec<u32>,
    /// Scratch for one component: what each of its states stands for. `DEAD` elsewhere.
    place: Vec<u32>,
    row: Vec<u64>,
}

/// The steps of a component's states: symbols with known classes, or with `SELF` and the member
/// that they lead to.
#[derive(Default)]
struct Steps {
    steps: Vec<(u64, u32)>,
    ends: Vec<usize>,
}

impl Steps {
    fn of(&self, member: usize) -> &[(u64, u32)] {
        let start = if member == 0 { 0 } else { self.ends[member - 1] };
        &self.steps[start..self.ends[member]]
    }

    /// A hash that components with the same language in each state share, and the member to
    /// compare first. A component that leads to another with its language has a different one.
    fn shape(&self) -> (u64, usize) {
        let members = self.ends.len();
        let mut shown = vec![0u64; members];
        for _ in 0..SHAPE_STEPS {
            shown = (0..members)
                .map(|member| {
                    hash(self.of(member).iter().flat_map(|&(step, inside)| {
                        [step, if inside == DEAD { 0 } else { shown[inside as usize] }]
                    }))
                })
                .collect();
        }
        let first = (0..members).min_by_key(|&member| shown[member]).expect("a component has members");
        shown.sort_unstable();
        shown.dedup();
        (hash(shown.into_iter()), first)
    }
}

impl<'a> Known<'a> {
    fn new(transitions: &'a [Vec<(u8, u32)>], symbols: usize) -> Self {
        Self {
            transitions,
            symbols,
            class: vec![DEAD; transitions.len()],
            representatives: Vec::new(),
            rows: Vec::new(),
            row_ends: Vec::new(),
            by_row: FxHashMap::default(),
            older: Vec::new(),
            compared: Vec::new(),
            component: Vec::new(),
            components: Vec::new(),
            component_compared: Vec::new(),
            by_shape: FxHashMap::default(),
            unshaped: Vec::new(),
            place: vec![DEAD; transitions.len()],
            row: Vec::new(),
        }
    }

    /// Tarjan's algorithm. A state is open while it has a number and no class.
    fn class_all(&mut self) {
        let transitions = self.transitions;
        let mut number = vec![0u32; transitions.len()];
        let mut lowest = vec![0u32; transitions.len()];
        let mut open = Vec::<u32>::new();
        let mut calls = Vec::<(u32, usize)>::new();
        let mut numbered = 0u32;
        for root in 0..transitions.len() as u32 {
            if number[root as usize] != 0 {
                continue;
            }
            let mut entering = Some(root);
            loop {
                if let Some(state) = entering.take() {
                    numbered += 1;
                    number[state as usize] = numbered;
                    lowest[state as usize] = numbered;
                    open.push(state);
                    calls.push((state, 0));
                }
                let Some((state, next)) = calls.last_mut() else { break };
                let state = *state;
                while let Some(&(_, target)) = transitions[state as usize].get(*next) {
                    *next += 1;
                    let seen = number[target as usize];
                    if seen == 0 {
                        entering = Some(target);
                        break;
                    }
                    if self.class[target as usize] == DEAD {
                        lowest[state as usize] = lowest[state as usize].min(seen);
                    }
                }
                if entering.is_some() {
                    continue;
                }
                calls.pop();
                check_build_time(stage::MASKS);
                let reached = lowest[state as usize];
                if let Some(&(caller, _)) = calls.last() {
                    lowest[caller as usize] = lowest[caller as usize].min(reached);
                }
                if reached == number[state as usize] {
                    let first = open.iter().rposition(|&other| other == state).expect("a state is open until its component closes");
                    if first + 1 == open.len() {
                        self.class_one(state);
                    } else {
                        self.class_component(&open[first..]);
                    }
                    open.truncate(first);
                }
            }
        }
    }

    fn row(&self, class: u32) -> &[u64] {
        let start = if class == 0 { 0 } else { self.row_ends[class as usize - 1] };
        &self.rows[start..self.row_ends[class as usize]]
    }

    /// A state that only leads on, or to itself.
    fn class_one(&mut self, state: u32) {
        let mut row = std::mem::take(&mut self.row);
        row.clear();
        row.extend(self.transitions[state as usize].iter().map(|&(symbol, target)| {
            entry(symbol, if target == state { SELF } else { self.class[target as usize] })
        }));
        let class = match self.same_as_target(state, &row).or_else(|| self.with_row(&row)) {
            Some(class) => class,
            None => {
                let class = self.add(state, &row);
                if row.iter().any(|&entry| entry as u32 == SELF) {
                    self.add_component(class);
                    self.unshaped.push(class);
                }
                class
            }
        };
        self.class[state as usize] = class;
        self.row = row;
    }

    /// The class that a state leads to and is itself: what goes there, loops there.
    fn same_as_target(&mut self, state: u32, row: &[u64]) -> Option<u32> {
        for &target in row {
            let class = target as u32;
            if class == SELF || self.compared[class as usize] == state {
                continue;
            }
            self.compared[class as usize] = state;
            let theirs = self.row(class);
            if theirs.len() == row.len()
                && theirs.iter().zip(row).all(|(&theirs, &ours)| {
                    theirs == if ours as u32 == class { ours | u64::from(SELF) } else { ours }
                })
            {
                return Some(class);
            }
        }
        None
    }

    fn with_row(&self, row: &[u64]) -> Option<u32> {
        let mut class = *self.by_row.get(&hash(row.iter().copied()))?;
        while class != DEAD {
            if self.row(class) == row {
                return Some(class);
            }
            class = self.older[class as usize];
        }
        None
    }

    fn add(&mut self, representative: u32, row: &[u64]) -> u32 {
        count_build_bytes(stage::MASKS, 50 + row.len() * 8);
        let class = self.representatives.len() as u32;
        self.representatives.push(representative);
        self.rows.extend_from_slice(row);
        self.row_ends.push(self.rows.len());
        self.older.push(self.by_row.insert(hash(row.iter().copied()), class).unwrap_or(DEAD));
        self.compared.push(DEAD);
        self.component.push(DEAD);
        class
    }

    /// The classes from `first` on are a component.
    fn add_component(&mut self, first: u32) {
        let classes = first..self.representatives.len() as u32;
        self.component[first as usize..].fill(self.components.len() as u32);
        self.components.push(classes);
        self.component_compared.push(DEAD);
    }

    /// Several states that all lead to each other. If one of them is a known class, then so are
    /// the others, which it leads to. If none is, no step inside leads to a known class.
    fn class_component(&mut self, members: &[u32]) {
        for (at, &member) in members.iter().enumerate() {
            self.place[member as usize] = at as u32;
        }
        let mut steps = Steps::default();
        for &member in members {
            steps.steps.extend(self.transitions[member as usize].iter().map(|&(symbol, target)| {
                match self.place[target as usize] {
                    DEAD => (entry(symbol, self.class[target as usize]), DEAD),
                    at => (entry(symbol, SELF), at),
                }
            }));
            steps.ends.push(steps.steps.len());
        }
        for &member in members {
            self.place[member as usize] = DEAD;
        }
        if self.follow_target(members, &steps) {
            return;
        }
        for class in std::mem::take(&mut self.unshaped) {
            let row = self.row(class);
            let steps = Steps {
                steps: row.iter().map(|&step| (step, if step as u32 == SELF { 0 } else { DEAD })).collect(),
                ends: vec![row.len()],
            };
            self.by_shape.entry(steps.shape().0).or_default().push(class);
        }
        let (shape, first) = steps.shape();
        for at in 0..self.by_shape.get(&shape).map_or(0, |known| known.len().min(MOST_OF_A_SHAPE)) {
            if self.follow(members, members[first], self.by_shape[&shape][at]) {
                return;
            }
        }
        self.refine(members, &steps);
        self.by_shape.entry(shape).or_default().push(self.class[members[first] as usize]);
    }

    /// Class a component that leads to its own classes: whatever steps to one of them is one of
    /// those that do so.
    fn follow_target(&mut self, members: &[u32], steps: &Steps) -> bool {
        for (at, &member) in members.iter().enumerate() {
            for &(step, _) in steps.of(at) {
                let target = step as u32;
                if target == SELF || self.component[target as usize] == DEAD {
                    continue;
                }
                let component = self.component[target as usize] as usize;
                if std::mem::replace(&mut self.component_compared[component], members[0]) == members[0] {
                    continue;
                }
                for class in self.components[component].clone().take(MOST_LED_TO) {
                    let step = if class == target { step | u64::from(SELF) } else { step };
                    if self.row(class).binary_search(&step).is_ok() && self.follow(members, member, class) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Class a component by walking it beside the known classes, one member from `class`.
    fn follow(&mut self, members: &[u32], member: u32, class: u32) -> bool {
        let mut place = std::mem::take(&mut self.place);
        place[member as usize] = class;
        let mut walk = vec![member];
        let mut same = true;
        'walk: while let Some(state) = walk.pop() {
            let class = place[state as usize];
            let edges = &self.transitions[state as usize];
            let row = self.row(class);
            same = row.len() == edges.len();
            if !same {
                break;
            }
            for (&theirs, &(symbol, target)) in row.iter().zip(edges) {
                let leads_to = if theirs as u32 == SELF { class } else { theirs as u32 };
                let mut ours = self.class[target as usize];
                if ours == DEAD {
                    let place = &mut place[target as usize];
                    if *place == DEAD {
                        *place = leads_to;
                        walk.push(target);
                    }
                    ours = *place;
                }
                same = theirs >> 32 == u64::from(symbol) && ours == leads_to;
                if !same {
                    break 'walk;
                }
            }
        }
        for &member in members {
            if same {
                self.class[member as usize] = place[member as usize];
            }
            place[member as usize] = DEAD;
        }
        self.place = place;
        same
    }

    /// Class a component of which no state is known.
    fn refine(&mut self, members: &[u32], steps: &Steps) {
        let mut ids = FxHashMap::<Vec<u64>, u32>::default();
        let mut inside = Vec::with_capacity(members.len());
        let blocks = (0..members.len())
            .map(|member| {
                let steps = steps.of(member);
                count_build_bytes(stage::MASKS, 100 + steps.len() * 16);
                inside.push(
                    steps
                        .iter()
                        .filter(|&&(_, inside)| inside != DEAD)
                        .map(|&(step, inside)| ((step >> 32) as u8, inside))
                        .collect::<Vec<_>>(),
                );
                let next = ids.len() as u32;
                *ids.entry(steps.iter().map(|&(step, _)| step).collect()).or_insert(next)
            })
            .collect::<Vec<_>>();
        let blocks = split(&inside, self.symbols, &blocks);
        let first_class = self.representatives.len() as u32;
        let mut representatives = Vec::<u32>::new();
        for (&member, &block) in members.iter().zip(&blocks) {
            self.class[member as usize] = first_class + block;
            if representatives.len() <= block as usize {
                representatives.resize(block as usize + 1, DEAD);
            }
            representatives[block as usize] = member;
        }
        let mut row = std::mem::take(&mut self.row);
        for representative in representatives {
            let own = self.class[representative as usize];
            row.clear();
            row.extend(self.transitions[representative as usize].iter().map(|&(symbol, target)| {
                let class = self.class[target as usize];
                entry(symbol, if class == own { SELF } else { class })
            }));
            let class = self.add(representative, &row);
            debug_assert_eq!(class, own);
        }
        self.row = row;
        self.add_component(first_class);
    }
}

/// Sets of symbols: the first holds all that end a text, the next all that come right before the
/// end or at it, and so on: each holds the one before it, read from the back.
pub(super) type FromTheEnd = [[u64; 4]];

/// Class the states of a machine by the texts that step through it to their end, among those
/// whose `n`-th symbol from the end is always in `symbols[n - 1]`. Each set must hold the next.
///
/// Two states of a class may lead to different ones, but then no text can tell those apart in the
/// steps that it has left. So any state can stand for its class.
fn classes_of_texts(transitions: &[Vec<(u8, u32)>], symbols: &FromTheEnd) -> Vec<u32> {
    struct Group {
        class: u32,
        state: u32,
        size: u32,
        older: u32,
    }
    let states = transitions.len();
    let mut starts = vec![0u32; states + 1];
    for &(_, target) in transitions.iter().flatten() {
        starts[target as usize] += 1;
    }
    let mut steps = 0;
    for start in &mut starts {
        steps += *start;
        *start = steps;
    }
    let mut to = vec![(0u8, 0u32); steps as usize];
    for (source, row) in transitions.iter().enumerate() {
        for &(symbol, target) in row {
            starts[target as usize] -= 1;
            to[starts[target as usize] as usize] = (symbol, source as u32);
        }
    }

    // The classes for texts that are one longer. Of a class, only the states that step to one
    // whose class is new can differ from the others, and they do.
    let mut class = vec![0u32; states];
    let mut sizes = vec![states as u32];
    let mut stepping = (0..states as u32).collect::<Vec<_>>();
    let mut seen = vec![0usize; states];
    let mut groups = Vec::<Group>::new();
    let mut by_row = FxHashMap::<u64, u32>::default();
    let mut group_of = Vec::<u32>::new();
    let mut largest = Vec::<u32>::new();
    for (at, set) in symbols.iter().enumerate() {
        check_build_time(stage::MASKS);
        let row = |state: u32| {
            transitions[state as usize]
                .iter()
                .filter(|&&(symbol, _)| holds(set, symbol))
                .map(|&(symbol, target)| entry(symbol, class[target as usize]))
        };
        groups.clear();
        by_row.clear();
        group_of.clear();
        for &state in &stepping {
            let own = class[state as usize];
            let key = hash(row(state).chain([u64::from(own)]));
            let mut group = by_row.get(&key).copied().unwrap_or(DEAD);
            while let Some(known) = groups.get(group as usize) {
                if known.class == own && row(known.state).eq(row(state)) {
                    break;
                }
                group = known.older;
            }
            if group == DEAD {
                group = groups.len() as u32;
                let older = by_row.insert(key, group).unwrap_or(DEAD);
                groups.push(Group { class: own, state, size: 0, older });
            }
            groups[group as usize].size += 1;
            group_of.push(group);
        }
        // The largest group keeps the class, unless there are others that keep it.
        largest.resize(sizes.len(), DEAD);
        for (group, of) in groups.iter().enumerate() {
            sizes[of.class as usize] -= of.size;
            let largest = &mut largest[of.class as usize];
            if *largest == DEAD || groups[*largest as usize].size < of.size {
                *largest = group as u32;
            }
        }
        for (group, of) in groups.iter_mut().enumerate() {
            let old = of.class as usize;
            if sizes[old] == 0 && largest[old] == group as u32 {
                continue;
            }
            of.class = sizes.len() as u32;
            sizes.push(of.size);
        }
        for &state in &stepping {
            let old = class[state as usize] as usize;
            if largest[old] != DEAD && groups[largest[old] as usize].class as usize == old {
                sizes[old] = groups[largest[old] as usize].size;
            }
            largest[old] = DEAD;
        }
        let renamed = std::mem::take(&mut stepping).into_iter().zip(&group_of).filter(|&(state, &group)| {
            let new = groups[group as usize].class;
            std::mem::replace(&mut class[state as usize], new) != new
        });
        let Some(next) = symbols.get(at + 1) else {
            renamed.for_each(drop);
            break;
        };
        let mut sources = Vec::new();
        for (state, _) in renamed {
            for &(symbol, source) in &to[starts[state as usize] as usize..starts[state as usize + 1] as usize] {
                if holds(next, symbol) && std::mem::replace(&mut seen[source as usize], at + 1) != at + 1 {
                    sources.push(source);
                }
            }
        }
        if sources.is_empty() {
            break;
        }
        stepping = sources;
    }
    class
}

fn holds(set: &[u64; 4], symbol: u8) -> bool {
    set[usize::from(symbol) / 64] >> (symbol % 64) & 1 != 0
}

/// Hopcroft's algorithm: the coarsest classes inside `initial_classes` that every step respects.
/// States that lack a step on some symbol are told apart from those that have one.
pub(super) fn split(
    transitions: &[Vec<(u8, u32)>],
    symbols: usize,
    initial_classes: &[u32],
) -> Vec<u32> {
    let live = transitions.len();
    debug_assert_eq!(initial_classes.len(), live);

    let mut class = initial_classes.to_vec();
    let block_count = class
        .iter()
        .copied()
        .max()
        .map_or(0usize, |value| value as usize + 1);
    let mut blocks = vec![Vec::<u32>::new(); block_count.max(usize::from(live != 0))];
    let mut position_in_block = vec![0u32; live];
    for (state, &block) in class.iter().enumerate() {
        position_in_block[state] = blocks[block as usize].len() as u32;
        blocks[block as usize].push(state as u32);
    }

    debug_assert!(symbols <= 256);
    let cells = symbols.saturating_mul(live);
    count_build_bytes(stage::MASKS, cells + live * 50 + transitions.iter().map(|row| row.len() * 12).sum::<usize>());
    let target_symbol_words = symbols.div_ceil(64);
    let mut target_symbol_bits = vec![0u64; live.saturating_mul(target_symbol_words)];
    for row in transitions {
        for &(symbol, target) in row {
            if target_symbol_words != 0 {
                let word = symbol as usize / 64;
                let bit = symbol as usize % 64;
                target_symbol_bits[target as usize * target_symbol_words + word] |= 1u64 << bit;
            }
        }
    }
    // Keep one compact rank byte per `(symbol, target)` cell, but store counts
    // and predecessor offsets only for non-empty cells. This preserves O(1)
    // splitter lookup while avoiding several dense u32 arrays of
    // `symbols * live` entries.
    let mut target_symbol_counts = vec![0u32; live];
    for target in 0..live {
        let start = target * target_symbol_words;
        let end = start + target_symbol_words;
        target_symbol_counts[target] = target_symbol_bits[start..end]
            .iter()
            .map(|word| word.count_ones())
            .sum();
    }
    let mut target_symbol_offsets = vec![0u32; live + 1];
    for target in 0..live {
        target_symbol_offsets[target + 1] =
            target_symbol_offsets[target] + target_symbol_counts[target];
    }
    let mut target_symbols = vec![(0u8, 0u32); target_symbol_offsets[live] as usize];
    // Rank among the non-empty symbols for this target. With fewer than 256
    // symbols, rank 255 is free as an absent sentinel, so the refinement hot
    // loop can avoid a separate presence-bit lookup. A full 256-symbol
    // alphabet can legitimately use rank 255 and therefore retains the exact
    // `target_symbol_bits` presence check.
    let mut pair_rank = vec![u8::MAX; cells];
    for target in 0..live {
        let bits_start = target * target_symbol_words;
        let mut rank = 0usize;
        for word_index in 0..target_symbol_words {
            let mut bits = target_symbol_bits[bits_start + word_index];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let symbol = word_index * 64 + bit;
                debug_assert!(symbol < symbols);
                debug_assert!(rank <= u8::MAX as usize);
                let pair = target_symbol_offsets[target] as usize + rank;
                target_symbols[pair].0 = symbol as u8;
                pair_rank[symbol * live + target] = rank as u8;
                rank += 1;
                bits &= bits - 1;
            }
        }
        debug_assert_eq!(rank, target_symbol_counts[target] as usize);
    }
    for row in transitions {
        for &(symbol, target) in row {
            let rank = pair_rank[symbol as usize * live + target as usize];
            let pair = target_symbol_offsets[target as usize] as usize + rank as usize;
            target_symbols[pair].1 += 1;
        }
    }
    let pair_count = target_symbols.len();
    let mut predecessor_offsets = vec![0u32; pair_count + 1];
    for (pair, &(_, count)) in target_symbols.iter().enumerate() {
        predecessor_offsets[pair + 1] = predecessor_offsets[pair] + count;
    }
    let mut next = predecessor_offsets[..pair_count].to_vec();
    let mut predecessors = vec![0u32; predecessor_offsets[pair_count] as usize];
    for (source, row) in transitions.iter().enumerate() {
        for &(symbol, target) in row {
            let rank = pair_rank[symbol as usize * live + target as usize];
            let pair = target_symbol_offsets[target as usize] as usize + rank as usize;
            let slot = &mut next[pair];
            predecessors[*slot as usize] = source as u32;
            *slot += 1;
        }
    }
    drop(next);
    drop(target_symbol_counts);
    let target_symbol_bits = (symbols == 256).then_some(target_symbol_bits);

    // There can be at most `live` blocks. Keep their per-symbol incoming counts
    // contiguous so splits append one zeroed row instead of allocating and
    // boxing a fresh row ~once per final equivalence class.
    let mut block_incoming = Vec::<u32>::with_capacity(live.saturating_mul(symbols));
    block_incoming.resize(blocks.len().saturating_mul(symbols), 0);
    for row in transitions {
        for &(symbol, target) in row {
            let block = class[target as usize] as usize;
            block_incoming[block * symbols + symbol as usize] += 1;
        }
    }
    // A `(u32, usize)` queue entry occupies 16 bytes on 64-bit targets. The
    // symbol fits in one byte, so pack it into the low byte of a u64 and keep
    // the block ID in the upper bits. FIFO order and refinement semantics are
    // unchanged while large worklists move half as many bytes.
    let mut queue = VecDeque::<u64>::new();
    // Input symbols are u8-valued, so four words cover every possible symbol.
    // Inline masks avoid one allocation per block and make queue membership a
    // compact bit test instead of a pointer-chasing byte lookup.
    let mut queued = vec![[0u64; 4]; blocks.len()];
    for block in 0..blocks.len() {
        for symbol in 0..symbols {
            if block_incoming[block * symbols + symbol] != 0 {
                queue.push_back(((block as u64) << 8) | symbol as u64);
                queued[block][symbol / 64] |= 1u64 << (symbol % 64);
            }
        }
    }
    let mut affected_members = vec![Vec::<u32>::new(); blocks.len()];
    let mut affected_blocks = Vec::<u32>::new();
    let mut affected_mark = vec![false; live];

    while let Some(work) = queue.pop_front() {
        check_build_time(stage::MASKS);
        let splitter = (work >> 8) as u32;
        let symbol = (work & 0xff) as usize;
        queued[splitter as usize][symbol / 64] &= !(1u64 << (symbol % 64));
        for &target in &blocks[splitter as usize] {
            let cell = symbol * live + target as usize;
            let rank = if symbols < 256 {
                let rank = pair_rank[cell];
                if rank == u8::MAX {
                    continue;
                }
                rank
            } else {
                let word = symbol / 64;
                let bit = 1u64 << (symbol % 64);
                if target_symbol_bits.as_ref().expect("full alphabet presence bits")
                    [target as usize * target_symbol_words + word]
                    & bit
                    == 0
                {
                    continue;
                }
                pair_rank[cell]
            };
            let pair = target_symbol_offsets[target as usize] as usize + rank as usize;
            let start = predecessor_offsets[pair] as usize;
            let end = predecessor_offsets[pair + 1] as usize;
            for &source in &predecessors[start..end] {
                let block = class[source as usize];
                let members = &mut affected_members[block as usize];
                if members.is_empty() {
                    affected_blocks.push(block);
                }
                members.push(source);
            }
        }
        for block_id in affected_blocks.drain(..) {
            let block_id = block_id as usize;
            let mut sources = std::mem::take(&mut affected_members[block_id]);
            if sources.len() == blocks[block_id].len() {
                sources.clear();
                affected_members[block_id] = sources;
                continue;
            }
            let new_id = blocks.len();
            // For one fixed input symbol a deterministic DFA has at most one
            // outgoing edge per source, so `sources` contains no duplicates.
            if sources.len() <= blocks[block_id].len() - sources.len() {
                // The affected side is the smaller half. Remove just those
                // states from the old block; this is cheaper than rescanning
                // the whole block to materialize its complement.
                let mut inside = Vec::with_capacity(sources.len());
                for &source in &sources {
                    let source = source as usize;
                    let position = position_in_block[source] as usize;
                    debug_assert_eq!(blocks[block_id][position] as usize, source);
                    let removed = blocks[block_id].swap_remove(position);
                    debug_assert_eq!(removed as usize, source);
                    if position < blocks[block_id].len() {
                        let moved = blocks[block_id][position] as usize;
                        position_in_block[moved] = position as u32;
                    }
                    position_in_block[source] = inside.len() as u32;
                    class[source] = new_id as u32;
                    inside.push(source as u32);
                }
                blocks.push(inside);
                sources.clear();
                affected_members[block_id] = sources;
            } else {
                // The affected side is the larger half. Keep it under the old
                // block id and move the smaller complement instead. `sources`
                // already materializes the whole affected side, so replace the
                // old block with it directly and recycle the old block buffer
                // as this block's predecessor scratch.
                for &source in &sources {
                    affected_mark[source as usize] = true;
                }
                let mut old_block = std::mem::take(&mut blocks[block_id]);
                let mut complement = Vec::with_capacity(old_block.len() - sources.len());
                for &state in &old_block {
                    if !affected_mark[state as usize] {
                        complement.push(state);
                    }
                }
                debug_assert_eq!(complement.len() + sources.len(), old_block.len());
                for (position, &source) in sources.iter().enumerate() {
                    let source = source as usize;
                    debug_assert_eq!(class[source] as usize, block_id);
                    affected_mark[source] = false;
                    position_in_block[source] = position as u32;
                }
                for (position, &state) in complement.iter().enumerate() {
                    let state = state as usize;
                    class[state] = new_id as u32;
                    position_in_block[state] = position as u32;
                }
                blocks[block_id] = sources;
                blocks.push(complement);
                old_block.clear();
                affected_members[block_id] = old_block;
            }

            count_build_bytes(stage::MASKS, 100 + symbols * 4);
            block_incoming.resize((new_id + 1).saturating_mul(symbols), 0);
            let new_base = new_id * symbols;
            let old_base = block_id * symbols;
            let mut touched = [0u64; 4];
            for &state in &blocks[new_id] {
                let start = target_symbol_offsets[state as usize] as usize;
                let end = target_symbol_offsets[state as usize + 1] as usize;
                for &(symbol, count) in &target_symbols[start..end] {
                    let symbol = symbol as usize;
                    block_incoming[new_base + symbol] += count;
                    touched[symbol / 64] |= 1u64 << (symbol % 64);
                }
            }
            for (word_index, &word) in touched.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let symbol = word_index * 64 + bit;
                    block_incoming[old_base + symbol] -= block_incoming[new_base + symbol];
                    bits &= bits - 1;
                }
            }
            queued.push([0u64; 4]);
            affected_members.push(Vec::new());

            for other_symbol in 0..symbols {
                let word = other_symbol / 64;
                let bit = 1u64 << (other_symbol % 64);
                if queued[block_id][word] & bit != 0 {
                    if block_incoming[new_base + other_symbol] != 0 {
                        queue.push_back(((new_id as u64) << 8) | other_symbol as u64);
                        queued[new_id][word] |= bit;
                    }
                } else {
                    let smaller = if blocks[block_id].len() <= blocks[new_id].len() {
                        block_id
                    } else {
                        new_id
                    };
                    if block_incoming[smaller * symbols + other_symbol] != 0
                        && queued[smaller][word] & bit == 0
                    {
                        queue.push_back(((smaller as u64) << 8) | other_symbol as u64);
                        queued[smaller][word] |= bit;
                    }
                }
            }
        }
    }
    class
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Moore's algorithm: classes in the order of their first state.
    fn plainly(transitions: &[Vec<(u8, u32)>], initial: &[u32]) -> Vec<u32> {
        let mut class = first_seen(initial.iter().copied());
        loop {
            let next = first_seen(transitions.iter().zip(&class).map(|(row, &own)| {
                (own, row.iter().map(|&(symbol, target)| (symbol, class[target as usize])).collect::<Vec<_>>())
            }));
            if next == class {
                return class;
            }
            class = next;
        }
    }

    fn first_seen<T: std::hash::Hash + Eq>(of_states: impl Iterator<Item = T>) -> Vec<u32> {
        let mut ids = FxHashMap::default();
        of_states
            .map(|shown| {
                let next = ids.len() as u32;
                *ids.entry(shown).or_insert(next)
            })
            .collect()
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }

        /// A small machine, then states that copy the steps of earlier ones up to equivalence:
        /// each copy leads to some copy of where its original leads.
        fn automaton(&mut self, symbols: usize) -> Vec<Vec<(u8, u32)>> {
            let core = 1 + self.below(7);
            let backwards = self.below(3) == 0;
            let density = 1 + self.below(3);
            let mut rows = (0..core)
                .map(|state| {
                    (0..symbols)
                        .filter_map(|symbol| {
                            let target = self.below(core);
                            (self.below(4) < density && (backwards || target >= state))
                                .then_some((symbol as u8, target as u32))
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut copies = (0..core as u32).map(|state| vec![state]).collect::<Vec<_>>();
            let originals = (0..self.below(20)).map(|_| self.below(core)).collect::<Vec<_>>();
            for (at, &original) in originals.iter().enumerate() {
                copies[original].push((core + at) as u32);
            }
            for original in originals {
                let row = rows[original]
                    .clone()
                    .into_iter()
                    .map(|(symbol, target)| {
                        let of_target = copies.iter().find(|of| of.contains(&target)).expect("every state is a copy");
                        (symbol, of_target[self.below(of_target.len())])
                    })
                    .collect();
                rows.push(row);
            }
            // The order of the states must not matter.
            let mut order = (0..rows.len()).collect::<Vec<_>>();
            for at in (1..order.len()).rev() {
                order.swap(at, self.below(at + 1));
            }
            let mut shuffled = vec![Vec::new(); rows.len()];
            for (state, row) in rows.into_iter().enumerate() {
                shuffled[order[state]] =
                    row.into_iter().map(|(symbol, target)| (symbol, order[target as usize] as u32)).collect();
            }
            shuffled
        }
    }

    #[test]
    fn classes_are_those_of_a_plain_refinement() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for _ in 0..20_000 {
            let alphabet = *b"abc";
            let transitions = random.automaton(alphabet.len());
            let least = minimize(&transitions, &alphabet);
            assert_eq!(
                first_seen(least.classes.iter().copied()),
                plainly(&transitions, &vec![0; transitions.len()]),
                "{transitions:?}",
            );
            for (row, &class) in transitions.iter().zip(&least.classes) {
                let mut leads_to = [DEAD; 3];
                for &(symbol, target) in row {
                    leads_to[symbol as usize] = least.classes[target as usize];
                }
                for (symbol, &byte) in alphabet.iter().enumerate() {
                    assert_eq!(usize::from(least.byte_class[byte as usize]), symbol);
                    assert_eq!(least.columns[symbol][class as usize], leads_to[symbol]);
                }
            }
            assert_eq!(least.classes.iter().max().map_or(0, |&last| last as usize + 1), least.state_count);
        }
    }

    #[test]
    fn splits_are_those_of_a_plain_refinement() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        for _ in 0..5_000 {
            let transitions = random.automaton(3);
            let kinds = 1 + random.below(3);
            let initial = first_seen((0..transitions.len()).map(|_| random.below(kinds)));
            let classes = split(&transitions, 3, &initial);
            assert_eq!(first_seen(classes.into_iter()), plainly(&transitions, &initial), "{transitions:?} {initial:?}");
        }
    }

    #[test]
    fn splits_on_the_last_of_256_symbols() {
        let to = |last: u32| (0..=255u8).map(|symbol| (symbol, if symbol == 255 { last } else { 2 })).collect();
        let transitions = [to(2), to(3), Vec::new(), Vec::new()];
        assert_eq!(first_seen(split(&transitions, 256, &[0, 0, 1, 2]).into_iter()), [0, 1, 2, 3]);
    }

    #[test]
    fn a_deep_machine_needs_no_deep_stack() {
        let length = 300_000u32;
        let transitions = (0..length).map(|state| vec![(0, (state + 1) % length)]).collect::<Vec<_>>();
        assert_eq!(minimize(&transitions, b"a").state_count, 1);
    }

    #[test]
    fn look_alikes_are_told_apart_and_found_again() {
        // Pairs of states that differ only in where they lead, down a chain. All of them twice.
        let pairs = 500u32;
        let mut transitions = (0..pairs).map(|at| at.checked_sub(1).map(|next| (0, next)).into_iter().collect()).collect::<Vec<_>>();
        for at in 0..2 * pairs {
            let first = transitions.len() as u32;
            transitions.push(vec![(1, first + 1)]);
            transitions.push(vec![(0, at % pairs), (1, first)]);
        }
        assert_eq!(minimize(&transitions, b"ab").state_count, 3 * pairs as usize);
    }

    #[test]
    fn classes_of_texts_are_those_of_a_plain_refinement() {
        let mut random = Random(0x1b87_3593_cc9e_2d51);
        for _ in 0..20_000 {
            let transitions = random.automaton(3);
            let mut symbols = Vec::new();
            let mut set = 0b111u64;
            for _ in 0..random.below(8) {
                set &= !(u64::from(random.below(4) == 0) << random.below(3));
                symbols.push([set, 0, 0, 0]);
            }
            let mut class = vec![0u32; transitions.len()];
            for set in &symbols {
                class = first_seen(transitions.iter().zip(&class).map(|(row, &own)| {
                    let steps = row.iter().filter(|&&(symbol, _)| holds(set, symbol));
                    (own, steps.map(|&(symbol, target)| (symbol, class[target as usize])).collect::<Vec<_>>())
                }));
            }
            assert_eq!(
                first_seen(classes_of_texts(&transitions, &symbols).into_iter()),
                class,
                "{transitions:?} {symbols:?}",
            );
        }
    }

    #[test]
    fn a_machine_only_for_some_texts_is_right_for_their_ends() {
        let mut random = Random(0x4cf5_ad43_2745_937f);
        for _ in 0..20_000 {
            let transitions = random.automaton(3);
            let texts = (0..1 + random.below(4))
                .map(|_| (0..random.below(9)).map(|_| random.below(3) as u8).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let mut machine = minimize(&transitions, &[0, 1, 2]);
            let least = machine.state_count;
            machine.only_for(texts.iter().map(Vec::as_slice));
            assert!(machine.state_count <= least);
            for end in texts.iter().flat_map(|text| (0..=text.len()).map(|start| &text[start..])) {
                for state in 0..transitions.len() as u32 {
                    let whole = end.iter().try_fold(state, |state, &symbol| {
                        transitions[state as usize].iter().find(|step| step.0 == symbol).map(|step| step.1)
                    });
                    let short = end.iter().try_fold(machine.classes[state as usize], |class, &symbol| {
                        Some(machine.columns[symbol as usize][class as usize]).filter(|&class| class != DEAD)
                    });
                    assert_eq!(whole.is_some(), short.is_some(), "{transitions:?} {texts:?} {end:?} {state}");
                }
            }
        }
    }
}
