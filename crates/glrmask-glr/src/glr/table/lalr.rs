//! LALR(1) tables for grammars with tens of thousands of states.
//!
//! - States, steps and rule ends live in a few flat arrays.
//! - What may follow a finished rule is worked out only for rules that do finish,
//!   once per loop in the grammar, and equal sets are kept once.
//! - States with equal rows are merged before any row is written out.

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::row::{ActionRow, GotoRow, SparseRow};
use super::{Action, AdmissionPolicy, GLRTable, GlrTableConstruction};
use crate::ds::bitset::BitSet;
use crate::glr::analysis::{AnalyzedGrammar, EOF};
use crate::grammar::flat::{NonterminalID, Symbol, TerminalID};
use glrmask_invariant::__private::charge_template_build_budget as charge_build_budget;
use glrmask_invariant::build_limits::{check_build_time, count_build_bytes, stage};

#[cfg(test)]
pub(super) mod reference;
#[cfg(test)]
pub(super) mod tests;

/// Marks the place behind the last symbol of a rule. The other bits name the rule.
const END: u32 = 1 << 31;
/// Marks a nonterminal, so that terminals sort first.
const NONTERMINAL: u32 = 1 << 30;
const NONE: u32 = u32::MAX;
/// Tables with fewer states are written on one thread.
const MIN_PARALLEL_STATES: usize = 1024;

/// The rules as one array of symbols. A place is a rule with a dot in it.
struct Rules<'a> {
    grammar: &'a AnalyzedGrammar,
    symbols: Vec<u32>,
    /// The first place of each rule.
    starts: Vec<u32>,
    nullable: Vec<bool>,
}

impl<'a> Rules<'a> {
    fn new(grammar: &'a AnalyzedGrammar) -> Self {
        let places = grammar.rules.iter().map(|rule| rule.rhs.len() + 1).sum::<usize>();
        assert!(places < NONTERMINAL as usize, "too many grammar symbols for one parser table");
        let mut symbols = Vec::with_capacity(places);
        let mut starts = Vec::with_capacity(grammar.rules.len());
        for (index, rule) in grammar.rules.iter().enumerate() {
            starts.push(symbols.len() as u32);
            symbols.extend(rule.rhs.iter().map(|symbol| match *symbol {
                Symbol::Terminal(terminal) => {
                    debug_assert!(terminal < NONTERMINAL);
                    terminal
                }
                Symbol::Nonterminal(nonterminal) => nonterminal | NONTERMINAL,
            }));
            symbols.push(index as u32 | END);
        }
        let mut nullable = vec![false; grammar.rules_by_lhs.len()];
        for &nonterminal in &grammar.nullable {
            nullable[nonterminal as usize] = true;
        }
        Self { grammar, symbols, starts, nullable }
    }

    fn len(&self, rule: u32) -> u32 {
        self.grammar.rules[rule as usize].rhs.len() as u32
    }

    fn of(&self, nonterminal: NonterminalID) -> &'a [u32] {
        &self.grammar.rules_by_lhs[nonterminal as usize]
    }

    /// Whether everything from this place to the end of its rule can be empty.
    fn can_end(&self, mut place: u32) -> bool {
        loop {
            let symbol = self.symbols[place as usize];
            if symbol & END != 0 {
                return true;
            }
            if symbol & NONTERMINAL == 0 || !self.nullable[(symbol & !NONTERMINAL) as usize] {
                return false;
            }
            place += 1;
        }
    }
}

/// Finds numbered things again by their hash.
struct Index {
    slots: Vec<(u32, u32)>,
    len: usize,
}

impl Index {
    fn new() -> Self {
        Self { slots: vec![(0, NONE); 64], len: 0 }
    }

    fn find(&self, hash: u32, mut same: impl FnMut(u32) -> bool) -> Option<u32> {
        let mask = self.slots.len() - 1;
        let mut at = hash as usize & mask;
        loop {
            let (other, value) = self.slots[at];
            if value == NONE {
                return None;
            }
            if other == hash && same(value) {
                return Some(value);
            }
            at = (at + 1) & mask;
        }
    }

    fn insert(&mut self, hash: u32, value: u32) {
        self.len += 1;
        if self.len * 2 > self.slots.len() {
            let grown = vec![(0, NONE); self.slots.len() * 4];
            for (hash, value) in std::mem::replace(&mut self.slots, grown) {
                if value != NONE {
                    self.put(hash, value);
                }
            }
        }
        self.put(hash, value);
    }

    fn put(&mut self, hash: u32, value: u32) {
        let mask = self.slots.len() - 1;
        let mut at = hash as usize & mask;
        while self.slots[at].1 != NONE {
            at = (at + 1) & mask;
        }
        self.slots[at] = (hash, value);
    }
}

#[derive(Default)]
struct Mix(u64);

impl Mix {
    #[inline]
    fn add(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(26) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn finish(self) -> u32 {
        (self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32
    }
}

#[derive(Clone, Copy)]
struct Step {
    symbol: u32,
    target: u32,
    replace: bool,
}

/// A rule that ends in a state. The node knows what may follow it there.
#[derive(Clone, Copy)]
struct End {
    rule: u32,
    depth: u32,
    node: u32,
}

/// Whatever may follow `from` may follow `node`. With a place, `node` is followed
/// by what starts at that place, and by what follows `from` only if the rest of
/// the rule can be empty.
#[derive(Clone, Copy)]
struct Link {
    node: u32,
    from: u32,
    place: u32,
}

/// The LR(0) states. Row `i` of an array with `starts` is `starts[i]..starts[i + 1]`.
struct States {
    steps: Vec<Step>,
    step_starts: Vec<u32>,
    ends: Vec<End>,
    end_starts: Vec<u32>,
    links: Vec<Link>,
    nodes: u32,
}

fn row<'a, T>(items: &'a [T], starts: &[u32], index: usize) -> &'a [T] {
    &items[starts[index] as usize..starts[index + 1] as usize]
}

/// An item after its next symbol was read.
struct Read {
    /// The symbol, then the place behind it.
    key: u64,
    depth: u32,
    node: u32,
    first: bool,
}

impl States {
    fn new(rules: &Rules) -> Self {
        let mut states = Self {
            steps: Vec::new(),
            step_starts: vec![0],
            ends: Vec::new(),
            end_starts: vec![0],
            links: Vec::new(),
            nodes: 1,
        };
        // The items a state starts from: (place, stack depth).
        let mut kernels = vec![(rules.starts[0], rules.len(0))];
        let mut kernel_starts = vec![0u32, 1];
        // The node of the first of them.
        let mut kernel_nodes = vec![0u32];
        let mut index = Index::new();
        index.insert(kernel_hash(&kernels), 0);

        // The node of each nonterminal opened in the current state. Older marks are smaller.
        let mut opened_as = vec![0u32; rules.nullable.len()];
        let mut opened = Vec::<NonterminalID>::new();
        let mut read = Vec::<Read>::new();
        let mut key = Vec::<(u32, u32)>::new();

        let mut source = 0;
        while source < kernel_nodes.len() {
            let first_opened = states.nodes;
            opened.clear();
            read.clear();
            let open = |states: &mut Self,
                        opened_as: &mut [u32],
                        opened: &mut Vec<NonterminalID>,
                        symbol: u32,
                        place: u32,
                        from: u32| {
                let nonterminal = symbol & !NONTERMINAL;
                let node = &mut opened_as[nonterminal as usize];
                if *node < first_opened {
                    *node = states.nodes;
                    states.nodes += 1;
                    opened.push(nonterminal);
                }
                states.links.push(Link { node: *node, from, place: place + 1 });
            };

            let kernel = kernel_starts[source] as usize..kernel_starts[source + 1] as usize;
            for (offset, &(place, depth)) in kernels[kernel].iter().enumerate() {
                let node = kernel_nodes[source] + offset as u32;
                let symbol = rules.symbols[place as usize];
                if symbol & END != 0 {
                    states.ends.push(End { rule: symbol & !END, depth, node });
                    continue;
                }
                if symbol & NONTERMINAL != 0 {
                    open(&mut states, &mut opened_as, &mut opened, symbol, place, node);
                }
                read.push(Read {
                    key: u64::from(symbol) << 32 | u64::from(place + 1),
                    depth,
                    node,
                    first: source == 0,
                });
            }
            let mut next = 0;
            while next < opened.len() {
                let node = first_opened + next as u32;
                let alternatives = rules.of(opened[next]);
                next += 1;
                charge_build_budget("glr_table_lr1", 1 + alternatives.len() as u64);
                for &rule in alternatives {
                    let place = rules.starts[rule as usize];
                    let symbol = rules.symbols[place as usize];
                    if symbol & END != 0 {
                        states.ends.push(End { rule, depth: 0, node });
                        continue;
                    }
                    if symbol & NONTERMINAL != 0 {
                        open(&mut states, &mut opened_as, &mut opened, symbol, place, node);
                    }
                    read.push(Read {
                        key: u64::from(symbol) << 32 | u64::from(place + 1),
                        depth: rules.len(rule),
                        node,
                        first: true,
                    });
                }
            }
            states.end_starts.push(states.ends.len() as u32);

            read.sort_unstable_by_key(|read| read.key);
            for group in read.chunk_by(|left, right| left.key >> 32 == right.key >> 32) {
                // A symbol that opens no rule replaces the top of the stack.
                let replace = !group.iter().any(|read| read.first);
                key.clear();
                for read in group {
                    let place = read.key as u32;
                    if key.last().is_none_or(|last| last.0 != place) {
                        key.push((place, read.depth.saturating_sub(u32::from(replace))));
                    }
                }
                let hash = kernel_hash(&key);
                let known = index.find(hash, |state| {
                    row(&kernels, &kernel_starts, state as usize) == key.as_slice()
                });
                let target = known.unwrap_or_else(|| {
                    let state = kernel_nodes.len() as u32;
                    index.insert(hash, state);
                    kernels.extend_from_slice(&key);
                    kernel_starts.push(kernels.len() as u32);
                    kernel_nodes.push(states.nodes);
                    states.nodes += key.len() as u32;
                    state
                });
                let mut node = kernel_nodes[target as usize];
                for (position, read) in group.iter().enumerate() {
                    node += u32::from(position > 0 && group[position - 1].key != read.key);
                    states.links.push(Link { node, from: read.node, place: NONE });
                }
                states.steps.push(Step { symbol: (group[0].key >> 32) as u32, target, replace });
            }
            states.step_starts.push(states.steps.len() as u32);
            // What was read in this state, and a link for every nonterminal opened.
            count_build_bytes(stage::PARSER_TABLE, 64 + 32 * (read.len() + opened.len()));
            source += 1;
        }
        states
    }

    fn len(&self) -> usize {
        self.step_starts.len() - 1
    }

    fn steps(&self, state: usize) -> &[Step] {
        row(&self.steps, &self.step_starts, state)
    }

    fn ends(&self, state: usize) -> &[End] {
        row(&self.ends, &self.end_starts, state)
    }
}

fn kernel_hash(items: &[(u32, u32)]) -> u32 {
    let mut mix = Mix::default();
    for &(place, depth) in items {
        mix.add(u64::from(place) << 32 | u64::from(depth));
    }
    mix.finish()
}

fn terminal_steps(steps: &[Step]) -> &[Step] {
    &steps[..steps.partition_point(|step| step.symbol < NONTERMINAL)]
}

/// What a finished rule does: accept, or pop `depth` and push a nonterminal.
const ACCEPT: u64 = u64::MAX;

fn effect(rules: &Rules, end: &End) -> u64 {
    if end.rule == 0 {
        return ACCEPT;
    }
    u64::from(rules.grammar.rules[end.rule as usize].lhs) << 32 | u64::from(end.depth)
}

/// Whether ending a rule on anything that may follow its nonterminal anywhere
/// (SLR) leaves every state with one thing to do for each terminal.
fn follow_is_enough(rules: &Rules, states: &States) -> bool {
    let grammar = rules.grammar;
    let follow = |end: &End| {
        grammar.follow[grammar.rules[end.rule as usize].lhs as usize].words()
    };
    let meet = |left: &[u64], right: &[u64]| left.iter().zip(right).any(|(l, r)| l & r != 0);
    let words = (grammar.num_terminals as usize + 1).div_ceil(64);
    let mut shifts = vec![0u64; words];
    let mut taken = vec![0u64; words];
    for state in 0..states.len() {
        let ends = states.ends(state);
        if ends.is_empty() {
            continue;
        }
        shifts.fill(0);
        for step in terminal_steps(states.steps(state)) {
            shifts[step.symbol as usize / 64] |= 1 << (step.symbol % 64);
        }
        taken.fill(0);
        for (position, end) in ends.iter().enumerate() {
            let own = follow(end);
            if meet(own, &shifts) {
                return false;
            }
            if meet(own, &taken)
                && ends[..position].iter().any(|other| {
                    effect(rules, other) != effect(rules, end) && meet(own, follow(other))
                })
            {
                return false;
            }
            for (word, own) in taken.iter_mut().zip(own) {
                *word |= own;
            }
        }
    }
    true
}

/// Sets of terminals, each kept once. Set 0 is empty. The last bit stands for
/// the end of the input.
struct Sets {
    words: Vec<u64>,
    width: usize,
    index: Index,
    scratch: Vec<u64>,
}

impl Sets {
    fn new(num_terminals: u32) -> Self {
        let width = (num_terminals as usize + 1).div_ceil(64);
        let mut sets = Self {
            words: Vec::new(),
            width,
            index: Index::new(),
            scratch: vec![0; width],
        };
        let empty = sets.keep();
        debug_assert_eq!(empty, 0);
        sets
    }

    fn get(&self, set: u32) -> &[u64] {
        &self.words[set as usize * self.width..][..self.width]
    }

    /// The number of the set in `scratch`, which is emptied.
    fn keep(&mut self) -> u32 {
        let mut mix = Mix::default();
        for &word in &self.scratch {
            mix.add(word);
        }
        let hash = mix.finish();
        let known = self.index.find(hash, |set| {
            self.words[set as usize * self.width..][..self.width] == self.scratch
        });
        let set = known.unwrap_or_else(|| {
            let set = (self.words.len() / self.width) as u32;
            self.words.extend_from_slice(&self.scratch);
            self.index.insert(hash, set);
            set
        });
        self.scratch.fill(0);
        set
    }

    fn add_words(&mut self, words: &[u64]) {
        for (word, other) in self.scratch.iter_mut().zip(words) {
            *word |= other;
        }
    }

    fn add_bit(&mut self, bit: u32) {
        self.scratch[bit as usize / 64] |= 1 << (bit % 64);
    }

    /// The union of some sets. Changes the order of the list.
    fn union(&mut self, parts: &mut Vec<u32>) -> u32 {
        parts.sort_unstable();
        parts.dedup();
        match parts[..] {
            [] => return 0,
            [one] | [0, one] => return one,
            _ => {}
        }
        for &part in parts.iter() {
            for offset in 0..self.width {
                self.scratch[offset] |= self.words[part as usize * self.width + offset];
            }
        }
        self.keep()
    }
}

/// What may follow each node (LALR). Nodes that lead to each other share one set.
struct Follow<'a> {
    rules: &'a Rules<'a>,
    links: Vec<(u32, u32)>,
    link_starts: Vec<u32>,
    sets: Sets,
    /// The set of each node, once known.
    known: Vec<u32>,
    /// The terminals each symbol, and each rest of a rule, can start with, once asked for.
    symbol_sets: FxHashMap<u32, u32>,
    place_sets: Vec<u32>,
    order: Vec<u32>,
    low: Vec<u32>,
    visited: u32,
    waiting: Vec<u32>,
    path: Vec<(u32, u32)>,
    parts: Vec<u32>,
}

impl<'a> Follow<'a> {
    fn new(rules: &'a Rules<'a>, states: &States) -> Self {
        let nodes = states.nodes as usize;
        let mut link_starts = vec![0u32; nodes + 2];
        for link in &states.links {
            link_starts[link.node as usize + 2] += 1;
        }
        for node in 2..link_starts.len() {
            link_starts[node] += link_starts[node - 1];
        }
        let mut links = vec![(0, 0); states.links.len()];
        for link in &states.links {
            let at = &mut link_starts[link.node as usize + 1];
            links[*at as usize] = (link.from, link.place);
            *at += 1;
        }
        link_starts.pop();
        Self {
            rules,
            links,
            link_starts,
            sets: Sets::new(rules.grammar.num_terminals),
            known: vec![NONE; nodes],
            symbol_sets: FxHashMap::default(),
            place_sets: vec![NONE; rules.symbols.len()],
            order: vec![0; nodes],
            low: vec![0; nodes],
            visited: 0,
            waiting: Vec::new(),
            path: Vec::new(),
            parts: Vec::new(),
        }
    }

    fn starts_of_symbol(&mut self, symbol: u32) -> u32 {
        if let Some(&set) = self.symbol_sets.get(&symbol) {
            return set;
        }
        if symbol & NONTERMINAL == 0 {
            self.sets.add_bit(symbol);
        } else {
            let first = &self.rules.grammar.first[(symbol & !NONTERMINAL) as usize];
            self.sets.add_words(first.words());
        }
        let set = self.sets.keep();
        self.symbol_sets.insert(symbol, set);
        set
    }

    /// The terminals that can come first from this place on in its rule.
    fn starts_at(&mut self, place: u32) -> u32 {
        if self.place_sets[place as usize] != NONE {
            return self.place_sets[place as usize];
        }
        let mut parts = Vec::new();
        let mut at = place as usize;
        while self.rules.symbols[at] & END == 0 {
            let symbol = self.rules.symbols[at];
            parts.push(self.starts_of_symbol(symbol));
            if symbol & NONTERMINAL == 0
                || !self.rules.nullable[(symbol & !NONTERMINAL) as usize]
            {
                break;
            }
            at += 1;
        }
        let set = self.sets.union(&mut parts);
        self.place_sets[place as usize] = set;
        set
    }

    fn visit(&mut self, node: u32) {
        self.visited += 1;
        self.order[node as usize] = self.visited;
        self.low[node as usize] = self.visited;
        self.waiting.push(node);
        self.path.push((node, self.link_starts[node as usize]));
    }

    /// Tarjan's algorithm: a loop of nodes is finished after everything it leads to.
    fn of(&mut self, wanted: u32) -> u32 {
        if self.known[wanted as usize] != NONE {
            return self.known[wanted as usize];
        }
        self.visit(wanted);
        while let Some(top) = self.path.last_mut() {
            let node = top.0 as usize;
            if top.1 < self.link_starts[node + 1] {
                let (from, place) = self.links[top.1 as usize];
                top.1 += 1;
                if place != NONE && !self.rules.can_end(place) {
                    continue;
                }
                if self.order[from as usize] == 0 {
                    self.visit(from);
                } else if self.known[from as usize] == NONE {
                    self.low[node] = self.low[node].min(self.order[from as usize]);
                }
                continue;
            }
            self.path.pop();
            if let Some(&(parent, _)) = self.path.last() {
                self.low[parent as usize] = self.low[parent as usize].min(self.low[node]);
            }
            if self.low[node] == self.order[node] {
                self.finish(node as u32);
            }
        }
        self.known[wanted as usize]
    }

    fn finish(&mut self, node: u32) {
        let first = self.waiting.iter().rposition(|&other| other == node).unwrap();
        let members = self.waiting.split_off(first);
        let mut parts = std::mem::take(&mut self.parts);
        parts.clear();
        for &member in &members {
            if member == 0 {
                // The whole input ends after the start rule.
                self.sets.add_bit(self.rules.grammar.num_terminals);
                parts.push(self.sets.keep());
            }
            for at in self.link_starts[member as usize]..self.link_starts[member as usize + 1] {
                let (from, place) = self.links[at as usize];
                if place != NONE {
                    parts.push(self.starts_at(place));
                    if !self.rules.can_end(place) {
                        continue;
                    }
                }
                // Nodes of this loop aren't known yet.
                if self.known[from as usize] != NONE {
                    parts.push(self.known[from as usize]);
                }
            }
        }
        let set = self.sets.union(&mut parts);
        for &member in &members {
            self.known[member as usize] = set;
        }
        self.parts = parts;
    }
}

/// What each state does when a rule ends there, in order: (effect, on which terminals).
struct Ends {
    effects: Vec<(u64, u32)>,
    starts: Vec<u32>,
    sets: Sets,
}

impl Ends {
    fn new(rules: &Rules, states: &States, slr: bool) -> Self {
        let mut effects = Vec::with_capacity(states.ends.len());
        let mut starts = Vec::with_capacity(states.len() + 1);
        starts.push(0);
        let mut follow = (!slr).then(|| Follow::new(rules, states));
        let mut sets = Sets::new(rules.grammar.num_terminals);
        let mut anywhere = vec![NONE; rules.nullable.len()];
        let mut parts = Vec::new();
        for state in 0..states.len() {
            let first = effects.len();
            for end in states.ends(state) {
                let set = match &mut follow {
                    Some(follow) => follow.of(end.node),
                    None => {
                        let lhs = rules.grammar.rules[end.rule as usize].lhs as usize;
                        if anywhere[lhs] == NONE {
                            sets.add_words(rules.grammar.follow[lhs].words());
                            anywhere[lhs] = sets.keep();
                        }
                        anywhere[lhs]
                    }
                };
                if set != 0 {
                    effects.push((effect(rules, end), set));
                }
            }
            if effects.len() - first > 1 {
                effects[first..].sort_unstable();
                // Join the sets of equal effects.
                let mut kept = first;
                let mut at = first;
                while at < effects.len() {
                    let what = effects[at].0;
                    parts.clear();
                    while at < effects.len() && effects[at].0 == what {
                        parts.push(effects[at].1);
                        at += 1;
                    }
                    let sets = follow.as_mut().map_or(&mut sets, |follow| &mut follow.sets);
                    effects[kept] = (what, sets.union(&mut parts));
                    kept += 1;
                }
                effects.truncate(kept);
            }
            starts.push(effects.len() as u32);
        }
        Self { effects, starts, sets: follow.map_or(sets, |follow| follow.sets) }
    }

    fn of(&self, state: usize) -> &[(u64, u32)] {
        row(&self.effects, &self.starts, state)
    }
}

/// Puts states with equal rows together until all rows differ. Returns the
/// number of each state's group; groups are in the order of their first state.
fn merge_equal(states: &States, ends: &Ends) -> (Vec<u32>, usize) {
    let count = states.len();
    // Who steps to each state.
    let mut starts = vec![0u32; count + 2];
    for step in &states.steps {
        starts[step.target as usize + 2] += 1;
    }
    for state in 2..starts.len() {
        starts[state] += starts[state - 1];
    }
    let mut sources = vec![0u32; states.steps.len()];
    for state in 0..count {
        for step in states.steps(state) {
            let at = &mut starts[step.target as usize + 1];
            sources[*at as usize] = state as u32;
            *at += 1;
        }
    }
    starts.pop();

    // A group is named after one of its states, and only that state is still looked at.
    let mut group = (0..count as u32).collect::<Vec<_>>();
    let mut next_member = group.clone();
    let mut weight = (0..count).map(|state| starts[state + 1] - starts[state]).collect::<Vec<_>>();
    let mut hashes = vec![0u32; count];
    let mut listed = vec![false; count];
    let mut index = Index::new();
    let mut queue = (0..count as u32).rev().collect::<Vec<_>>();
    let mut queued = vec![true; count];

    while let Some(state) = queue.pop() {
        check_build_time(stage::PARSER_TABLE);
        queued[state as usize] = false;
        if group[state as usize] != state {
            continue;
        }
        let own_steps = states.steps(state as usize);
        let own_ends = ends.of(state as usize);
        let mut mix = Mix::default();
        for step in own_steps {
            let target = group[step.target as usize];
            mix.add(u64::from(step.symbol) << 32 | u64::from(target << 1) | u64::from(step.replace));
        }
        for &(effect, set) in own_ends {
            mix.add(effect);
            mix.add(u64::from(set));
        }
        let hash = mix.finish();
        let same = index.find(hash, |other| {
            other != state
                && group[other as usize] == other
                && hashes[other as usize] == hash
                && ends.of(other as usize) == own_ends
                && states.steps(other as usize).len() == own_steps.len()
                && states.steps(other as usize).iter().zip(own_steps).all(|(left, right)| {
                    left.symbol == right.symbol
                        && left.replace == right.replace
                        && group[left.target as usize] == group[right.target as usize]
                })
        });
        if !listed[state as usize] || hashes[state as usize] != hash {
            hashes[state as usize] = hash;
            listed[state as usize] = true;
            index.insert(hash, state);
        }
        let Some(other) = same else { continue };
        // Rename the group with fewer steps into it: only their rows change.
        let (kept, gone) = if weight[state as usize] > weight[other as usize] {
            (state, other)
        } else {
            (other, state)
        };
        weight[kept as usize] += weight[gone as usize];
        let mut member = gone;
        loop {
            group[member as usize] = kept;
            for &source in row(&sources, &starts, member as usize) {
                if group[source as usize] == source && !queued[source as usize] {
                    queued[source as usize] = true;
                    queue.push(source);
                }
            }
            member = next_member[member as usize];
            if member == gone {
                break;
            }
        }
        next_member.swap(kept as usize, gone as usize);
    }

    let mut numbers = vec![NONE; count];
    let mut groups = 0;
    for name in &mut group {
        let number = &mut numbers[*name as usize];
        if *number == NONE {
            *number = groups;
            groups += 1;
        }
        *name = *number;
    }
    (group, groups as usize)
}

/// One state's row, with the terminals it has an action for.
fn write_row(
    steps: &[Step],
    ends: &[(u64, u32)],
    sets: &Sets,
    group: &[u32],
    num_terminals: u32,
) -> (ActionRow, GotoRow, BitSet) {
    let (shifts, gotos) = steps.split_at(terminal_steps(steps).len());
    let mut words = SmallVec::<[u64; 16]>::from_elem(0, sets.width);
    for &(_, set) in ends {
        for (word, other) in words.iter_mut().zip(sets.get(set)) {
            *word |= other;
        }
    }
    for step in shifts {
        words[step.symbol as usize / 64] |= 1 << (step.symbol % 64);
    }

    let count = words.iter().map(|word| word.count_ones() as usize).sum();
    let mut entries = Vec::<(TerminalID, Action)>::with_capacity(count);
    let mut shifts = shifts.iter().peekable();
    for (position, &word) in words.iter().enumerate() {
        let mut left = word;
        while left != 0 {
            let bit = left & left.wrapping_neg();
            left ^= bit;
            let terminal = (position * 64) as u32 + bit.trailing_zeros();
            let shift = shifts
                .next_if(|step| step.symbol == terminal)
                .map(|step| (group[step.target as usize], step.replace));
            let mut here = ends
                .iter()
                .filter(|(_, set)| sets.get(*set)[position] & bit != 0)
                .map(|&(effect, _)| effect);
            let action = match (shift, here.next(), here.next()) {
                (Some((target, replace)), None, _) => Action::Shift(target, replace),
                (None, Some(ACCEPT), None) => Action::Accept,
                (None, Some(effect), None) => Action::Reduce((effect >> 32) as u32, effect as u32),
                (shift, first, second) => {
                    let effects = first.into_iter().chain(second).chain(here);
                    let mut accept = false;
                    let mut reduces = Vec::new();
                    for effect in effects {
                        if effect == ACCEPT {
                            accept = true;
                        } else {
                            reduces.push(((effect >> 32) as u32, effect as u32));
                        }
                    }
                    Action::Split { shift, reduces, accept }
                }
            };
            entries.push((if terminal == num_terminals { EOF } else { terminal }, action));
        }
    }

    let gotos = gotos.iter().map(|step| {
        (step.symbol & !NONTERMINAL, (group[step.target as usize], step.replace))
    });
    (
        ActionRow::Sparse(SparseRow::from_sorted_unique(entries)),
        gotos.collect(),
        BitSet::from_dense_words(num_terminals as usize + 1, &words)
            .expect("the last bit is the end of the input"),
    )
}

pub(super) fn build_lalr_table(grammar: &AnalyzedGrammar) -> GLRTable {
    let profile = glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
        || glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE_SUMMARY").is_some();
    let mut times = Vec::new();
    let mut started = glrmask_invariant::Instant::now();
    let mut lap = |name: &str| {
        if profile {
            times.push(format!("{name}_ms={:.3}", started.elapsed().as_secs_f64() * 1000.0));
            started = glrmask_invariant::Instant::now();
        }
    };

    let rules = Rules::new(grammar);
    let states = States::new(&rules);
    lap("states");
    let slr = follow_is_enough(&rules, &states);
    let ends = Ends::new(&rules, &states, slr);
    lap("follow");
    let (group, groups) = merge_equal(&states, &ends);
    lap("merge");

    let mut firsts = Vec::with_capacity(groups);
    for (state, &group) in group.iter().enumerate() {
        if group as usize == firsts.len() {
            firsts.push(state);
        }
    }
    let write = |&state: &usize| {
        write_row(states.steps(state), ends.of(state), &ends.sets, &group, grammar.num_terminals)
    };
    let rows: Vec<_> = if groups < MIN_PARALLEL_STATES || rayon::current_num_threads() == 1 {
        firsts.iter().map(write).collect()
    } else {
        firsts.par_iter().map(write).collect()
    };
    let mut action = Vec::with_capacity(groups);
    let mut goto = Vec::with_capacity(groups);
    let mut advance = Vec::with_capacity(groups);
    for (actions, gotos, terminals) in rows {
        count_build_bytes(stage::PARSER_TABLE, 256 + 32 * actions.len());
        action.push(actions);
        goto.push(gotos);
        advance.push(terminals);
    }
    lap("rows");
    if profile {
        eprintln!(
            "[glrmask/profile][lalr] states={} groups={} slr={} nodes={} links={} sets={} {}",
            states.len(),
            groups,
            slr,
            states.nodes,
            states.links.len(),
            ends.sets.words.len() / ends.sets.width,
            times.join(" "),
        );
    }

    GLRTable {
        action,
        goto,
        num_states: groups as u32,
        num_terminals: grammar.num_terminals,
        num_rules: grammar.rules.len() as u32,
        rules: grammar.rules.clone(),
        nonterminal_display_names: grammar.nonterminal_display_names.clone(),
        construction: GlrTableConstruction::Lalr,
        admission_policy: AdmissionPolicy::ExactSimulation,
        advance,
        unconditional_advance: Vec::new(),
        sole_reduction: Vec::new(),
        forwarded_shifts: Default::default(),
        control_terminals: Default::default(),
        skip_terminals: Default::default(),
        // No action has a guard yet.
        guarded_shift_index: vec![FxHashMap::default(); groups],
        direct_regular_wide_frontiers: Vec::new(),
    }
}
