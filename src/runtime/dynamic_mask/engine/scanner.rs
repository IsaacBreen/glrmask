//! The lexer half of a walk, which knows nothing of the parser.
//!
//! What walks need of the lexer is laid out once, when the constraint is made
//! ([`Plan`]). Bytes that lead a state to the same place form a class, and
//! everything downstream is worked out per class, not per byte. States that
//! split the bytes into the same classes share one [`Shape`].

mod plain;
mod settle;

use rayon::prelude::*;
use smallvec::SmallVec;

use plain::PLAIN_BYTES;
pub(super) use plain::PLAIN_GROUPS;

use crate::automata::lexer::Lexer;
use crate::automata::lexer::tokenizer::{CountedLexer, CountedState, Tokenizer};
use crate::compiler::glr::stacks::has;
use crate::compiler::glr::table::GLRTable;
use crate::ds::stamped::{Table, list_key, pair};
use crate::runtime::artifact::{Constraint, DynamicMaskVocab};
use crate::runtime::compact_walk::{
    ASCII_GROUP, ASCII_GROUPS, MULTIBYTE, MULTIBYTES, ends_space, lead_phase, phase_rest,
};

pub(super) const NONE: u32 = u32::MAX;
/// The number of the state that starts a new terminal.
pub(super) const RESET: u32 = 0;
/// The number of the empty set of pending guards.
pub(super) const PASSED: u32 = 0;
/// Not worked out yet: a target of a state of a counted lexer, or what is ahead
/// of it. Most are never asked for.
const LATER: u32 = u32::MAX - 1;
/// The slack of a state that no number of characters matters to.
pub(super) const NO_LIMIT: u8 = u8::MAX;
/// In a [`Stored`] set of terminals: a place in [`Plan::several`].
const SEVERAL: u32 = 1 << 31;
/// The most states that a search for [closed states](`Scanner::close`) goes through.
const MAX_CLOSED: usize = 16;

/// A set of bytes.
pub(super) type Bytes = [u64; 4];

#[inline(always)]
fn within(part: &Bytes, whole: &Bytes) -> bool {
    part.iter().zip(whole).all(|(part, whole)| part & !whole == 0)
}

#[inline(always)]
fn meet(one: &Bytes, other: &Bytes) -> bool {
    one.iter().zip(other).any(|(one, other)| one & other != 0)
}

const fn byte_range(low: u8, high: u8) -> Bytes {
    let mut bytes = [0; 4];
    let mut byte = low as usize;
    while byte <= high as usize {
        bytes[byte / 64] |= 1 << (byte % 64);
        byte += 1;
    }
    bytes
}

/// The bytes of each group of [`ASCII_GROUP`].
const GROUP_BYTES: [Bytes; ASCII_GROUPS] = {
    let mut groups = [[0; 4]; ASCII_GROUPS];
    let mut byte = 0;
    while byte < 128 {
        groups[ASCII_GROUP[byte] as usize][byte / 64] |= 1 << (byte % 64);
        byte += 1;
    }
    groups
};

/// The bytes that continue a character, by [phase](`phase_rest`).
const REST_BYTES: [Bytes; 8] = {
    let mut rest = [[0; 4]; 8];
    let mut phase = 1;
    while phase < 8 {
        let (low, high, _) = phase_rest(phase as u8);
        rest[phase] = byte_range(low, high);
        phase += 1;
    }
    rest
};

/// Keep in `kept` only what is in `other` too.
#[inline(always)]
pub(super) fn intersect(kept: &mut Bytes, other: &Bytes) {
    for (kept, other) in kept.iter_mut().zip(other) {
        *kept &= other;
    }
}

#[inline(always)]
fn each_byte(bytes: &Bytes, mut f: impl FnMut(usize)) {
    for (index, &word) in bytes.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            f(index * 64 + rest.trailing_zeros() as usize);
            rest &= rest - 1;
        }
    }
}

/// A set of terminals, with the ignored terminal kept out of it.
#[derive(Clone, Copy)]
pub(super) enum Terminals<'a> {
    None,
    One(u32),
    /// These words may include the ignored terminal's bit.
    Several(&'a [u64]),
}

impl Terminals<'_> {
    #[inline(always)]
    pub(super) fn contains(self, terminal: u32) -> bool {
        match self {
            Self::None => false,
            Self::One(one) => one == terminal,
            Self::Several(words) => has(words, terminal),
        }
    }
}

/// One way to split the bytes into classes. Class 0 leads nowhere.
#[derive(Clone, Debug)]
pub(super) struct Shape {
    pub(super) class: [u8; 256],
    /// Where the bytes of its classes start.
    first: u32,
    pub(super) classes: u32,
    /// The class with the most ASCII bytes, 0 when none has any.
    most: u8,
    /// The groups with all their bytes in that class.
    groups: u64,
    /// The groups without a byte that leads nowhere.
    alive: u64,
}

#[derive(Debug, Default)]
struct Shapes {
    shapes: Vec<Shape>,
    bytes: Vec<Bytes>,
}

/// More classes than this do not fit in a byte.
const MAX_CLASSES: usize = 254;

impl Shapes {
    /// Add the shape with these classes from class 1 on. `first` is what the
    /// place of its bytes counts from.
    fn add(&mut self, classes: &[Bytes], first: u32) -> u32 {
        debug_assert!(classes.len() <= MAX_CLASSES);
        let mut shape = Shape {
            class: [0; 256],
            first: first + self.bytes.len() as u32,
            classes: classes.len() as u32 + 1,
            most: 0,
            groups: 0,
            alive: 0,
        };
        let dead = self.bytes.len();
        self.bytes.push([u64::MAX; 4]);
        let mut most = 0;
        for (bytes, number) in classes.iter().zip(1u8..) {
            each_byte(bytes, |byte| shape.class[byte] = number);
            for (dead, bytes) in self.bytes[dead].iter_mut().zip(bytes) {
                *dead &= !bytes;
            }
            let ascii = bytes[0].count_ones() + bytes[1].count_ones();
            if ascii > most {
                most = ascii;
                shape.most = number;
            }
            self.bytes.push(*bytes);
        }
        if most != 0 {
            let most = self.bytes[dead + usize::from(shape.most)];
            let dead = self.bytes[dead];
            for (group, bytes) in GROUP_BYTES.iter().enumerate() {
                shape.groups |= u64::from(within(bytes, &most)) << group;
                shape.alive |= u64::from(!meet(bytes, &dead)) << group;
            }
        }
        self.shapes.push(shape);
        self.shapes.len() as u32 - 1
    }
}

/// A lexer state as walks need it.
#[derive(Clone, Copy, Debug)]
struct Stored {
    /// `NONE` for a state of a counted lexer that nothing was read from yet.
    shape: u32,
    /// Where its targets start, one per class of the shape. `NONE` leads
    /// nowhere. From the reset state they are places in [`Plan::starts`].
    targets: u32,
    /// Terminals that end here, without the ignored one: `NONE`, the only one,
    /// or several ([`SEVERAL`]).
    ended: u32,
    /// Terminals that can still end after more bytes, likewise.
    ahead: u32,
    /// The state that takes this one's place where no number of characters can
    /// matter.
    settled: u32,
    /// How many bytes can be read before one may.
    slack: u8,
    /// How many bytes of plain text can be read, whatever they are, with the
    /// same terminals ahead all the way.
    plain: u8,
    /// The phase of the character that such text goes on with.
    phase: u8,
    ends_ignored: bool,
    ignored_ahead: bool,
}

/// What a lexer state means to the parser.
#[derive(Clone, Copy)]
pub(super) struct State<'a> {
    /// Terminals that end here.
    pub(super) ended: Terminals<'a>,
    /// Terminals that can still end after more bytes.
    pub(super) ahead: Terminals<'a>,
    pub(super) ends_ignored: bool,
    pub(super) ignored_ahead: bool,
}

/// Where most ASCII bytes lead from a lexer state, and the groups that all do.
#[derive(Clone, Copy)]
pub(super) struct Level {
    pub(super) groups: u64,
    pub(super) next: u32,
}

/// A lexer state that a first byte leads to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Start {
    pub(super) state: u32,
    /// The only terminal that ends there or later, `NONE` when there are more.
    pub(super) only: u32,
}

/// What a constraint's walks need to know before they start. Made when the
/// constraint is compiled or loaded.
///
/// Lexer states have the lexer's own numbers, except that the reset state is
/// [`RESET`]. States of [counted lexers](`Counters`) are numbered after them,
/// anew in every walk.
#[derive(Debug)]
pub(crate) struct Plan {
    shapes: Shapes,
    states: Vec<Stored>,
    targets: Vec<u32>,
    /// Sets of terminals, as parts of `words`.
    several: Vec<(u32, u32)>,
    words: Vec<u64>,
    /// The part of `arrivals` each class of first bytes leads to.
    pub(super) starts: Vec<(u32, u32)>,
    pub(super) arrivals: Vec<Start>,
    /// The lexer's number of the reset state.
    initial: u32,
    /// The terminal the parser never sees, or `NONE`.
    ignored: u32,
    /// The length of the longest token.
    reach: usize,
    /// How many states the lexer has, without those of its counters.
    lexer_states: u32,
    counters: Counters,
}

/// The parts of the lexer that count characters, state by state as they go.
#[derive(Debug, Default)]
struct Counters {
    lexers: Vec<CountedLexer>,
    /// The states that first bytes lead to. A walk numbers these first.
    first: Vec<(u32, CountedState)>,
}

impl Counters {
    /// `state`, without its number of characters if no token can make it matter.
    fn settled(&self, lexer: u32, state: CountedState, reach: usize) -> CountedState {
        match self.lexers[lexer as usize].slack(state) {
            Some(slack) if slack >= reach.max(1) => state.without_count(),
            _ => state,
        }
    }
}

/// The parser's table, if the walk takes this parser.
fn parser_table(constraint: &Constraint) -> Result<&GLRTable, &'static str> {
    if constraint.has_template_parser() {
        return Err("template parser");
    }
    let table = constraint.table.as_lr().ok_or("parser without a table")?;
    for (unsupported, what) in [
        (constraint.static_dynamic_overlay.is_some(), "composed parser"),
        (constraint.uses_sparse_direct_regular_runtime(), "direct regular parser"),
        (constraint.parser_has_controls(), "parser with controls"),
        (constraint.runtime_source_state_offset.is_some(), "offset lexer states"),
    ] {
        if unsupported {
            return Err(what);
        }
    }
    let last = table.num_states.checked_sub(1).ok_or("parser table without states")?;
    if table.advance_row(last).is_none() || table.unconditional_advance_row(last).is_none() {
        return Err("parser table without rows");
    }
    Ok(table)
}

/// The lexer that masks run on. It is not always the one that commits do, but
/// treats every token alike.
fn mask_lexer<'a>(constraint: &'a Constraint, vocab: &'a DynamicMaskVocab) -> &'a Tokenizer {
    vocab.mask_runtime_tokenizer().unwrap_or(&constraint.tokenizer)
}

/// The reset state's number is 0, so the state with that number gets the reset
/// state's.
#[inline(always)]
fn renumber(state: u32, initial: u32) -> u32 {
    if state == initial {
        RESET
    } else if state == RESET {
        initial
    } else {
        state
    }
}

/// Times the making of a plan, when that is profiled.
struct Clock {
    last: Option<glrmask_invariant::Instant>,
    laps: String,
}

impl Clock {
    fn new() -> Self {
        Self {
            last: super::profiled().then(glrmask_invariant::Instant::now),
            laps: String::new(),
        }
    }

    fn lap(&mut self, what: &str) {
        if let Some(last) = &mut self.last {
            let us = last.elapsed().as_secs_f64() * 1e6;
            self.laps += &format!(" {what}_us={us:.1}");
            *last = glrmask_invariant::Instant::now();
        }
    }

    fn report(self, plan: &Plan, states: u32) {
        if self.last.is_some() {
            eprintln!(
                "[glrmask/profile][dynamic_engine] plan lexer_states={states} added={} shapes={} targets={} sets={}{}",
                plan.states.len() - states as usize,
                plan.shapes.shapes.len(),
                plan.targets.len(),
                plan.several.len(),
                self.laps,
            );
        }
    }
}

/// The states that lead to each state.
struct Sources {
    starts: Vec<u32>,
    sources: Vec<u32>,
}

impl Sources {
    /// From pairs of a state and one that leads to it.
    fn new(states: usize, ways: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut starts = vec![0u32; states + 1];
        for (to, _) in ways.clone() {
            starts[to as usize + 1] += 1;
        }
        for at in 1..starts.len() {
            starts[at] += starts[at - 1];
        }
        let mut next = starts.clone();
        let mut sources = vec![0u32; starts[states] as usize];
        for (to, from) in ways {
            sources[next[to as usize] as usize] = from;
            next[to as usize] += 1;
        }
        Self { starts, sources }
    }

    fn of(&self, state: u32) -> &[u32] {
        let (start, end) = (self.starts[state as usize], self.starts[state as usize + 1]);
        &self.sources[start as usize..end as usize]
    }
}

/// Reads the lexer's rows into a plan.
#[derive(Default)]
struct Rows {
    shapes: Shapes,
    /// The runs that each shape was made from, as parts of `runs`.
    made_from: Vec<(u32, u32)>,
    runs: Vec<(u8, u8, u8)>,
    known: Table,
    /// The shape that only takes this byte, `NONE` when there is none yet.
    single: Vec<u32>,
    targets: Vec<u32>,
    // The row being read: runs with their classes, and where the classes lead.
    row: Vec<(u8, u8, u8)>,
    reached: Vec<u32>,
}

impl Rows {
    /// Add a run of bytes to the row. Runs come in order. `false` when there are
    /// too many classes.
    #[inline]
    fn run(&mut self, first: u8, last: u8, to: u32) -> bool {
        let class = self.reached.iter().position(|&known| known == to).unwrap_or_else(|| {
            self.reached.push(to);
            self.reached.len() - 1
        });
        self.row.push((first, last, class as u8 + 1));
        self.reached.len() <= MAX_CLASSES
    }

    /// End the row. Returns its shape and where its targets start.
    fn end(&mut self) -> (u32, u32) {
        let targets = self.targets.len() as u32;
        self.targets.push(NONE);
        self.targets.append(&mut self.reached);
        let shape = match self.row[..] {
            [(first, last, _)] if first == last => {
                let single = self.single[usize::from(first)];
                if single == NONE { self.shape() } else { single }
            }
            _ => self.shape(),
        };
        self.row.clear();
        (shape, targets)
    }

    fn shape(&mut self) -> u32 {
        let key = list_key(self.row.iter().map(|&(first, last, class)| {
            u64::from(first) | u64::from(last) << 8 | u64::from(class) << 16
        }));
        let known = self.known.find(key, |shape| {
            let (start, end) = self.made_from[shape as usize];
            self.runs[start as usize..end as usize] == self.row[..]
        });
        if let Some(shape) = known {
            return shape;
        }
        let start = self.runs.len() as u32;
        self.runs.extend_from_slice(&self.row);
        self.made_from.push((start, self.runs.len() as u32));
        let mut classes = Vec::<Bytes>::new();
        for &(first, last, class) in &self.row {
            if usize::from(class) > classes.len() {
                classes.push([0; 4]);
            }
            for byte in first..=last {
                classes[usize::from(class) - 1][usize::from(byte) / 64] |= 1 << (byte % 64);
            }
        }
        let shape = self.shapes.add(&classes, 0);
        self.known.insert(key, shape);
        if let [(first, last, _)] = self.row[..]
            && first == last
        {
            self.single[usize::from(first)] = shape;
        }
        shape
    }
}

/// Gives sets of several terminals their numbers.
#[derive(Default)]
struct Sets {
    several: Vec<(u32, u32)>,
    words: Vec<u64>,
    known: Table,
}

impl Sets {
    /// The [`Stored`] form of a set, and whether the ignored terminal is in it.
    #[inline]
    fn store(&mut self, set: &[u64], ignored: u32) -> (u32, bool) {
        let ignores = has(set, ignored);
        let mut count = set.iter().map(|word| word.count_ones()).sum::<u32>();
        count -= u32::from(ignores);
        if count > 1 {
            return (self.number(set) | SEVERAL, ignores);
        }
        let mut only = NONE;
        if count == 1 {
            for (&word, index) in set.iter().zip(0u32..) {
                let mut rest = word;
                while rest != 0 {
                    let terminal = index * 64 + rest.trailing_zeros();
                    if terminal != ignored {
                        only = terminal;
                    }
                    rest &= rest - 1;
                }
            }
        }
        (only, ignores)
    }

    fn number(&mut self, set: &[u64]) -> u32 {
        let key = list_key(set.iter().copied());
        let known = self.known.find(key, |number| {
            let (start, end) = self.several[number as usize];
            &self.words[start as usize..end as usize] == set
        });
        known.unwrap_or_else(|| {
            let start = self.words.len() as u32;
            self.words.extend_from_slice(set);
            self.several.push((start, self.words.len() as u32));
            let number = self.several.len() as u32 - 1;
            self.known.insert(key, number);
            number
        })
    }
}

/// So many states are worth a thread.
const PART_STATES: u32 = 256;

/// The states of a lexer from one number to another.
struct Part {
    rows: Rows,
    sets: Sets,
    states: Vec<Stored>,
    /// No state in it is known to lead on without a byte or to a virtual state.
    scalar: bool,
    /// The bytes fall into few enough classes.
    fits: bool,
}

impl Part {
    fn read(
        tokenizer: &Tokenizer, counters: &Counters, ignored: u32, numbers: std::ops::Range<u32>,
    ) -> Self {
        let initial = tokenizer.initial_state();
        let count = tokenizer.num_states();
        let mut rows = Rows { single: vec![NONE; 256], ..Rows::default() };
        let mut sets = Sets::default();
        let mut states = Vec::with_capacity(numbers.len());
        let mut transitions = tokenizer.transition_runs();
        let (mut scalar, mut fits) = (true, true);
        for number in numbers {
            let state = renumber(number, initial);
            if number != RESET
                && !counters.lexers.iter().any(|lexer| lexer.root_state() == state)
            {
                scalar &= !tokenizer.state_has_epsilon_transitions(state);
                transitions.each(state, |first, last, to| {
                    scalar &= to < count;
                    if fits {
                        fits = rows.run(first, last, renumber(to, initial));
                    }
                });
            }
            if !fits {
                break;
            }
            let (shape, targets) = rows.end();
            let ended = tokenizer.matched_terminal_bitset(state).words();
            let ahead = tokenizer.possible_future_terminals(state).words();
            let (ended, ends_ignored) = sets.store(ended, ignored);
            let (ahead, ignored_ahead) = sets.store(ahead, ignored);
            states.push(Stored {
                shape,
                targets,
                ended,
                ahead,
                settled: number,
                slack: NO_LIMIT,
                plain: 0,
                phase: 0,
                ends_ignored,
                ignored_ahead,
            });
        }
        Self { rows, sets, states, scalar, fits }
    }

    /// Add the states that come next. All numbers become what they would be had
    /// they been read together.
    fn append(&mut self, next: Self) {
        self.scalar &= next.scalar;
        self.fits &= next.fits;
        let shapes = next.rows.made_from.iter().map(|&(start, end)| {
            self.rows.row.extend_from_slice(&next.rows.runs[start as usize..end as usize]);
            let shape = self.rows.shape();
            self.rows.row.clear();
            shape
        });
        let shapes = shapes.collect::<Vec<_>>();
        let sets = next.sets.several.iter().map(|&(start, end)| {
            self.sets.number(&next.sets.words[start as usize..end as usize]) | SEVERAL
        });
        let sets = sets.collect::<Vec<_>>();
        let set = |stored: u32| {
            if stored == NONE || stored & SEVERAL == 0 {
                stored
            } else {
                sets[(stored & !SEVERAL) as usize]
            }
        };
        let targets = self.rows.targets.len() as u32;
        self.rows.targets.extend_from_slice(&next.rows.targets);
        self.states.extend(next.states.iter().map(|state| Stored {
            shape: shapes[state.shape as usize],
            targets: targets + state.targets,
            ended: set(state.ended),
            ahead: set(state.ahead),
            ..*state
        }));
    }
}

impl Plan {
    /// An error says what the walk does not take in this constraint.
    pub(crate) fn new(
        constraint: &Constraint, vocab: &DynamicMaskVocab,
    ) -> Result<Self, &'static str> {
        let mut clock = Clock::new();
        parser_table(constraint)?;
        let tokenizer = mask_lexer(constraint, vocab);
        let mut counters = Counters {
            lexers: tokenizer.counted_lexers().ok_or("virtual lexer states")?,
            first: Vec::new(),
        };
        let mut roots = if tokenizer.has_epsilon_transitions() {
            tokenizer.deterministic_dispatch_roots().ok_or("lexer without dispatch roots")?.to_vec()
        } else {
            vec![tokenizer.initial_state()]
        };
        // A guard follows the one lexer state its terminal ended in, so no
        // terminal may live in two parts of the lexer.
        let mut seen = Vec::<u64>::new();
        for &root in &roots {
            let words = tokenizer.possible_future_terminals(root).words();
            seen.resize(seen.len().max(words.len()), 0);
            for (seen, &word) in seen.iter_mut().zip(words) {
                if *seen & word != 0 {
                    return Err("terminal in two parts of the lexer");
                }
                *seen |= word;
            }
        }
        for lexer in &counters.lexers {
            let place = roots.iter().position(|&root| root == lexer.root_state());
            roots.swap_remove(place.ok_or("counted lexer below another state")?);
        }
        clock.lap("checks");
        let ignored = constraint.ignore_terminal.unwrap_or(NONE);
        let initial = tokenizer.initial_state();
        let count = tokenizer.num_states();
        let read = |numbers| Part::read(tokenizer, &counters, ignored, numbers);
        let parts = (count / PART_STATES).min(rayon::current_num_threads() as u32).min(16);
        let Part { mut rows, sets, states: stored, scalar, fits } = if parts < 2 {
            read(0..count)
        } else {
            let size = count.div_ceil(parts);
            let parts = (0..parts)
                .into_par_iter()
                .map(|part| read((part * size).min(count)..((part + 1) * size).min(count)))
                .collect::<Vec<_>>();
            let mut parts = parts.into_iter();
            let mut all = parts.next().expect("two parts or more");
            parts.for_each(|part| all.append(part));
            all
        };
        if !fits {
            return Err("too many classes of bytes");
        }
        // A state that nothing leads to may be anything.
        if !scalar && !tokenizer.is_scalar_from(&roots) {
            return Err("nondeterministic lexer");
        }
        let mut plan = Self {
            shapes: Shapes::default(),
            states: stored,
            targets: std::mem::take(&mut rows.targets),
            several: sets.several,
            words: sets.words,
            starts: Vec::new(),
            arrivals: Vec::new(),
            initial,
            ignored,
            reach: vocab.max_token_byte_len(),
            lexer_states: count,
            counters: Counters::default(),
        };
        clock.lap("rows");
        plan.settle();
        clock.lap("settle");

        // The first bytes, now that all states have their numbers.
        let mut by_byte = vec![Vec::<Start>::new(); 256];
        for (lexer, number) in counters.lexers.iter().zip(0..) {
            for (class, bytes) in lexer.classes().enumerate() {
                let Some(state) = lexer.step(lexer.start(), class) else { continue };
                let first = (number, counters.settled(number, state, plan.reach));
                let place = counters.first.iter().position(|&known| known == first);
                let place = place.unwrap_or_else(|| {
                    counters.first.push(first);
                    counters.first.len() - 1
                });
                let state = (plan.states.len() + place) as u32;
                each_byte(&bytes, |byte| {
                    by_byte[byte].push(Start { state, only: lexer.terminal() });
                });
            }
        }
        let mut transitions = tokenizer.transition_runs();
        for &root in &roots {
            transitions.each(root, |first, last, to| {
                let state = plan.committed(renumber(to, initial));
                let Stored { ended, ahead, ends_ignored, ignored_ahead, .. } =
                    plan.states[state as usize];
                let only = match (ended, ahead) {
                    _ if ends_ignored || ignored_ahead => NONE,
                    (NONE, only) | (only, NONE) if only & SEVERAL == 0 => only,
                    (ended, ahead) if ended == ahead && ended & SEVERAL == 0 => ended,
                    _ => NONE,
                };
                for byte in first..=last {
                    by_byte[usize::from(byte)].push(Start { state, only });
                }
            });
        }
        let mut known = rustc_hash::FxHashMap::<Vec<u32>, u32>::default();
        for (byte, reached) in (0..=u8::MAX).zip(&by_byte) {
            if reached.is_empty() {
                continue;
            }
            let start = *known.entry(reached.iter().map(|to| to.state).collect()).or_insert_with(|| {
                let first = plan.arrivals.len() as u32;
                plan.arrivals.extend_from_slice(reached);
                plan.starts.push((first, plan.arrivals.len() as u32));
                plan.starts.len() as u32 - 1
            });
            if !rows.run(byte, byte, start) {
                return Err("too many classes of first bytes");
            }
        }
        let places = plan.targets.len() as u32;
        let (shape, targets) = rows.end();
        plan.targets.append(&mut rows.targets);
        let reset = &mut plan.states[RESET as usize];
        (reset.shape, reset.targets) = (shape, places + targets);
        plan.shapes = rows.shapes;
        plan.counters = counters;
        clock.lap("starts");
        plan.follow_plain_text();
        clock.lap("plain");
        clock.report(&plan, count);
        Ok(plan)
    }

    /// The parser's table, if the plan is still for this constraint. Putting
    /// grammars together can exchange the parser of a finished one.
    pub(super) fn table<'a>(
        &self, constraint: &'a Constraint, vocab: &DynamicMaskVocab,
    ) -> Result<&'a GLRTable, &'static str> {
        if self.lexer_states != mask_lexer(constraint, vocab).num_states()
            || self.reach != vocab.max_token_byte_len()
            || self.ignored != constraint.ignore_terminal.unwrap_or(NONE)
        {
            return Err("plan for another lexer");
        }
        parser_table(constraint)
    }

    #[inline(always)]
    fn terminals(&self, stored: u32) -> Terminals<'_> {
        if stored == NONE {
            Terminals::None
        } else if stored & SEVERAL == 0 {
            Terminals::One(stored)
        } else {
            let (start, end) = self.several[(stored & !SEVERAL) as usize];
            Terminals::Several(&self.words[start as usize..end as usize])
        }
    }

    /// The state to go on from when a token starts in `state`: without its
    /// number of characters if no token is long enough to make that matter.
    #[inline]
    fn committed(&self, state: u32) -> u32 {
        let Stored { slack, settled, .. } = self.states[state as usize];
        if slack != NO_LIMIT && usize::from(slack) >= self.reach { settled } else { state }
    }
}

/// Guards that travel with a branch: the part of [`Memory::pending`], and the
/// least slack of the states in it.
#[derive(Clone, Copy)]
struct Guard {
    start: u32,
    end: u32,
    slack: u8,
}

/// Lexer states and terminals. If the terminal ends again on the way from its
/// state, the branch dies.
pub(super) type Pending = SmallVec<[(u32, u32); 8]>;

/// A state of a counted lexer.
#[derive(Clone, Copy)]
struct Counted {
    lexer: u32,
    state: CountedState,
    /// Once something was read from it: its place in [`Memory::splits`].
    split: u32,
}

/// How the states with one [model](`CountedLexer::model`) split the bytes. Close
/// to a limit every number of characters is a state, and only the first pays.
#[derive(Clone, Copy)]
struct Split {
    shape: u32,
    /// Where each class from class 1 on leads from the model: a part of
    /// [`Memory::split_targets`].
    start: u32,
    end: u32,
}

/// States that no text with some needs leads out of, however long it is.
#[derive(Clone, Copy)]
struct Closed {
    needs: u64,
    /// A part of [`Memory::closed_states`].
    start: u32,
    end: u32,
}

/// The scanner's arenas, kept between walks for their memory alone.
pub(super) struct Memory {
    /// States of counted lexers.
    counted: Vec<Counted>,
    counted_ids: Table,
    /// By lexer and model.
    split_ids: Table,
    splits: Vec<Split>,
    split_targets: Vec<CountedState>,
    // The same as in the plan, numbered after it, for these states.
    states: Vec<Stored>,
    targets: Vec<u32>,
    shapes: Shapes,
    guards: Vec<Guard>,
    pending: Vec<(u32, u32)>,
    guard_ids: Table,
    /// Whether states take [multi-byte characters](`Scanner::level_takes_multibyte`).
    multibyte: Table,
    /// The closed states found so far, by the state that they were found from.
    closed_ids: Table,
    closed: Vec<Closed>,
    closed_states: Vec<u32>,
}

impl Memory {
    pub(super) fn new() -> Self {
        Self {
            counted: Vec::new(),
            counted_ids: Table::new(),
            split_ids: Table::new(),
            splits: Vec::new(),
            split_targets: Vec::new(),
            states: Vec::new(),
            targets: Vec::new(),
            shapes: Shapes::default(),
            guards: Vec::new(),
            pending: Vec::new(),
            guard_ids: Table::new(),
            multibyte: Table::new(),
            closed_ids: Table::new(),
            closed: Vec::new(),
            closed_states: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.counted.clear();
        self.counted_ids.clear();
        self.split_ids.clear();
        self.splits.clear();
        self.split_targets.clear();
        self.states.clear();
        self.targets.clear();
        self.shapes.shapes.clear();
        self.shapes.bytes.clear();
        self.guards.clear();
        self.pending.clear();
        self.guard_ids.clear();
        self.multibyte.clear();
        self.closed_ids.clear();
        self.closed.clear();
        self.closed_states.clear();
        self.guards.push(Guard { start: 0, end: 0, slack: NO_LIMIT });
    }
}

pub(super) struct Scanner<'a> {
    tokenizer: &'a Tokenizer,
    vocab: &'a DynamicMaskVocab,
    pub(super) plan: &'a Plan,
    memory: Memory,
    /// Met something the scanner cannot express.
    pub(super) stuck: bool,
}

impl<'a> Scanner<'a> {
    pub(super) fn new(
        constraint: &'a Constraint, vocab: &'a DynamicMaskVocab, plan: &'a Plan, mut memory: Memory,
    ) -> Self {
        memory.clear();
        let tokenizer = mask_lexer(constraint, vocab);
        let mut scanner = Self { tokenizer, vocab, plan, memory, stuck: false };
        for (&(lexer, state), place) in plan.counters.first.iter().zip(plan.states.len() as u32..) {
            let number = scanner.counted(lexer, state);
            debug_assert_eq!(number, place);
        }
        scanner
    }

    pub(super) fn into_memory(self) -> Memory {
        self.memory
    }

    /// The number of a state of the lexer that commits run on.
    pub(super) fn committed_state(&mut self, raw: u32) -> u32 {
        let plan = self.plan;
        let raw = if plan.counters.lexers.is_empty() {
            self.vocab.mask_runtime_state(raw)
        } else if let Some((lexer, state)) = self.tokenizer.counted_state(raw) {
            return self.counted(lexer as u32, state);
        } else {
            raw
        };
        let state = renumber(raw, plan.initial);
        if state as usize >= plan.states.len() {
            self.stuck = true;
            return RESET;
        }
        plan.committed(state)
    }

    #[inline(always)]
    fn stored(&self, state: u32) -> Stored {
        let states = &self.plan.states;
        match states.get(state as usize) {
            Some(state) => *state,
            None => self.memory.states[state as usize - states.len()],
        }
    }

    #[inline(always)]
    pub(super) fn state(&mut self, state: u32) -> State<'a> {
        let plan = self.plan;
        let mut stored = self.stored(state);
        if stored.ahead == LATER {
            stored = self.look_ahead(state);
        }
        let Stored { ended, ahead, ends_ignored, ignored_ahead, .. } = stored;
        State {
            ended: plan.terminals(ended),
            ahead: plan.terminals(ahead),
            ends_ignored,
            ignored_ahead,
        }
    }

    /// A state of a counted lexer with what is ahead of it known. That takes a
    /// search in the middle of a character, and most of those are only passed.
    #[inline(never)]
    fn look_ahead(&mut self, state: u32) -> Stored {
        let place = state as usize - self.plan.states.len();
        let Counted { lexer, state, .. } = self.memory.counted[place];
        let lexer = &self.plan.counters.lexers[lexer as usize];
        let (open, ignores) = (lexer.is_open(state), lexer.terminal() == self.plan.ignored);
        let stored = &mut self.memory.states[place];
        stored.ahead = if open && !ignores { lexer.terminal() } else { NONE };
        stored.ignored_ahead = open && ignores;
        *stored
    }

    /// The state with its shape and the place of its targets known.
    #[inline(always)]
    fn opened(&mut self, state: u32) -> Stored {
        let stored = self.stored(state);
        if stored.shape == NONE { self.open_counted(state) } else { stored }
    }

    #[inline(always)]
    pub(super) fn shape(&self, shape: u32) -> &Shape {
        let shapes = &self.plan.shapes.shapes;
        match shapes.get(shape as usize) {
            Some(shape) => shape,
            None => &self.memory.shapes.shapes[shape as usize - shapes.len()],
        }
    }

    /// The shape of a state and where its targets start.
    #[inline]
    pub(super) fn row(&mut self, state: u32) -> (u32, u32) {
        let Stored { shape, targets, .. } = self.opened(state);
        (shape, targets)
    }

    /// Where a class leads from `state`, given where its targets start.
    #[inline(always)]
    pub(super) fn target(&mut self, state: u32, targets: u32, class: usize) -> u32 {
        let place = targets as usize + class;
        let known = &self.plan.targets;
        if let Some(target) = known.get(place) {
            return *target;
        }
        let place = place - known.len();
        match self.memory.targets[place] {
            LATER => self.counted_target(state, place, class),
            target => target,
        }
    }

    #[inline(never)]
    fn counted_target(&mut self, state: u32, place: usize, class: usize) -> u32 {
        let Counted { lexer, state, split } =
            self.memory.counted[state as usize - self.plan.states.len()];
        let Split { start, .. } = self.memory.splits[split as usize];
        let reached = self.memory.split_targets[start as usize + class - 1];
        let next = self.plan.counters.lexers[lexer as usize].step_like(state, reached);
        let target = self.counted(lexer, next);
        self.memory.targets[place] = target;
        target
    }

    /// The bytes of a class.
    #[inline(always)]
    pub(super) fn bytes(&self, shape: &Shape, class: usize) -> &Bytes {
        let place = shape.first as usize + class;
        let bytes = &self.plan.shapes.bytes;
        match bytes.get(place) {
            Some(bytes) => bytes,
            None => &self.memory.shapes.bytes[place - bytes.len()],
        }
    }

    /// Where a byte leads from a state, and all bytes that lead there with it.
    #[inline(always)]
    fn follow(&mut self, state: u32, byte: u8) -> (u32, &Bytes) {
        let (shape, targets) = self.row(state);
        let class = usize::from(self.shape(shape).class[usize::from(byte)]);
        let target = self.target(state, targets, class);
        (target, self.bytes(self.shape(shape), class))
    }

    /// The number of a state of a counted lexer.
    fn counted(&mut self, lexer: u32, state: CountedState) -> u32 {
        let Plan { counters, states, reach, ignored, .. } = self.plan;
        let state = counters.settled(lexer, state, *reach);
        let key = u64::from(lexer) << 56 | state.key();
        if let Some(number) = self.memory.counted_ids.get(key) {
            return number;
        }
        let number = (states.len() + self.memory.states.len()) as u32;
        self.memory.counted.push(Counted { lexer, state, split: NONE });
        self.memory.counted_ids.insert(key, number);
        let lexer = &counters.lexers[lexer as usize];
        let (ends, ignores) = (lexer.ends(state), lexer.terminal() == *ignored);
        self.memory.states.push(Stored {
            shape: NONE,
            targets: NONE,
            ended: if ends && !ignores { lexer.terminal() } else { NONE },
            ahead: LATER,
            settled: NONE,
            slack: lexer.slack(state).map_or(NO_LIMIT, |slack| slack.min(254) as u8),
            plain: 0,
            phase: 0,
            ends_ignored: ends && ignores,
            ignored_ahead: false,
        });
        number
    }

    #[inline(never)]
    fn open_counted(&mut self, state: u32) -> Stored {
        let plan = self.plan;
        let place = state as usize - plan.states.len();
        let Counted { lexer, state, .. } = self.memory.counted[place];
        let model = plan.counters.lexers[lexer as usize].model(state);
        let key = u64::from(lexer) << 56 | model.key();
        let split = match self.memory.split_ids.get(key) {
            Some(split) => split,
            None => {
                let split = self.split(lexer, model);
                self.memory.split_ids.insert(key, split);
                split
            }
        };
        self.memory.counted[place].split = split;
        let Split { shape, start, end } = self.memory.splits[split as usize];
        let first = self.memory.targets.len();
        self.memory.targets.push(NONE);
        self.memory.targets.resize(first + 1 + (end - start) as usize, LATER);
        let stored = &mut self.memory.states[place];
        stored.shape = shape;
        stored.targets = (plan.targets.len() + first) as u32;
        *stored
    }

    /// The number of the split of a model.
    #[inline(never)]
    fn split(&mut self, lexer: u32, model: CountedState) -> u32 {
        let plan = self.plan;
        let lexer = &plan.counters.lexers[lexer as usize];
        let start = self.memory.split_targets.len();
        let mut classes = SmallVec::<[Bytes; 16]>::new();
        for (class, bytes) in lexer.classes().enumerate() {
            let Some(next) = lexer.step(model, class) else { continue };
            let reached = &mut self.memory.split_targets;
            let place = reached[start..].iter().position(|&known| known == next);
            let place = place.unwrap_or_else(|| {
                reached.push(next);
                classes.push([0; 4]);
                classes.len() - 1
            });
            for (all, bytes) in classes[place].iter_mut().zip(bytes) {
                *all |= bytes;
            }
        }
        if classes.len() > MAX_CLASSES {
            self.stuck = true;
            classes.clear();
            self.memory.split_targets.truncate(start);
        }
        let shape = self.memory.shapes.add(&classes, plan.shapes.bytes.len() as u32);
        self.memory.splits.push(Split {
            shape: plan.shapes.shapes.len() as u32 + shape,
            start: start as u32,
            end: self.memory.split_targets.len() as u32,
        });
        self.memory.splits.len() as u32 - 1
    }

    /// How many bytes can be read from `state` with `guard` pending before a
    /// number of characters may matter.
    #[inline]
    pub(super) fn slack(&self, state: u32, guard: u32) -> u8 {
        self.stored(state).slack.min(self.memory.guards[guard as usize].slack)
    }

    /// How many bytes of plain text can be read from a state, and the phase of
    /// the character that it is in.
    #[inline]
    pub(super) fn plain(&self, state: u32) -> (u8, u8) {
        let Stored { plain, phase, .. } = self.stored(state);
        (plain, phase)
    }

    /// `state` where its number of characters is known not to matter any more.
    pub(super) fn settled(&mut self, state: u32) -> u32 {
        let Stored { settled, slack, .. } = self.stored(state);
        if slack == NO_LIMIT {
            return state;
        }
        if settled != NONE {
            return settled;
        }
        let Counted { lexer, state, .. } =
            self.memory.counted[state as usize - self.plan.states.len()];
        self.counted(lexer, state.without_count())
    }

    /// The state that takes this one's place for a whole mask, if no token is long
    /// enough to reach a limit.
    pub(super) fn settled_for_all(&mut self, state: u32) -> u32 {
        let slack = self.stored(state).slack;
        if slack != NO_LIMIT && usize::from(slack) >= self.plan.reach {
            self.settled(state)
        } else {
            state
        }
    }

    /// Whether every token of plain text is known to survive in `state`.
    pub(super) fn survives_any_text(&self, state: u32) -> bool {
        let Stored { plain, phase, .. } = self.stored(state);
        phase == 0 && usize::from(plain) >= self.plan.reach
    }

    /// The same for the states of a set of guards.
    pub(super) fn settled_guard(&mut self, guard: u32) -> u32 {
        let Guard { start, end, slack } = self.memory.guards[guard as usize];
        if slack == NO_LIMIT {
            return guard;
        }
        let mut pending = Pending::new();
        for at in start..end {
            let (state, terminal) = self.memory.pending[at as usize];
            pending.push((self.settled(state), terminal));
        }
        self.guard(&mut pending)
    }

    /// The number of a set of guards.
    pub(super) fn guard(&mut self, pending: &mut Pending) -> u32 {
        if pending.is_empty() {
            return PASSED;
        }
        pending.sort_unstable();
        pending.dedup();
        let pending = &pending[..];
        let key = list_key(pending.iter().map(|&(state, terminal)| pair(state, terminal)));
        let known = self.memory.guard_ids.find(key, |guard| {
            let Guard { start, end, .. } = self.memory.guards[guard as usize];
            &self.memory.pending[start as usize..end as usize] == pending
        });
        if let Some(guard) = known {
            return guard;
        }
        let slack = pending.iter().map(|&(state, _)| self.stored(state).slack).min();
        let start = self.memory.pending.len() as u32;
        self.memory.pending.extend_from_slice(pending);
        let end = self.memory.pending.len() as u32;
        self.memory.guards.push(Guard { start, end, slack: slack.unwrap_or(NO_LIMIT) });
        let guard = self.memory.guards.len() as u32 - 1;
        self.memory.guard_ids.insert(key, guard);
        guard
    }

    fn pending(&self, guard: u32) -> &[(u32, u32)] {
        let Guard { start, end, .. } = self.memory.guards[guard as usize];
        &self.memory.pending[start as usize..end as usize]
    }

    /// `guard`, and `terminal` must not end again on the way from `state`.
    pub(super) fn guard_with(&mut self, guard: u32, state: u32, terminal: u32) -> u32 {
        if state == RESET {
            self.stuck = true;
            return guard;
        }
        let mut pending = Pending::from_slice(self.pending(guard));
        pending.push((state, terminal));
        self.guard(&mut pending)
    }

    /// Both sets of guards.
    pub(super) fn both_guards(&mut self, one: u32, other: u32) -> u32 {
        if one == PASSED || one == other {
            return other;
        }
        let mut pending = Pending::from_slice(self.pending(one));
        pending.extend_from_slice(self.pending(other));
        self.guard(&mut pending)
    }

    /// What `byte` does to a set of guards: `None` when the branch dies,
    /// otherwise what is still pending. Leaves in `alike` only bytes that do the
    /// same.
    pub(super) fn read_guards(
        &mut self, guard: u32, byte: u8, alike: &mut Bytes,
    ) -> Option<Pending> {
        let Guard { start, end, .. } = self.memory.guards[guard as usize];
        let mut pending = Pending::new();
        let mut together = [u64::MAX; 4];
        for at in start..end {
            let (from, terminal) = self.memory.pending[at as usize];
            let (to, bytes) = self.follow(from, byte);
            let bytes = *bytes;
            if to != NONE {
                let state = self.state(to);
                if state.ended.contains(terminal) {
                    intersect(alike, &bytes);
                    return None;
                }
                if state.ahead.contains(terminal) {
                    self.stuck |= to == RESET;
                    pending.push((to, terminal));
                }
            }
            intersect(&mut together, &bytes);
        }
        intersect(alike, &together);
        Some(pending)
    }

    /// The state that every way of finishing a character from `phase` leads to,
    /// if there is only one.
    pub(super) fn finish_character(&mut self, state: u32, phase: u8) -> Option<u32> {
        if phase == 0 {
            return (state != RESET).then_some(state);
        }
        let (low, _, rest) = phase_rest(phase);
        let wanted = &REST_BYTES[usize::from(phase)];
        let (to, bytes) = self.follow(state, low);
        if within(wanted, bytes) {
            return if to == NONE { None } else { self.finish_character(to, rest) };
        }
        let (shape, targets) = self.row(state);
        let mut end = None;
        for class in 0..self.shape(shape).classes as usize {
            let bytes = self.bytes(self.shape(shape), class);
            if bytes.iter().zip(wanted).all(|(bytes, wanted)| bytes & wanted == 0) {
                continue;
            }
            let to = self.target(state, targets, class);
            if to == NONE {
                return None;
            }
            let reached = self.finish_character(to, rest)?;
            if *end.get_or_insert(reached) != reached {
                return None;
            }
        }
        end
    }

    /// Where most ASCII bytes lead from a state other than the reset state.
    #[inline]
    pub(super) fn level(&mut self, state: u32) -> Level {
        let (shape, targets) = self.row(state);
        let &Shape { most, groups, .. } = self.shape(shape);
        match self.target(state, targets, usize::from(most)) {
            NONE | RESET => Level { groups: 0, next: state },
            next => Level { groups, next },
        }
    }

    /// The groups of plain characters that all lead somewhere from a state other
    /// than the reset state.
    pub(super) fn alive(&mut self, state: u32) -> u64 {
        let (shape, _) = self.row(state);
        self.shape(shape).alive & PLAIN_GROUPS
    }

    /// The needs of the text that is known to lead from `state` only to a few
    /// states, and those states.
    pub(super) fn closed(&self, state: u32) -> (u64, &[u32]) {
        let Some(place) = self.memory.closed_ids.get(u64::from(state)) else {
            return (0, &[]);
        };
        let Closed { needs, start, end } = self.memory.closed[place as usize];
        (needs, &self.memory.closed_states[start as usize..end as usize])
    }

    /// Look for the few states that text with these needs leads to from `state`,
    /// whatever its order and length, together with the text that is known to.
    /// `false` when some of it leads nowhere, or the states are too many.
    pub(super) fn close(&mut self, state: u32, needs: u64) -> bool {
        let needs = needs | self.closed(state).0;
        let mut ascii = [0; 4];
        for (group, bytes) in GROUP_BYTES.iter().enumerate() {
            if needs >> group & 1 != 0 {
                ascii[0] |= bytes[0];
                ascii[1] |= bytes[1];
            }
        }
        let mut states = SmallVec::<[u32; MAX_CLOSED + 1]>::new();
        states.push(state);
        let mut at = 0;
        while let Some(&from) = states.get(at) {
            at += 1;
            let (shape, targets) = self.row(from);
            if meet(&ascii, self.bytes(self.shape(shape), 0)) {
                return false;
            }
            for class in 1..self.shape(shape).classes as usize {
                if !meet(&ascii, self.bytes(self.shape(shape), class)) {
                    continue;
                }
                let to = self.target(from, targets, class);
                if to == NONE || to == RESET {
                    return false;
                }
                if !states.contains(&to) {
                    states.push(to);
                }
                if states.len() > MAX_CLOSED {
                    return false;
                }
            }
            if needs & MULTIBYTES != 0 {
                if needs & MULTIBYTES & !self.level_takes_multibyte(from) != 0 {
                    return false;
                }
                let Level { next, .. } = self.level(from);
                if !states.contains(&next) {
                    states.push(next);
                }
                if states.len() > MAX_CLOSED {
                    return false;
                }
            }
        }
        let start = self.memory.closed_states.len() as u32;
        self.memory.closed_states.extend_from_slice(&states);
        let closed = Closed { needs, start, end: start + states.len() as u32 };
        match self.memory.closed_ids.get(u64::from(state)) {
            Some(place) => self.memory.closed[place as usize] = closed,
            None => {
                self.memory.closed_ids.insert(u64::from(state), self.memory.closed.len() as u32);
                self.memory.closed.push(closed);
            }
        }
        true
    }

    /// The state after any one character of plain text, if there is only one.
    pub(super) fn next_character(&mut self, state: u32) -> Option<u32> {
        let Level { groups, next } = self.level(state);
        let takes_all = PLAIN_GROUPS & !groups == 0 && self.level_takes_multibyte(state) == MULTIBYTES;
        takes_all.then_some(next)
    }

    /// Whether no character of plain text leads anywhere.
    pub(super) fn refuses_plain_text(&mut self, state: u32) -> bool {
        let (shape, _) = self.row(state);
        within(&PLAIN_BYTES, self.bytes(self.shape(shape), 0))
    }

    /// The phases that the plain first bytes in a class of the reset state leave a
    /// character in, as bits.
    pub(super) fn plain_phases(&mut self, class: usize) -> u8 {
        let (shape, _) = self.row(RESET);
        let mut plain = PLAIN_BYTES;
        intersect(&mut plain, self.bytes(self.shape(shape), class));
        let mut phases = 0;
        each_byte(&plain, |byte| phases |= 1 << lead_phase(byte as u8).unwrap_or(0));
        phases
    }

    /// The needs for multi-byte characters that a state meets: all of
    /// [`MULTIBYTES`] when every such character leads where most ASCII bytes do,
    /// and [`MULTIBYTE`] alone when all but white space does.
    pub(super) fn level_takes_multibyte(&mut self, state: u32) -> u64 {
        if let Some(takes) = self.memory.multibyte.get(u64::from(state)) {
            return u64::from(takes) << MULTIBYTE;
        }
        let Level { groups, next } = self.level(state);
        let mut takes = if groups == 0 { 0 } else { MULTIBYTES };
        let mut last = None;
        for byte in 0xC2..=0xF4u8 {
            if takes == 0 {
                break;
            }
            let phase = lead_phase(byte).expect("every byte in this range leads a character");
            let (to, _) = self.follow(state, byte);
            if last == Some((to, phase)) {
                continue;
            }
            if to != NONE && self.finish_character(to, phase) == Some(next) {
                last = Some((to, phase));
            } else if to != NONE && self.others_finish(to, [0, byte], phase, next) {
                takes = 1 << MULTIBYTE;
            } else {
                takes = 0;
            }
        }
        self.memory.multibyte.insert(u64::from(state), (takes >> MULTIBYTE) as u32);
        takes
    }

    /// Whether every way of finishing a character from `phase` leads to `next`,
    /// except those that make it white space. `start` ends with the bytes of the
    /// character so far.
    fn others_finish(&mut self, state: u32, start: [u8; 2], phase: u8, next: u32) -> bool {
        let (_, _, rest) = phase_rest(phase);
        let (shape, targets) = self.row(state);
        (0..self.shape(shape).classes as usize).all(|class| {
            let mut bytes = REST_BYTES[usize::from(phase)];
            intersect(&mut bytes, self.bytes(self.shape(shape), class));
            if bytes == [0; 4] {
                return true;
            }
            let to = self.target(state, targets, class);
            if to != NONE && self.finish_character(to, rest) == Some(next) {
                return true;
            }
            let mut finish = true;
            each_byte(&bytes, |byte| {
                let byte = byte as u8;
                finish = finish
                    && if rest == 0 {
                        ends_space([start[0], start[1], byte])
                    } else {
                        to != NONE && self.others_finish(to, [start[1], byte], rest, next)
                    };
            });
            finish
        })
    }
}
