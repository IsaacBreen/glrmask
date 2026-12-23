//! The lexer half of a walk, which knows nothing of the parser.
//!
//! A scan is a lexer state together with the pending guards that travel with
//! it. Bytes that lead a scan to the same place form a class, and everything
//! downstream is worked out per class, not per byte.

use smallvec::SmallVec;

use super::table::{Table, list_key, pair};
use crate::automata::lexer::Lexer;
use crate::automata::lexer::tokenizer::{CountedLexer, CountedState, Tokenizer};
use crate::runtime::artifact::{Constraint, DynamicMaskVocab};
use crate::runtime::compact_walk::{ASCII_GROUP, ASCII_GROUPS, lead_phase, phase_rest};

pub(super) const NONE: u32 = u32::MAX;
/// The number of the state that starts a new terminal.
pub(super) const RESET: u32 = 0;
/// The number of the empty set of pending guards.
pub(super) const PASSED: u32 = 0;
/// In the lexer's own numbering, a state of a counted lexer has this bit and its
/// place in [`Memory::counted`].
const COUNTED: u32 = 1 << 31;
/// The slack of a state that no number of characters matters to.
pub(super) const NO_LIMIT: u8 = u8::MAX;

/// A set of bytes.
pub(super) type Bytes = [u64; 4];

#[inline(always)]
pub(super) fn has(words: &[u64], bit: u32) -> bool {
    words.get(bit as usize / 64).is_some_and(|word| word >> (bit % 64) & 1 != 0)
}

#[inline(always)]
fn within(part: &Bytes, whole: &Bytes) -> bool {
    part.iter().zip(whole).all(|(part, whole)| part & !whole == 0)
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

/// A set of terminals, with the ignored terminal kept out of it.
#[derive(Clone, Copy)]
pub(super) enum Terminals<'a> {
    None,
    One(u32),
    /// These words may include the ignored terminal's bit.
    Several(&'a [u64]),
}

impl<'a> Terminals<'a> {
    fn new(words: &'a [u64], ignored: u32) -> Self {
        let mut count = words.iter().map(|word| word.count_ones()).sum::<u32>();
        if has(words, ignored) {
            count -= 1;
        }
        match count {
            0 => Self::None,
            1 => Self::One(Self::Several(words).each().find(|&terminal| terminal != ignored)
                .expect("one terminal is left")),
            _ => Self::Several(words),
        }
    }

    fn each(self) -> impl Iterator<Item = u32> + 'a {
        let (one, words) = match self {
            Self::None => (None, &[][..]),
            Self::One(terminal) => (Some(terminal), &[][..]),
            Self::Several(words) => (None, words),
        };
        one.into_iter().chain(words.iter().zip(0u32..).flat_map(|(&word, index)| {
            std::iter::successors((word != 0).then_some(word), |word| {
                let rest = word & (word - 1);
                (rest != 0).then_some(rest)
            })
            .map(move |word| index * 64 + word.trailing_zeros())
        }))
    }

    #[inline(always)]
    pub(super) fn contains(self, terminal: u32) -> bool {
        match self {
            Self::None => false,
            Self::One(one) => one == terminal,
            Self::Several(words) => has(words, terminal),
        }
    }
}

/// Where most bytes lead from a lexer state, and the groups that all do.
#[derive(Clone, Copy)]
pub(super) struct Level {
    pub(super) groups: u64,
    /// `NONE` until the level is known.
    pub(super) next: u32,
    /// Whether every multi-byte character leads there too, once asked.
    multibyte: Option<bool>,
}

#[derive(Clone, Copy)]
pub(super) struct State<'a> {
    raw: u32,
    map: u32,
    /// Terminals that end here.
    pub(super) ended: Terminals<'a>,
    /// Terminals that can still end after more bytes.
    pub(super) ahead: Terminals<'a>,
    pub(super) ends_ignored: bool,
    pub(super) ignored_ahead: bool,
    /// How many bytes can be read before a number of characters may matter.
    pub(super) slack: u8,
    level: Level,
}

impl State<'_> {
    fn new(raw: u32) -> Self {
        Self {
            raw,
            map: NONE,
            ended: Terminals::None,
            ahead: Terminals::None,
            ends_ignored: false,
            ignored_ahead: false,
            slack: NO_LIMIT,
            level: Level { groups: 0, next: NONE, multibyte: None },
        }
    }
}

/// Bytes that lead a scan to the same place.
#[derive(Clone, Copy, Debug)]
pub(super) struct Class {
    pub(super) bytes: Bytes,
    /// `NONE` when they lead nowhere. From the reset state, a number of
    /// [`Plan::starts`]. Otherwise a lexer state in the lexer's own numbering.
    pub(super) to: u32,
    /// The guards pending afterwards.
    pub(super) guard: u32,
}

const NOWHERE: Class = Class { bytes: [0; 4], to: NONE, guard: PASSED };

/// The class of every byte. Class 0 leads nowhere.
#[derive(Clone, Debug)]
pub(super) struct ByteMap {
    pub(super) class: [u8; 256],
    /// Where its classes start in [`Memory::classes`].
    pub(super) first: u32,
    pub(super) classes: u32,
}

/// Number disjoint classes. `None` when a byte cannot count them.
fn number_classes(found: &[Class], classes: &mut Vec<Class>) -> Option<ByteMap> {
    if found.len() > 255 {
        return None;
    }
    let mut map =
        ByteMap { class: [0; 256], first: classes.len() as u32, classes: found.len() as u32 + 1 };
    let mut dead = [u64::MAX; 4];
    classes.push(NOWHERE);
    for (class, number) in found.iter().zip(1u8..) {
        for (dead, bytes) in dead.iter_mut().zip(class.bytes) {
            *dead &= !bytes;
        }
        each_byte(&class.bytes, |byte| map.class[byte] = number);
        classes.push(*class);
    }
    classes[map.first as usize].bytes = dead;
    Some(map)
}

/// Where the class that leads to `to` is among `found`, or a new one is added.
fn place_of(found: &mut SmallVec<[Class; 16]>, to: u32) -> usize {
    found.iter().position(|class| class.to == to).unwrap_or_else(|| {
        found.push(Class { to, ..NOWHERE });
        found.len() - 1
    })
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

/// A lexer state that a first byte leads to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Start {
    pub(super) raw: u32,
    /// The only terminal that ends there or later, `NONE` when there are more.
    pub(super) only: u32,
}

/// What a constraint's walks need to know before they start. Made when the
/// constraint is compiled or loaded.
#[derive(Debug)]
pub(crate) struct Plan {
    /// The classes of the reset state.
    map: ByteMap,
    classes: Vec<Class>,
    /// The part of `targets` each class leads to.
    pub(super) starts: Vec<(u32, u32)>,
    pub(super) targets: Vec<Start>,
    counters: Counters,
}

/// The parts of the lexer that count characters.
#[derive(Debug, Default)]
struct Counters {
    lexers: Vec<CountedLexer>,
    /// The states that first bytes lead to. A walk numbers these first.
    first: Vec<(u32, CountedState)>,
    /// The length of the longest token.
    reach: usize,
}

impl Counters {
    /// `state`, without its number of characters if no token can make it matter.
    fn settled(&self, lexer: u32, state: CountedState) -> CountedState {
        match self.lexers[lexer as usize].slack(state) {
            Some(slack) if slack >= self.reach.max(1) => state.without_count(),
            _ => state,
        }
    }
}

impl Plan {
    /// An error says what the walk does not take in this constraint.
    pub(crate) fn new(
        constraint: &Constraint, vocab: &DynamicMaskVocab,
    ) -> Result<Self, &'static str> {
        let tokenizer = mask_lexer(constraint, vocab);
        for (unsupported, what) in [
            (constraint.uses_compact_segmented_parser_runtime(), "segmented parser"),
            (constraint.has_template_parser(), "template parser"),
            (constraint.uses_sparse_direct_regular_runtime(), "direct regular parser"),
            (constraint.parser_has_controls(), "parser with controls"),
            (constraint.static_dynamic_overlay.is_some(), "static overlay"),
            (constraint.runtime_source_state_offset.is_some(), "offset lexer states"),
        ] {
            if unsupported {
                return Err(what);
            }
        }
        let states = constraint.table.num_states;
        if states == 0
            || constraint.table.advance_row(states - 1).is_none()
            || constraint.table.unconditional_advance_row(states - 1).is_none()
        {
            return Err("parser table without rows");
        }
        let mut counters = Counters {
            lexers: tokenizer.counted_lexers().ok_or("virtual lexer states")?,
            first: Vec::new(),
            reach: vocab.max_token_byte_len(),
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

        let mut by_byte = vec![Vec::<u32>::new(); 256];
        for (number, lexer) in counters.lexers.iter().enumerate() {
            let place = roots.iter().position(|&root| root == lexer.root_state());
            roots.swap_remove(place.ok_or("counted lexer below another state")?);
            for (class, bytes) in lexer.classes().enumerate() {
                let Some(state) = lexer.step(lexer.start(), class) else { continue };
                let first = (number as u32, counters.settled(number as u32, state));
                let place = counters.first.iter().position(|&known| known == first);
                let place = place.unwrap_or(counters.first.len());
                if place == counters.first.len() {
                    counters.first.push(first);
                }
                each_byte(&bytes, |byte| by_byte[byte].push(COUNTED | place as u32));
            }
        }
        let scalar = if counters.lexers.is_empty() {
            !tokenizer.has_epsilon_transitions() || tokenizer.has_scalar_deterministic_dispatch()
        } else {
            tokenizer.is_scalar_from(&roots)
        };
        if !scalar {
            return Err("nondeterministic lexer");
        }
        for &root in &roots {
            for (byte, target) in tokenizer.transitions_from(root) {
                by_byte[usize::from(byte)].push(target);
            }
        }
        let mut found = Vec::<Class>::new();
        let mut starts = Vec::new();
        let mut targets = Vec::<Start>::new();
        let mut known = rustc_hash::FxHashMap::<&[u32], usize>::default();
        for (byte, reached) in by_byte.iter().enumerate().filter(|(_, reached)| !reached.is_empty()) {
            let number = *known.entry(reached).or_insert_with(|| {
                let first = targets.len() as u32;
                targets.extend(reached.iter().map(|&raw| Start {
                    raw,
                    only: if raw & COUNTED != 0 {
                        let (lexer, _) = counters.first[(raw & !COUNTED) as usize];
                        counters.lexers[lexer as usize].terminal()
                    } else {
                        only_terminal(
                            tokenizer.matched_terminal_bitset(raw).words(),
                            tokenizer.possible_future_terminals(raw).words(),
                        )
                    },
                }));
                starts.push((first, targets.len() as u32));
                found.push(Class { to: found.len() as u32, ..NOWHERE });
                found.len() - 1
            });
            found[number].bytes[byte / 64] |= 1 << (byte % 64);
        }
        let mut classes = Vec::with_capacity(found.len() + 1);
        let map = number_classes(&found, &mut classes).ok_or("too many classes of first bytes")?;
        Ok(Self { map, classes, starts, targets, counters })
    }

    /// Whether some part of the lexer counts characters.
    pub(super) fn counts(&self) -> bool {
        !self.counters.lexers.is_empty()
    }
}

/// The lexer that masks run on. It is not always the one that commits do, but
/// treats every token alike.
fn mask_lexer<'a>(constraint: &'a Constraint, vocab: &'a DynamicMaskVocab) -> &'a Tokenizer {
    vocab.mask_runtime_tokenizer().unwrap_or(&constraint.tokenizer)
}

fn only_terminal(ended: &[u64], ahead: &[u64]) -> u32 {
    let mut only = NONE;
    for index in 0..ended.len().max(ahead.len()) {
        let word = ended.get(index).unwrap_or(&0) | ahead.get(index).unwrap_or(&0);
        if word == 0 {
            continue;
        }
        if only != NONE || word & (word - 1) != 0 {
            return NONE;
        }
        only = index as u32 * 64 + word.trailing_zeros();
    }
    only
}

#[derive(Clone, Copy)]
struct Scan {
    lexer: u32,
    guard: u32,
    map: u32,
}

/// The scanner's arenas, kept between walks for their memory alone.
pub(super) struct Memory {
    states: Vec<State<'static>>,
    state_ids: Table,
    /// States of counted lexers: which lexer, the state there, its number here.
    counted: Vec<(u32, CountedState, u32)>,
    counted_ids: Table,
    pub(super) maps: Vec<ByteMap>,
    pub(super) classes: Vec<Class>,
    /// The part of `pending` each set of guards is.
    guards: Vec<(u32, u32)>,
    /// A guard is a lexer state and a terminal. If the terminal ends again on
    /// the way from that state, the branch dies.
    pending: Vec<(u32, u32)>,
    guard_ids: Table,
    scans: Vec<Scan>,
    scan_ids: Table,
}

impl Memory {
    pub(super) fn new() -> Self {
        Self {
            states: Vec::new(),
            state_ids: Table::new(),
            counted: Vec::new(),
            counted_ids: Table::new(),
            maps: Vec::new(),
            classes: Vec::new(),
            guards: Vec::new(),
            pending: Vec::new(),
            guard_ids: Table::new(),
            scans: Vec::new(),
            scan_ids: Table::new(),
        }
    }
}

/// An empty vector with the same allocation.
fn emptied<'a>(mut states: Vec<State<'_>>) -> Vec<State<'a>> {
    states.clear();
    states.into_iter().map(|_| unreachable!("the vector is empty")).collect()
}

pub(super) struct Scanner<'a> {
    tokenizer: &'a Tokenizer,
    vocab: &'a DynamicMaskVocab,
    pub(super) plan: &'a Plan,
    /// The terminal the parser never sees, or `NONE`.
    pub(super) ignored: u32,
    initial: u32,
    pub(super) states: Vec<State<'a>>,
    pub(super) memory: Memory,
    /// Met something the scanner cannot express.
    pub(super) stuck: bool,
}

impl<'a> Scanner<'a> {
    pub(super) fn new(
        constraint: &'a Constraint, vocab: &'a DynamicMaskVocab, plan: &'a Plan, mut memory: Memory,
    ) -> Self {
        let states = emptied(std::mem::take(&mut memory.states));
        memory.state_ids.clear();
        memory.counted.clear();
        memory.counted_ids.clear();
        memory.maps.clear();
        memory.classes.clear();
        memory.guards.clear();
        memory.pending.clear();
        memory.guard_ids.clear();
        memory.scans.clear();
        memory.scan_ids.clear();
        memory.classes.extend_from_slice(&plan.classes);
        memory.maps.push(plan.map.clone());
        memory.guards.push((0, 0));
        let tokenizer = mask_lexer(constraint, vocab);
        let mut scanner = Self {
            tokenizer,
            vocab,
            plan,
            ignored: constraint.ignore_terminal.unwrap_or(NONE),
            initial: tokenizer.initial_state(),
            states,
            memory,
            stuck: false,
        };
        let reset = scanner.state(scanner.initial);
        debug_assert_eq!(reset, RESET);
        scanner.states[RESET as usize].map = 0;
        for (&(lexer, state), place) in plan.counters.first.iter().zip(0..) {
            let raw = scanner.counted(lexer, state);
            debug_assert_eq!(raw, COUNTED | place);
        }
        scanner
    }

    pub(super) fn into_memory(self) -> Memory {
        let mut memory = self.memory;
        memory.states = emptied(self.states);
        memory
    }

    /// The number of a state of the lexer that commits run on.
    pub(super) fn committed_state(&mut self, raw: u32) -> u32 {
        let raw = if !self.plan.counts() {
            self.vocab.mask_runtime_state(raw)
        } else if let Some((lexer, state)) = self.tokenizer.counted_state(raw) {
            self.counted(lexer as u32, state)
        } else {
            raw
        };
        self.state(raw)
    }

    /// A state of a counted lexer, in the lexer's own numbering.
    fn counted(&mut self, lexer: u32, state: CountedState) -> u32 {
        let counters = &self.plan.counters;
        let state = counters.settled(lexer, state);
        let key = u64::from(lexer) << 56 | state.key();
        if let Some(raw) = self.memory.counted_ids.get(key) {
            return raw;
        }
        let raw = COUNTED | self.memory.counted.len() as u32;
        self.memory.counted.push((lexer, state, self.states.len() as u32));
        self.memory.counted_ids.insert(key, raw);
        let lexer = &counters.lexers[lexer as usize];
        let (ends, open) = (lexer.ends(state), lexer.is_open(state));
        let ignored = lexer.terminal() == self.ignored;
        let only = |is: bool| {
            if is && !ignored { Terminals::One(lexer.terminal()) } else { Terminals::None }
        };
        self.states.push(State {
            ended: only(ends),
            ahead: only(open),
            ends_ignored: ends && ignored,
            ignored_ahead: open && ignored,
            slack: lexer.slack(state).map_or(NO_LIMIT, |slack| slack.min(254) as u8),
            ..State::new(raw)
        });
        raw
    }

    /// `state` when its number of characters is known not to matter any more.
    pub(super) fn without_count(&mut self, state: u32) -> u32 {
        let State { raw, slack, .. } = self.states[state as usize];
        if slack == NO_LIMIT {
            return state;
        }
        let (lexer, counted, _) = self.memory.counted[(raw & !COUNTED) as usize];
        let raw = self.counted(lexer, counted.without_count());
        self.state(raw)
    }

    /// The number of a lexer state in this walk.
    #[inline]
    pub(super) fn state(&mut self, raw: u32) -> u32 {
        if raw & COUNTED != 0 {
            return self.memory.counted[(raw & !COUNTED) as usize].2;
        }
        if let Some(state) = self.memory.state_ids.get(u64::from(raw)) {
            return state;
        }
        let ended = self.tokenizer.matched_terminal_bitset(raw).words();
        let ahead = self.tokenizer.possible_future_terminals(raw).words();
        let state = self.states.len() as u32;
        self.states.push(State {
            ended: Terminals::new(ended, self.ignored),
            ahead: Terminals::new(ahead, self.ignored),
            ends_ignored: has(ended, self.ignored),
            ignored_ahead: has(ahead, self.ignored),
            ..State::new(raw)
        });
        self.memory.state_ids.insert(u64::from(raw), state);
        state
    }

    /// The byte classes of a lexer state without guards.
    fn state_map(&mut self, state: u32) -> u32 {
        let State { raw, map, .. } = self.states[state as usize];
        if map != NONE {
            return map;
        }
        let mut found = SmallVec::<[Class; 16]>::new();
        if raw & COUNTED != 0 {
            self.counted_classes(raw, &mut found);
        } else {
            let mut last = 0;
            for (byte, to) in self.tokenizer.transitions_from(raw) {
                if found.get(last).is_none_or(|class| class.to != to) {
                    last = place_of(&mut found, to);
                }
                found[last].bytes[usize::from(byte) / 64] |= 1 << (byte % 64);
            }
        }
        let map = self.add_map(&found);
        self.states[state as usize].map = map;
        map
    }

    fn counted_classes(&mut self, raw: u32, found: &mut SmallVec<[Class; 16]>) {
        let (number, state, _) = self.memory.counted[(raw & !COUNTED) as usize];
        let lexer = &self.plan.counters.lexers[number as usize];
        let mut last = None::<(CountedState, usize)>;
        for (class, bytes) in lexer.classes().enumerate() {
            let Some(next) = lexer.step(state, class) else { continue };
            let place = match last {
                Some((state, place)) if state == next => place,
                _ => {
                    let to = self.counted(number, next);
                    place_of(found, to)
                }
            };
            last = Some((next, place));
            for (all, bytes) in found[place].bytes.iter_mut().zip(bytes) {
                *all |= bytes;
            }
        }
    }

    fn add_map(&mut self, found: &[Class]) -> u32 {
        let Some(map) = number_classes(found, &mut self.memory.classes) else {
            self.stuck = true;
            return 0;
        };
        self.memory.maps.push(map);
        self.memory.maps.len() as u32 - 1
    }

    #[inline(always)]
    fn class(&self, map: u32, byte: u8) -> &Class {
        let map = &self.memory.maps[map as usize];
        &self.memory.classes[map.first as usize + usize::from(map.class[usize::from(byte)])]
    }

    /// The number of a lexer state with these guards pending.
    #[inline]
    pub(super) fn scan(&mut self, lexer: u32, guard: u32) -> u32 {
        let key = pair(lexer, guard);
        if let Some(scan) = self.memory.scan_ids.get(key) {
            return scan;
        }
        self.memory.scans.push(Scan { lexer, guard, map: NONE });
        let scan = self.memory.scans.len() as u32 - 1;
        self.memory.scan_ids.insert(key, scan);
        scan
    }

    #[inline(always)]
    pub(super) fn scan_parts(&self, scan: u32) -> (u32, u32) {
        let scan = &self.memory.scans[scan as usize];
        (scan.lexer, scan.guard)
    }

    /// The byte classes of a scan.
    pub(super) fn scan_map(&mut self, scan: u32) -> u32 {
        let Scan { lexer, guard, map } = self.memory.scans[scan as usize];
        if map != NONE {
            return map;
        }
        let map = if guard == PASSED {
            self.state_map(lexer)
        } else {
            self.guarded_map(lexer, guard)
        };
        self.memory.scans[scan as usize].map = map;
        map
    }

    /// Classes of `lexer` split by what each guard does on the way.
    fn guarded_map(&mut self, lexer: u32, guard: u32) -> u32 {
        type Pending = SmallVec<[(u32, u32); 4]>;
        let map = self.state_map(lexer);
        let ByteMap { first, classes, .. } = self.memory.maps[map as usize];
        let mut parts = self.memory.classes[first as usize + 1..(first + classes) as usize]
            .iter()
            .map(|class| (class.bytes, class.to, Pending::new()))
            .collect::<Vec<_>>();
        let (start, end) = self.memory.guards[guard as usize];
        for at in start..end {
            let (from, terminal) = self.memory.pending[at as usize];
            let map = self.state_map(from);
            let ByteMap { first, classes, .. } = self.memory.maps[map as usize];
            let mut dies = [0u64; 4];
            let mut stays = SmallVec::<[(Bytes, u32); 8]>::new();
            for at in first + 1..first + classes {
                let Class { bytes, to, .. } = self.memory.classes[at as usize];
                let to = self.state(to);
                let state = &self.states[to as usize];
                if state.ended.contains(terminal) {
                    for (dies, bytes) in dies.iter_mut().zip(bytes) {
                        *dies |= bytes;
                    }
                } else if state.ahead.contains(terminal) {
                    if to == RESET {
                        self.stuck = true;
                    }
                    stays.push((bytes, to));
                }
            }
            let mut split = Vec::with_capacity(parts.len());
            for (bytes, to, pending) in parts {
                let mut rest: Bytes = std::array::from_fn(|index| bytes[index] & !dies[index]);
                for &(stay, from) in &stays {
                    let part: Bytes = std::array::from_fn(|index| rest[index] & stay[index]);
                    if part == [0; 4] {
                        continue;
                    }
                    let mut pending = pending.clone();
                    pending.push((from, terminal));
                    split.push((part, to, pending));
                    for (rest, part) in rest.iter_mut().zip(part) {
                        *rest &= !part;
                    }
                }
                if rest != [0; 4] {
                    split.push((rest, to, pending));
                }
            }
            parts = split;
        }
        let mut found = Vec::with_capacity(parts.len());
        for (bytes, to, mut pending) in parts {
            let guard = self.guard(&mut pending);
            found.push(Class { bytes, to, guard });
        }
        self.add_map(&found)
    }

    /// The number of a set of guards.
    pub(super) fn guard(&mut self, pending: &mut [(u32, u32)]) -> u32 {
        if pending.is_empty() {
            return PASSED;
        }
        pending.sort_unstable();
        let pending = &*pending;
        let key = list_key(pending.iter().map(|&(state, terminal)| pair(state, terminal)));
        let known = self.memory.guard_ids.find(key, |guard| {
            let (start, end) = self.memory.guards[guard as usize];
            &self.memory.pending[start as usize..end as usize] == pending
        });
        if let Some(guard) = known {
            return guard;
        }
        let start = self.memory.pending.len() as u32;
        self.memory.pending.extend_from_slice(pending);
        self.memory.guards.push((start, self.memory.pending.len() as u32));
        let guard = self.memory.guards.len() as u32 - 1;
        self.memory.guard_ids.insert(key, guard);
        guard
    }

    /// `guard`, and `terminal` must not end again on the way from `state`.
    pub(super) fn guard_with(&mut self, guard: u32, state: u32, terminal: u32) -> u32 {
        if state == RESET {
            self.stuck = true;
            return guard;
        }
        let (start, end) = self.memory.guards[guard as usize];
        let mut pending =
            SmallVec::<[_; 8]>::from_slice(&self.memory.pending[start as usize..end as usize]);
        if !pending.contains(&(state, terminal)) {
            pending.push((state, terminal));
        }
        self.guard(&mut pending)
    }

    /// The state that every way of finishing a character from `phase` leads to,
    /// if there is only one.
    pub(super) fn finish_character(&mut self, state: u32, phase: u8) -> Option<u32> {
        if phase == 0 {
            return (state != RESET).then_some(state);
        }
        let (low, _, rest) = phase_rest(phase);
        let wanted = REST_BYTES[usize::from(phase)];
        let map = self.state_map(state);
        let class = *self.class(map, low);
        if within(&wanted, &class.bytes) {
            return self.finish_class(&class, rest);
        }
        let ByteMap { first, classes, .. } = self.memory.maps[map as usize];
        let mut end = None;
        for at in first..first + classes {
            let class = self.memory.classes[at as usize];
            if class.bytes.iter().zip(wanted).all(|(bytes, wanted)| bytes & wanted == 0) {
                continue;
            }
            let reached = self.finish_class(&class, rest)?;
            if *end.get_or_insert(reached) != reached {
                return None;
            }
        }
        end
    }

    fn finish_class(&mut self, class: &Class, phase: u8) -> Option<u32> {
        if class.to == NONE {
            return None;
        }
        let next = self.state(class.to);
        self.finish_character(next, phase)
    }

    /// Where most ASCII bytes lead from a state.
    #[inline]
    pub(super) fn level(&mut self, state: u32) -> Level {
        let level = self.states[state as usize].level;
        if level.next == NONE { self.make_level(state) } else { level }
    }

    fn make_level(&mut self, state: u32) -> Level {
        let map = self.state_map(state);
        let ByteMap { first, classes, .. } = self.memory.maps[map as usize];
        let raw = self.states[state as usize].raw;
        let mut best = (0, NOWHERE);
        for class in &self.memory.classes[first as usize + 1..(first + classes) as usize] {
            let count = class.bytes[0].count_ones() + class.bytes[1].count_ones();
            if (count, class.to == raw) > (best.0, best.1.to == raw) {
                best = (count, *class);
            }
        }
        let mut level = Level { groups: 0, next: state, multibyte: Some(false) };
        if best.0 > 0 && best.1.to != self.initial {
            for (group, bytes) in GROUP_BYTES.iter().enumerate() {
                level.groups |= u64::from(within(bytes, &best.1.bytes)) << group;
            }
            level.next = self.state(best.1.to);
            level.multibyte = None;
        }
        self.states[state as usize].level = level;
        level
    }

    /// Whether every multi-byte character leads where most ASCII bytes do.
    pub(super) fn level_takes_multibyte(&mut self, state: u32) -> bool {
        let level = self.level(state);
        if let Some(known) = level.multibyte {
            return known;
        }
        let map = self.state_map(state);
        let mut last = None;
        let takes = (0xC2..=0xF4u8).all(|byte| {
            let phase = lead_phase(byte).expect("every byte in this range leads a character");
            let class = *self.class(map, byte);
            if last == Some((class.to, phase)) {
                return true;
            }
            last = Some((class.to, phase));
            self.finish_class(&class, phase) == Some(level.next)
        });
        self.states[state as usize].level.multibyte = Some(takes);
        takes
    }
}
