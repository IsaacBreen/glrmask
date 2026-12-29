//! The dynamic mask: one walk over the vocabulary, straight from the state's
//! lexer states and parser stacks.
//!
//! A branch is one way to read the bytes so far: a set of parser stacks, a lexer
//! state and the guards pending. A frontier is the set of all branches alive
//! after some bytes. Many tokens lead to the same few frontiers,
//! so each distinct one is numbered and gets a row of 256 cells, one per next
//! byte. A byte already seen at a frontier costs one load.
//!
//! Everything is found when it is first needed, and forgotten when the mask is
//! done:
//!
//! - [`Stacks`] keeps each set of stacks once, so equal parsers are equal
//!   numbers however they were reached.
//! - [`Scanner`] knows which bytes a lexer state does not tell apart.
//! - A branch is stepped once per class of such bytes, and a cell is filled for
//!   every byte that all branches of its frontier treat alike. Guards are read
//!   on their own, so branches that differ in nothing else share their steps.
//! - An edge without edges below it only asks whether anything survives, so it
//!   never makes a frontier.
//! - A subtree is skipped whole when nothing survives above it, when a branch is
//!   in a state that all its plain text survives in, or when one branch provably
//!   survives every byte in it, by one way ([`Walk::prove`]) or by several
//!   ([`Walk::prove_closed`]).
//! - Where it is known how many characters of plain text survive, the tokens of
//!   plain text are taken from ready made sets ([`text::Sorted`]).
//! - A lexer state that counts characters goes without its count in every
//!   subtree too short to reach a limit ([`Walk::settle`]).
//! - A walk that gets long goes over the [shapes](`Shapes`) of the tokens
//!   instead ([`Walk::run_by_shape`]).

mod scanner;
mod text;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::mem::MaybeUninit;

use super::*;
use crate::compiler::glr::stacks::{NOTHING, Set, Stacks, has};
use crate::compiler::glr::table::GLRTable;
use crate::ds::stamped::{Table, list_key, pair};
use crate::runtime::compact_walk::{
    self, ASCII_GROUPS, BIG, CLASS, CLASS_BYTES, CLASSES, CompactPart, CompactWalk, HEADER, LEAF,
    MULTIBYTE, MULTIBYTES, NEEDS, PHASE, Shapes, TOKEN, needs_depth,
};
pub(crate) use scanner::Plan;
use scanner::{
    Bytes, NO_LIMIT, NONE, PASSED, PLAIN_GROUPS, RESET, Scanner, State, Terminals, intersect,
};

/// The frontier without branches. Its row is all zero.
const DEAD: u16 = 0;
/// Something survives, but which branches is not known yet.
const ALIVE: u16 = u16::MAX - 1;
const UNKNOWN: u16 = u16::MAX;
/// With more frontiers than this the general walk takes over.
const MAX_FRONTIERS: usize = 16_384;
/// With more sets of stacks than this the general walk takes over.
const MAX_SETS: usize = 1 << 20;
/// Skipped runs of at least this many tokens are kept as spans instead of
/// being written out token by token.
const MIN_SPAN_TOKENS: usize = 64;
/// In a frontier with more branches than this, those that differ only in their
/// parsers become one. A text that can be cut into terminals in many ways, such
/// as a long run of dashes, would otherwise get a branch for every way.
const CROWD: usize = 16;
/// A frontier is worth a proof once this many edges were met below it.
const PROOF_EDGES: u32 = 48;
/// After so many more, it is worth a search for a [closed
/// proof](`Walk::prove_closed`).
const CLOSED_EDGES: u32 = if cfg!(test) { 64 } else { 512 };
/// A mask gives such searches up after this many in vain. That bounds what they
/// cost where they are no use.
const MAX_VAIN: usize = 8;
/// After this many edges, a walk tries the shapes. Strings of any text and words with
/// a limit take up to 13,000. There are about 18,500 edges of shapes, so a try in
/// vain costs at most that many, and usually far fewer: bytes that differ after many
/// tokens show early.
const LONG_WALK: usize = if cfg!(test) { 64 } else { 14_000 };
/// The shapes are no use when more first bytes than this lead elsewhere than the
/// rest of their class.
const MAX_ODD: u32 = 8;

#[cfg(test)]
std::thread_local! {
    /// Whether the walks of this thread may go over the shapes.
    static BY_SHAPE: Cell<bool> = const { Cell::new(true) };
}

type Row = [u16; 256];

/// The step of a branch nothing survives.
const NO_BRANCH: u32 = 0;
const STEP_ALIVE: u32 = u32::MAX - 1;
const STEP_UNKNOWN: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Branch {
    parser: Set,
    lexer: u32,
    guard: u32,
    /// The same branch without guards, which is the one that is stepped.
    plain: u32,
    /// The lexer state's shape, `NONE` until the branch is stepped.
    shape: u32,
    /// The first of its steps, one per class of the shape.
    steps: u32,
}

/// A part of [`Memory::lists`]: branch numbers in order.
#[derive(Clone, Copy)]
struct List {
    start: u32,
    end: u32,
    /// The frontier of just these branches, `UNKNOWN` until it is numbered.
    frontier: u16,
}

/// What a frontier is known to survive.
#[derive(Clone, Copy)]
struct Proof {
    /// Any string of up to `plain_depth` bytes with these needs, known from the
    /// start.
    plain: u64,
    /// Any string of up to `depth` bytes made of these groups.
    survives: u64,
    /// Any string with these needs, however long.
    closed: u64,
    /// What a search for `closed` may add: where nothing is lost at once.
    alive: u64,
    /// One byte of these groups, by at least one branch.
    possible: u64,
    /// Strings of `far` bytes or more, by at least one branch, when they begin
    /// between two characters.
    possible_far: u64,
    seen: u32,
    plain_depth: u8,
    depth: u8,
    far: u8,
}

impl Proof {
    const NEW: Self = Self {
        plain: 0,
        survives: 0,
        closed: 0,
        alive: 0,
        possible: u64::MAX,
        possible_far: u64::MAX,
        seen: 0,
        plain_depth: 0,
        depth: 0,
        far: u8::MAX,
    };

    #[inline(always)]
    fn covers(&self, needs: u64) -> bool {
        (needs & NEEDS & !self.plain == 0) & (needs_depth(needs) <= self.plain_depth)
            | (needs & NEEDS & !self.survives == 0) & (needs_depth(needs) <= self.depth)
            | (needs & NEEDS & !self.closed == 0)
    }

    /// Whether it is worth looking for a proof by several ways.
    #[inline(always)]
    fn may_close(&self, needs: u64) -> bool {
        needs & NEEDS & !self.alive == 0
    }

    /// Whether it is worth looking for a proof.
    #[inline(always)]
    fn may_cover(&self, needs: u64) -> bool {
        let far = needs_depth(needs) >= self.far && needs >> PHASE & 1 != 0;
        let possible = if far { self.possible_far } else { self.possible };
        needs & NEEDS & !possible == 0
    }
}

/// A run of consecutive token ends that all got the same verdict.
struct Span {
    start: u32,
    end: u32,
    allowed: bool,
}

/// All arenas, kept between walks for their memory alone.
struct Memory {
    stacks: Stacks,
    scanner: scanner::Memory,
    branches: Vec<Branch>,
    /// Branches without guards by parser and lexer state, and the others by the
    /// one without and the guards.
    plain_ids: Table,
    guarded_ids: Table,
    /// A number of `found` for each class of each stepped branch.
    steps: Vec<u32>,
    /// What steps lead to with more guards pending.
    guarded_steps: Table,
    /// What steps lead to. The first is the empty list.
    found: Vec<List>,
    lists: Vec<u32>,
    frontiers: Vec<(u32, u32)>,
    frontier_ids: Table,
    /// How high a subtree each frontier can go without counts in, and the
    /// frontier it is then.
    settled: Vec<(u8, u16)>,
    proofs: Vec<Proof>,
    /// `MAX_FRONTIERS` rows. A row is written when its frontier is numbered.
    cells: Box<[MaybeUninit<Row>]>,
    /// One per token end, in walk order.
    verdicts: Vec<u8>,
    spans: Vec<Span>,
    /// Where each class of bytes leads from each frontier, then whether anything
    /// survives it at an edge without edges below. Rows are added as needed.
    class_cells: Vec<[u16; 2 * CLASSES]>,
    /// One per shape.
    shape_verdicts: Vec<u8>,
    /// Whether the verdicts of the shapes are complete, and the mask is made of them.
    by_shape: bool,
    /// The runs of tokens that have verdicts of their own beside the shapes.
    odd: Vec<(u32, u32)>,
    reached: Vec<u32>,
    merged: Vec<u32>,
}

impl Memory {
    fn new() -> Box<Self> {
        let mut cells = Box::new_uninit_slice(MAX_FRONTIERS);
        cells[usize::from(DEAD)].write([DEAD; 256]);
        Box::new(Self {
            stacks: Stacks::new(),
            scanner: scanner::Memory::new(),
            branches: Vec::new(),
            plain_ids: Table::new(),
            guarded_ids: Table::new(),
            steps: Vec::new(),
            guarded_steps: Table::new(),
            found: Vec::new(),
            lists: Vec::new(),
            frontiers: Vec::new(),
            frontier_ids: Table::new(),
            settled: Vec::new(),
            proofs: Vec::new(),
            cells,
            verdicts: Vec::new(),
            spans: Vec::new(),
            class_cells: Vec::new(),
            shape_verdicts: Vec::new(),
            by_shape: false,
            odd: Vec::new(),
            reached: Vec::new(),
            merged: Vec::new(),
        })
    }

    fn clear(&mut self) {
        self.branches.clear();
        self.plain_ids.clear();
        self.guarded_ids.clear();
        self.steps.clear();
        self.guarded_steps.clear();
        self.found.clear();
        self.lists.clear();
        self.frontiers.clear();
        self.frontier_ids.clear();
        self.settled.clear();
        self.proofs.clear();
        self.spans.clear();
        self.class_cells.clear();
        self.by_shape = false;
        self.odd.clear();
        self.found.push(List { start: 0, end: 0, frontier: DEAD });
        self.frontiers.push((0, 0));
        self.settled.push((0, UNKNOWN));
        self.proofs.push(Proof::NEW);
    }
}

std::thread_local! {
    static MEMORY: Cell<Option<Box<Memory>>> = const { Cell::new(None) };
}

#[derive(Default)]
struct Counts {
    misses: usize,
    leaf_misses: usize,
    steps: usize,
    proofs: usize,
    /// Searches for closed proofs, and those in vain.
    closed: usize,
    vain: usize,
}

struct Walk<'a> {
    table: &'a GLRTable,
    /// The terminal the parser never sees, or `NONE`.
    ignored: u32,
    scanner: Scanner<'a>,
    memory: &'a mut Memory,
    deadline: Option<Instant>,
    late: bool,
    /// The shapes, until they are tried.
    shapes: Option<&'a Shapes>,
    /// First bytes that lead elsewhere than the rest of their class.
    odd: Bytes,
    /// Whether the shapes were given up for a class that leads to several places.
    mixed: bool,
    counts: Counts,
}

/// Write `cell` for each of `bytes`.
#[inline]
fn fill(row: &mut Row, bytes: &Bytes, cell: u16) {
    for (cells, &word) in row.as_chunks_mut::<64>().0.iter_mut().zip(bytes) {
        let mut rest = word;
        while rest != 0 {
            let start = rest.trailing_zeros() as usize;
            let len = (rest >> start).trailing_ones() as usize;
            cells[start..start + len].fill(cell);
            if start + len == 64 {
                break;
            }
            rest &= u64::MAX << (start + len);
        }
    }
}

impl Walk<'_> {
    /// Whether the walk can go on.
    #[inline]
    fn sound(&self) -> bool {
        !(self.scanner.stuck || self.late || self.memory.stacks.full())
    }

    /// Whether the parser takes any terminal that can still end after `state`.
    #[inline]
    fn wants(&mut self, parser: Set, state: &State<'_>) -> bool {
        state.ignored_ahead || self.admits(parser, state.ahead)
    }

    /// Whether the parser takes any of `terminals` next.
    #[inline]
    fn admits(&mut self, parser: Set, terminals: Terminals<'_>) -> bool {
        let stacks = &mut self.memory.stacks;
        match terminals {
            Terminals::None => false,
            Terminals::One(terminal) => stacks.admits(self.table, parser, terminal),
            Terminals::Several(words) => stacks.admits_any(self.table, parser, words),
        }
    }

    /// The number of a branch.
    fn branch(&mut self, parser: Set, lexer: u32, guard: u32) -> u32 {
        let key = pair(parser, lexer);
        let plain = self.memory.plain_ids.get(key).unwrap_or_else(|| {
            self.memory.stacks.prepare(self.table, parser);
            let plain = self.memory.branches.len() as u32;
            self.memory.branches.push(Branch {
                parser,
                lexer,
                guard: PASSED,
                plain,
                shape: NONE,
                steps: 0,
            });
            self.memory.plain_ids.insert(key, plain);
            plain
        });
        self.guarded(plain, guard)
    }

    /// The number of a branch, given the one without guards.
    #[inline]
    fn guarded(&mut self, plain: u32, guard: u32) -> u32 {
        if guard == PASSED {
            return plain;
        }
        let key = pair(plain, guard);
        if let Some(branch) = self.memory.guarded_ids.get(key) {
            return branch;
        }
        let branch = Branch { guard, ..self.memory.branches[plain as usize] };
        self.memory.branches.push(branch);
        let branch = self.memory.branches.len() as u32 - 1;
        self.memory.guarded_ids.insert(key, branch);
        branch
    }

    /// Everything that follows when a branch's lexer arrives in `lexer`: the
    /// terminals that end there, and going on.
    fn arrive(&mut self, parser: Set, lexer: u32, reached: &mut Vec<u32>) {
        let state = self.scanner.state(lexer);
        if state.ends_ignored {
            let guard = if state.open_gap {
                self.scanner.guard_of(scanner::Pending::from_slice(&[(lexer, self.ignored)]))
            } else {
                PASSED
            };
            reached.push(self.branch(parser, RESET, guard));
        }
        match state.ended {
            Terminals::None => {}
            Terminals::One(terminal) => self.end(parser, lexer, &state, terminal, reached),
            Terminals::Several(words) => {
                for (index, word) in words.iter().enumerate() {
                    let may = self.memory.stacks.may(self.table, parser);
                    let mut rest = word & may.get(index).unwrap_or(&0);
                    while rest != 0 {
                        let terminal = index as u32 * 64 + rest.trailing_zeros();
                        rest &= rest - 1;
                        if terminal != self.ignored {
                            self.end(parser, lexer, &state, terminal, reached);
                        }
                    }
                }
            }
        }
        if lexer == RESET || self.wants(parser, &state) {
            reached.push(self.branch(parser, lexer, PASSED));
        }
    }

    /// `terminal` ends in `lexer`: the parser takes it and a new one starts.
    fn end(
        &mut self, parser: Set, lexer: u32, state: &State<'_>, terminal: u32,
        reached: &mut Vec<u32>,
    ) {
        let stacks = &mut self.memory.stacks;
        if !has(stacks.may(self.table, parser), terminal) {
            return;
        }
        let after = stacks.advance(self.table, parser, terminal);
        if after == NOTHING {
            return;
        }
        // Of two ends of one terminal, only the longer counts.
        let guard = if state.ahead.contains(terminal) {
            self.scanner.guard_of(scanner::Pending::from_slice(&[(lexer, terminal)]))
        } else {
            PASSED
        };
        reached.push(self.branch(after, RESET, guard));
    }

    /// Whether anything follows when a branch's lexer arrives in `lexer`.
    fn lands(&mut self, parser: Set, lexer: u32) -> bool {
        let state = self.scanner.state(lexer);
        lexer == RESET
            || state.ends_ignored
            || self.wants(parser, &state)
            || self.admits(parser, state.ended)
    }

    /// The place of a step of a branch without guards, and its class.
    #[inline(always)]
    fn step_at(&mut self, plain: u32, byte: u8, alike: &mut Bytes) -> (usize, usize) {
        let mut known = self.memory.branches[plain as usize];
        if known.shape == NONE {
            known = self.open(plain);
        }
        let shape = self.scanner.shape(known.shape);
        let class = usize::from(shape.class[usize::from(byte)]);
        intersect(alike, self.scanner.bytes(shape, class));
        (known.steps as usize + class, class)
    }

    #[inline(never)]
    fn open(&mut self, plain: u32) -> Branch {
        let mut known = self.memory.branches[plain as usize];
        (known.shape, _) = self.scanner.row(known.lexer);
        known.steps = self.memory.steps.len() as u32;
        let classes = self.scanner.shape(known.shape).classes as usize;
        self.memory.steps.resize(known.steps as usize + classes, STEP_UNKNOWN);
        self.memory.steps[known.steps as usize] = NO_BRANCH;
        self.memory.branches[plain as usize] = known;
        known
    }

    /// Call `f` with every lexer state that a class of a branch leads to and
    /// that has something to do with what the parser takes, until it is true.
    #[inline(always)]
    fn any_arrival(
        &mut self, plain: u32, class: usize, mut f: impl FnMut(&mut Self, Set, u32) -> bool,
    ) -> bool {
        let Branch { parser, lexer, .. } = self.memory.branches[plain as usize];
        let (_, targets) = self.scanner.row(lexer);
        let to = self.scanner.target(targets, class);
        if to == NONE {
            return false;
        }
        if lexer != RESET {
            return f(self, parser, to);
        }
        let plan = self.scanner.plan;
        let (start, end) = plan.starts[to as usize];
        for start in &plan.arrivals[start as usize..end as usize] {
            if start.only != NONE && !has(self.memory.stacks.may(self.table, parser), start.only) {
                continue;
            }
            if f(self, parser, start.state) {
                return true;
            }
        }
        false
    }

    /// Work out what a class of a branch without guards leads to.
    #[inline(never)]
    fn step(&mut self, plain: u32, class: usize) -> u32 {
        self.counts.steps += 1;
        let mut reached = std::mem::take(&mut self.memory.reached);
        reached.clear();
        self.any_arrival(plain, class, |walk, parser, state| {
            walk.arrive(parser, state, &mut reached);
            false
        });
        let step = self.found(&mut reached);
        self.memory.reached = reached;
        step
    }

    /// The step that leads to these branches.
    fn found(&mut self, reached: &mut Vec<u32>) -> u32 {
        if reached.is_empty() {
            return NO_BRANCH;
        }
        reached.sort_unstable();
        reached.dedup();
        let start = self.memory.lists.len() as u32;
        self.memory.lists.extend_from_slice(reached);
        let end = self.memory.lists.len() as u32;
        self.memory.found.push(List { start, end, frontier: UNKNOWN });
        self.memory.found.len() as u32 - 1
    }

    /// What a step leads to when `guard` is pending afterwards as well.
    fn guarded_step(&mut self, step: u32, guard: u32) -> u32 {
        if step == NO_BRANCH || guard == PASSED {
            return step;
        }
        let key = pair(step, guard);
        if let Some(step) = self.memory.guarded_steps.get(key) {
            return step;
        }
        let List { start, end, .. } = self.memory.found[step as usize];
        let mut reached = std::mem::take(&mut self.memory.reached);
        reached.clear();
        for at in start..end {
            let branch = self.memory.branches[self.memory.lists[at as usize] as usize];
            let guard = self.scanner.both_guards(branch.guard, guard);
            reached.push(self.guarded(branch.plain, guard));
        }
        let guarded = self.found(&mut reached);
        self.memory.reached = reached;
        self.memory.guarded_steps.insert(key, guarded);
        guarded
    }

    /// The number of the frontier of these branches, `UNKNOWN` when there are
    /// too many.
    fn number(&mut self, start: u32, end: u32) -> u16 {
        let memory = &mut *self.memory;
        let list = &memory.lists[start as usize..end as usize];
        let key = list_key(list.iter().map(|&branch| u64::from(branch)));
        let known = memory.frontier_ids.find(key, |frontier| {
            let (start, end) = memory.frontiers[frontier as usize];
            &memory.lists[start as usize..end as usize] == list
        });
        if let Some(frontier) = known {
            return frontier as u16;
        }
        let frontier = memory.frontiers.len();
        if frontier >= MAX_FRONTIERS {
            return UNKNOWN;
        }
        memory.cells[frontier].write([UNKNOWN; 256]);
        memory.frontiers.push((start, end));
        memory.frontier_ids.insert(key, frontier as u32);
        let mut slack = NO_LIMIT;
        let mut proof = Proof::NEW;
        for &branch in &memory.lists[start as usize..end as usize] {
            let Branch { lexer, guard, .. } = memory.branches[branch as usize];
            slack = slack.min(self.scanner.slack(lexer, guard));
            // The parser takes something ahead of every branch in a frontier.
            let (plain, phase) = self.scanner.plain(lexer);
            if guard == PASSED && plain > proof.plain_depth {
                proof.plain = PLAIN_GROUPS | MULTIBYTES | 1 << (PHASE + u32::from(phase));
                proof.plain_depth = plain;
            }
        }
        memory.settled.push((if slack == NO_LIMIT { 0 } else { slack }, UNKNOWN));
        memory.proofs.push(proof);
        frontier as u16
    }

    /// Make one branch of all that have the same lexer state and guards.
    #[cold]
    fn merge(&mut self, branches: &mut Vec<u32>) {
        let all = &self.memory.branches;
        branches.sort_unstable_by_key(|&branch| {
            let Branch { lexer, guard, .. } = all[branch as usize];
            (lexer, guard)
        });
        let (mut kept, mut at) = (0, 0);
        while at < branches.len() {
            let Branch { mut parser, lexer, guard, .. } =
                self.memory.branches[branches[at] as usize];
            at += 1;
            while let Some(&next) = branches.get(at) {
                let next = self.memory.branches[next as usize];
                if (next.lexer, next.guard) != (lexer, guard) {
                    break;
                }
                parser = self.memory.stacks.union(parser, next.parser);
                at += 1;
            }
            branches[kept] = self.branch(parser, lexer, guard);
            kept += 1;
        }
        branches.truncate(kept);
        branches.sort_unstable();
    }

    /// The number of the frontier of these branches, in any order.
    fn gather(&mut self, branches: &mut Vec<u32>) -> u16 {
        branches.sort_unstable();
        branches.dedup();
        if branches.len() > CROWD {
            self.merge(branches);
        }
        let start = self.memory.lists.len() as u32;
        self.memory.lists.extend_from_slice(branches);
        let end = self.memory.lists.len() as u32;
        let before = self.memory.frontiers.len();
        let frontier = self.number(start, end);
        if self.memory.frontiers.len() == before {
            self.memory.lists.truncate(start as usize);
        }
        frontier
    }

    /// The frontier as it is where no count can reach a limit. `UNKNOWN` when
    /// the walk has to be given up.
    fn settle(&mut self, frontier: u16) -> u16 {
        let (_, known) = self.memory.settled[usize::from(frontier)];
        if known != UNKNOWN {
            return known;
        }
        let (start, end) = self.memory.frontiers[usize::from(frontier)];
        let mut merged = std::mem::take(&mut self.memory.merged);
        merged.clear();
        for at in start..end {
            let branch = self.memory.lists[at as usize];
            let Branch { parser, lexer, guard, .. } = self.memory.branches[branch as usize];
            let lexer = self.scanner.settled(lexer);
            let guard = self.scanner.settled_guard(guard);
            merged.push(self.branch(parser, lexer, guard));
        }
        let settled = self.gather(&mut merged);
        self.memory.merged = merged;
        if !self.sound() {
            return UNKNOWN;
        }
        self.memory.settled[usize::from(frontier)].1 = settled;
        settled
    }

    #[inline(always)]
    fn row(&mut self, frontier: u16) -> &mut Row {
        assert!(usize::from(frontier) < self.memory.frontiers.len());
        // SAFETY: the rows of numbered frontiers were written in `number`, and
        // the dead frontier's in `Memory::new`.
        unsafe { self.memory.cells[usize::from(frontier)].assume_init_mut() }
    }

    fn check_time(&mut self) {
        if let Some(deadline) = self.deadline
            && (self.counts.misses + self.counts.leaf_misses).is_multiple_of(1024)
            && Instant::now() >= deadline
        {
            self.late = true;
        }
    }

    /// The frontier after `byte`, for every byte treated alike.
    #[cold]
    #[inline(never)]
    fn miss(&mut self, from: u16, byte: u8) -> u16 {
        self.counts.misses += 1;
        self.check_time();
        let (start, end) = self.memory.frontiers[usize::from(from)];
        let mut alike = [u64::MAX; 4];
        let mut merged = std::mem::take(&mut self.memory.merged);
        merged.clear();
        let (mut live, mut last) = (0, NO_BRANCH);
        for at in start..end {
            let branch = self.memory.lists[at as usize];
            let Branch { plain, guard, .. } = self.memory.branches[branch as usize];
            let mut pending = scanner::Pending::new();
            if guard != PASSED {
                let Some(left) = self.scanner.read_guards(guard, byte, &mut alike) else {
                    continue;
                };
                pending = left;
            }
            let (slot, class) = self.step_at(plain, byte, &mut alike);
            let mut step = self.memory.steps[slot];
            if step >= STEP_ALIVE {
                step = self.step(plain, class);
                self.memory.steps[slot] = step;
            }
            if step == NO_BRANCH {
                continue;
            }
            if !pending.is_empty() {
                let guard = self.scanner.guard(&mut pending);
                step = self.guarded_step(step, guard);
            }
            live += 1;
            for step in [last, step].into_iter().skip(usize::from(live != 2)) {
                if live > 1 {
                    let List { start, end, .. } = self.memory.found[step as usize];
                    merged.extend_from_slice(&self.memory.lists[start as usize..end as usize]);
                }
            }
            last = step;
        }
        let cell = match live {
            0 => DEAD,
            1 => {
                let List { start, end, frontier } = self.memory.found[last as usize];
                if frontier != UNKNOWN {
                    frontier
                } else {
                    let frontier = self.number(start, end);
                    self.memory.found[last as usize].frontier = frontier;
                    frontier
                }
            }
            _ => self.gather(&mut merged),
        };
        self.memory.merged = merged;
        if !self.sound() {
            return UNKNOWN;
        }
        if cell != UNKNOWN {
            fill(self.row(from), &alike, cell);
        }
        cell
    }

    /// Whether anything survives `byte`, for an edge without edges below it.
    #[cold]
    #[inline(never)]
    fn leaf_miss(&mut self, from: u16, byte: u8) -> u16 {
        self.counts.leaf_misses += 1;
        self.check_time();
        let (start, end) = self.memory.frontiers[usize::from(from)];
        let mut alike = [u64::MAX; 4];
        for at in start..end {
            let branch = self.memory.lists[at as usize];
            let Branch { plain, guard, .. } = self.memory.branches[branch as usize];
            // The bytes that this branch does the same with.
            let mut own = [u64::MAX; 4];
            let mut lands = guard == PASSED
                || self.scanner.read_guards(guard, byte, &mut own).is_some();
            if lands {
                let (slot, class) = self.step_at(plain, byte, &mut own);
                if self.memory.steps[slot] == STEP_UNKNOWN {
                    let lands = self.any_arrival(plain, class, |walk, parser, state| {
                        walk.lands(parser, state)
                    });
                    self.memory.steps[slot] = if lands { STEP_ALIVE } else { NO_BRANCH };
                }
                lands = self.memory.steps[slot] != NO_BRANCH;
            }
            if !lands {
                intersect(&mut alike, &own);
                continue;
            }
            if !self.sound() {
                return UNKNOWN;
            }
            // It alone keeps them all alive.
            let row = self.row(from);
            for (index, &word) in own.iter().enumerate() {
                let mut rest = word;
                while rest != 0 {
                    let cell = &mut row[index * 64 + rest.trailing_zeros() as usize];
                    if *cell == UNKNOWN {
                        *cell = ALIVE;
                    }
                    rest &= rest - 1;
                }
            }
            return ALIVE;
        }
        if !self.sound() {
            return UNKNOWN;
        }
        fill(self.row(from), &alike, DEAD);
        DEAD
    }

    /// The frontier after every byte of a class, for an edge of the shapes. When the
    /// edge has no edges below it, only [`DEAD`] or [`ALIVE`]. `UNKNOWN` when the
    /// shapes or the whole walk have to be given up.
    #[inline]
    fn class_cell(&mut self, from: u16, word: u32) -> u16 {
        if from == DEAD {
            return DEAD;
        }
        let at = usize::from(word as u8) + if word & LEAF == 0 { 0 } else { CLASSES };
        match self.memory.class_cells.get(usize::from(from)) {
            Some(row) if row[at] != UNKNOWN => row[at],
            _ => self.class_miss(from, word, at),
        }
    }

    /// Ask every byte of the class. They must agree, but a few first bytes may
    /// [differ](`Self::odd`). After a first byte, one that differs ends it at once:
    /// where keywords begin, nearly every letter does.
    #[cold]
    #[inline(never)]
    fn class_miss(&mut self, from: u16, word: u32, at: usize) -> u16 {
        let leaf = word & LEAF != 0;
        let first = compact_walk::depth(word) == 0;
        // Where the bytes lead, and which of them lead there.
        let mut places = SmallVec::<[(u16, Bytes); 4]>::new();
        for (index, &bytes) in CLASS_BYTES[usize::from(word as u8)].iter().enumerate() {
            let mut rest = bytes;
            while rest != 0 {
                let byte = (index as u32 * 64 + rest.trailing_zeros()) as u8;
                rest &= rest - 1;
                let mut cell = self.row(from)[usize::from(byte)];
                if cell == UNKNOWN || cell == ALIVE && !leaf {
                    cell = if leaf { self.leaf_miss(from, byte) } else { self.miss(from, byte) };
                    if cell == UNKNOWN {
                        return UNKNOWN;
                    }
                }
                if leaf && cell != DEAD {
                    cell = ALIVE;
                }
                let place = places.iter().position(|place| place.0 == cell).unwrap_or_else(|| {
                    places.push((cell, [0; 4]));
                    places.len() - 1
                });
                places[place].1[index] |= 1 << (byte % 64);
                if places.len() > 1 && !first {
                    self.mixed = true;
                    return UNKNOWN;
                }
            }
        }
        let count = |bytes: &Bytes| bytes.iter().map(|word| word.count_ones()).sum::<u32>();
        if places.len() > 1 {
            places.sort_by_key(|(_, bytes)| std::cmp::Reverse(count(bytes)));
            for (_, bytes) in &places[1..] {
                for (odd, word) in self.odd.iter_mut().zip(bytes) {
                    *odd |= word;
                }
            }
            self.mixed = count(&self.odd) > MAX_ODD;
            return if self.mixed { UNKNOWN } else { places[0].0 };
        }
        let rows = &mut self.memory.class_cells;
        if rows.len() <= usize::from(from) {
            rows.resize(usize::from(from) + 1, [UNKNOWN; 2 * CLASSES]);
        }
        rows[usize::from(from)][at] = places[0].0;
        places[0].0
    }

    /// Whether one branch survives every byte of a subtree with these needs,
    /// whatever happens to the others.
    ///
    /// The branch must have no pending guard. Then each byte carries it along
    /// its lexer's transitions, whether or not that also starts other branches,
    /// and its parser never changes. The terminals still ahead only get fewer on
    /// the way. So if every character of the subtree's groups leads from one
    /// level to the next, and the parser takes a terminal still ahead of the
    /// last level reached, a token may end anywhere below.
    #[inline(never)]
    fn prove(&mut self, frontier: u16, needs: u64, edges: usize) -> bool {
        const GROUPS: u64 = (1 << ASCII_GROUPS) - 1;
        let (start, end) = self.memory.frontiers[usize::from(frontier)];
        let mut proof = self.memory.proofs[usize::from(frontier)];
        let phase = ((needs & NEEDS) >> PHASE).trailing_zeros() as u8;
        if proof.seen < PROOF_EDGES {
            proof.seen = proof.seen.saturating_add(edges as u32);
            if proof.seen >= PROOF_EDGES {
                proof.possible = 0;
                for at in start..end {
                    if let Some((_, lexer)) = self.lone(self.memory.lists[at as usize]) {
                        proof.possible |= self.scanner.level(lexer).groups
                            | MULTIBYTES
                            | (NEEDS & u64::MAX << PHASE);
                        if self.counts.vain < MAX_VAIN
                            && let Some(lexer) = self.scanner.finish_character(lexer, phase)
                        {
                            proof.alive |= self.scanner.alive(lexer);
                        }
                    }
                }
            }
            if proof.alive != 0 {
                proof.alive |= MULTIBYTES | 1 << (PHASE + u32::from(phase));
            }
            self.memory.proofs[usize::from(frontier)] = proof;
            if proof.seen < PROOF_EDGES || !proof.may_cover(needs) {
                return false;
            }
        }
        self.counts.proofs += 1;
        // Where every branch fails, and what might still survive there.
        let (mut far, mut possible_far) = (0, NEEDS & u64::MAX << PHASE & !MULTIBYTES);
        for at in start..end {
            let Some((parser, lexer)) = self.lone(self.memory.lists[at as usize]) else {
                continue;
            };
            let Some(mut lexer) = self.scanner.finish_character(lexer, phase) else {
                far = u8::MAX;
                continue;
            };
            let mut survives = GROUPS | 1 << (PHASE + u32::from(phase)) | needs & MULTIBYTES;
            let mut depth = 0u8;
            let survived = loop {
                let level = self.scanner.level(lexer);
                survives &= level.groups | !GROUPS;
                if needs & GROUPS & !survives != 0 {
                    survives |= MULTIBYTES;
                    break false;
                }
                if needs >> MULTIBYTE & 1 != 0 {
                    survives &= self.scanner.level_takes_multibyte(lexer) | !MULTIBYTES;
                    if needs & MULTIBYTES & !survives != 0 {
                        break false;
                    }
                }
                if level.next == lexer {
                    depth = u8::MAX;
                    break true;
                }
                lexer = level.next;
                depth += 1;
                // 255 stands for longer strings too.
                if depth == u8::MAX {
                    break false;
                }
                if depth >= needs_depth(needs) {
                    break true;
                }
            };
            let state = self.scanner.state(lexer);
            if survived && self.wants(parser, &state) {
                let proof = &mut self.memory.proofs[usize::from(frontier)];
                proof.survives = survives;
                proof.depth = depth;
                return true;
            }
            far = far.max(depth.saturating_add(u8::from(!survived)));
            if !survived {
                possible_far |= survives;
            }
        }
        if far == u8::MAX {
            possible_far = u64::MAX;
        }
        if phase == 0 {
            let proof = &mut self.memory.proofs[usize::from(frontier)];
            (proof.far, proof.possible_far) = (far, possible_far);
        }
        false
    }

    /// Whether one branch survives every byte of a subtree with these needs, by
    /// more ways than one.
    ///
    /// [`Self::prove`] follows most bytes only. But in a string that must end in
    /// `.java`, a dot and each letter of `java` may lead elsewhere than the rest.
    /// Here the branch may be in any of a few lexer states, as long as no byte in
    /// question leads out of them, and the parser takes a terminal still ahead of
    /// each. Then the order and the number of the bytes do not matter.
    #[inline(never)]
    fn prove_closed(&mut self, frontier: u16, needs: u64, edges: usize) -> bool {
        let (start, end) = self.memory.frontiers[usize::from(frontier)];
        let phase = ((needs & NEEDS) >> PHASE).trailing_zeros() as u8;
        let phase_bit = 1 << (PHASE + u32::from(phase));
        let text = needs & NEEDS & !phase_bit;
        let proof = &mut self.memory.proofs[usize::from(frontier)];
        proof.seen = proof.seen.saturating_add(edges as u32);
        let search = proof.seen >= PROOF_EDGES + CLOSED_EDGES;
        if search {
            proof.seen = PROOF_EDGES;
        }
        for at in start..end {
            let Some((parser, lexer)) = self.lone(self.memory.lists[at as usize]) else {
                continue;
            };
            let Some(lexer) = self.scanner.finish_character(lexer, phase) else {
                continue;
            };
            // Only the end of a character may need no text at all.
            let (known, states) = self.scanner.closed(lexer);
            if states.is_empty() || text & !known != 0 {
                if !search || self.counts.vain >= MAX_VAIN {
                    continue;
                }
                self.counts.closed += 1;
                if !self.scanner.close(lexer, text) {
                    self.counts.vain += 1;
                    continue;
                }
            }
            let (known, states) = self.scanner.closed(lexer);
            let states = SmallVec::<[u32; 16]>::from_slice(states);
            let wanted = states.into_iter().all(|lexer| {
                let state = self.scanner.state(lexer);
                self.wants(parser, &state)
            });
            let proof = &mut self.memory.proofs[usize::from(frontier)];
            if wanted {
                proof.closed = known | phase_bit;
                return true;
            }
            // The parser would refuse the same states every time.
            proof.alive = 0;
        }
        if self.counts.vain >= MAX_VAIN {
            self.memory.proofs[usize::from(frontier)].alive = 0;
        }
        false
    }

    /// The parser and lexer state of a branch in the middle of a terminal with
    /// no guard pending.
    #[inline]
    fn lone(&self, branch: u32) -> Option<(Set, u32)> {
        let Branch { parser, lexer, guard, .. } = self.memory.branches[branch as usize];
        (guard == PASSED && lexer != RESET).then_some((parser, lexer))
    }

    /// Walk the edges of one part from the frontier `root`. `false` when the
    /// walk has to be given up. In the walk over the shapes, a token end is a shape.
    fn run<const SHAPES: bool>(
        &mut self, walk: &CompactWalk, part: &CompactPart, root: u16,
    ) -> bool {
        let words = &walk.words[..part.end as usize];
        assert!(self.memory.verdicts.len() > part.end_token as usize);
        let verdicts = self.memory.verdicts.as_mut_ptr();
        let cells = self.memory.cells.as_mut_ptr().cast::<u16>();
        // The frontier above each depth of the current path.
        let mut above = SmallVec::<[u16; 256]>::from_elem(DEAD, walk.longest + 1);
        let above = &mut above[..];
        above[0] = root;
        let mut at = part.start as usize;
        let mut token = part.first_token as usize;
        // Large subtrees that were opened, and the words of those that were not.
        let (mut opened, mut skipped) = (0, 0);
        // SAFETY: `CompactWalk::build` keeps depths below `longest`, whole headers
        // after BIG edges, and `token` at or below the part's `end_token`, which
        // was checked above. Only the numbers of frontiers whose rows were
        // written are stepped from (a LEAF edge has no edges below it, and only
        // those get ALIVE), and the rows never move.
        unsafe {
            while at < words.len() {
                let word = *words.get_unchecked(at);
                at += 1;
                let depth = compact_walk::depth(word);
                let from = *above.get_unchecked(depth);
                let class = SHAPES && word & CLASS != 0;
                let mut cell = if class {
                    self.class_cell(from, word)
                } else {
                    *cells.add(usize::from(from) << 8 | (word & 0xff) as usize)
                };
                if class && cell == UNKNOWN {
                    return false;
                }
                if cell >= ALIVE {
                    if word & LEAF == 0 {
                        cell = self.miss(from, word as u8);
                    } else if cell == UNKNOWN {
                        cell = self.leaf_miss(from, word as u8);
                    }
                    if cell == UNKNOWN {
                        return false;
                    }
                }
                *above.get_unchecked_mut(depth + 1) = cell;
                // Overwritten by the next edge unless this one ends a token.
                *verdicts.add(token) = u8::from(cell != DEAD);
                token += usize::from(word & TOKEN != 0);
                if word & BIG == 0 {
                    continue;
                }
                let len = *words.get_unchecked(at) as usize;
                let below = *words.get_unchecked(at + 1) as usize;
                let needs = u64::from(*words.get_unchecked(at + 2))
                    | u64::from(*words.get_unchecked(at + 3)) << 32;
                at += HEADER;
                if cell != DEAD {
                    let (slack, _) = *self.memory.settled.get_unchecked(usize::from(cell));
                    if needs_depth(needs) <= slack {
                        cell = self.settle(cell);
                        if cell == UNKNOWN {
                            return false;
                        }
                        *above.get_unchecked_mut(depth + 1) = cell;
                    }
                    let proof = *self.memory.proofs.get_unchecked(usize::from(cell));
                    let survives = proof.covers(needs)
                        || proof.may_cover(needs) && self.prove(cell, needs, len)
                        || proof.may_close(needs) && self.prove_closed(cell, needs, len);
                    if !survives {
                        opened += 1;
                        let walked = at - part.start as usize - skipped - opened * HEADER;
                        if !SHAPES
                            && walked >= LONG_WALK
                            && let Some(shapes) = self.shapes.take()
                        {
                            match self.run_by_shape(shapes, walk, part, root) {
                                None => return false,
                                Some(true) => return true,
                                Some(false) => {}
                            }
                        }
                        continue;
                    }
                }
                if below >= MIN_SPAN_TOKENS {
                    self.span(token, below, cell != DEAD);
                } else {
                    verdicts.add(token).write_bytes(u8::from(cell != DEAD), below);
                }
                at += len;
                skipped += HEADER + len;
                token += below;
            }
        }
        true
    }

    #[inline(never)]
    fn span(&mut self, token: usize, tokens: usize, allowed: bool) {
        let (start, end) = (token as u32, (token + tokens) as u32);
        if let Some(last) = self.memory.spans.last_mut()
            && last.end == start
            && last.allowed == allowed
        {
            last.end = end;
            return;
        }
        self.memory.spans.push(Span { start, end, allowed });
    }

    /// Give each token of the spans a verdict.
    fn spread_spans(&mut self) {
        let Memory { spans, verdicts, .. } = &mut *self.memory;
        for Span { start, end, allowed } in spans.drain(..) {
            verdicts[start as usize..end as usize].fill(u8::from(allowed));
        }
    }

    /// Walk the shapes in place of the only part of `walk`, and then the tokens with
    /// an [odd](`Self::odd`) first byte one by one. `false` when shapes are no use
    /// here: then the walk over the tokens can go on, with all it had found so far.
    /// `None` when the whole walk has to be given up.
    #[cold]
    #[inline(never)]
    fn run_by_shape(
        &mut self, shapes: &Shapes, walk: &CompactWalk, part: &CompactPart, root: u16,
    ) -> Option<bool> {
        // Where keys or fixed strings begin, too many first letters differ. Better
        // to know that before the walk. It costs nothing: the walk over the tokens
        // has to ask the same bytes.
        for &class in &shapes.first_classes {
            if self.class_cell(root, class) == UNKNOWN {
                return self.mixed.then_some(false);
            }
        }
        // The verdicts and spans of the tokens are put aside, not moved in memory.
        let spans = std::mem::take(&mut self.memory.spans);
        std::mem::swap(&mut self.memory.verdicts, &mut self.memory.shape_verdicts);
        if self.memory.verdicts.len() <= shapes.walk.tokens {
            self.memory.verdicts.resize(shapes.walk.tokens + 1, 0);
        }
        let complete = shapes.walk.parts.iter().all(|part| self.run::<true>(&shapes.walk, part, root));
        self.spread_spans();
        std::mem::swap(&mut self.memory.verdicts, &mut self.memory.shape_verdicts);
        if !complete {
            self.memory.spans = spans;
            return self.mixed.then_some(false);
        }
        for (byte, tokens) in walk.by_first_byte(*part) {
            if self.odd[usize::from(byte / 64)] >> (byte % 64) & 1 != 0 {
                if !self.run::<false>(walk, &tokens, root) {
                    return None;
                }
                self.spread_spans();
                self.memory.odd.push((tokens.first_token, tokens.end_token));
            }
        }
        self.memory.by_shape = true;
        Some(true)
    }

    /// The branches the state starts from, in order. `None` when they cannot be
    /// expressed.
    fn roots(&mut self, state: &ConstraintState) -> Option<Vec<u32>> {
        let mut roots = Vec::new();
        // Many lexer states can share one graph of stacks, and graphs their parts.
        let mut parsers = FxHashMap::<usize, SmallVec<[(Set, u32); 2]>>::default();
        let mut known = FxHashMap::default();
        for (&raw, stacks) in &state.state {
            if stacks.is_empty() {
                continue;
            }
            if stacks.max_depth() > MAX_STACK_DEPTH {
                return None;
            }
            let lexer = self.scanner.committed_state(raw);
            let parsers = parsers.entry(stacks.ptr_key()).or_insert_with(|| {
                let mut path = SmallVec::<[u32; 64]>::new();
                let mut parsers = SmallVec::new();
                if let Some(guards) = stacks.single_path_top_first_and_acc(&mut path) {
                    let parser = self.memory.stacks.one(&path);
                    self.root_guards(parser, &guards, &mut parsers);
                } else {
                    for (guards, parser) in self.memory.stacks.import(stacks, &mut known) {
                        self.root_guards(parser, &guards, &mut parsers);
                    }
                }
                parsers
            });
            let state = self.scanner.state(lexer);
            for &(parser, guard) in parsers.iter() {
                let root = self.branch(parser, lexer, guard);
                if lexer == RESET || self.wants(parser, &state) {
                    roots.push(root);
                }
            }
        }
        roots.sort_unstable();
        roots.dedup();
        self.sound().then_some(roots)
    }

    /// `parser` with the guard of each reading: a token needs only one of them.
    fn root_guards(
        &mut self, parser: Set, guards: &TerminalsDisallowed, parsers: &mut SmallVec<[(Set, u32); 2]>,
    ) {
        for guards in guards.alternatives() {
            parsers.push((parser, self.root_guard(guards)));
        }
    }

    fn root_guard(&mut self, guards: &TerminalsDisallowed) -> u32 {
        let mut pending = scanner::Pending::new();
        for (&raw, terminals) in guards.iter() {
            let lexer = self.scanner.committed_state(raw);
            for &terminal in terminals.iter() {
                if self.scanner.state(lexer).goes_on(terminal, self.ignored) {
                    pending.push((lexer, terminal));
                }
            }
        }
        self.scanner.guard_of(pending)
    }
}

/// Deeper stacks go to the general walk: sets of stacks are merged recursively.
const MAX_STACK_DEPTH: u32 = 4096;

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_flag("GLRMASK_DISABLE_DYNAMIC_ENGINE", false))
}

fn profiled() -> bool {
    static PROFILED: OnceLock<bool> = OnceLock::new();
    *PROFILED.get_or_init(|| env_flag("GLRMASK_PROFILE_DYNAMIC_ENGINE", false))
}

/// Write the whole mask of `state`. `false` when the general walk has to do it,
/// with `buf` left as it was.
pub(super) fn try_fill(
    state: &ConstraintState, vocab: &DynamicMaskVocab, deadline: Option<Instant>, buf: &mut [u32],
) -> Result<bool, String> {
    let started = profiled().then(glrmask_invariant::Instant::now);
    let constraint: &Constraint = &state.constraint;
    let trie = vocab.trie.as_ref();
    let ready = constraint.dynamic_engine_plan().and_then(|plan| {
        let table = plan.table(constraint, vocab)?;
        let walk = trie.compact_walk().ok_or("vocabulary without a compact walk")?;
        Ok((plan, table, walk))
    });
    let (plan, table, walk) = match ready {
        Ok(ready) => ready,
        Err(why) => {
            if started.is_some() {
                eprintln!(
                    "[glrmask/profile][dynamic_engine] generation={} declined: {why}",
                    state.generation(),
                );
            }
            return Ok(false);
        }
    };
    let mut memory = MEMORY.take().unwrap_or_else(Memory::new);
    memory.clear();
    memory.stacks.clear(table, MAX_SETS);
    let scanner_memory = std::mem::replace(&mut memory.scanner, scanner::Memory::new());
    let mut walker = Walk {
        table,
        ignored: constraint.ignore_terminal.unwrap_or(NONE),
        scanner: Scanner::new(constraint, vocab, plan, scanner_memory),
        memory: &mut memory,
        deadline,
        late: false,
        shapes: None,
        odd: [0; 4],
        mixed: false,
        counts: Counts::default(),
    };
    // The token ends walked, as runs with a gap before each.
    let mut walked = SmallVec::<[(u32, u32); 8]>::new();
    let roots = walker.roots(state);
    let prepared = started.map(|started| started.elapsed());
    let sorted = roots.as_ref().and_then(|roots| walker.sorted(vocab, roots));
    let (trie, walk) = sorted.map_or((trie, walk), |sorted| (sorted.trie, sorted.walk));
    walker.shapes = if sorted.is_none() { trie.shapes() } else { None };
    #[cfg(test)]
    if !BY_SHAPE.get() {
        walker.shapes = None;
    }
    if walker.memory.verdicts.len() <= walk.tokens {
        walker.memory.verdicts.resize(walk.tokens + 1, 0);
    }
    let complete = roots.as_ref().is_some_and(|roots| {
        walker.memory.lists.extend_from_slice(roots);
        let root = if roots.is_empty() { DEAD } else { walker.number(0, roots.len() as u32) };
        let mut run = |part: &CompactPart| {
            match walked.last_mut() {
                Some((_, end)) if *end == part.first_token => *end = part.end_token,
                _ => walked.push((part.first_token, part.end_token)),
            }
            walker.run::<false>(walk, part, root)
        };
        match sorted {
            _ if root == DEAD => true,
            None => walk.parts.iter().all(run),
            Some(sorted) => sorted.other_parts().all(&mut run),
        }
    });
    let Walk { scanner, late, counts, mixed, .. } = walker;
    memory.scanner = scanner.into_memory();
    let walked_at = started.map(|started| started.elapsed());
    if complete {
        let allowed = sorted.map(|sorted| sorted.allowed);
        match trie.shapes().filter(|_| memory.by_shape) {
            Some(shapes) => write_mask_by_shape(vocab, trie, shapes, &memory, buf),
            None => write_mask(vocab, trie, walk, &memory, &walked, allowed, buf),
        }
    }
    if let (Some(started), Some(prepared), Some(walked_at)) = (started, prepared, walked_at) {
        let us = |time: Duration| time.as_secs_f64() * 1e6;
        eprintln!(
            "[glrmask/profile][dynamic_engine] generation={} us={:.1} roots_us={:.1} walk_us={:.1} complete={complete} roots={} tokens={} text={} shapes={} mixed={mixed} frontiers={} misses={} leaf_misses={} steps={} branches={} proofs={} closed={} vain={} parsers={} spans={}",
            state.generation(),
            us(started.elapsed()),
            us(prepared),
            us(walked_at - prepared),
            roots.map_or(0, |roots| roots.len()),
            walked.iter().map(|(first, end)| end - first).sum::<u32>(),
            sorted.is_some(),
            memory.by_shape,
            memory.frontiers.len() - 1,
            counts.misses,
            counts.leaf_misses,
            counts.steps,
            memory.branches.len(),
            counts.proofs,
            counts.closed,
            counts.vain,
            memory.stacks.len(),
            memory.spans.len(),
        );
    }
    MEMORY.set(Some(memory));
    if late {
        return Err("glrmask_dynamic mask generation timed out".to_owned());
    }
    Ok(complete)
}

/// Call `f` with the index of every byte of `verdicts` that equals `wanted`.
#[inline(always)]
fn each_verdict(verdicts: &[u8], wanted: bool, mut f: impl FnMut(usize)) {
    const ONES: u64 = u64::from_ne_bytes([1; 8]);
    let flip = if wanted { 0 } else { ONES };
    let (chunks, rest) = verdicts.as_chunks::<8>();
    for (index, chunk) in chunks.iter().enumerate() {
        let mut found = u64::from_le_bytes(*chunk) ^ flip;
        while found != 0 {
            f(index * 8 + found.trailing_zeros() as usize / 8);
            found &= found - 1;
        }
    }
    for (index, &verdict) in rest.iter().enumerate() {
        if (verdict != 0) == wanted {
            f(chunks.len() * 8 + index);
        }
    }
}

/// Begin a mask with these words.
fn begin_mask(words: &[u32], buf: &mut [u32]) {
    let len = buf.len().min(words.len());
    buf[..len].copy_from_slice(&words[..len]);
    buf[len..].fill(0);
}

/// Turn the verdicts of the shapes into mask bits, and those of the tokens beside
/// them.
fn write_mask_by_shape(
    vocab: &DynamicMaskVocab, trie: &DynamicMaskTrie, shapes: &Shapes, memory: &Memory,
    buf: &mut [u32],
) {
    let markers = vocab.full_walk_token_markers_for(trie);
    let verdicts = &memory.shape_verdicts[..shapes.walk.tokens];
    let mut allowed = 0;
    each_verdict(verdicts, true, |shape| allowed += shapes.tokens(shape).len());
    let additions = allowed * 2 <= markers.len();
    begin_mask(if additions { &[] } else { vocab.all_original_token_words() }, buf);
    let mut write = |token: u32, allowed: bool| {
        if allowed {
            mark_dynamic_token_marker(vocab, markers[token as usize], buf);
        } else {
            clear_dynamic_token_marker(vocab, markers[token as usize], buf);
        }
    };
    each_verdict(verdicts, additions, |shape| {
        shapes.tokens(shape).iter().for_each(|&token| write(token, additions));
    });
    for &(first, end) in &memory.odd {
        (first..end).for_each(|token| write(token, memory.verdicts[token as usize] != 0));
    }
}

/// Turn the verdicts into mask bits, writing whichever side has fewer tokens, or
/// adding to those `known` to be allowed.
fn write_mask(
    vocab: &DynamicMaskVocab, trie: &DynamicMaskTrie, walk: &CompactWalk, memory: &Memory,
    walked: &[(u32, u32)], known: Option<&[u32]>, buf: &mut [u32],
) {
    let markers = vocab.full_walk_token_markers_for(trie);
    // Runs of token ends with their own verdicts, between the spans.
    let mut loose = SmallVec::<[(usize, usize); 32]>::new();
    let mut spans = memory.spans.iter().peekable();
    let mut allowed = 0usize;
    for &(first, end) in walked {
        let mut at = first;
        while let Some(span) = spans.next_if(|span| span.end <= end) {
            loose.push((at as usize, span.start as usize));
            allowed += if span.allowed { (span.end - span.start) as usize } else { 0 };
            at = span.end;
        }
        loose.push((at as usize, end as usize));
    }
    for &(start, end) in loose.iter().filter(|_| known.is_none()) {
        allowed += memory.verdicts[start..end]
            .chunks(255)
            .map(|chunk| usize::from(chunk.iter().sum::<u8>()))
            .sum::<usize>();
    }

    let additions = known.is_some() || allowed * 2 <= walk.tokens;
    let words = if additions { known } else { Some(vocab.all_original_token_words()) };
    begin_mask(words.unwrap_or_default(), buf);
    let mut write = |token: usize| {
        if additions {
            mark_dynamic_token_marker(vocab, markers[token], buf);
        } else {
            clear_dynamic_token_marker(vocab, markers[token], buf);
        }
    };
    for span in memory.spans.iter().filter(|span| span.allowed == additions) {
        (span.start as usize..span.end as usize).for_each(&mut write);
    }
    for &(start, end) in &loose {
        each_verdict(&memory.verdicts[start..end], additions, |index| write(start + index));
    }
    if !additions {
        let mut at = 0;
        for &(first, end) in walked {
            (at..first as usize).for_each(&mut write);
            at = end as usize;
        }
        (at..walk.tokens).for_each(&mut write);
    }
}
