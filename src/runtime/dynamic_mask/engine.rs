//! The dynamic mask: one walk over the vocabulary, straight from the state's
//! lexer states and parser stacks.
//!
//! A branch is one way to read the bytes so far: a set of parser stacks and a
//! scan (a lexer state with its pending guards). A frontier is the set of all
//! branches alive after some bytes. Many tokens lead to the same few frontiers,
//! so each distinct one is numbered and gets a row of 256 cells, one per next
//! byte. A byte already seen at a frontier costs one load.
//!
//! Everything is found when it is first needed, and forgotten when the mask is
//! done:
//!
//! - [`Stacks`] keeps each set of stacks once, so equal parsers are equal
//!   numbers however they were reached.
//! - [`Scanner`] knows which bytes a scan does not tell apart.
//! - A branch is stepped once per class of such bytes, and a cell is filled for
//!   every byte that all branches of its frontier treat alike.
//! - An edge without edges below it only asks whether anything survives, so it
//!   never makes a frontier.
//! - A subtree is skipped whole when nothing survives above it, or when one
//!   branch provably survives every byte in it ([`Walk::prove`]).
//! - A lexer state that counts characters goes without its count in every
//!   subtree too short to reach a limit ([`Walk::settle`]).

mod scanner;
mod stacks;
mod table;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::mem::MaybeUninit;

use super::*;
use crate::compiler::glr::table::GLRTable;
use crate::runtime::compact_walk::{
    ASCII_GROUPS, BIG, CompactPart, CompactWalk, HEADER, HEIGHT, LEAF, MULTIBYTE, NEEDS, PHASE,
    TOKEN, needs_depth,
};
pub(crate) use scanner::Plan;
use scanner::{Bytes, NO_LIMIT, NONE, PASSED, RESET, Scanner, State, Terminals, has};
use stacks::{NOTHING, Set, Stacks};
use table::{Table, list_key, pair};

/// The frontier without branches. Its row is all zero.
const DEAD: u16 = 0;
/// Something survives, but which branches is not known yet.
const ALIVE: u16 = u16::MAX - 1;
const UNKNOWN: u16 = u16::MAX;
/// With more frontiers than this the general walk takes over.
const MAX_FRONTIERS: usize = 16_384;
/// Skipped runs of at least this many tokens are kept as spans instead of
/// being written out token by token.
const MIN_SPAN_TOKENS: usize = 64;
/// A frontier is worth a proof once this many edges were met below it.
const PROOF_EDGES: u32 = 48;

type Row = [u16; 256];

/// The step of a branch nothing survives.
const NO_BRANCH: u32 = 0;
const STEP_ALIVE: u32 = u32::MAX - 1;
const STEP_UNKNOWN: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Branch {
    parser: Set,
    scan: u32,
    /// The scan's byte map, `NONE` until the branch is stepped.
    map: u32,
    /// The first of its steps, one per class of the map.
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
    /// Any string of up to `depth` bytes made of these groups.
    survives: u64,
    /// One byte of these groups, by at least one branch.
    possible: u64,
    seen: u32,
    depth: u8,
    /// No branch survives every string of this many bytes, of any groups.
    limit: u8,
}

impl Proof {
    const NEW: Self =
        Self { survives: 0, possible: u64::MAX, seen: 0, depth: 0, limit: u8::MAX };

    #[inline(always)]
    fn covers(&self, needs: u64) -> bool {
        (needs & NEEDS & !self.survives == 0) & (needs_depth(needs) <= self.depth)
    }

    /// Whether it is worth looking for a proof.
    #[inline(always)]
    fn may_cover(&self, needs: u64) -> bool {
        (needs & NEEDS & !self.possible == 0) & (needs_depth(needs) < self.limit)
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
    branch_ids: Table,
    /// A number of `found` for each class of each stepped branch.
    steps: Vec<u32>,
    /// What steps lead to. The first is the empty list.
    found: Vec<List>,
    lists: Vec<u32>,
    frontiers: Vec<(u32, u32)>,
    frontier_ids: Table,
    /// How high a subtree each frontier can go without counts in, and the
    /// frontier it is then. Kept only when the lexer counts.
    settled: Vec<(u8, u16)>,
    proofs: Vec<Proof>,
    /// `MAX_FRONTIERS` rows. A row is written when its frontier is numbered.
    cells: Box<[MaybeUninit<Row>]>,
    /// One per token end, in walk order.
    verdicts: Vec<u8>,
    spans: Vec<Span>,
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
            branch_ids: Table::new(),
            steps: Vec::new(),
            found: Vec::new(),
            lists: Vec::new(),
            frontiers: Vec::new(),
            frontier_ids: Table::new(),
            settled: Vec::new(),
            proofs: Vec::new(),
            cells,
            verdicts: Vec::new(),
            spans: Vec::new(),
            reached: Vec::new(),
            merged: Vec::new(),
        })
    }

    fn clear(&mut self) {
        self.branches.clear();
        self.branch_ids.clear();
        self.steps.clear();
        self.found.clear();
        self.lists.clear();
        self.frontiers.clear();
        self.frontier_ids.clear();
        self.settled.clear();
        self.proofs.clear();
        self.spans.clear();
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
}

struct Walk<'a> {
    table: &'a GLRTable,
    scanner: Scanner<'a>,
    memory: &'a mut Memory,
    deadline: Option<Instant>,
    late: bool,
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

    /// Whether the parser takes `terminal` next.
    #[inline]
    fn admits(&mut self, parser: Set, terminal: u32) -> bool {
        let stacks = &mut self.memory.stacks;
        has(stacks.may(self.table, parser), terminal)
            && (has(stacks.surely(self.table, parser), terminal)
                || has(stacks.takes(self.table, parser), terminal))
    }

    /// Whether the parser takes any terminal that can still end after `state`.
    #[inline]
    fn wants(&mut self, parser: Set, state: &State<'_>) -> bool {
        if state.ignored_ahead {
            return true;
        }
        match state.ahead {
            Terminals::None => false,
            Terminals::One(terminal) => self.admits(parser, terminal),
            Terminals::Several(words) => self.admits_any(parser, words),
        }
    }

    fn admits_any(&mut self, parser: Set, words: &[u64]) -> bool {
        let meets = |row: &[u64]| words.iter().zip(row).any(|(word, row)| word & row != 0);
        let stacks = &mut self.memory.stacks;
        meets(stacks.surely(self.table, parser))
            || meets(stacks.may(self.table, parser)) && meets(stacks.takes(self.table, parser))
    }

    /// The number of a branch.
    fn branch(&mut self, parser: Set, lexer: u32, guard: u32) -> u32 {
        let scan = self.scanner.scan(lexer, guard);
        let key = pair(parser, scan);
        if let Some(branch) = self.memory.branch_ids.get(key) {
            return branch;
        }
        self.memory.stacks.prepare(self.table, parser);
        self.memory.branches.push(Branch { parser, scan, map: NONE, steps: 0 });
        let branch = self.memory.branches.len() as u32 - 1;
        self.memory.branch_ids.insert(key, branch);
        branch
    }

    /// Everything that follows when a branch's lexer arrives in `lexer`: the
    /// terminals that end there, and going on. `guard` is what is pending.
    fn arrive(&mut self, parser: Set, lexer: u32, guard: u32, reached: &mut Vec<u32>) {
        let state = self.scanner.states[lexer as usize];
        if state.ends_ignored {
            reached.push(self.branch(parser, RESET, guard));
        }
        match state.ended {
            Terminals::None => {}
            Terminals::One(terminal) => self.end(parser, lexer, &state, terminal, guard, reached),
            Terminals::Several(words) => {
                for (index, word) in words.iter().enumerate() {
                    let may = self.memory.stacks.may(self.table, parser);
                    let mut rest = word & may.get(index).unwrap_or(&0);
                    while rest != 0 {
                        let terminal = index as u32 * 64 + rest.trailing_zeros();
                        rest &= rest - 1;
                        if terminal != self.scanner.ignored {
                            self.end(parser, lexer, &state, terminal, guard, reached);
                        }
                    }
                }
            }
        }
        if lexer == RESET || self.wants(parser, &state) {
            reached.push(self.branch(parser, lexer, guard));
        }
    }

    /// `terminal` ends in `lexer`: the parser takes it and a new one starts.
    fn end(
        &mut self, parser: Set, lexer: u32, state: &State<'_>, terminal: u32, guard: u32,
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
            self.scanner.guard_with(guard, lexer, terminal)
        } else {
            guard
        };
        reached.push(self.branch(after, RESET, guard));
    }

    /// Whether anything follows when a branch's lexer arrives in `lexer`.
    fn lands(&mut self, parser: Set, lexer: u32) -> bool {
        let state = self.scanner.states[lexer as usize];
        if lexer == RESET || state.ends_ignored || self.wants(parser, &state) {
            return true;
        }
        match state.ended {
            Terminals::None => false,
            Terminals::One(terminal) => self.admits(parser, terminal),
            Terminals::Several(words) => self.admits_any(parser, words),
        }
    }

    /// The first of a branch's steps and the first of its classes.
    #[inline(always)]
    fn step_at(&mut self, branch: u32, byte: u8) -> (usize, usize) {
        let mut known = self.memory.branches[branch as usize];
        if known.map == NONE {
            known = self.open(branch);
        }
        let map = &self.scanner.memory.maps[known.map as usize];
        let class = usize::from(map.class[usize::from(byte)]);
        (known.steps as usize + class, map.first as usize + class)
    }

    #[inline(never)]
    fn open(&mut self, branch: u32) -> Branch {
        let mut known = self.memory.branches[branch as usize];
        known.map = self.scanner.scan_map(known.scan);
        known.steps = self.memory.steps.len() as u32;
        let classes = self.scanner.memory.maps[known.map as usize].classes as usize;
        self.memory.steps.resize(known.steps as usize + classes, STEP_UNKNOWN);
        self.memory.steps[known.steps as usize] = NO_BRANCH;
        self.memory.branches[branch as usize] = known;
        known
    }

    /// Call `f` with every lexer state that a class of a branch leads to and
    /// that has something to do with what the parser takes, until it is true.
    #[inline(always)]
    fn any_arrival(
        &mut self, parser: Set, lexer: u32, to: u32, mut f: impl FnMut(&mut Self, u32) -> bool,
    ) -> bool {
        if to == NONE {
            return false;
        }
        if lexer != RESET {
            let state = self.scanner.state(to);
            return f(self, state);
        }
        let plan = self.scanner.plan;
        let (start, end) = plan.starts[to as usize];
        for start in &plan.targets[start as usize..end as usize] {
            if start.only != NONE
                && start.only != self.scanner.ignored
                && !has(self.memory.stacks.may(self.table, parser), start.only)
            {
                continue;
            }
            let state = self.scanner.state(start.raw);
            if f(self, state) {
                return true;
            }
        }
        false
    }

    /// Work out what a class of a branch leads to.
    #[inline(never)]
    fn step(&mut self, branch: u32, class: usize) -> u32 {
        self.counts.steps += 1;
        let Branch { parser, scan, .. } = self.memory.branches[branch as usize];
        let (lexer, _) = self.scanner.scan_parts(scan);
        let scanner::Class { to, guard, .. } = self.scanner.memory.classes[class];
        let mut reached = std::mem::take(&mut self.memory.reached);
        reached.clear();
        self.any_arrival(parser, lexer, to, |walk, state| {
            walk.arrive(parser, state, guard, &mut reached);
            false
        });
        let step = if reached.is_empty() {
            NO_BRANCH
        } else {
            reached.sort_unstable();
            reached.dedup();
            let start = self.memory.lists.len() as u32;
            self.memory.lists.extend_from_slice(&reached);
            let end = self.memory.lists.len() as u32;
            self.memory.found.push(List { start, end, frontier: UNKNOWN });
            self.memory.found.len() as u32 - 1
        };
        self.memory.reached = reached;
        step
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
        memory.proofs.push(Proof::NEW);
        memory.frontier_ids.insert(key, frontier as u32);
        if self.scanner.plan.counts() {
            let slack = memory.lists[start as usize..end as usize]
                .iter()
                .map(|&branch| {
                    let scan = memory.branches[branch as usize].scan;
                    self.scanner.states[self.scanner.scan_parts(scan).0 as usize].slack
                })
                .min()
                .unwrap_or(NO_LIMIT);
            memory.settled.push((if slack == NO_LIMIT { 0 } else { slack }, UNKNOWN));
        }
        frontier as u16
    }

    /// The number of the frontier of these branches, in any order.
    fn gather(&mut self, branches: &mut Vec<u32>) -> u16 {
        branches.sort_unstable();
        branches.dedup();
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

    /// The frontier as it is where no count can reach a limit.
    #[inline]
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
            let Branch { parser, scan, .. } = self.memory.branches[branch as usize];
            let (lexer, guard) = self.scanner.scan_parts(scan);
            let lexer = self.scanner.without_count(lexer);
            merged.push(self.branch(parser, lexer, guard));
        }
        let settled = self.gather(&mut merged);
        self.memory.merged = merged;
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
            let (slot, class) = self.step_at(branch, byte);
            let mut step = self.memory.steps[slot];
            if step >= STEP_ALIVE {
                step = self.step(branch, class);
                self.memory.steps[slot] = step;
            }
            for (alike, bytes) in alike.iter_mut().zip(self.scanner.memory.classes[class].bytes) {
                *alike &= bytes;
            }
            if step == NO_BRANCH {
                continue;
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
            let (slot, class) = self.step_at(branch, byte);
            if self.memory.steps[slot] == STEP_UNKNOWN {
                let Branch { parser, scan, .. } = self.memory.branches[branch as usize];
                let (lexer, _) = self.scanner.scan_parts(scan);
                let to = self.scanner.memory.classes[class].to;
                let lands = self.any_arrival(parser, lexer, to, |walk, state| {
                    walk.lands(parser, state)
                });
                self.memory.steps[slot] = if lands { STEP_ALIVE } else { NO_BRANCH };
            }
            let bytes = self.scanner.memory.classes[class].bytes;
            if self.memory.steps[slot] == NO_BRANCH {
                for (alike, bytes) in alike.iter_mut().zip(bytes) {
                    *alike &= bytes;
                }
                continue;
            }
            if !self.sound() {
                return UNKNOWN;
            }
            // This branch alone keeps all its class alive.
            let row = self.row(from);
            for (index, &word) in bytes.iter().enumerate() {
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
        if proof.seen < PROOF_EDGES {
            proof.seen = proof.seen.saturating_add(edges as u32);
            if proof.seen >= PROOF_EDGES {
                proof.possible = 0;
                for at in start..end {
                    if let Some((_, lexer)) = self.lone(self.memory.lists[at as usize]) {
                        proof.possible |= self.scanner.level(lexer).groups
                            | 1 << MULTIBYTE
                            | (NEEDS & u64::MAX << PHASE);
                    }
                }
            }
            self.memory.proofs[usize::from(frontier)] = proof;
            if proof.seen < PROOF_EDGES || !proof.may_cover(needs) {
                return false;
            }
        }
        self.counts.proofs += 1;
        let phase = ((needs & NEEDS) >> PHASE).trailing_zeros() as u8;
        let mut limit = 0;
        for at in start..end {
            let Some((parser, lexer)) = self.lone(self.memory.lists[at as usize]) else {
                continue;
            };
            let Some(mut lexer) = self.scanner.finish_character(lexer, phase) else {
                limit = u8::MAX;
                continue;
            };
            let mut survives = GROUPS | 1 << (PHASE + u32::from(phase));
            if needs >> MULTIBYTE & 1 != 0 {
                survives |= 1 << MULTIBYTE;
            }
            let mut depth = 0u8;
            let mut ends;
            let survived = loop {
                let level = self.scanner.level(lexer);
                ends = level.groups == 0;
                survives &= level.groups | !GROUPS;
                if needs & GROUPS & !survives != 0
                    || needs >> MULTIBYTE & 1 != 0 && !self.scanner.level_takes_multibyte(lexer)
                {
                    break false;
                }
                if level.next == lexer {
                    depth = u8::MAX;
                    break true;
                }
                lexer = level.next;
                depth += 1;
                if depth >= needs_depth(needs) {
                    break true;
                }
            };
            let state = self.scanner.states[lexer as usize];
            if survived && self.wants(parser, &state) {
                let proof = &mut self.memory.proofs[usize::from(frontier)];
                proof.survives = survives;
                proof.depth = depth;
                return true;
            }
            // The levels are the same for all needs from between two characters.
            limit = limit.max(match (phase, survived, ends) {
                (0, true, _) => depth,
                (0, false, true) => depth + 1,
                _ => u8::MAX,
            });
        }
        if limit != u8::MAX {
            self.memory.proofs[usize::from(frontier)].limit = limit;
        }
        false
    }

    /// The parser and lexer state of a branch in the middle of a terminal with
    /// no guard pending.
    #[inline]
    fn lone(&self, branch: u32) -> Option<(Set, u32)> {
        let Branch { parser, scan, .. } = self.memory.branches[branch as usize];
        let (lexer, guard) = self.scanner.scan_parts(scan);
        (guard == PASSED && lexer != RESET).then_some((parser, lexer))
    }

    /// Walk the edges of one part from the frontier `root`. `false` when the
    /// walk has to be given up. `COUNTS` says whether the lexer counts.
    fn run<const COUNTS: bool>(
        &mut self, walk: &CompactWalk, part: &CompactPart, root: u16,
    ) -> bool {
        let words = &walk.words[..part.end as usize];
        assert!(self.memory.verdicts.len() > part.end_token as usize);
        let verdicts = self.memory.verdicts.as_mut_ptr();
        let cells = self.memory.cells.as_mut_ptr().cast::<u16>();
        // The frontier above each depth of the current path.
        let mut above = [DEAD; 256];
        above[0] = root;
        let mut at = part.start as usize;
        let mut token = part.first_token as usize;
        // SAFETY: `CompactWalk::build` keeps depths below 255, whole headers
        // after BIG edges, and `token` at or below the part's `end_token`, which
        // was checked above. Only the numbers of frontiers whose rows were
        // written are stepped from (a LEAF edge has no edges below it, and only
        // those get ALIVE), and the rows never move.
        unsafe {
            while at < words.len() {
                let word = *words.get_unchecked(at);
                at += 1;
                let depth = (word >> 8 & 0xff) as usize;
                let from = *above.get_unchecked(depth);
                let mut cell = *cells.add(usize::from(from) << 8 | (word & 0xff) as usize);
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
                if COUNTS && word & LEAF == 0 {
                    let (slack, _) = *self.memory.settled.get_unchecked(usize::from(cell));
                    if word >> HEIGHT <= u32::from(slack) {
                        cell = self.settle(cell);
                        if cell == UNKNOWN || !self.sound() {
                            return false;
                        }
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
                    let proof = *self.memory.proofs.get_unchecked(usize::from(cell));
                    let survives =
                        proof.covers(needs) || proof.may_cover(needs) && self.prove(cell, needs, len);
                    if !survives {
                        continue;
                    }
                }
                if below >= MIN_SPAN_TOKENS {
                    self.span(token, below, cell != DEAD);
                } else {
                    verdicts.add(token).write_bytes(u8::from(cell != DEAD), below);
                }
                at += len;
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
                if let Some(guards) = stacks.single_path_top_first_and_acc(&mut path) {
                    return smallvec::smallvec![(self.memory.stacks.one(&path), self.root_guard(&guards))];
                }
                let parts = stacks.partition_by_accumulator().into_iter();
                parts
                    .map(|(stacks, guards)| {
                        let parser = self.memory.stacks.import(&stacks, &mut known);
                        (parser, self.root_guard(&guards))
                    })
                    .collect()
            });
            roots.extend(parsers.iter().map(|&(parser, guard)| self.branch(parser, lexer, guard)));
        }
        roots.sort_unstable();
        roots.dedup();
        self.sound().then_some(roots)
    }

    fn root_guard(&mut self, guards: &TerminalsDisallowed) -> u32 {
        let mut guard = PASSED;
        for (&raw, terminals) in guards.iter() {
            let lexer = self.scanner.committed_state(raw);
            for &terminal in terminals.iter() {
                if self.scanner.states[lexer as usize].ahead.contains(terminal) {
                    guard = self.scanner.guard_with(guard, lexer, terminal);
                }
            }
        }
        guard
    }
}

/// Deeper stacks go to the general walk: sets of stacks are merged recursively.
const MAX_STACK_DEPTH: u32 = 4096;

pub(super) fn enabled() -> bool {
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
        trie.compact_walk().map(|walk| (plan, walk)).ok_or("vocabulary without a compact walk")
    });
    let (plan, walk) = match ready {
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
    memory.stacks.clear(&constraint.table);
    if memory.verdicts.len() <= walk.tokens {
        memory.verdicts.resize(walk.tokens + 1, 0);
    }
    let scanner_memory = std::mem::replace(&mut memory.scanner, scanner::Memory::new());
    let mut walker = Walk {
        table: &constraint.table,
        scanner: Scanner::new(constraint, vocab, plan, scanner_memory),
        memory: &mut memory,
        deadline,
        late: false,
        counts: Counts::default(),
    };
    // The token ends walked, as runs with a gap before each.
    let mut walked = SmallVec::<[(u32, u32); 8]>::new();
    let roots = walker.roots(state);
    let prepared = started.map(|started| started.elapsed());
    let complete = roots.as_ref().is_some_and(|roots| {
        walker.memory.lists.extend_from_slice(roots);
        let root = if roots.is_empty() { DEAD } else { walker.number(0, roots.len() as u32) };
        root == DEAD
            || walk.parts.iter().all(|part| {
                match walked.last_mut() {
                    Some((_, end)) if *end == part.first_token => *end = part.end_token,
                    _ => walked.push((part.first_token, part.end_token)),
                }
                if plan.counts() {
                    walker.run::<true>(walk, part, root)
                } else {
                    walker.run::<false>(walk, part, root)
                }
            })
    });
    let Walk { scanner, late, counts, .. } = walker;
    let (states, maps) = (scanner.states.len(), scanner.memory.maps.len());
    memory.scanner = scanner.into_memory();
    let walked_at = started.map(|started| started.elapsed());
    if complete {
        write_mask(vocab, trie, walk, &memory, &walked, buf);
    }
    if let (Some(started), Some(prepared), Some(walked_at)) = (started, prepared, walked_at) {
        let us = |time: Duration| time.as_secs_f64() * 1e6;
        eprintln!(
            "[glrmask/profile][dynamic_engine] generation={} us={:.1} roots_us={:.1} walk_us={:.1} complete={complete} roots={} tokens={} frontiers={} misses={} leaf_misses={} steps={} branches={} proofs={} parsers={} lexer_states={states} maps={maps} spans={}",
            state.generation(),
            us(started.elapsed()),
            us(prepared),
            us(walked_at - prepared),
            roots.map_or(0, |roots| roots.len()),
            walked.iter().map(|(first, end)| end - first).sum::<u32>(),
            memory.frontiers.len() - 1,
            counts.misses,
            counts.leaf_misses,
            counts.steps,
            memory.branches.len(),
            counts.proofs,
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

/// Turn the verdicts into mask bits, writing whichever side has fewer tokens.
fn write_mask(
    vocab: &DynamicMaskVocab, trie: &DynamicMaskTrie, walk: &CompactWalk, memory: &Memory,
    walked: &[(u32, u32)], buf: &mut [u32],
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
    for &(start, end) in &loose {
        allowed += memory.verdicts[start..end]
            .chunks(255)
            .map(|chunk| usize::from(chunk.iter().sum::<u8>()))
            .sum::<usize>();
    }

    let additions = allowed * 2 <= walk.tokens;
    if additions {
        buf.fill(0);
    } else {
        let words = vocab.all_original_token_words();
        let len = buf.len().min(words.len());
        buf[..len].copy_from_slice(&words[..len]);
        buf[len..].fill(0);
    }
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
