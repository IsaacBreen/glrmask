//! The vocabulary walk, one frontier at a time.
//!
//! A frontier is the set of lexer/parser branches alive after some bytes. Many
//! tokens reach the same few frontiers, so each distinct one is numbered and
//! gets a row of 256 cells: the frontier after each byte, and whether a token
//! may end there. A byte already seen at a frontier costs one load, however
//! many branches the frontier holds.
//!
//! Subtrees are skipped whole when the frontier above them is dead, or when one
//! of its branches provably survives every byte below (see [`Stepper::prove`]).
//!
//! Rows are filled as the walk needs them and forgotten when it ends. Only the
//! memory is kept, per thread.

use super::*;
use crate::runtime::compact_walk::{
    ASCII_GROUP, ASCII_GROUPS, BIG, CompactPart, CompactWalk, HEADER, MULTIBYTE, NEEDS, PHASE,
    TOKEN, lead_phase, needs_depth, phase_rest,
};
use std::cell::Cell;
use std::mem::MaybeUninit;

/// Every branch alive after some bytes, in the general walk's own forms.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Frontier {
    One(u32, u32),
    Two((u32, u32), (u32, u32)),
    Guarded(FullWalkGuardedPair),
    Many(FullWalkManyState),
}

/// A cell is a frontier's number, with this bit set when a token may end there.
const ENDS: u16 = 1 << 15;
/// The number of the frontier with no branches. Its row is all zero.
const DEAD: u16 = 0;
const UNKNOWN: u16 = u16::MAX;
/// More distinct frontiers than this and the general walk takes over.
const MAX_FRONTIERS: usize = 4096;
/// Skipped runs of at least this many tokens are kept as spans instead of
/// being written out token by token.
const MIN_SPAN_TOKENS: usize = 64;
/// Proving a frontier costs about as much as walking this many edges.
const PROOF_EDGES: u32 = 160;

type Row = [u16; 256];

/// What a frontier is known to survive: any string of up to `depth` bytes made
/// of these groups. Zero needs are covered by nothing.
#[derive(Clone, Copy)]
struct Proof {
    survives: u64,
    /// Edges met below this frontier in subtrees worth proving.
    seen: u32,
    depth: u8,
    /// Another attempt could still prove more.
    open: bool,
}

impl Proof {
    const NEW: Self = Self { survives: 0, seen: 0, depth: 0, open: true };

    #[inline(always)]
    fn covers(&self, needs: u64) -> bool {
        (needs & NEEDS & !self.survives == 0) & (needs_depth(needs) <= self.depth)
    }
}

/// Where one lexer state goes on most bytes, and the groups that take it there.
#[derive(Clone, Copy)]
struct Level {
    groups: u64,
    next: u32,
}

/// A run of consecutive token ends that all got the same verdict.
struct Span {
    start: u32,
    end: u32,
    allowed: bool,
}

struct Scratch {
    /// `MAX_FRONTIERS` rows. A row is written when its frontier is numbered.
    cells: Box<[MaybeUninit<Row>]>,
    /// One per token end, in walk order, zero between walks.
    verdicts: Vec<u8>,
    frontiers: Vec<Frontier>,
    proofs: Vec<Proof>,
    single: FxHashMap<(u32, u32), u16>,
    other: FxHashMap<Frontier, u16>,
    levels: FxHashMap<(u32, u32), Level>,
    spans: Vec<Span>,
    pair_unions: FxHashMap<(u32, u32), Option<u32>>,
    triple_unions: FxHashMap<(u32, u32, u32), Option<u32>>,
}

impl Scratch {
    fn new() -> Box<Self> {
        let mut cells = Box::new_uninit_slice(MAX_FRONTIERS);
        cells[usize::from(DEAD)].write([0; 256]);
        Box::new(Self {
            cells,
            verdicts: Vec::new(),
            frontiers: Vec::new(),
            proofs: Vec::new(),
            single: FxHashMap::default(),
            other: FxHashMap::default(),
            levels: FxHashMap::default(),
            spans: Vec::new(),
            pair_unions: FxHashMap::default(),
            triple_unions: FxHashMap::default(),
        })
    }

    /// Everything the last walk learnt. `verdicts` is zeroed by the output step.
    fn forget(&mut self) {
        self.frontiers.clear();
        self.proofs.clear();
        self.single.clear();
        self.other.clear();
        self.levels.clear();
        self.spans.clear();
        self.pair_unions.clear();
        self.triple_unions.clear();
    }
}

std::thread_local! {
    static SCRATCH: Cell<Option<Box<Scratch>>> = const { Cell::new(None) };
}

/// Steps frontiers with the general walk's own step functions.
struct Stepper<'a, T> {
    constraint: &'a Constraint,
    vocab: &'a DynamicMaskVocab,
    tokenizer: &'a Tokenizer,
    table: &'a T,
    parser: &'a mut FullWalkParserCache,
    initial: u32,
    finalizer_code: &'a [u32],
    single_finalizer_continues: &'a [u8],
}

impl<T: FullWalkTransitionTable> Stepper<'_, T> {
    #[inline(always)]
    fn allowed(&mut self, parser: u32, lexer: u32) -> bool {
        self.parser.physical_token_boundary_allowed(
            self.constraint, self.tokenizer, self.table, parser, lexer,
        )
    }

    fn token_may_end(&mut self, frontier: &Frontier) -> bool {
        let initial = self.initial;
        let mut ends = |lexer, parser| lexer == initial || self.allowed(parser, lexer);
        match frontier {
            &Frontier::One(lexer, parser) => ends(lexer, parser),
            &Frontier::Two(first, second) => ends(first.0, first.1) || ends(second.0, second.1),
            // The pending branch has just reset the lexer, so a token may end.
            Frontier::Guarded(_) => true,
            Frontier::Many(FullWalkManyState::Branches(branches)) => {
                branches.iter().any(|branch| ends(branch.lexer_state, branch.parser_node))
            }
            &Frontier::Many(FullWalkManyState::ThreeSameParser { lexers, parser_node }) => {
                [lexers.0, lexers.1, lexers.2].into_iter().any(|lexer| ends(lexer, parser_node))
            }
        }
    }

    /// The one form a set of branches is kept in.
    fn settle(&mut self, scratch: &mut Unions, branches: FullWalkBranches) -> Option<Frontier> {
        match branches.as_slice() {
            [] => None,
            [one] if one.prune_guard.is_passed() => {
                Some(Frontier::One(one.lexer_state, one.parser_node))
            }
            [first, second] if first.prune_guard.is_passed() && second.prune_guard.is_passed() => {
                Some(self.settle_two(
                    scratch,
                    (first.lexer_state, first.parser_node),
                    (second.lexer_state, second.parser_node),
                ))
            }
            _ => Some(
                if let Some(pair) = full_walk_guarded_pair_from_branches(&branches, self.initial) {
                    Frontier::Guarded(pair)
                } else if let Some((lexer, parser)) = full_walk_merge_branches_same_parser(
                    self.table, self.vocab, scratch.pairs, scratch.triples, &branches,
                ) {
                    Frontier::One(lexer, parser)
                } else {
                    Frontier::Many(full_walk_many_state_from_branches(branches))
                },
            ),
        }
    }

    fn settle_two(
        &mut self,
        scratch: &mut Unions,
        first: (u32, u32),
        second: (u32, u32),
    ) -> Frontier {
        match full_walk_merge_two_same_parser(
            self.table, self.vocab, scratch.pairs, first, second,
        ) {
            Some((lexer, parser)) => Frontier::One(lexer, parser),
            None => Frontier::Two(first, second),
        }
    }

    /// The frontier after one more byte; `None` when no branch survives it.
    fn step(&mut self, scratch: &mut Unions, from: &Frontier, byte: u8) -> Option<Frontier> {
        match *from {
            Frontier::One(lexer, parser) => {
                let cell = self.table.cell(lexer, byte);
                if T::cell_is_dead(cell) {
                    return None;
                }
                let target = T::cell_target(cell);
                if !T::cell_has_finalizer(cell) {
                    return self.allowed(parser, target).then_some(Frontier::One(target, parser));
                }
                match full_walk_scalar_finalizer(
                    target, parser, self.initial, self.finalizer_code,
                    self.single_finalizer_continues, self.tokenizer, self.table, self.parser,
                    self.constraint,
                ) {
                    FullWalkScalarFinalizerOutcome::Scalar(branch) => {
                        Some(Frontier::One(branch.lexer_state, branch.parser_node))
                    }
                    FullWalkScalarFinalizerOutcome::Two(first, second) => {
                        let mut branches = FullWalkBranches::new();
                        branches.push(first);
                        branches.push(second);
                        self.settle(scratch, branches)
                    }
                    FullWalkScalarFinalizerOutcome::Many(branches) => {
                        self.settle(scratch, branches)
                    }
                }
            }
            Frontier::Two(first, second) => {
                match full_walk_step_two(
                    (first, second), byte, self.initial, self.finalizer_code,
                    self.single_finalizer_continues, self.tokenizer, self.table, self.parser,
                    self.constraint,
                ) {
                    FullWalkTwoStepOutcome::Dead => None,
                    FullWalkTwoStepOutcome::One((lexer, parser)) => {
                        Some(Frontier::One(lexer, parser))
                    }
                    FullWalkTwoStepOutcome::Two(first, second) => {
                        Some(self.settle_two(scratch, first, second))
                    }
                    FullWalkTwoStepOutcome::Many(branches) => self.settle(scratch, branches),
                }
            }
            Frontier::Guarded(pair) => {
                match full_walk_step_guarded_pair_bound(
                    pair, byte, self.initial, self.finalizer_code,
                    self.single_finalizer_continues, self.tokenizer, self.table, self.parser,
                    self.constraint, self.vocab, scratch.pairs, scratch.triples, &mut None,
                    &mut [0; 4],
                ) {
                    FullWalkGuardedStepOutcome::Dead => None,
                    FullWalkGuardedStepOutcome::Scalar(lexer, parser) => {
                        Some(Frontier::One(lexer, parser))
                    }
                    FullWalkGuardedStepOutcome::Two(first, second) => {
                        Some(Frontier::Two(first, second))
                    }
                    FullWalkGuardedStepOutcome::Guarded(pair) => Some(Frontier::Guarded(pair)),
                    FullWalkGuardedStepOutcome::Many(many) => Some(Frontier::Many(many)),
                }
            }
            Frontier::Many(ref many) => {
                match full_walk_step_many_state(
                    many, byte, self.initial, self.finalizer_code,
                    self.single_finalizer_continues, self.tokenizer, self.table, self.parser,
                    self.constraint,
                ) {
                    FullWalkManyState::Branches(branches) => self.settle(scratch, branches),
                    many @ FullWalkManyState::ThreeSameParser { lexers, parser_node } => Some(
                        match full_walk_merge_three_same_parser(
                            self.table, self.vocab, scratch.triples, lexers, parser_node,
                        ) {
                            Some((lexer, parser)) => Frontier::One(lexer, parser),
                            None => Frontier::Many(many),
                        },
                    ),
                }
            }
        }
    }

    /// Clears `same[b]` unless every lexer state the step looks at treats `b`
    /// exactly like `byte`, so that both lead to the same frontier. `false` when
    /// the table cannot tell for a whole row at once.
    fn same_step(&self, from: &Frontier, byte: u8, same: &mut Row) -> bool {
        let mut keep = |lexer| self.table.keep_same_cells(lexer, byte, same);
        match from {
            &Frontier::One(lexer, _) => keep(lexer),
            &Frontier::Two(first, second) => keep(first.0) && keep(second.0),
            Frontier::Guarded(pair) => keep(pair.continuing_lexer) && keep(self.initial),
            Frontier::Many(FullWalkManyState::Branches(branches)) => {
                branches.iter().all(|branch| {
                    keep(branch.lexer_state)
                        && match &branch.prune_guard {
                            FullWalkPruneGuard::Passed => true,
                            FullWalkPruneGuard::Pending(memories) => {
                                memories.iter().all(|&(lexer, _)| keep(lexer))
                            }
                        }
                })
            }
            Frontier::Many(FullWalkManyState::ThreeSameParser { lexers, .. }) => {
                keep(lexers.0) && keep(lexers.1) && keep(lexers.2)
            }
        }
    }

    /// The state every way of finishing a character from `phase` leads to, if
    /// there is only one and the branch is alive all the way.
    fn finish_character(&mut self, lexer: u32, parser: u32, phase: u8) -> Option<u32> {
        if phase == 0 {
            return Some(lexer);
        }
        let (low, high, rest) = phase_rest(phase);
        let (mut last, mut end) = (None, None);
        for byte in low..=high {
            let next = self.table.transition(lexer, byte);
            if last == Some(next) {
                continue;
            }
            last = Some(next);
            if next == u32::MAX || !self.allowed(parser, next) {
                return None;
            }
            let reached = self.finish_character(next, parser, rest)?;
            if *end.get_or_insert(reached) != reached {
                return None;
            }
        }
        end
    }

    fn level(&mut self, lexer: u32, parser: u32) -> Level {
        // Prefer the state itself, then wherever a common byte leads.
        let common = *b"gG1 -_.,/aA0";
        let mut next = u32::MAX;
        for byte in common {
            let target = self.table.transition(lexer, byte);
            if target == lexer {
                next = lexer;
                break;
            }
            if next == u32::MAX {
                next = target;
            }
        }
        if next == u32::MAX || !self.allowed(parser, next) {
            return Level { groups: 0, next: u32::MAX };
        }
        let mut other = 0u64;
        for byte in 0..128u8 {
            let differs = self.table.transition(lexer, byte) != next;
            other |= u64::from(differs) << ASCII_GROUP[usize::from(byte)];
        }
        let mut groups = !other & ((1 << ASCII_GROUPS) - 1);
        let mut last = None;
        let multibyte = (0xC2..=0xF4u8).all(|byte| {
            let phase = lead_phase(byte).expect("every byte in this range leads a character");
            let after = self.table.transition(lexer, byte);
            if last == Some((after, phase)) {
                return true;
            }
            last = Some((after, phase));
            after != u32::MAX
                && self.allowed(parser, after)
                && self.finish_character(after, parser, phase) == Some(next)
        });
        groups |= u64::from(multibyte) << MULTIBYTE;
        Level { groups, next }
    }

    /// What one branch survives on its own, whatever happens to the others.
    ///
    /// The branch must have no pending guard. Then each byte carries it along
    /// its lexer's transitions, whether or not that also starts other branches,
    /// and its parser never changes. So if every character of some groups takes
    /// the lexer from this state to one next state, and from there to the next,
    /// `depth` times, with the parser still wanting a terminal the lexer can
    /// reach each time, then every string over those groups of up to `depth`
    /// characters keeps the branch alive, and a token may end anywhere in it.
    fn prove_branch(
        &mut self,
        levels: &mut FxHashMap<(u32, u32), Level>,
        lexer: u32,
        parser: u32,
        phase: u8,
        depth: u8,
    ) -> Option<Proof> {
        let mut at = self.finish_character(lexer, parser, phase)?;
        let mut proof = Proof { survives: 0, seen: 0, depth: 0, open: false };
        loop {
            let level = match levels.get(&(at, parser)) {
                Some(&level) => level,
                None => {
                    let level = self.level(at, parser);
                    levels.insert((at, parser), level);
                    level
                }
            };
            if proof.depth == 0 {
                proof.survives = level.groups;
            } else if proof.survives & !level.groups != 0 {
                break;
            }
            if level.groups == 0 {
                break;
            }
            if level.next == at {
                proof.depth = u8::MAX;
                break;
            }
            proof.depth += 1;
            if proof.depth >= depth {
                proof.open = true;
                break;
            }
            at = level.next;
        }
        proof.survives |= 1 << (PHASE + u32::from(phase));
        Some(proof)
    }

    /// The strongest proof any single branch of the frontier gives.
    fn prove(
        &mut self,
        levels: &mut FxHashMap<(u32, u32), Level>,
        frontier: &Frontier,
        needs: u64,
    ) -> Proof {
        let mut branches = SmallVec::<[(u32, u32); 8]>::new();
        match frontier {
            &Frontier::One(lexer, parser) => branches.push((lexer, parser)),
            &Frontier::Two(first, second) => branches.extend([first, second]),
            Frontier::Guarded(pair) => {
                branches.push((pair.continuing_lexer, pair.continuing_parser));
            }
            Frontier::Many(FullWalkManyState::Branches(many)) => branches.extend(
                many.iter()
                    .filter(|branch| branch.prune_guard.is_passed())
                    .map(|branch| (branch.lexer_state, branch.parser_node)),
            ),
            &Frontier::Many(FullWalkManyState::ThreeSameParser { lexers, parser_node }) => {
                branches.extend([lexers.0, lexers.1, lexers.2].map(|lexer| (lexer, parser_node)));
            }
        }
        let phase = ((needs & NEEDS) >> PHASE).trailing_zeros() as u8;
        let mut best = Proof { survives: 0, seen: 0, depth: 0, open: false };
        for (lexer, parser) in branches {
            // A union state stands for its members, and one of them is enough.
            for member in self.table.continuation_witness_components(lexer) {
                let Some(proof) =
                    self.prove_branch(levels, member, parser, phase, needs_depth(needs))
                else {
                    continue;
                };
                if proof.covers(needs) {
                    return proof;
                }
                if proof.survives.count_ones() > best.survives.count_ones() {
                    best = proof;
                }
            }
        }
        best
    }
}

struct Unions<'a> {
    pairs: &'a mut FxHashMap<(u32, u32), Option<u32>>,
    triples: &'a mut FxHashMap<(u32, u32, u32), Option<u32>>,
}

struct Walk<'a, T> {
    stepper: Stepper<'a, T>,
    scratch: &'a mut Scratch,
    misses: usize,
    proofs: usize,
}

impl<T: FullWalkTransitionTable> Walk<'_, T> {
    /// The cell for a frontier, numbering it if it is new. `UNKNOWN` when there
    /// are too many.
    fn number(&mut self, frontier: Frontier) -> u16 {
        let known = match &frontier {
            &Frontier::One(lexer, parser) => self.scratch.single.get(&(lexer, parser)),
            other => self.scratch.other.get(other),
        };
        if let Some(&cell) = known {
            return cell;
        }
        let id = self.scratch.frontiers.len();
        if id >= MAX_FRONTIERS {
            return UNKNOWN;
        }
        let cell = id as u16 | if self.stepper.token_may_end(&frontier) { ENDS } else { 0 };
        self.scratch.cells[id].write([UNKNOWN; 256]);
        self.scratch.proofs.push(Proof::NEW);
        match &frontier {
            &Frontier::One(lexer, parser) => {
                self.scratch.single.insert((lexer, parser), cell);
            }
            other => {
                self.scratch.other.insert(other.clone(), cell);
            }
        }
        self.scratch.frontiers.push(frontier);
        cell
    }

    /// Steps a frontier for real and fills the cells of every byte that leads
    /// to the same place.
    #[cold]
    #[inline(never)]
    fn miss(&mut self, id: usize, byte: u8) -> u16 {
        self.misses += 1;
        let scratch = &mut *self.scratch;
        let mut unions =
            Unions { pairs: &mut scratch.pair_unions, triples: &mut scratch.triple_unions };
        let from = &scratch.frontiers[id];
        let next = self.stepper.step(&mut unions, from, byte);
        let mut same = [u16::MAX; 256];
        let whole_row = self.stepper.same_step(from, byte, &mut same);
        let cell = match next {
            None => DEAD,
            Some(frontier) => self.number(frontier),
        };
        if cell == UNKNOWN {
            return UNKNOWN;
        }
        // Rows below `frontiers.len()` were written when they were numbered.
        let row = unsafe { self.scratch.cells[id].assume_init_mut() };
        if whole_row {
            for (slot, same) in row.iter_mut().zip(same) {
                *slot = (*slot & !same) | (cell & same);
            }
        } else {
            row[usize::from(byte)] = cell;
        }
        cell
    }

    #[inline(never)]
    fn prove(&mut self, id: usize, needs: u64, edges: usize) -> bool {
        let scratch = &mut *self.scratch;
        let proof = &mut scratch.proofs[id];
        if proof.survives == 0 {
            proof.seen = proof.seen.saturating_add(edges as u32);
            if proof.seen < PROOF_EDGES {
                return false;
            }
        } else if needs & NEEDS & !proof.survives != 0 {
            return false;
        }
        self.proofs += 1;
        *proof = self.stepper.prove(&mut scratch.levels, &scratch.frontiers[id], needs);
        proof.covers(needs)
    }

    /// Walks the edges of one part from the frontier numbered `root`. `false`
    /// when it met too many frontiers.
    fn run(&mut self, walk: &CompactWalk, part: &CompactPart, root: u16) -> bool {
        let words = &walk.words[..part.end as usize];
        assert!(self.scratch.verdicts.len() > part.end_token as usize);
        let verdicts = self.scratch.verdicts.as_mut_ptr();
        let cells = self.scratch.cells.as_mut_ptr().cast::<u16>();
        // The frontier above each depth of the current path.
        let mut above = [DEAD; 256];
        above[0] = root;
        let mut at = part.start as usize;
        let mut token = part.first_token as usize;
        // SAFETY: `CompactWalk::build` keeps depths below 255, whole headers
        // after BIG edges, and `token` at or below the part's `end_token`, which
        // was checked above. Cells hold numbers of frontiers whose rows were
        // written, and the rows never move.
        unsafe {
            while at < words.len() {
                let word = *words.get_unchecked(at);
                at += 1;
                let depth = (word >> 8 & 0xff) as usize;
                let from = usize::from(*above.get_unchecked(depth));
                let mut cell = *cells.add(from << 8 | (word & 0xff) as usize);
                if cell == UNKNOWN {
                    cell = self.miss(from, word as u8);
                    if cell == UNKNOWN {
                        return false;
                    }
                }
                let to = cell & !ENDS;
                *above.get_unchecked_mut(depth + 1) = to;
                // Overwritten by the next edge unless this one ends a token.
                *verdicts.add(token) = (cell >> 15) as u8;
                token += usize::from(word & TOKEN != 0);
                if word & BIG == 0 {
                    continue;
                }
                let len = *words.get_unchecked(at) as usize;
                let below = *words.get_unchecked(at + 1) as usize;
                let needs = u64::from(*words.get_unchecked(at + 2))
                    | u64::from(*words.get_unchecked(at + 3)) << 32;
                at += HEADER;
                if to == DEAD {
                    if below >= MIN_SPAN_TOKENS {
                        self.span(token, below, false);
                    }
                } else {
                    let proof = *self.scratch.proofs.get_unchecked(usize::from(to));
                    if !(proof.covers(needs) || proof.open && self.prove(usize::from(to), needs, len))
                    {
                        continue;
                    }
                    if below >= MIN_SPAN_TOKENS {
                        self.span(token, below, true);
                    } else {
                        verdicts.add(token).write_bytes(1, below);
                    }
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
        if let Some(last) = self.scratch.spans.last_mut()
            && last.end == start
            && last.allowed == allowed
        {
            last.end = end;
            return;
        }
        self.scratch.spans.push(Span { start, end, allowed });
    }
}

/// Calls `f` with the index of every byte of `verdicts` that equals `wanted`.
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

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_flag("GLRMASK_DISABLE_FRONTIER_WALK", false))
}

fn profiled() -> bool {
    static PROFILED: OnceLock<bool> = OnceLock::new();
    *PROFILED.get_or_init(|| env_flag("GLRMASK_PROFILE_FRONTIER_WALK", false))
}

pub(super) struct Request<'a, T> {
    pub(super) constraint: &'a Constraint,
    pub(super) generation: u64,
    pub(super) vocab: &'a DynamicMaskVocab,
    pub(super) trie: &'a DynamicMaskTrie,
    pub(super) walk: &'a CompactWalk,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) table: &'a T,
    pub(super) parser: &'a mut FullWalkParserCache,
    pub(super) initial: u32,
    pub(super) finalizer_code: &'a [u32],
    pub(super) single_finalizer_continues: &'a [u8],
    /// The only byte any root branch can take, when that is known.
    pub(super) only_byte: Option<u8>,
    /// The mask already holds the tokens this walk does not cover. Otherwise
    /// the walk covers every token, and the mask holds nothing yet.
    pub(super) seeded: bool,
}

/// Writes the walk's part of the mask. `false` when the general walk has to do
/// it, with `buf` left as it was.
pub(super) fn try_fill<T: FullWalkTransitionTable>(
    request: Request<'_, T>,
    roots: FullWalkBranches,
    mut skip_class: impl FnMut(u16) -> bool,
    buf: &mut [u32],
) -> bool {
    let Request {
        constraint, generation, vocab, trie, walk, tokenizer, table, parser, initial,
        finalizer_code, single_finalizer_continues, only_byte, seeded,
    } = request;
    let started = profiled().then(glrmask_invariant::Instant::now);
    let mut scratch = SCRATCH.take().unwrap_or_else(Scratch::new);
    scratch.forget();
    if scratch.verdicts.len() <= walk.tokens {
        scratch.verdicts.resize(walk.tokens + 1, 0);
    }
    // Number 0 is the dead frontier. Its row is all zero, so it is never
    // stepped and this entry is never read.
    scratch.frontiers.push(Frontier::One(u32::MAX, u32::MAX));
    scratch.proofs.push(Proof { open: false, ..Proof::NEW });

    let mut walker = Walk {
        stepper: Stepper {
            constraint, vocab, tokenizer, table, parser, initial, finalizer_code,
            single_finalizer_continues,
        },
        scratch: &mut scratch,
        misses: 0,
        proofs: 0,
    };
    let root = {
        let scratch = &mut *walker.scratch;
        let mut unions =
            Unions { pairs: &mut scratch.pair_unions, triples: &mut scratch.triple_unions };
        walker.stepper.settle(&mut unions, roots)
    };
    let root = root.map_or(DEAD, |root| walker.number(root) & !ENDS);
    // The token ends walked, as runs with a gap before each.
    let mut walked = SmallVec::<[(u32, u32); 8]>::new();
    let mut run = |part: &CompactPart| {
        match walked.last_mut() {
            Some((_, end)) if *end == part.first_token => *end = part.end_token,
            _ => walked.push((part.first_token, part.end_token)),
        }
        walker.run(walk, part, root)
    };
    let complete = root == DEAD
        || match only_byte.and_then(|byte| walk.first_bytes.get(usize::from(byte))) {
            Some(part) => part.as_ref().is_none_or(&mut run),
            None => walk
                .parts
                .iter()
                .filter(|part| !part.class.is_some_and(&mut skip_class))
                .all(run),
        };
    let (misses, proofs) = (walker.misses, walker.proofs);
    if complete {
        write_mask(vocab, trie, walk, &scratch, &walked, seeded, buf);
    }
    for &(first, end) in &walked {
        scratch.verdicts[first as usize..=end as usize].fill(0);
    }
    if let Some(started) = started {
        eprintln!(
            "[glrmask/profile][frontier_walk] generation={generation} us={:.1} complete={complete} root={} tokens={} frontiers={} misses={misses} proofs={proofs} levels={} spans={} parser_nodes={}",
            started.elapsed().as_secs_f64() * 1e6,
            match scratch.frontiers.get(usize::from(root)) {
                _ if root == DEAD => "dead",
                Some(Frontier::One(..)) => "one",
                Some(Frontier::Two(..)) => "two",
                Some(Frontier::Guarded(_)) => "guarded",
                _ => "many",
            },
            walked.iter().map(|(first, end)| end - first).sum::<u32>(),
            scratch.frontiers.len() - 1,
            scratch.levels.len(),
            scratch.spans.len(),
            parser.nodes.len(),
        );
    }
    SCRATCH.set(Some(scratch));
    complete
}

/// `buf` becomes `words`, cut or padded with zeros.
pub(super) fn copy_words(buf: &mut [u32], words: &[u32]) {
    let len = buf.len().min(words.len());
    buf[..len].copy_from_slice(&words[..len]);
    buf[len..].fill(0);
}

/// Turns the verdicts into mask bits, writing whichever side has fewer tokens.
fn write_mask(
    vocab: &DynamicMaskVocab,
    trie: &DynamicMaskTrie,
    walk: &CompactWalk,
    scratch: &Scratch,
    walked: &[(u32, u32)],
    seeded: bool,
    buf: &mut [u32],
) {
    let markers = vocab.full_walk_token_markers_for(trie);
    // Runs of token ends with their own verdicts, between the spans.
    let mut loose = SmallVec::<[(usize, usize); 32]>::new();
    let mut spans = scratch.spans.iter().peekable();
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
        allowed += scratch.verdicts[start..end]
            .chunks(255)
            .map(|chunk| usize::from(chunk.iter().sum::<u8>()))
            .sum::<usize>();
    }

    let additions = seeded || allowed * 2 <= walk.tokens;
    if !additions {
        copy_words(buf, vocab.all_original_token_words());
    } else if !seeded {
        buf.fill(0);
    }
    let mut write = |token: usize| {
        if additions {
            mark_dynamic_token_marker(vocab, markers[token], buf);
        } else {
            clear_dynamic_token_marker(vocab, markers[token], buf);
        }
    };
    for span in scratch.spans.iter().filter(|span| span.allowed == additions) {
        (span.start as usize..span.end as usize).for_each(&mut write);
    }
    for &(start, end) in &loose {
        each_verdict(&scratch.verdicts[start..end], additions, |index| write(start + index));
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
