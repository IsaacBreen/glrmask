//! Sets of LR stacks, each kept once per use of the work space.
//!
//! A set is a number, and equal sets have equal numbers. So everything that
//! follows from a set (the set after a terminal, the terminals it admits) is
//! worked out once. A set is stored as its top states, in order, each with the
//! set of stacks that continue below it.
//!
//! A dynamic mask walks the vocabulary with these sets. A commit uses them for
//! the parser steps that branch.

use std::hash::Hash;

use rustc_hash::FxHashMap;
use smallvec::{SmallVec, smallvec};

use super::table::{Action, GLRTable, StackShiftGuard};
use crate::ds::leveled_gss::{LeveledGSS, Merge, Nodes, StackFold, StackSource};
use crate::ds::stamped::{Table, list_key, pair};

pub type Set = u32;
/// No stack at all.
pub const NOTHING: Set = 0;
/// Only the stack without a state on it.
const BOTTOM: Set = 1;

/// Whether `bit` is in the set `words`. Words that are missing are empty.
#[inline(always)]
pub fn has(words: &[u64], bit: u32) -> bool {
    words.get(bit as usize / 64).is_some_and(|word| word >> (bit % 64) & 1 != 0)
}

/// A top state and the stacks below it.
type Cell = (u32, Set);
/// One bit per terminal.
pub type Row = SmallVec<[u64; 4]>;

#[derive(Clone, Copy)]
struct Node {
    /// The only cell. For a wide node, where its cells start and its rows (one
    /// more than their place, 0 when not made yet).
    cell: Cell,
    /// How many cells a wide node has.
    len: u32,
    wide: bool,
    /// Holds the stack without a state on it.
    empty: bool,
    /// How many terminals were asked about one by one.
    asked: u8,
    /// Where its exact row starts, one more than its place. 0 when not made yet.
    takes: u32,
}

/// After this many single questions about a set its exact row is made.
const SINGLE_QUESTIONS: u8 = 3;

/// A cell to be stepped, and the piece of work before it with the same state.
#[derive(Clone, Copy)]
struct Work {
    cell: Cell,
    before: u32,
}

/// Cells to be stepped, in order, and where each state was met last.
struct Queue {
    work: Vec<Work>,
    done: usize,
    /// For each LR state the round it was last met in, and its place there.
    last: Vec<(u32, u32)>,
    round: u32,
}

const NO_WORK: u32 = u32::MAX;

impl Queue {
    fn start(&mut self) {
        self.work.clear();
        self.done = 0;
        self.round = self.round.wrapping_add(1);
        if self.round == 0 {
            self.last.fill((0, 0));
            self.round = 1;
        }
    }

    #[inline]
    fn next(&mut self) -> Option<Cell> {
        let work = self.work.get(self.done)?;
        self.done += 1;
        Some(work.cell)
    }

    /// The last piece of work with this state.
    #[inline]
    fn last(&self, state: u32) -> u32 {
        let (round, at) = self.last[state as usize];
        if round == self.round { at } else { NO_WORK }
    }

    #[inline]
    fn push(&mut self, cell: Cell) {
        let before = self.last(cell.0);
        self.last[cell.0 as usize] = (self.round, self.work.len() as u32);
        self.work.push(Work { cell, before });
    }
}

pub struct Stacks {
    nodes: Vec<Node>,
    cells: Vec<Cell>,
    narrow: Table,
    wide: Table,
    unions: Table,
    pops: Table,
    advances: Table,
    /// Exact rows, and for wide nodes what may advance and what surely does.
    rows: Vec<u64>,
    row_words: usize,
    queue: Queue,
    /// The terminals that each piece of work is asked about.
    asked: Vec<u64>,
    found: Vec<Cell>,
    /// With this many sets the work is given up.
    limit: usize,
    full: bool,
}

impl Stacks {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            cells: Vec::new(),
            narrow: Table::new(),
            wide: Table::new(),
            unions: Table::new(),
            pops: Table::new(),
            advances: Table::new(),
            rows: Vec::new(),
            row_words: 0,
            queue: Queue { work: Vec::new(), done: 0, last: Vec::new(), round: 0 },
            asked: Vec::new(),
            found: Vec::new(),
            limit: 0,
            full: false,
        }
    }

    /// Forget everything. No more than `limit` sets will be made.
    pub fn clear(&mut self, table: &GLRTable, limit: usize) {
        self.nodes.clear();
        self.cells.clear();
        for table in [
            &mut self.narrow, &mut self.wide, &mut self.unions, &mut self.pops,
            &mut self.advances,
        ] {
            table.clear();
        }
        self.rows.clear();
        self.row_words = (table.num_terminals as usize + 1).div_ceil(64);
        if self.queue.last.len() < table.num_states as usize {
            self.queue.last.resize(table.num_states as usize, (0, 0));
        }
        self.limit = limit;
        self.full = false;
        let empty = Node { cell: (0, NOTHING), len: 0, wide: true, empty: false, asked: 0, takes: 0 };
        self.nodes.extend([empty, Node { empty: true, ..empty }]);
    }

    /// There were too many sets, and what was found since may be wrong.
    #[inline(always)]
    pub fn full(&self) -> bool {
        self.full
    }

    /// How many sets there are.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline(always)]
    fn node(&self, set: Set) -> Node {
        self.nodes[set as usize]
    }

    #[inline(always)]
    fn cell(&self, node: &Node, index: u32) -> Cell {
        if node.wide { self.cells[(node.cell.0 + index) as usize] } else { node.cell }
    }

    fn add(&mut self, node: Node) -> Set {
        if self.nodes.len() >= self.limit {
            self.full = true;
            return BOTTOM;
        }
        self.nodes.push(node);
        (self.nodes.len() - 1) as Set
    }

    /// Every stack of `below` with `state` put on top.
    fn push(&mut self, state: u32, below: Set) -> Set {
        if below == NOTHING {
            return NOTHING;
        }
        let key = pair(state, below);
        if let Some(set) = self.narrow.get(key) {
            return set;
        }
        let cell = (state, below);
        let set = self.add(Node { cell, len: 1, wide: false, empty: false, asked: 0, takes: 0 });
        self.narrow.insert(key, set);
        set
    }

    /// The set with these cells. They are in order of state, each state once,
    /// and none is empty.
    fn set(&mut self, cells: &[Cell], empty: bool) -> Set {
        match cells {
            [] => return if empty { BOTTOM } else { NOTHING },
            &[(state, below)] if !empty => return self.push(state, below),
            _ => {}
        }
        let key = list_key(cells.iter().map(|&(state, below)| pair(state, below))) ^ u64::from(empty);
        let known = self.wide.find(key, |set| {
            let node = self.node(set);
            let start = node.cell.0 as usize;
            node.empty == empty && &self.cells[start..start + node.len as usize] == cells
        });
        if let Some(set) = known {
            return set;
        }
        let start = self.cells.len() as u32;
        self.cells.extend_from_slice(cells);
        let len = cells.len() as u32;
        let set = self.add(Node { cell: (start, 0), len, wide: true, empty, asked: 0, takes: 0 });
        self.wide.insert(key, set);
        set
    }

    /// The set with these cells, in any order, some states perhaps twice.
    fn gather(&mut self, cells: &mut Vec<Cell>, empty: bool) -> Set {
        if cells.len() > 1 {
            cells.sort_unstable();
            let mut kept = 0;
            for index in 1..cells.len() {
                let (state, below) = cells[index];
                if cells[kept].0 == state {
                    cells[kept].1 = self.union(cells[kept].1, below);
                } else {
                    kept += 1;
                    cells[kept] = (state, below);
                }
            }
            cells.truncate(kept + 1);
        }
        self.set(cells, empty)
    }

    /// The stacks of either set.
    pub fn union(&mut self, left: Set, right: Set) -> Set {
        if left == right || right == NOTHING {
            return left;
        }
        if left == NOTHING {
            return right;
        }
        let key = pair(left.min(right), left.max(right));
        if let Some(set) = self.unions.get(key) {
            return set;
        }
        let nodes = [self.node(left), self.node(right)];
        let mut cells = SmallVec::<[Cell; 8]>::new();
        let mut at = [0u32; 2];
        loop {
            let next = [0, 1].map(|side| {
                (at[side] < nodes[side].len).then(|| self.cell(&nodes[side], at[side]))
            });
            let cell = match next {
                [None, None] => break,
                [Some(left), Some(right)] if left.0 == right.0 => {
                    at = [at[0] + 1, at[1] + 1];
                    (left.0, self.union(left.1, right.1))
                }
                [Some(left), Some(right)] if left.0 > right.0 => {
                    at[1] += 1;
                    right
                }
                [Some(left), _] => {
                    at[0] += 1;
                    left
                }
                [None, Some(right)] => {
                    at[1] += 1;
                    right
                }
            };
            cells.push(cell);
        }
        let set = self.set(&cells, nodes[0].empty || nodes[1].empty);
        self.unions.insert(key, set);
        set
    }

    /// Every stack without its top `count` states. Shorter stacks are dropped.
    fn pop(&mut self, mut set: Set, mut count: u32) -> Set {
        let mut node = self.node(set);
        while count > 0 && !node.wide {
            set = node.cell.1;
            node = self.node(set);
            count -= 1;
        }
        if count == 0 {
            return set;
        }
        if node.len == 0 {
            return NOTHING;
        }
        let key = pair(set, count);
        if let Some(popped) = self.pops.get(key) {
            return popped;
        }
        let mut all = NOTHING;
        for index in 0..node.len {
            let popped = self.pop(self.cell(&node, index).1, count - 1);
            all = self.union(all, popped);
        }
        self.pops.insert(key, all);
        all
    }

    /// The stacks of `set` that pass every guard, when `depth` states have
    /// already been taken off them.
    fn guarded(&mut self, set: Set, depth: u32, guards: &[StackShiftGuard]) -> Set {
        if set == NOTHING || guards.iter().all(|guard| guard.pop < depth) {
            return set;
        }
        let node = self.node(set);
        let mut cells = SmallVec::<[Cell; 8]>::new();
        for index in 0..node.len {
            let (state, below) = self.cell(&node, index);
            let passes = guards
                .iter()
                .all(|guard| guard.pop != depth || guard.states.binary_search(&state).is_ok());
            if passes {
                let below = self.guarded(below, depth + 1, guards);
                if below != NOTHING {
                    cells.push((state, below));
                }
            }
        }
        // A stack that ends above a guarded state fails that guard.
        self.set(&cells, false)
    }

    /// Put `pushes` on what is left of a cell after taking `pop` states off.
    /// Returns whether that includes the stack without a state on it.
    fn shift(&mut self, cell: Cell, pop: u32, pushes: &[u32], found: &mut Vec<Cell>) -> bool {
        let base = match pop {
            0 => self.push(cell.0, cell.1),
            _ => self.pop(cell.1, pop - 1),
        };
        if base == NOTHING {
            return false;
        }
        let Some((&top, under)) = pushes.split_last() else {
            let node = self.node(base);
            for index in 0..node.len {
                found.push(self.cell(&node, index));
            }
            return node.empty;
        };
        let below = under.iter().fold(base, |set, &state| self.push(state, set));
        found.push((top, below));
        false
    }

    /// Every cell that a reduction of `cell` leads to.
    fn reduce(
        &mut self, table: &GLRTable, cell: Cell, (rule, len): (u32, u32),
        mut f: impl FnMut(&mut Self, Cell),
    ) {
        let base = match len {
            0 => self.push(cell.0, cell.1),
            _ => self.pop(cell.1, len - 1),
        };
        let node = self.node(base);
        for index in 0..node.len {
            let (state, below) = self.cell(&node, index);
            if let Some((target, replaces)) = table.goto_target(state, rule) {
                let below = if replaces { below } else { self.push(state, below) };
                f(self, (target, below));
            }
        }
    }

    /// Step `cell` later, together with work not done yet if that has its state.
    fn queue(&mut self, (state, below): Cell) {
        let mut at = self.queue.last(state);
        while at != NO_WORK {
            let Work { cell: (_, known), before } = self.queue.work[at as usize];
            let all = self.union(known, below);
            if at as usize >= self.queue.done {
                self.queue.work[at as usize].cell.1 = all;
                return;
            }
            if all == known {
                return;
            }
            at = before;
        }
        self.queue.push((state, below));
    }

    /// The stacks after `terminal`.
    pub fn advance(&mut self, table: &GLRTable, set: Set, terminal: u32) -> Set {
        let key = pair(set, terminal);
        if let Some(set) = self.advances.get(key) {
            return set;
        }
        let mut found = std::mem::take(&mut self.found);
        found.clear();
        self.queue.start();
        let node = self.node(set);
        for index in 0..node.len {
            self.queue.push(self.cell(&node, index));
        }
        let mut empty = false;
        while let Some(cell) = self.queue.next() {
            if self.full {
                break;
            }
            if let Some(reduction) = table.sole_reduction(cell.0)
                && !table.unconditional_advance_row(cell.0).is_some_and(|row| has(row.words(), terminal))
            {
                let may = table.advance_row(cell.0).is_none_or(|row| has(row.words(), terminal));
                if may {
                    debug_assert_eq!(
                        table.action(cell.0, terminal),
                        Some(&Action::Reduce(reduction.0, reduction.1)),
                    );
                    self.reduce(table, cell, reduction, Self::queue);
                }
                continue;
            }
            match table.action(cell.0, terminal) {
                None | Some(Action::Accept) => {}
                Some(Action::Skip) => found.push(cell),
                Some(&Action::Shift(target, replaces)) => {
                    self.shift(cell, u32::from(replaces), &[target], &mut found);
                }
                Some(Action::ReplaceShifts(targets)) => {
                    found.extend(targets.iter().map(|&target| (target, cell.1)));
                }
                Some(Action::StackShifts(shifts)) => {
                    for shift in shifts {
                        empty |= self.shift(cell, shift.pop, &shift.pushes, &mut found);
                    }
                }
                Some(Action::GuardedStackShifts(shifts)) => {
                    for shift in shifts {
                        let passing = self.passing(cell, &shift.guards);
                        if let Some(cell) = passing {
                            empty |= self.shift(cell, shift.pop, &shift.pushes, &mut found);
                        }
                    }
                }
                Some(&Action::Reduce(rule, len)) => {
                    self.reduce(table, cell, (rule, len), Self::queue);
                }
                Some(Action::Split { shift, reduces, accept: _ }) => {
                    if let &Some((target, replaces)) = shift {
                        let replaces =
                            replaces && !table.forwarded_shifts.contains(&(cell.0, terminal));
                        self.shift(cell, u32::from(replaces), &[target], &mut found);
                    }
                    for &reduction in reduces {
                        self.reduce(table, cell, reduction, Self::queue);
                    }
                }
            }
        }
        let after = self.gather(&mut found, empty);
        self.advances.insert(key, after);
        self.found = found;
        after
    }

    /// The stacks of a cell that pass every guard.
    fn passing(&mut self, cell: Cell, guards: &[StackShiftGuard]) -> Option<Cell> {
        let passes = |guard: &StackShiftGuard| {
            guard.pop != 0 || guard.states.binary_search(&cell.0).is_ok()
        };
        if !guards.iter().all(passes) {
            return None;
        }
        let below = self.guarded(cell.1, 1, guards);
        (below != NOTHING).then_some((cell.0, below))
    }

    /// Whether some stack of a prepared set advances on `terminal`.
    #[inline]
    pub fn admits(&mut self, table: &GLRTable, set: Set, terminal: u32) -> bool {
        has(self.may(table, set), terminal)
            && (has(self.surely(table, set), terminal) || self.admits_deeper(table, set, terminal))
    }

    /// Whether some stack of a prepared set advances on any of these terminals.
    pub fn admits_any(&mut self, table: &GLRTable, set: Set, terminals: &[u64]) -> bool {
        let common = |row: &[u64], index: usize| terminals[index] & row.get(index).unwrap_or(&0);
        if (0..terminals.len()).any(|index| common(self.surely(table, set), index) != 0) {
            return true;
        }
        for index in 0..terminals.len() {
            let mut rest = common(self.may(table, set), index);
            while rest != 0 {
                if self.admits_deeper(table, set, index as u32 * 64 + rest.trailing_zeros()) {
                    return true;
                }
                rest &= rest - 1;
            }
        }
        false
    }

    /// The same for a terminal that the top states do not decide.
    fn admits_deeper(&mut self, table: &GLRTable, set: Set, terminal: u32) -> bool {
        let node = &mut self.nodes[set as usize];
        if node.takes == 0 {
            if node.asked < SINGLE_QUESTIONS {
                node.asked += 1;
                return self.advance(table, set, terminal) != NOTHING;
            }
            self.make_takes(table, set);
        }
        let start = self.node(set).takes as usize - 1;
        has(&self.rows[start..start + self.row_words], terminal)
    }

    /// Find all terminals that a prepared set advances on.
    #[inline(never)]
    fn make_takes(&mut self, table: &GLRTable, set: Set) {
        let all: Row = smallvec![u64::MAX; self.row_words];
        let takes = self.takes(table, set, &all);
        self.nodes[set as usize].takes = self.rows.len() as u32 + 1;
        self.rows.extend_from_slice(&takes);
    }

    /// The ones of `wanted` that some stack of a set advances on, following them
    /// through the parser's reductions together. Missing words are empty.
    pub fn takes(&mut self, table: &GLRTable, set: Set, wanted: &[u64]) -> Row {
        let words = self.row_words;
        let mut takes: Row = smallvec![0; words];
        let mut all: Row = smallvec![0; words];
        all.iter_mut().zip(wanted).for_each(|(all, wanted)| *all = *wanted);
        // The end of the text has a bit after the terminals, and is never asked for.
        all[table.num_terminals as usize / 64] &= (1 << (table.num_terminals % 64)) - 1;
        self.queue.start();
        self.asked.clear();
        let node = self.node(set);
        for index in 0..node.len {
            self.queue.push(self.cell(&node, index));
            self.asked.extend_from_slice(&all);
        }
        let mut reductions = SmallVec::<[((u32, u32), Row); 4]>::new();
        while let Some(cell) = self.queue.next() {
            if self.full {
                break;
            }
            let start = (self.queue.done - 1) * words;
            let mut rest = Row::from_slice(&self.asked[start..start + words]);
            let may = table.advance_row(cell.0).map_or(&[][..], |row| row.words());
            let surely = table.unconditional_advance_row(cell.0).map_or(&[][..], |row| row.words());
            let mut any = 0;
            for (index, rest) in rest.iter_mut().enumerate() {
                let word = |row: &[u64]| row.get(index).copied().unwrap_or(0);
                *rest &= word(may);
                takes[index] |= *rest & word(surely);
                *rest &= !takes[index];
                any |= *rest;
            }
            if any == 0 {
                continue;
            }
            if let Some(reduction) = table.sole_reduction(cell.0) {
                self.reduce(table, cell, reduction, |stacks, cell| stacks.ask(cell, &rest));
                continue;
            }
            reductions.clear();
            let mut last = 0;
            let mut reduce = |reduction: (u32, u32), terminal: u32| {
                if reductions.get(last).is_none_or(|(known, _)| *known != reduction) {
                    last = reductions
                        .iter()
                        .position(|(known, _)| *known == reduction)
                        .unwrap_or(reductions.len());
                    if last == reductions.len() {
                        reductions.push((reduction, smallvec![0; words]));
                    }
                }
                reductions[last].1[terminal as usize / 64] |= 1 << (terminal % 64);
            };
            each_action(table, cell.0, &rest, |terminal, action| match action {
                Action::Accept => {}
                Action::Skip | Action::Shift(..) | Action::ReplaceShifts(_) => {
                    takes[terminal as usize / 64] |= 1 << (terminal % 64);
                }
                Action::StackShifts(shifts) => {
                    if shifts.iter().any(|shift| self.leaves(cell, shift.pop)) {
                        takes[terminal as usize / 64] |= 1 << (terminal % 64);
                    }
                }
                Action::GuardedStackShifts(shifts) => {
                    let passes = shifts.iter().any(|shift| {
                        self.passing(cell, &shift.guards)
                            .is_some_and(|cell| self.leaves(cell, shift.pop))
                    });
                    if passes {
                        takes[terminal as usize / 64] |= 1 << (terminal % 64);
                    }
                }
                &Action::Reduce(rule, len) => reduce((rule, len), terminal),
                Action::Split { shift, reduces, accept: _ } => {
                    if shift.is_some() {
                        takes[terminal as usize / 64] |= 1 << (terminal % 64);
                    } else {
                        reduces.iter().for_each(|&reduction| reduce(reduction, terminal));
                    }
                }
            });
            for (reduction, terminals) in &reductions {
                self.reduce(table, cell, *reduction, |stacks, cell| stacks.ask(cell, terminals));
            }
        }
        takes
    }

    /// Whether any stack is left of a cell after taking `pop` states off.
    fn leaves(&mut self, cell: Cell, pop: u32) -> bool {
        pop == 0 || self.pop(cell.1, pop - 1) != NOTHING
    }

    /// Ask later which of `terminals` `cell` takes, unless that is known.
    fn ask(&mut self, (state, below): Cell, terminals: &Row) {
        let words = self.row_words;
        let mut terminals = SmallVec::<[u64; 4]>::from_slice(terminals);
        let mut at = self.queue.last(state);
        while at != NO_WORK {
            let Work { cell: (_, known), before } = self.queue.work[at as usize];
            let start = at as usize * words;
            if self.union(known, below) == known {
                let asked = &mut self.asked[start..start + words];
                if at as usize >= self.queue.done && known == below {
                    asked.iter_mut().zip(&terminals).for_each(|(asked, more)| *asked |= more);
                    return;
                }
                let mut any = 0;
                for (rest, asked) in terminals.iter_mut().zip(asked) {
                    *rest &= !*asked;
                    any |= *rest;
                }
                if any == 0 {
                    return;
                }
            }
            at = before;
        }
        self.queue.push((state, below));
        self.asked.extend_from_slice(&terminals);
    }

    /// Make the rows of a set, so that [`Self::may`] and [`Self::surely`] know it.
    #[inline]
    pub fn prepare(&mut self, table: &GLRTable, set: Set) {
        let node = self.node(set);
        if node.wide && node.cell.1 == 0 {
            self.prepare_wide(table, set);
        }
    }

    fn prepare_wide(&mut self, table: &GLRTable, set: Set) {
        let node = self.node(set);
        let start = self.rows.len();
        self.rows.resize(start + 2 * self.row_words, 0);
        let (may, surely) = self.rows[start..].split_at_mut(self.row_words);
        for index in 0..node.len {
            let (state, _) = self.cells[(node.cell.0 + index) as usize];
            for (row, all) in [
                (table.advance_row(state), &mut *may),
                (table.unconditional_advance_row(state), &mut *surely),
            ] {
                let words = row.map_or(&[][..], |row| row.words());
                for (all, &word) in all.iter_mut().zip(words) {
                    *all |= word;
                }
            }
        }
        self.nodes[set as usize].cell.1 = start as u32 + 1;
    }

    /// The terminals that some stack of a prepared set may advance on.
    #[inline(always)]
    pub fn may<'a>(&'a self, table: &'a GLRTable, set: Set) -> &'a [u64] {
        let node = self.node(set);
        if node.wide {
            let start = node.cell.1 as usize - 1;
            &self.rows[start..start + self.row_words]
        } else {
            table.advance_row(node.cell.0).map_or(&[], |row| row.words())
        }
    }

    /// The terminals that some stack of a prepared set surely advances on.
    #[inline(always)]
    fn surely<'a>(&'a self, table: &'a GLRTable, set: Set) -> &'a [u64] {
        let node = self.node(set);
        if node.wide {
            let start = node.cell.1 as usize - 1 + self.row_words;
            &self.rows[start..start + self.row_words]
        } else {
            table.unconditional_advance_row(node.cell.0).map_or(&[], |row| row.words())
        }
    }

    /// The set of one stack, its top state first.
    pub fn one(&mut self, top_first: &[u32]) -> Set {
        top_first.iter().rev().fold(BOTTOM, |set, &state| self.push(state, set))
    }

    /// The sets a parser state holds, one for each of its accumulators.
    /// `known` remembers shared parts by address.
    pub fn import<A: Merge + Clone + Eq + Hash>(
        &mut self, stacks: &LeveledGSS<u32, A>, known: &mut FxHashMap<usize, Set>,
    ) -> SmallVec<[(A, Set); 1]> {
        stacks.fold(known, self)
    }

    /// The set of a parser state with one accumulator, `None` if it has several.
    /// `nodes` remembers what the sets were made from, for [`Self::export`].
    pub fn import_keeping<A: Merge + Clone + Eq + Hash>(
        &mut self, stacks: &LeveledGSS<u32, A>, nodes: &mut Nodes<u32, Set>,
    ) -> Option<(A, Set)> {
        stacks.fold_keeping(nodes, self)
    }

    /// A parser state with the stacks of `set`, all with one accumulator.
    pub fn export<A: Merge + Clone + Eq + Hash>(
        &self, set: Set, accumulator: A, nodes: &mut Nodes<u32, Set>,
    ) -> LeveledGSS<u32, A> {
        match set {
            NOTHING => LeveledGSS::empty(),
            _ => LeveledGSS::unfold(set, accumulator, nodes, self),
        }
    }
}

impl StackSource<u32, Set> for Stacks {
    fn only(&self, set: Set) -> Option<Cell> {
        let node = self.node(set);
        (!node.wide).then_some(node.cell)
    }

    fn cells(&self, set: Set, mut f: impl FnMut(u32, Set)) {
        let node = self.node(set);
        for index in 0..node.len {
            let (state, below) = self.cell(&node, index);
            f(state, below);
        }
    }

    fn has_empty(&self, set: Set) -> bool {
        self.node(set).empty
    }
}

impl StackFold<u32, Set> for Stacks {
    fn push(&mut self, &state: &u32, below: Set) -> Set {
        Stacks::push(self, state, below)
    }

    fn gather(&mut self, cells: &mut Vec<Cell>, empty: bool) -> Set {
        cells.retain(|&(_, below)| below != NOTHING);
        Stacks::gather(self, cells, empty)
    }
}

/// Call `f` with what `state` does on each of `terminals`.
fn each_action<'a>(
    table: &'a GLRTable, state: u32, terminals: &[u64], mut f: impl FnMut(u32, &'a Action),
) {
    /// Fewer than this are looked up one by one.
    const FEW: u32 = 6;
    let Some(row) = table.action.get(state as usize) else { return };
    let count = terminals.iter().map(|word| word.count_ones()).sum::<u32>();
    if count >= FEW && !row.is_default_compressed() {
        for (terminal, action) in row {
            if has(terminals, terminal) {
                f(terminal, action);
            }
        }
        return;
    }
    for (index, &word) in terminals.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let terminal = index as u32 * 64 + rest.trailing_zeros();
            rest &= rest - 1;
            if let Some(action) = row.get(&terminal) {
                f(terminal, action);
            }
        }
    }
}
