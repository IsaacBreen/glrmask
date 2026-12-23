//! Sets of LR stacks, each kept once per walk.
//!
//! A set is a number, and equal sets have equal numbers. So everything that
//! follows from a set (the set after a terminal, the terminals it admits) is
//! worked out once. A set is stored as its top states, in order, each with the
//! set of stacks that continue below it.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::table::{Table, list_key, pair};
use crate::compiler::glr::table::{Action, GLRTable, StackShiftGuard};
use crate::ds::leveled_gss::LeveledGSS;

pub(super) type Set = u32;
/// No stack at all.
pub(super) const NOTHING: Set = 0;
/// Only the stack without a state on it.
const BOTTOM: Set = 1;

/// More sets than this and the walk is given up.
const MAX_SETS: usize = 1 << 20;

/// A top state and the stacks below it.
type Cell = (u32, Set);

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
}

pub(super) struct Stacks {
    nodes: Vec<Node>,
    cells: Vec<Cell>,
    narrow: Table,
    wide: Table,
    unions: Table,
    pops: Table,
    advances: Table,
    /// Rows of wide nodes: what may advance, then what surely does.
    rows: Vec<u64>,
    row_words: usize,
    work: Vec<Cell>,
    found: Vec<Cell>,
    full: bool,
}

impl Stacks {
    pub(super) fn new() -> Self {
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
            work: Vec::new(),
            found: Vec::new(),
            full: false,
        }
    }

    pub(super) fn clear(&mut self, table: &GLRTable) {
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
        self.full = false;
        let empty = Node { cell: (0, NOTHING), len: 0, wide: true, empty: false };
        self.nodes.extend([empty, Node { empty: true, ..empty }]);
    }

    /// There were too many sets, and what was found since may be wrong.
    #[inline(always)]
    pub(super) fn full(&self) -> bool {
        self.full
    }

    pub(super) fn len(&self) -> usize {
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
        if self.nodes.len() >= MAX_SETS {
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
        let set = self.add(Node { cell: (state, below), len: 1, wide: false, empty: false });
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
        let set = self.add(Node { cell: (start, 0), len: cells.len() as u32, wide: true, empty });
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

    fn union(&mut self, left: Set, right: Set) -> Set {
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

    /// Add what a reduction leads to, to be stepped with the same terminal.
    /// `work[..done]` has been stepped already.
    fn reduce(
        &mut self, table: &GLRTable, cell: Cell, rule: u32, len: u32, work: &mut Vec<Cell>,
        done: usize,
    ) {
        let base = match len {
            0 => self.push(cell.0, cell.1),
            _ => self.pop(cell.1, len - 1),
        };
        let node = self.node(base);
        for index in 0..node.len {
            let (state, below) = self.cell(&node, index);
            let Some((target, replaces)) = table.goto_target(state, rule) else {
                continue;
            };
            let below = if replaces { below } else { self.push(state, below) };
            // One cell per state, as far as the order of the work allows.
            let mut known = false;
            for at in 0..work.len() {
                if work[at].0 != target {
                    continue;
                }
                let all = self.union(work[at].1, below);
                if at >= done {
                    work[at].1 = all;
                }
                if at >= done || work[at].1 == all {
                    known = true;
                    break;
                }
            }
            if !known {
                work.push((target, below));
            }
        }
    }

    /// The stacks after `terminal`.
    pub(super) fn advance(&mut self, table: &GLRTable, set: Set, terminal: u32) -> Set {
        let key = pair(set, terminal);
        if let Some(set) = self.advances.get(key) {
            return set;
        }
        let mut work = std::mem::take(&mut self.work);
        let mut found = std::mem::take(&mut self.found);
        work.clear();
        found.clear();
        let node = self.node(set);
        work.extend((0..node.len).map(|index| self.cell(&node, index)));
        let mut empty = false;
        let mut done = 0;
        while done < work.len() && !self.full {
            let cell = work[done];
            done += 1;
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
                        let passes = shift.guards.iter().all(|guard| {
                            guard.pop != 0 || guard.states.binary_search(&cell.0).is_ok()
                        });
                        if !passes {
                            continue;
                        }
                        let below = self.guarded(cell.1, 1, &shift.guards);
                        if below != NOTHING {
                            empty |= self.shift((cell.0, below), shift.pop, &shift.pushes, &mut found);
                        }
                    }
                }
                Some(&Action::Reduce(rule, len)) => {
                    self.reduce(table, cell, rule, len, &mut work, done);
                }
                Some(Action::Split { shift, reduces, accept: _ }) => {
                    if let &Some((target, replaces)) = shift {
                        let replaces =
                            replaces && !table.forwarded_shifts.contains(&(cell.0, terminal));
                        self.shift(cell, u32::from(replaces), &[target], &mut found);
                    }
                    for &(rule, len) in reduces {
                        self.reduce(table, cell, rule, len, &mut work, done);
                    }
                }
            }
        }
        let after = self.gather(&mut found, empty);
        self.advances.insert(key, after);
        self.work = work;
        self.found = found;
        after
    }

    /// Make the rows of a set, so that [`Self::may`] and [`Self::surely`] know it.
    #[inline]
    pub(super) fn prepare(&mut self, table: &GLRTable, set: Set) {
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
    pub(super) fn may<'a>(&'a self, table: &'a GLRTable, set: Set) -> &'a [u64] {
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
    pub(super) fn surely<'a>(&'a self, table: &'a GLRTable, set: Set) -> &'a [u64] {
        let node = self.node(set);
        if node.wide {
            let start = node.cell.1 as usize - 1 + self.row_words;
            &self.rows[start..start + self.row_words]
        } else {
            table.unconditional_advance_row(node.cell.0).map_or(&[], |row| row.words())
        }
    }

    /// The set of one stack, its top state first.
    pub(super) fn one(&mut self, top_first: &[u32]) -> Set {
        top_first.iter().rev().fold(BOTTOM, |set, &state| self.push(state, set))
    }

    /// The set a parser state holds. `known` remembers shared parts by address
    /// and keeps them alive meanwhile.
    pub(super) fn import(
        &mut self, stacks: &LeveledGSS<u32, ()>,
        known: &mut FxHashMap<usize, (LeveledGSS<u32, ()>, Set)>,
    ) -> Set {
        if stacks.is_empty() {
            return NOTHING;
        }
        let address = stacks.single_interface_lower_id();
        if let Some((_, set)) = address.and_then(|address| known.get(&address)) {
            return *set;
        }
        let mut path = SmallVec::<[u32; 64]>::new();
        let set = if stacks.single_path_top_first_and_acc(&mut path).is_some() {
            self.one(&path)
        } else {
            let mut parts = SmallVec::<[(u32, LeveledGSS<u32, ()>); 8]>::new();
            stacks.for_each_decomposed(|state, below| parts.push((state, below)));
            let mut cells = Vec::with_capacity(parts.len());
            for (state, below) in parts {
                cells.push((state, self.import(&below, known)));
            }
            cells.retain(|&(_, below)| below != NOTHING);
            self.gather(&mut cells, stacks.contains_empty_stack())
        };
        if let Some(address) = address {
            known.insert(address, (stacks.clone(), set));
        }
        set
    }
}
