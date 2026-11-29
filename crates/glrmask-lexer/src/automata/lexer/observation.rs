//! Shared exact byte-action layouts for compiler observations.
use std::sync::Arc;
use super::{Lexer, tokenizer::{Tokenizer, TokenizerStateSet}};
use smallvec::SmallVec;
use crate::grammar::flat::TerminalID;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Borrowed regular slice language, with its productive-prefix subgraph.
pub struct ByteSlice<'a> {
    pub start: u32,
    pub width: usize,
    pub byte_to_class: &'a [u8; 256],
    pub transitions: &'a [u32],
    pub productive: &'a [bool],
}

/// First byte in every class of the intersection of two exact alphabets.
/// The full domain has only 256 bytes, even when both alphabets are dense.
pub fn paired_byte_representatives(
    left: impl Fn(u8) -> u8,
    right: impl Fn(u8) -> u8,
) -> SmallVec<[u8; 32]> {
    let mut seen = [0u64; 1024];
    let mut representatives = SmallVec::new();
    for byte in 0..=255u8 {
        let pair = usize::from(left(byte)) * 256 + usize::from(right(byte));
        let bit = 1u64 << (pair % 64);
        let word = &mut seen[pair / 64];
        if *word & bit == 0 {
            *word |= bit;
            representatives.push(byte);
        }
    }
    representatives
}

#[derive(Default)]
pub struct RadiusSearchWork {
    pub edges: usize,
    pub states: usize,
}

impl ByteSlice<'_> {
    pub fn is_valid(&self) -> bool {
        self.width > 0 && self.width <= 256
            && (self.start as usize) < self.productive.len()
            && self.productive.len().checked_mul(self.width) == Some(self.transitions.len())
            && self.byte_to_class.iter().all(|&class| (class as usize) < self.width)
    }

    /// Exact unbounded prefix containment. Only productive slice transitions
    /// can witness failure. A declined liveness query or exhausted budget
    /// leaves the result unknown.
    pub fn is_transparent<S: Copy + Eq + std::hash::Hash, C>(
        &self,
        source: S,
        representatives: &[u8],
        work_limit: usize,
        context: &mut C,
        mut step: impl FnMut(&mut C, S, u8) -> Option<S>,
        mut live: impl FnMut(&mut C, S) -> Option<bool>,
    ) -> Option<bool> {
        let mut seen = FxHashSet::default();
        let mut queue = VecDeque::from([(self.start, source)]);
        seen.insert((self.start, source));
        let mut work = 0usize;
        while let Some((p, q)) = queue.pop_front() {
            for &byte in representatives {
                let class = self.byte_to_class[byte as usize] as usize;
                let next = *self.transitions.get(p as usize * self.width + class)?;
                if !self.productive.get(next as usize).copied().unwrap_or(false) {
                    continue;
                }
                work = work.saturating_add(1);
                if work > work_limit {
                    return None;
                }
                let Some(target) = step(context, q, byte) else { return Some(false); };
                if !live(context, target)? {
                    return Some(false);
                }
                if seen.insert((next, target)) {
                    queue.push_back((next, target));
                }
            }
        }
        Some(true)
    }

    /// Shortest completed slice word with a non-live terminal prefix. The
    /// product's terminal coordinate can be a raw state, a quotient state,
    /// or a symbolic residual. `prepare` may build a row-local accelerator;
    /// `live` distinguishes a dead target from a declined proof.
    /// Representatives must cover the common exact byte partition. Work is
    /// charged before coalescing equal consecutive product edges.
    pub fn repeat_radius<S: Copy + Eq + std::hash::Hash, C, R>(
        &self,
        accepting: &[bool],
        source: S,
        representatives: &[u8],
        max_repetitions: u32,
        work_limit: usize,
        work: &mut RadiusSearchWork,
        context: &mut C,
        mut prepare: impl FnMut(&mut C, S) -> Option<R>,
        mut step: impl FnMut(&mut C, &R, S, u8) -> Option<S>,
        mut live: impl FnMut(&mut C, S) -> Option<bool>,
    ) -> Option<u32> {
        let mut best = FxHashMap::default();
        let mut queue = VecDeque::from([(self.start, source, 0u32)]);
        best.insert((self.start, source), 0);
        let mut first_bad = max_repetitions.saturating_add(1);
        while let Some((p, q, completed)) = queue.pop_front() {
            // Any productive outgoing edge either completes the next atom
            // immediately or can reach its first accepting state. The
            // shortest completion therefore always costs exactly one atom.
            let shortest = completed.saturating_add(1);
            if best.get(&(p, q)).copied() != Some(completed)
                || shortest >= first_bad || shortest > max_repetitions
            {
                continue;
            }
            let row = prepare(context, q)?;
            work.states += 1;
            let mut previous_edge = None;
            for &byte in representatives {
                let class = self.byte_to_class[byte as usize] as usize;
                let p_next = *self.transitions.get(p as usize * self.width + class)?;
                if !self.productive.get(p_next as usize).copied().unwrap_or(false) {
                    continue;
                }
                let Some(&accepting) = accepting.get(p_next as usize) else { continue; };
                let cost = u32::from(accepting);
                let next = completed.saturating_add(cost);
                work.edges = work.edges.saturating_add(1);
                if work.edges > work_limit {
                    return None;
                }
                let target = step(context, &row, q, byte);
                let edge = (p_next, target);
                if previous_edge == Some(edge) {
                    continue;
                }
                previous_edge = Some(edge);
                if let Some(q_next) = target {
                    if live(context, q_next)? {
                        let key = (p_next, q_next);
                        if next < best.get(&key).copied().unwrap_or(u32::MAX) {
                            best.insert(key, next);
                            if cost == 0 {
                                queue.push_front((p_next, q_next, next));
                            } else {
                                queue.push_back((p_next, q_next, next));
                            }
                        }
                        continue;
                    }
                }
                first_bad = shortest;
                break;
            }
        }
        Some(first_bad.saturating_sub(1).min(max_repetitions))
    }
}

/// Observe the successive nonempty images of a byte segment. The observer
/// decides which facts to retain (existential matches, latest finalizer
/// positions, or residual demand). Its rejection, like a dead transition,
/// means the caller has no continuation to publish. Observations already
/// emitted remain valid even when the final image is dead.
#[inline]
pub fn scan_segment<C, S>(
    context: &mut C,
    mut state: S,
    bytes: &[u8],
    mut step: impl FnMut(&mut C, S, u8) -> Option<S>,
    mut observe: impl FnMut(&mut C, &S, usize) -> bool,
) -> (Option<S>, usize) {
    for (index, &byte) in bytes.iter().enumerate() {
        let width = index + 1;
        let Some(next) = step(context, state, byte) else {
            return (None, width);
        };
        if !observe(context, &next, width) {
            return (None, width);
        }
        state = next;
    }
    (Some(state), bytes.len())
}

/// An exact byte action on the represented alphabet. Dense physical rows and
/// finite-vocabulary quotient rows differ only in their column map. The rows
/// always exist; derived transposes must never stand in for missing topology.
#[derive(Debug, Clone)]
pub struct ByteRows<C = u32> {
    pub values: Arc<[C]>,
    pub byte_to_column: [u8; 256],
    pub width: usize,
}

fn column_count(classes: &[u8; 256]) -> usize {
    checked_column_count(classes).expect("byte classes must be contiguous")
}

fn checked_column_count(classes: &[u8; 256]) -> Option<usize> {
    let mut seen = [false; 256];
    let mut width = 0;
    for &class in classes {
        let index = class as usize;
        seen[index] = true;
        width = width.max(index + 1);
    }
    seen[..width].iter().all(|&present| present).then_some(width)
}

// Serialize the class map and cells only. Width is a checked derivative of
// the map, never a second wire authority.
impl<C: serde::Serialize> serde::Serialize for ByteRows<C> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&(&self.byte_to_column[..], &self.values), serializer)
    }
}

impl<'de, C: serde::Deserialize<'de>> serde::Deserialize<'de> for ByteRows<C> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let (classes, values) = <(Vec<u8>, Arc<[C]>) as serde::Deserialize>::deserialize(deserializer)?;
        let byte_to_column = classes.try_into().map_err(|_| D::Error::custom("invalid byte class map length"))?;
        let width = checked_column_count(&byte_to_column)
            .ok_or_else(|| D::Error::custom("noncontiguous byte classes"))?;
        if values.len() % width != 0 {
            return Err(D::Error::custom("invalid byte row cell count"));
        }
        Ok(Self { values, byte_to_column, width })
    }
}

pub fn column_representatives(classes: &[u8; 256]) -> Vec<u8> {
    let width = column_count(classes);
    let mut representatives = vec![0; width];
    for byte in (0..=255u8).rev() {
        representatives[classes[byte as usize] as usize] = byte;
    }
    representatives
}

/// Give every relevant byte a column, reserving zero for the unused domain.
/// A wider alphabet can use the dense representation without expansion.
pub fn conservative_byte_classes(relevant: &[bool; 256]) -> Option<[u8; 256]> {
    if relevant.iter().filter(|&&active| active).count() >= 255 {
        return None;
    }
    let mut classes = [0; 256];
    let mut next = 1u8;
    for (byte, &active) in relevant.iter().enumerate() {
        if active {
            classes[byte] = next;
            next += 1;
        }
    }
    Some(classes)
}

/// Exact column refinement. Each live row splits current classes by target;
/// absent edges retain the dead subgroup. At most 256 classes can exist.
struct ColumnPartition {
    classes: [u8; 256],
    sizes: [u16; 256],
    relevant: [bool; 256],
    next: usize,
    limit: usize,
    groups: rustc_hash::FxHashMap<(u8, u32), u8>,
}

impl ColumnPartition {
    fn new(relevant: &[bool; 256], reserve_unobserved: bool) -> Self {
        let offset = usize::from(reserve_unobserved);
        let count = relevant.iter().filter(|&&yes| yes).count();
        let mut sizes = [0; 256];
        sizes[offset] = count as u16;
        Self {
            classes: relevant.map(|yes| if yes { offset as u8 } else { 0 }),
            sizes,
            relevant: *relevant,
            next: offset + usize::from(count != 0),
            limit: offset + count,
            groups: Default::default(),
        }
    }

    fn complete(&self) -> bool { self.next == self.limit }

    fn refine(&mut self, edges: impl IntoIterator<Item = (u8, u32)>) {
        if self.complete() { return; }
        // At most one edge per byte; singleton classes need no more work.
        let mut live = [(0u8, 0u8, 0u32); 256];
        let mut len = 0;
        let mut counts = [0u16; 256];
        let mut first = [u32::MAX; 256];
        let mut mixed = [false; 256];
        for (byte, target) in edges {
            let class = self.classes[byte as usize];
            if self.relevant[byte as usize] && target != u32::MAX && self.sizes[class as usize] > 1 {
                live[len] = (byte, class, target);
                len += 1;
                let index = class as usize;
                if counts[index] == 0 { first[index] = target; }
                else { mixed[index] |= first[index] != target; }
                counts[index] += 1;
            }
        }
        if len == 0 { return; }
        // The first live subgroup can keep its ID only when no byte is dead.
        let mut can_retain: [bool; 256] = std::array::from_fn(|class|
            counts[class] == self.sizes[class]);
        let unchanged: [bool; 256] = std::array::from_fn(|class|
            !mixed[class] && can_retain[class]);
        self.groups.clear();
        for &(byte, old, target) in &live[..len] {
            if unchanged[old as usize] {
                continue;
            }
            let class = if let Some(&class) = self.groups.get(&(old, target)) {
                class
            } else {
                let class = if std::mem::take(&mut can_retain[old as usize]) {
                    old
                } else {
                    let new = u8::try_from(self.next).expect("byte class domain");
                    self.next += 1;
                    new
                };
                self.groups.insert((old, target), class);
                class
            };
            if class != old {
                self.sizes[old as usize] -= 1;
                self.sizes[class as usize] += 1;
                self.classes[byte as usize] = class;
            }
        }
    }
}

/// One congruence for the concatenated exact observations of several lexers.
pub fn exact_byte_classes_for_tokenizers(tokenizers: &[&Tokenizer], relevant: &[bool; 256]) -> [u8; 256] {
    let mut partition = ColumnPartition::new(relevant, relevant.iter().any(|&yes| !yes));
    for tokenizer in tokenizers {
        for state in 0..tokenizer.num_states() {
            if partition.complete() { return partition.classes; }
            partition.refine(tokenizer.transitions_from(state));
        }
    }
    partition.classes
}

pub fn compute_tokenizer_byte_classes(tokenizer: &Tokenizer) -> [u8; 256] {
    exact_byte_classes_for_tokenizers(&[tokenizer], &[true; 256])
}

impl ByteRows {
    /// Build an exact scalar action from sparse live edges and a lookup of
    /// that same action. Only one representative per resulting class is
    /// materialized; the refinement scratch is bounded by the byte alphabet.
    pub fn from_sparse_rows<I: IntoIterator<Item = (u8, u32)>>(
        states: usize,
        edges: impl Fn(u32) -> I,
        step: impl Fn(u32, u8) -> u32,
    ) -> Self {
        let mut partition = ColumnPartition::new(&[true; 256], false);
        for state in 0..states as u32 {
            if partition.complete() {
                break;
            }
            partition.refine(edges(state));
        }
        let classes = partition.classes;
        let representatives = column_representatives(&classes);
        let mut values = Vec::with_capacity(states.checked_mul(representatives.len()).expect("byte row domain"));
        for state in 0..states as u32 {
            values.extend(representatives.iter().map(|&byte| step(state, byte)));
        }
        Self::new(Arc::from(values), classes)
    }

    /// Exact physical action, independent of any finite token alphabet.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        ByteRows::from_tokenizer_mapped(tokenizer, |target| target)
    }

    /// Rows in the supplied source order, with unchanged target coordinates.
    /// The caller owns the original-state to selected-row map.
    pub fn from_tokenizer_subset(tokenizer: &Tokenizer, states: &[u32]) -> Self {
        ByteRows::from_tokenizer_states_mapped(tokenizer, Some(states), |target| target)
    }
}

impl<C: Copy + PartialEq> ByteRows<C> {
    pub fn has_valid_shape(&self) -> bool {
        checked_column_count(&self.byte_to_column) == Some(self.width)
            && self.values.len() % self.width == 0
    }

    /// Encode the exact physical action in a different cell width without
    /// materializing a second u32 slab. The encoding must be a function of
    /// the target (including the dead sentinel), never of the source byte.
    pub fn from_tokenizer_mapped(tokenizer: &Tokenizer, encode: impl Fn(u32) -> C + Sync) -> Self
    where C: Send + Sync {
        Self::from_tokenizer_states_mapped(tokenizer, None, encode)
    }

    fn from_tokenizer_states_mapped(
        tokenizer: &Tokenizer,
        selected: Option<&[u32]>,
        encode: impl Fn(u32) -> C + Sync,
    ) -> Self
    where C: Send + Sync {
        let virtual_rows = tokenizer.has_any_virtual_runtime();
        let states = selected.map_or(tokenizer.num_states() as usize, <[u32]>::len);
        let source = |row: usize| selected.map_or(row as u32, |ids| ids[row]);
        let classes = if virtual_rows {
            std::array::from_fn(|byte| byte as u8)
        } else {
            let mut partition = ColumnPartition::new(&[true; 256], false);
            for row in 0..states {
                if partition.complete() { break; }
                partition.refine(tokenizer.transitions_from(source(row)));
            }
            partition.classes
        };
        let representatives = column_representatives(&classes);
        let width = representatives.len();
        use rayon::prelude::*;
        let mut values = vec![encode(u32::MAX); states.checked_mul(width).expect("byte row domain")];
        let build = |(row, output): (usize, &mut [C])| {
            let state = source(row);
            if virtual_rows || width >= 32 {
                let mut raw = [u32::MAX; 256];
                tokenizer.fill_transition_row(state, &mut raw);
                for (cell, &byte) in output.iter_mut().zip(&representatives) {
                    *cell = encode(raw[byte as usize]);
                }
            } else {
                for (cell, &byte) in output.iter_mut().zip(&representatives) {
                    *cell = encode(tokenizer.get_transition(state, byte));
                }
            }
        };
        if states >= 1024 && rayon::current_num_threads() > 1 {
            values.par_chunks_mut(width).enumerate().for_each(build);
        } else {
            values.chunks_mut(width).enumerate().for_each(build);
        }
        Self::new(Arc::from(values), classes)
    }

    pub fn dense(values: Arc<[C]>) -> Self {
        Self::new(values, std::array::from_fn(|byte| byte as u8))
    }

    pub fn new(values: Arc<[C]>, byte_to_column: [u8; 256]) -> Self {
        let width = column_count(&byte_to_column);
        assert_eq!(values.len() % width, 0, "invalid byte rows");
        Self { values, byte_to_column, width }
    }

    pub fn num_states(&self) -> usize {
        self.values.len() / self.width
    }

    #[inline]
    pub fn row(&self, state: usize) -> &[C] {
        let base = state * self.width;
        &self.values[base..base + self.width]
    }

    #[inline]
    pub fn trans(&self, state: usize, byte: usize) -> C {
        self.values[state * self.width + self.byte_to_column[byte] as usize]
    }

    pub fn same_topology(&self, other: &Self) -> bool {
        self.byte_to_column == other.byte_to_column
            && (Arc::ptr_eq(&self.values, &other.values) || self.values == other.values)
    }
}

impl ByteRows {
    /// Exact quotient after projecting targets. Refine one representative
    /// per already equal source column, then expand only the byte map.
    pub fn observed_classes(&self, relevant: &[bool; 256], project: impl Fn(usize, u32) -> u32) -> [u8; 256] {
        let mut by_column = [None; 256];
        let mut selected = [false; 256];
        for byte in (0..=255u8).rev() {
            if relevant[byte as usize] {
                by_column[self.byte_to_column[byte as usize] as usize] = Some(byte);
            }
        }
        let columns: Vec<_> = by_column.iter().enumerate()
            .filter_map(|(column, &byte)| byte.map(|byte| {
                selected[byte as usize] = true;
                (column, byte)
            })).collect();
        let mut partition = ColumnPartition::new(&selected, relevant.iter().any(|&yes| !yes));
        for (state, row) in self.values.chunks_exact(self.width).enumerate() {
            if partition.complete() { break; }
            partition.refine(columns.iter().map(|&(column, byte)| (byte, project(state, row[column]))));
        }
        std::array::from_fn(|byte| {
            if relevant[byte] {
                let representative = by_column[self.byte_to_column[byte] as usize].unwrap();
                partition.classes[representative as usize]
            } else { 0 }
        })
    }

    /// Inspect a compressed transition once, not every byte it represents.
    pub fn self_loop_byte_sets(&self, relevant: &[bool; 256]) -> Vec<crate::ds::u8set::U8Set> {
        use crate::ds::u8set::U8Set;
        let mut by_column = vec![U8Set::empty(); self.width];
        for byte in 0..=255u8 {
            if relevant[byte as usize] {
                by_column[self.byte_to_column[byte as usize] as usize].insert(byte);
            }
        }
        self.values.chunks_exact(self.width).enumerate().map(|(state, row)| {
            let mut result = U8Set::empty();
            for (&target, &bytes) in row.iter().zip(&by_column) {
                if target == state as u32 { result |= bytes; }
            }
            result
        }).collect()
    }

    /// Repack the entire represented action. The caller must have proved
    /// equality of the source columns for every pair of bytes in a class.
    /// This does not turn a finite-alphabet source into a physical lexer.
    pub fn repack(&self, classes: &[u8; 256], transposed: bool) -> Arc<[u32]> {
        self.repack_relevant(classes, &[true; 256], transposed)
    }

    /// Repack a certified byte partition on an explicit observation domain.
    /// Classes must be contiguous; only pairs of observed bytes in each class
    /// must have equal source actions. Classes with no observed byte are dead.
    /// In particular the unused finite-vocabulary catch-all cannot acquire the
    /// action of an arbitrary unobserved physical byte.
    pub fn repack_relevant(
        &self, classes: &[u8; 256], relevant: &[bool; 256], transposed: bool,
    ) -> Arc<[u32]> {
        let width = column_count(classes);
        let mut representatives = vec![None; width];
        for byte in (0..=255u8).rev() {
            if relevant[byte as usize] {
                representatives[classes[byte as usize] as usize] = Some(byte);
            }
        }
        if !transposed && self.byte_to_column == *classes {
            let unused = representatives.iter().enumerate()
                .filter_map(|(class, representative)| representative.is_none().then_some(class))
                .collect::<Vec<_>>();
            if unused.is_empty() || self.values.chunks_exact(width)
                .all(|row| unused.iter().all(|&class| row[class] == u32::MAX))
            {
                return Arc::clone(&self.values);
            }
        }
        let states = self.num_states();
        let mut values = vec![u32::MAX; states * width];
        let columns = representatives.iter().enumerate()
            .filter_map(|(class, byte)| byte.map(|b| (class, self.byte_to_column[b as usize] as usize)))
            .collect::<Vec<_>>();
        for state in 0..states {
            let row = self.row(state);
            for &(class, source_column) in &columns {
                let index = if transposed { class * states + state } else { state * width + class };
                values[index] = row[source_column];
            }
        }
        Arc::from(values)
    }
}


/// Candidate-only hash index for an exact interner. The caller owns each
/// canonical record and supplies its equality predicate; hash collisions
/// never establish identity. Supports compact IDs and disjoint ID spaces.
#[derive(Debug, Clone, Default)]
pub struct ExactHashIndex<I = u32> {
    buckets: rustc_hash::FxHashMap<u64, smallvec::SmallVec<[I; 1]>>,
}

impl<I: Copy> ExactHashIndex<I> {
    #[inline]
    pub fn hash<Q: std::hash::Hash + ?Sized>(key: &Q) -> u64 {
        use std::hash::Hasher;
        let mut hasher = rustc_hash::FxHasher::default();
        key.hash(&mut hasher);
        hasher.finish()
    }

    #[inline]
    pub fn find(&self, hash: u64, mut equal: impl FnMut(I) -> bool) -> Option<I> {
        self.buckets.get(&hash)?.iter().copied().find(|&id| equal(id))
    }

    #[inline]
    pub fn find_last(&self, hash: u64, mut equal: impl FnMut(I) -> bool) -> Option<I> {
        self.buckets.get(&hash)?.iter().rev().copied().find(|&id| equal(id))
    }

    pub fn reserve(&mut self, additional: usize) {
        self.buckets.reserve(additional);
    }

    #[inline]
    pub fn insert(&mut self, hash: u64, id: I) {
        self.buckets.entry(hash).or_default().push(id);
    }

    pub fn clear(&mut self) { self.buckets.clear(); }
}

/// Exact interning of sequences. The hash index owns only candidate IDs;
/// a row has one allocation, and collisions are resolved by full equality.
/// Dense singleton indexing is optional and is used for raw state IDs.
#[derive(Default)]
pub struct SliceInterner<T> {
    ids_by_hash: ExactHashIndex,
    configs: Vec<Box<[T]>>,
    singleton_ids: Vec<u32>,
}

pub type ConfigInterner = SliceInterner<u32>;

impl<T> std::ops::Deref for SliceInterner<T> {
    type Target = [Box<[T]>];
    fn deref(&self) -> &Self::Target { &self.configs }
}

impl<T: Copy + Default + Eq + std::hash::Hash + TryInto<usize>> SliceInterner<T> {
    /// Dense singleton indexing is useful for scanners seeded at every raw
    /// state; sparse powerset consumers keep the ordinary hash-only layout.
    pub fn with_singletons(state_count: usize) -> Self {
        Self { singleton_ids: vec![u32::MAX; state_count], ..Self::default() }
    }

    fn intern_singleton(&mut self, state: T) -> Option<u32> {
        let index = state.try_into().ok()?;
        let existing = *self.singleton_ids.get(index)?;
        if existing != u32::MAX { return Some(existing); }
        let id = u32::try_from(self.configs.len()).expect("configuration ID overflow");
        assert_ne!(id, u32::MAX, "configuration ID exhausted");
        self.configs.push(Box::new([state]));
        self.singleton_ids[index] = id;
        Some(id)
    }

    fn hash(states: &[T]) -> u64 {
        ExactHashIndex::<u32>::hash(states)
    }

    fn lookup(&self, hash: u64, states: &[T]) -> Option<u32> {
        self.ids_by_hash.find(hash, |id| self.configs[id as usize].as_ref() == states)
    }

    fn insert(&mut self, hash: u64, states: Box<[T]>) -> u32 {
        let id = u32::try_from(self.configs.len()).expect("configuration ID overflow");
        assert_ne!(id, u32::MAX, "configuration ID exhausted");
        self.configs.push(states);
        self.ids_by_hash.insert(hash, id);
        id
    }

    /// Query the canonical state-set identity without publishing a row.
    /// Bounded observers can admit a new configuration only after their
    /// independent state and memory budgets have been checked.
    pub fn find(&self, states: &[T]) -> Option<u32> {
        if let [state] = states {
            if let Some(&id) = (*state).try_into().ok().and_then(|index|self.singleton_ids.get(index)) {
                return (id != u32::MAX).then_some(id);
            }
        }
        self.lookup(Self::hash(states), states)
    }

    pub fn intern(&mut self, states: Vec<T>) -> u32 {
        self.intern_owned(states)
    }

    pub fn intern_boxed(&mut self, states: Box<[T]>) -> u32 {
        self.intern_owned(states)
    }

    fn intern_owned(&mut self, states: impl AsRef<[T]> + Into<Box<[T]>>) -> u32 {
        if let [state] = states.as_ref() {
            if let Some(id) = self.intern_singleton(*state) { return id; }
        }
        let hash = Self::hash(states.as_ref());
        if let Some(id) = self.lookup(hash, states.as_ref()) { return id; }
        self.insert(hash, states.into())
    }

    pub fn intern_slice(&mut self, states: &[T]) -> u32 {
        if let [state] = states {
            if let Some(id) = self.intern_singleton(*state) { return id; }
        }
        let hash = Self::hash(states);
        if let Some(id) = self.lookup(hash, states) { return id; }
        self.insert(hash, states.into())
    }

    pub fn into_configs(self) -> Vec<Box<[T]>> { self.configs }
}

#[derive(Debug, Clone)]
pub enum AdaptiveByteMemo<const UNKNOWN: u32 = { u32::MAX - 1 }> {
    Sparse(smallvec::SmallVec<[(u8, u32); 8]>),
    Dense(Box<[u32; 256]>),
}

impl<const UNKNOWN: u32> Default for AdaptiveByteMemo<UNKNOWN> {
    fn default() -> Self {
        Self::Sparse(smallvec::SmallVec::new())
    }
}

impl<const UNKNOWN: u32> AdaptiveByteMemo<UNKNOWN> {

    #[inline]
    pub fn get(&self, byte: u8) -> Option<u32> {
        match self {
            Self::Sparse(cells) => cells.iter().find_map(|&(b, value)| (b == byte).then_some(value)),
            Self::Dense(row) => {
                let value = row[byte as usize];
                (value != UNKNOWN).then_some(value)
            }
        }
    }

    pub fn insert(&mut self, byte: u8, value: u32) {
        match self {
            Self::Sparse(cells) => {
                if let Some((_, existing)) = cells.iter_mut().find(|(b, _)| *b == byte) {
                    *existing = value;
                } else if cells.len() < 8 {
                    cells.push((byte, value));
                } else {
                    let mut dense = Box::new([UNKNOWN; 256]);
                    for &(b, v) in cells.iter() {
                        dense[b as usize] = v;
                    }
                    dense[byte as usize] = value;
                    *self = Self::Dense(dense);
                }
            }
            Self::Dense(row) => row[byte as usize] = value,
        }
    }
}

/// A lazy exact configuration action. The caller supplies the byte domain
/// and, optionally, a physical-column equivalence proof. Bytes outside that
/// domain may still be evaluated but cannot read or write a memo row.
/// Observed configurations have a single canonical ID and one transition row.
pub struct ConfigActionCache {
    configs: ConfigInterner,
    byte_slot: [u16; 256],
    width: usize,
    transitions: ConfigMemoRows,
}

enum ConfigMemoRows {
    Flat(Vec<u32>),
    Lazy(Vec<AdaptiveByteMemo>),
    Sparse(rustc_hash::FxHashMap<(u32, u8), u32>),
}

impl ConfigActionCache {
    pub const DEAD: u32 = u32::MAX;
    const UNKNOWN: u32 = u32::MAX - 1;

    pub fn new(
        bytes: impl IntoIterator<Item = u8>,
        physical_class: impl Fn(u8) -> usize,
        singleton_state_count: Option<usize>,
    ) -> Self {
        Self::new_with_layout(bytes, physical_class, singleton_state_count, ConfigMemoRows::Flat(Vec::new()))
    }

    pub fn new_lazy(
        bytes: impl IntoIterator<Item = u8>,
        physical_class: impl Fn(u8) -> usize,
    ) -> Self {
        Self::new_with_layout(bytes, physical_class, None, ConfigMemoRows::Lazy(Vec::new()))
    }

    /// Sparse edge retention for bounded observations with few visited cells
    /// per configuration. The caller can cap actual inserted cells instead
    /// of allocating a full-width row on its first observed transition.
    pub fn new_sparse(
        bytes: impl IntoIterator<Item = u8>,
        physical_class: impl Fn(u8) -> usize,
    ) -> Self {
        Self::new_with_layout(bytes, physical_class, None, ConfigMemoRows::Sparse(Default::default()))
    }

    fn new_with_layout(
        bytes: impl IntoIterator<Item = u8>,
        physical_class: impl Fn(u8) -> usize,
        singleton_state_count: Option<usize>,
        mut transitions: ConfigMemoRows,
    ) -> Self {
        let mut byte_slot = [u16::MAX; 256];
        let mut physical_slots = [u16::MAX; 256];
        let mut width = 0usize;
        for byte in bytes {
            let slot = &mut physical_slots[physical_class(byte)];
            if *slot == u16::MAX {
                *slot = width as u16;
                width += 1;
            }
            byte_slot[byte as usize] = *slot;
        }
        let configs = singleton_state_count.map_or_else(
            ConfigInterner::default, ConfigInterner::with_singletons,
        );
        if let ConfigMemoRows::Flat(rows) = &mut transitions {
            rows.reserve(singleton_state_count.unwrap_or(0).saturating_mul(width));
        }
        Self { configs, byte_slot, width, transitions }
    }

    pub fn configs(&self) -> &ConfigInterner { &self.configs }

    fn publish_config(&mut self, before: usize, id: u32) -> (u32, bool) {
        assert!(id < Self::UNKNOWN, "configuration ID exhausted");
        let inserted = self.configs.len() != before;
        if inserted {
            match &mut self.transitions {
                ConfigMemoRows::Flat(rows) => rows.resize(self.configs.len() * self.width, Self::UNKNOWN),
                ConfigMemoRows::Lazy(rows) => rows.resize_with(self.configs.len(), AdaptiveByteMemo::default),
                ConfigMemoRows::Sparse(_) => {},
            }
        }
        (id, inserted)
    }

    pub fn intern(&mut self, mut states: Vec<u32>) -> (u32, bool) {
        states.sort_unstable();
        states.dedup();
        self.intern_canonical(states)
    }

    /// Take ownership of an already sorted, deduplicated configuration.
    pub fn intern_canonical(&mut self, states: Vec<u32>) -> (u32, bool) {
        if states.is_empty() { return (Self::DEAD, false); }
        debug_assert!(states.windows(2).all(|w| w[0] < w[1]));
        let before = self.configs.len();
        let id = self.configs.intern(states);
        self.publish_config(before, id)
    }

    /// Only use for a sorted, deduplicated configuration.
    pub fn intern_canonical_slice(&mut self, states: &[u32]) -> (u32, bool) {
        if states.is_empty() { return (Self::DEAD, false); }
        debug_assert!(states.windows(2).all(|w| w[0] < w[1]));
        let before = self.configs.len();
        let id = self.configs.intern_slice(states);
        self.publish_config(before, id)
    }

    #[inline]
    fn column(&self, byte: u8) -> Option<usize> {
        let slot = self.byte_slot[byte as usize];
        (slot != u16::MAX).then_some(slot as usize)
    }

    #[inline]
    pub fn get(&self, state: u32, byte: u8) -> Option<u32> {
        let column = self.column(byte)?;
        let target = match &self.transitions {
            ConfigMemoRows::Flat(rows) => rows[state as usize * self.width + column],
            ConfigMemoRows::Lazy(rows) => rows[state as usize].get(column as u8)?,
            ConfigMemoRows::Sparse(rows) => *rows.get(&(state, column as u8))?,
        };
        (target != Self::UNKNOWN).then_some(target)
    }

    #[inline]
    pub fn set(&mut self, state: u32, byte: u8, target: u32) {
        let Some(column) = self.column(byte) else { return; };
        match &mut self.transitions {
            ConfigMemoRows::Flat(rows) => rows[state as usize * self.width + column] = target,
            ConfigMemoRows::Lazy(rows) => rows[state as usize].insert(column as u8, target),
            ConfigMemoRows::Sparse(rows) => { rows.insert((state, column as u8), target); }
        }
    }
}

/// Source-pinned, unrestricted epsilon action shared by lexical observations.
/// Boundary pruning may supply a nonclosed set; the closed bit is only an
/// acceleration certificate, not part of its semantic identity. Every byte
/// step denotes closure(move(closure(S), byte)).
pub struct LexicalStateAction<'a> {
    tokenizer: &'a Tokenizer,
    memo: ConfigActionCache,
    closed: Vec<bool>,
    finalizers: Vec<Option<Box<[(TerminalID, u32)]>>>,
    raw_start: Vec<u32>,
}

impl<'a> LexicalStateAction<'a> {
    pub fn new(tokenizer: &'a Tokenizer) -> Self {
        Self {
            tokenizer,
            memo: ConfigActionCache::new_lazy(0..=u8::MAX, |byte| byte as usize),
            closed: Vec::new(),
            finalizers: Vec::new(),
            raw_start: vec![ConfigActionCache::DEAD; tokenizer.num_states() as usize],
        }
    }

    pub fn states(&self, config: u32) -> &[u32] {
        if config == ConfigActionCache::DEAD { &[] }
        else { &self.memo.configs()[config as usize] }
    }

    /// Ordered, unrestricted terminal/end-state relation of a configuration.
    /// Consumers independently project active labels or forget endpoints.
    pub fn finalizers(&mut self, config: u32) -> &[(TerminalID, u32)] {
        if config == ConfigActionCache::DEAD { return &[]; }
        let index = config as usize;
        if self.finalizers.len() <= index {
            self.finalizers.resize_with(index + 1, || None);
        }
        if self.finalizers[index].is_none() {
            let entries = self.states(config).iter().flat_map(|&state|
                self.tokenizer.matched_terminals_iter(state).map(move |terminal| (terminal, state))
            ).collect();
            self.finalizers[index] = Some(entries);
        }
        self.finalizers[index].as_deref().unwrap()
    }

    fn publish(&mut self, id: u32, inserted: bool, closed: bool) -> u32 {
        if id == ConfigActionCache::DEAD { return id; }
        if inserted { self.closed.push(closed); }
        else { self.closed[id as usize] |= closed; }
        id
    }

    /// Arbitrary projected roots may need closure again before their first
    /// byte. Their membership is preserved exactly for endpoint observations.
    pub fn intern_boundary(&mut self, states: &[u32]) -> u32 {
        let mut states = TokenizerStateSet::from_slice(states);
        states.sort_unstable();
        states.dedup();
        self.intern_sorted(&states, false)
    }

    fn intern_sorted(&mut self, states: &[u32], closed: bool) -> u32 {
        let (id, inserted) = self.memo.intern_canonical_slice(states);
        self.publish(id, inserted, closed)
    }

    pub fn start(&mut self, state: u32) -> u32 {
        let cached = self.raw_start[state as usize];
        if cached != ConfigActionCache::DEAD { return cached; }
        let mut closure = self.tokenizer.execute_from_state_end_only(&[], state);
        closure.sort_unstable();
        closure.dedup();
        let config = self.intern_sorted(&closure, true);
        self.raw_start[state as usize] = config;
        config
    }

    pub fn step(&mut self, config: u32, byte: u8) -> u32 {
        if config == ConfigActionCache::DEAD { return config; }
        if let Some(target) = self.memo.get(config, byte) { return target; }
        let target = if self.closed[config as usize] {
            // Preserve the lazy raw-closure cache: large disjoint lexers must
            // not materialize every singleton closure for a small trie.
            let mut direct = SmallVec::<[u32; 8]>::new();
            for &state in self.states(config) {
                if let Some(target) = self.tokenizer.step(state, byte) {
                    direct.push(target);
                }
            }
            direct.sort_unstable();
            direct.dedup();
            let mut closure = TokenizerStateSet::new();
            for state in direct {
                let config = self.start(state);
                closure.extend_from_slice(self.states(config));
            }
            closure.sort_unstable();
            closure.dedup();
            self.intern_sorted(&closure, true)
        } else {
            let mut closure = self.tokenizer.step_all(self.states(config), byte);
            closure.sort_unstable();
            closure.dedup();
            self.intern_sorted(&closure, true)
        };
        self.memo.set(config, byte, target);
        target
    }
}

/// Reusable exact epsilon-image accumulator. The caller selects the
/// observation domain and whether the source is already closed. In
/// particular a PM boundary projection may require re-closing the source.
pub struct EpsilonImageScratch {
    marks: Vec<u32>,
    generation: u32,
    targets: Vec<u32>,
}

impl EpsilonImageScratch {
    pub fn new(state_count: usize) -> Self {
        Self { marks: vec![0; state_count], generation: 0, targets: Vec::new() }
    }

    pub fn step(
        &mut self,
        config: &[u32],
        byte: u8,
        source_closed: bool,
        closures: &super::dfa::SingletonEpsilonClosures,
        active: Option<&[bool]>,
        transition: impl FnMut(u32, u8) -> u32,
    ) -> &[u32] {
        self.step_union(config, &[], byte, source_closed, closures, active, transition)
    }

    /// Union the already-closed additional image, not its preimage. This
    /// factors repeated reset transitions without changing the recurrence.
    pub fn step_union(
        &mut self,
        config: &[u32],
        extra: &[u32],
        byte: u8,
        source_closed: bool,
        closures: &super::dfa::SingletonEpsilonClosures,
        active: Option<&[bool]>,
        mut transition: impl FnMut(u32, u8) -> u32,
    ) -> &[u32] {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.marks.fill(0);
            self.generation = 1;
        }
        self.targets.clear();
        for &state in extra {
            if active.is_some_and(|a| !a[state as usize]) { continue; }
            let mark = &mut self.marks[state as usize];
            if *mark != self.generation {
                *mark = self.generation;
                self.targets.push(state);
            }
        }
        for &source in config {
            let sources = if source_closed {
                std::slice::from_ref(&source)
            } else {
                closures[source as usize].as_ref()
            };
            for &closed_source in sources {
                let target = transition(closed_source, byte);
                if target == u32::MAX { continue; }
                for &reachable in closures[target as usize].iter() {
                    if active.is_some_and(|a| !a[reachable as usize]) { continue; }
                    let mark = &mut self.marks[reachable as usize];
                    if *mark != self.generation {
                        *mark = self.generation;
                        self.targets.push(reachable);
                    }
                }
            }
        }
        self.targets.sort_unstable();
        &self.targets
    }
}
#[cfg(test)]
mod config_action_tests {
    use super::*;

    #[test]
    fn paired_alphabet_and_prefix_containment_preserve_unknown() {
        let representatives = paired_byte_representatives(
            |byte| byte % 2, |byte| byte % 3,
        );
        assert_eq!(representatives.as_slice(), &[0, 1, 2, 3, 4, 5]);
        let mut classes = [1; 256];
        classes[b'a' as usize] = 0;
        let slice = ByteSlice {
            start: 0, width: 2, byte_to_class: &classes,
            transitions: &[0, 1, 1, 1], productive: &[true, false],
        };
        let prove = |future, budget| {
            slice.is_transparent(
                0u32, b"ab", budget, &mut (),
                |_, state, byte| (byte == b'a').then_some(state),
                |_, _| future,
            )
        };
        assert!(slice.is_valid());
        assert_eq!(prove(Some(true), 1), Some(true));
        assert_eq!(prove(Some(false), 1), Some(false));
        assert_eq!(prove(None, 1), None);
        assert_eq!(prove(Some(true), 0), None);
    }

    #[test]
    fn atom_radius_counts_completions_not_bytes() {
        // The slice is (ab|c)+. Only entering state 2 completes an atom.
        let mut classes = [3; 256];
        classes[b'a' as usize] = 0;
        classes[b'b' as usize] = 1;
        classes[b'c' as usize] = 2;
        let slice = ByteSlice {
            start: 0,
            width: 4,
            byte_to_class: &classes,
            transitions: &[1, 3, 2, 3, 3, 2, 3, 3, 1, 3, 2, 3, 3, 3, 3, 3],
            productive: &[true, true, true, false],
        };
        let prove = |byte_limit: u32, work_limit: usize| {
            slice.repeat_radius(
                &[false, false, true, false],
                0u32, b"abcd", 3, work_limit, &mut RadiusSearchWork::default(), &mut (),
                |_, _| Some(()),
                |_, _, state, _| (state < byte_limit).then_some(state + 1),
                |_, _| Some(true),
            )
        };
        // At most two bytes per atom; the longest n-atom word is (ab)^n.
        for limit in 0..=6 {
            assert_eq!(prove(limit, 1000), Some((limit / 2).min(3)));
        }
        assert_eq!(prove(6, 0), None);
    }

    #[test]
    fn segment_observations_survive_dead_suffix_and_demand_stop() {
        let mut events = Vec::new();
        let step = |_: &mut Vec<(u32, usize)>, state, byte| match (state, byte) {
            (0, b'a') => Some(1),
            (1, b'b') => Some(2),
            _ => None,
        };
        let (end, scanned) = scan_segment(&mut events, 0, b"abx", step,
            |events, &state, width| {
                events.push((state, width));
                true
            });
        assert_eq!((end, scanned), (None, 3));
        assert_eq!(events, [(1, 1), (2, 2)]);
        events.clear();
        let (end, scanned) = scan_segment(&mut events, 0, b"abx", step,
            |events, &state, width| {
                events.push((state, width));
                false
            });
        assert_eq!((end, scanned), (None, 1));
        assert_eq!(events, [(1, 1)]);
        let (end, scanned) = scan_segment(&mut events, 0, b"ab", step, |_, _, _| true);
        assert_eq!((end, scanned), (Some(2), 2));
    }

    #[test]
    fn exact_byte_rows_match_physical_fill_for_nested_lexers() {
        use crate::automata::lexer::{ast::{bytes, choice, plus}, compile::{build_regex_monolithic, build_regex_partitioned}};
        let exprs = vec![bytes(b"abc"), plus(choice(vec![bytes(b"a"), bytes(b"bc")])), bytes(b"!ab")];
        let first = build_regex_monolithic(&exprs).into_tokenizer(3, None);
        let second = build_regex_partitioned(&exprs, &[0, 1, 2]).into_tokenizer(3, None);
        let (nested, _) = Tokenizer::disjoint_union_with_terminal_offsets(&[(&first, 0), (&second, 3)]);
        for tokenizer in [first, second, nested] {
            let rows = ByteRows::from_tokenizer(&tokenizer);
            assert_eq!(rows.num_states(), tokenizer.num_states() as usize);
            assert!(rows.width < 256);
            let selected = (0..tokenizer.num_states()).rev().filter(|state| state % 2 == 0).collect::<Vec<_>>();
            let subset = ByteRows::from_tokenizer_subset(&tokenizer, &selected);
            assert_eq!(subset.num_states(), selected.len());
            for (row, state) in selected.into_iter().enumerate() {
                let mut expected = [u32::MAX; 256];
                tokenizer.fill_transition_row(state, &mut expected);
                for (byte, target) in expected.into_iter().enumerate() {
                    assert_eq!(subset.trans(row, byte), target);
                }
            }
            for state in 0..tokenizer.num_states() {
                let mut expected = [u32::MAX; 256];
                tokenizer.fill_transition_row(state, &mut expected);
                for (byte, target) in expected.into_iter().enumerate() {
                    assert_eq!(rows.trans(state as usize, byte), target);
                }
            }
        }
    }

    #[test]
    fn sparse_byte_rows_roundtrip_and_reject_bad_shape() {
        let rows = ByteRows::from_sparse_rows(
            2,
            |state| [(b'a', state), (b'b', 1)].into_iter(),
            |state, byte| match byte {
                b'a' => state,
                b'b' => 1,
                _ => u32::MAX,
            },
        );
        assert_eq!(rows.width, 3);
        let restored: ByteRows = bincode::deserialize(&bincode::serialize(&rows).unwrap()).unwrap();
        assert!(restored.same_topology(&rows));
        for state in 0..2 {
            for byte in 0..256 {
                assert_eq!(rows.trans(state, byte), match byte as u8 {
                    b'a' => state as u32,
                    b'b' => 1,
                    _ => u32::MAX,
                });
            }
        }
        let mut malformed = rows.clone();
        malformed.byte_to_column[0] = 255;
        assert!(bincode::deserialize::<ByteRows>(&bincode::serialize(&malformed).unwrap()).is_err());
        let mut malformed = rows;
        malformed.values = Arc::from([0u32]);
        assert!(bincode::deserialize::<ByteRows>(&bincode::serialize(&malformed).unwrap()).is_err());
    }

    #[test]
    fn partition_refinement_matches_literal_projected_columns() {
        let rows = [
            [u32::MAX; 256],
            std::array::from_fn(|byte| (byte % 13) as u32),
            std::array::from_fn(|byte| if byte % 5 == 0 { u32::MAX } else { (byte % 7) as u32 }),
            std::array::from_fn(|byte| byte as u32),
        ];
        for count in 0..=rows.len() {
            let dense = ByteRows::dense(Arc::from(rows[..count].concat()));
            let all = [true; 256];
            let classes = dense.observed_classes(&all, |_, target| target);
            let compressed = ByteRows::new(dense.repack(&classes, false), classes);
            for relevant in [all, [false; 256], std::array::from_fn(|byte| byte % 3 == 0)] {
                let project = |state, target| if state == 3 || target == u32::MAX { u32::MAX } else { target % 3 };
                let actual = compressed.observed_classes(&relevant, project);
                column_count(&actual);
                for left in 0..256 {
                    if !relevant[left] {
                        assert_eq!(actual[left], 0);
                        continue;
                    }
                    for right in 0..256 {
                        if relevant[right] {
                            assert_eq!(actual[left] == actual[right],
                                (0..count).all(|state| project(state, rows[state][left]) == project(state, rows[state][right])));
                        }
                    }
                }
            }
        }
    }


    #[test]
    fn mask_rows_preserve_full_width_and_order() {
        let mut rows=SliceInterner::<u64>::default();
        let a=rows.intern(vec![1u64<<63,0]);
        let b=rows.intern_slice(&[0,1u64<<63]);
        let c=rows.intern(vec![1u64<<63]);
        assert_ne!(a,b);assert_ne!(a,c);assert_ne!(b,c);
        assert_eq!(rows.find(&[1u64<<63,0]),Some(a));
        assert_eq!(rows.intern_slice(&[0,1u64<<63]),b);
        assert_eq!(rows.len(),3);
    }

    #[test]
    fn exact_index_and_adaptive_rows_do_not_confuse_candidates_or_unknown_cells() {
        let mut index = ExactHashIndex::<u16>::default();
        index.insert(17, 3);
        index.insert(17, 7);
        assert_eq!(index.find(17, |id| id == 7), Some(7));
        assert_eq!(index.find(17, |id| id == 5), None);
        index.clear();
        assert_eq!(index.find(17, |_| true), None);

        let mut row = AdaptiveByteMemo::<{ u32::MAX - 1 }>::default();
        for byte in 0..8 {
            row.insert(byte, u32::from(byte));
        }
        row.insert(3, u32::MAX);
        assert!(matches!(&row, AdaptiveByteMemo::Sparse(_)));
        row.insert(255, 42);
        assert!(matches!(&row, AdaptiveByteMemo::Dense(_)));
        for byte in 0..8 {
            assert_eq!(row.get(byte), Some(if byte == 3 { u32::MAX } else { u32::from(byte) }));
        }
        assert_eq!(row.get(8), None);
        assert_eq!(row.get(255), Some(42));
    }

    #[test]
    fn memo_rows_share_only_proven_observed_columns() {
        let physical_class=|byte| if byte == b'b' || byte == b'd' { b'a' as usize } else { byte as usize };
        for mut cache in [ConfigActionCache::new([b'a', b'b', b'c'],physical_class,Some(8)),
            ConfigActionCache::new_lazy([b'a',b'b',b'c'],physical_class),
            ConfigActionCache::new_sparse([b'a',b'b',b'c'],physical_class)] {
        let (a, inserted) = cache.intern_canonical_slice(&[3]);
        assert!(inserted);
        assert_eq!(cache.intern(vec![3, 3]), (a, false));
        let (b, inserted) = cache.intern(vec![5, 1, 5]);
        assert!(inserted);
        assert_eq!(cache.configs()[b as usize].as_ref(), &[1, 5]);
        cache.set(a, b'a', b);
        assert_eq!(cache.get(a, b'b'), Some(b));
        assert_eq!(cache.get(a, b'c'), None);
        assert_eq!(cache.get(a, b'd'), None);
        cache.set(a, b'd', ConfigActionCache::DEAD);
        assert_eq!(cache.get(a, b'a'), Some(b));
        cache.set(b, b'c', ConfigActionCache::DEAD);
        assert_eq!(cache.get(b, b'c'), Some(ConfigActionCache::DEAD));
        assert_eq!(cache.intern(Vec::new()), (ConfigActionCache::DEAD, false));
        }
    }
}
