use crate::automata::lexer::Lexer;
use std::sync::{Arc, Mutex, Weak};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;
use std::thread::LocalKey;
use super::ConstraintData;

use crate::compiler::glr::accumulator::TerminalsDisallowed;
use crate::compiler::glr::parser::{
    ParserGSS, stacks_finished, stacks_finished_control_closed,
};
use crate::ds::bitset::BitSet;
use crate::ds::leveled_gss::GssSemanticKeyInterner;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use super::constraint::Constraint;

pub(crate) const LINEAR_STACK_RESERVE: usize = 64;
// Work buffers retain their tuned capacity; live sequence storage is smaller.
pub(crate) const INLINE_PARSER_STATE_CAPACITY: usize = 64;
pub(crate) const LIVE_FRONTIER_CAPACITY: usize = 4;
pub(crate) type FrontierEntries = SmallVec<[(u32, ParserGSS); LIVE_FRONTIER_CAPACITY]>;

/// Parser paths grouped by tokenizer state, stored inline for the common small
/// frontier. Entries remain sorted by tokenizer-state ID. The bounded flat
/// runtime may temporarily retain multiple single-stack entries with the same
/// key instead of materializing them into one allocating GSS; general paths
/// normalize equal-key entries when they need map semantics.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct ParserStateMap {
    pub(crate) entries: FrontierEntries,
}

impl std::fmt::Debug for ParserStateMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.entries.iter().map(|(k, v)| (k, v))).finish()
    }
}

impl ParserStateMap {
    pub(crate) fn singleton(key: u32, value: ParserGSS) -> Self {
        let mut entries = SmallVec::new();
        entries.push((key, value));
        Self { entries }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize { self.entries.len() }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool { self.entries.is_empty() }

    #[inline]
    pub(crate) fn clear(&mut self) { self.entries.clear(); }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&u32, &ParserGSS)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &ParserGSS> {
        self.entries.iter().map(|(_, value)| value)
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut ParserGSS> {
        self.entries.iter_mut().map(|(_, value)| value)
    }

    #[inline]
    pub(crate) fn keys(&self) -> impl Iterator<Item = &u32> {
        self.entries.iter().map(|(key, _)| key)
    }

    fn equal_range(&self, key: u32) -> std::ops::Range<usize> {
        let start = self.entries.partition_point(|(entry_key, _)| *entry_key < key);
        let end = self.entries.partition_point(|(entry_key, _)| *entry_key <= key);
        start..end
    }

    /// Return the sole entry for `key`. A duplicate-key flat frontier is not a
    /// map value and deliberately returns `None` so map-only optimizations fall
    /// back rather than observing just one parser alternative.
    pub(crate) fn get(&self, key: &u32) -> Option<&ParserGSS> {
        let range = self.equal_range(*key);
        (range.len() == 1).then(|| &self.entries[range.start].1)
    }

    pub(crate) fn get_mut(&mut self, key: &u32) -> Option<&mut ParserGSS> {
        let range = self.equal_range(*key);
        if range.len() != 1 {
            return None;
        }
        Some(&mut self.entries[range.start].1)
    }

    pub(crate) fn values_for_key(&self, key: u32) -> impl Iterator<Item = &ParserGSS> {
        let range = self.equal_range(key);
        self.entries[range].iter().map(|(_, value)| value)
    }

    pub(crate) fn has_duplicate_keys(&self) -> bool {
        self.entries.windows(2).any(|pair| pair[0].0 == pair[1].0)
    }

    /// Materialize duplicate-key flat alternatives into one GSS per tokenizer
    /// state. This is the explicit boundary between the bounded allocation-free
    /// representation and general map/GSS algorithms.
    pub(crate) fn normalize_duplicate_keys(&mut self) {
        if !self.has_duplicate_keys() {
            return;
        }
        let old = std::mem::take(&mut self.entries);
        for (key, value) in old {
            self.merge_insert(key, value);
        }
    }

    /// Map-style insertion. Any bounded flat alternatives already stored under
    /// this key are merged into the returned old value before replacement.
    pub(crate) fn insert(&mut self, key: u32, value: ParserGSS) -> Option<ParserGSS> {
        let range = self.equal_range(key);
        if range.is_empty() {
            self.entries.insert(range.start, (key, value));
            return None;
        }

        let mut old = std::mem::replace(&mut self.entries[range.start].1, value);
        for _ in range.start + 1..range.end {
            let (_, duplicate) = self.entries.remove(range.start + 1);
            old = old.merge(&duplicate);
        }
        Some(old)
    }

    pub(crate) fn pop_first(&mut self) -> Option<(u32, ParserGSS)> {
        (!self.entries.is_empty()).then(|| self.entries.remove(0))
    }

    pub(crate) fn merge_insert(&mut self, key: u32, mut value: ParserGSS) {
        let range = self.equal_range(key);
        if range.is_empty() {
            self.entries.insert(range.start, (key, value));
            return;
        }
        for _ in range.clone() {
            let (_, existing) = self.entries.remove(range.start);
            value = value.merge(&existing);
        }
        self.entries.insert(range.start, (key, value));
    }

    /// Insert one correlated flat alternative without merging equal keys.
    ///
    /// This is the relation-preserving counterpart to `merge_insert`: callers
    /// use it when the same tokenizer state is paired with distinct parser
    /// languages that must remain separate for a later lexer transition.
    pub(crate) fn insert_flat_alternative(&mut self, key: u32, value: ParserGSS) {
        let index = self.entries.partition_point(|(entry_key, _)| *entry_key <= key);
        self.entries.insert(index, (key, value));
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&u32, &mut ParserGSS) -> bool) {
        let mut index = 0;
        while index < self.entries.len() {
            let should_keep = {
                let (key, value) = &mut self.entries[index];
                keep(key, value)
            };
            if should_keep {
                index += 1;
            } else {
                self.entries.remove(index);
            }
        }
    }

    /// Replace the sole tokenizer-state key without moving or reallocating its GSS.
    pub(crate) fn replace_single_key(&mut self, key: u32) -> bool {
        self.replace_single_keys(std::slice::from_ref(&key))
    }

    /// Associate the sole existing GSS with a small sorted set of tokenizer
    /// states. Arc clones are allocation-free; the vector may spill independently.
    pub(crate) fn replace_single_keys(&mut self, keys: &[u32]) -> bool {
        if self.entries.len() != 1 || keys.is_empty() {
            return false;
        }
        if keys.windows(2).any(|pair| pair[0] >= pair[1]) {
            return false;
        }
        let (_, gss) = self.entries.pop().unwrap();
        self.entries.reserve(keys.len());
        for &key in &keys[..keys.len() - 1] {
            self.entries.push((key, gss.clone()));
        }
        self.entries.push((*keys.last().unwrap(), gss));
        true
    }


    /// Replace a small set of structurally identical parser states with one
    /// shared GSS under a new sorted set of tokenizer-state keys.
    pub(crate) fn replace_uniform_gss_keys(&mut self, keys: &[u32]) -> bool {
        if self.entries.is_empty()
            || keys.is_empty()
            || keys.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return false;
        }
        let representative = &self.entries[0].1;
        if self
            .entries
            .iter()
            .skip(1)
            .any(|(_, gss)| !representative.ptr_eq(gss) && representative != gss)
        {
            return false;
        }

        let (_, gss) = self.entries.swap_remove(0);
        self.entries.clear();
        self.entries.reserve(keys.len());
        for &key in &keys[..keys.len() - 1] {
            self.entries.push((key, gss.clone()));
        }
        self.entries.push((*keys.last().unwrap(), gss));
        true
    }
}

impl FromIterator<(u32, ParserGSS)> for ParserStateMap {
    fn from_iter<T: IntoIterator<Item = (u32, ParserGSS)>>(iter: T) -> Self {
        let mut result = Self::default();
        for (key, value) in iter {
            if let Some(existing) = result.insert(key, value) {
                let current = result.get_mut(&key).unwrap();
                *current = existing.merge(current);
            }
        }
        result
    }
}

impl IntoIterator for ParserStateMap {
    type Item = (u32, ParserGSS);
    type IntoIter = smallvec::IntoIter<[(u32, ParserGSS); LIVE_FRONTIER_CAPACITY]>;

    fn into_iter(self) -> Self::IntoIter { self.entries.into_iter() }
}

impl<'a> IntoIterator for &'a ParserStateMap {
    type Item = (&'a u32, &'a ParserGSS);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (u32, ParserGSS)>,
        fn(&(u32, ParserGSS)) -> (&u32, &ParserGSS),
    >;

    fn into_iter(self) -> Self::IntoIter {
        fn pair_refs(pair: &(u32, ParserGSS)) -> (&u32, &ParserGSS) { (&pair.0, &pair.1) }
        self.entries.iter().map(pair_refs)
    }
}


// Each thread keeps a few sets of idle work buffers. A step finds the set that
// the same compiled constraint used last. A thread that takes turns between more
// constraints than there are sets empties the one that was idle the longest and
// uses that: a step doesn't build a new set, and memory doesn't grow with the
// number of constraints. Weak identity prevents pointer ABA without retaining a
// compiled grammar. A checkout removes the slot before invoking any parser or
// mask code, so nested/reentrant calls obtain independent storage and no RefCell
// borrow or synchronization guard spans runtime work. The lease is !Send; a
// public state contains no lease and can move freely between threads. On unwind
// discard the affected scratch.
type ScratchSlot<T> = (Weak<ConstraintData>, Box<T>);
struct ScratchPool<T> {
    /// The slot that was idle the longest comes first.
    idle: Vec<ScratchSlot<T>>,
    leased: usize,
}
type ThreadScratch<T> = LocalKey<RefCell<ScratchPool<T>>>;
const SCRATCH_SETS: usize = 8;

impl<T> ScratchPool<T> {
    const fn new() -> Self { Self { idle: Vec::new(), leased: 0 } }
}

thread_local! {
    static COMMIT_SCRATCH: RefCell<ScratchPool<CommitBuffers>> = const { RefCell::new(ScratchPool::new()) };
    static MASK_SCRATCH: RefCell<ScratchPool<MaskScratch>> = const { RefCell::new(ScratchPool::new()) };
}

/// Work buffers that one constraint can take over from another.
pub(crate) trait Scratch: 'static {
    fn for_constraint(constraint: &Constraint) -> Self;
    /// Forgets the last constraint and prepares for this one. Allocates only what is too small.
    fn take_over(&mut self, constraint: &Constraint);
}

pub(crate) struct ScratchLease<T: 'static> {
    slot: Option<ScratchSlot<T>>,
    pool: &'static ThreadScratch<T>,
    counted: bool,
    _thread_bound: PhantomData<Rc<()>>,
}

impl<T: 'static> Deref for ScratchLease<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T { &self.slot.as_ref().expect("live scratch lease").1 }
}

impl<T: 'static> DerefMut for ScratchLease<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T { &mut self.slot.as_mut().expect("live scratch lease").1 }
}

impl<T: 'static> Drop for ScratchLease<T> {
    fn drop(&mut self) {
        // What isn't returned is dropped outside the TLS borrow. TLS destruction
        // and reentrant acquisition must not panic in Drop.
        let mut slot = self.slot.take();
        let _ = self.pool.try_with(|cell| {
            let Ok(mut pool) = cell.try_borrow_mut() else { return; };
            pool.leased -= usize::from(self.counted);
            // Retain nested leases too, so subsequent reentrant work does
            // not have to rebuild scratch.
            if !std::thread::panicking() {
                pool.idle.extend(slot.take());
            }
        });
    }
}

#[inline]
fn checkout_scratch<T: Scratch>(pool: &'static ThreadScratch<T>, constraint: &Constraint) -> ScratchLease<T> {
    let ptr = Arc::as_ptr(&constraint.data);
    // First, so that a panic below still gives back what was counted.
    let mut lease = ScratchLease { slot: None, pool, counted: false, _thread_bound: PhantomData };
    let slot = pool.try_with(|cell| {
        let mut pool = cell.try_borrow_mut().ok()?;
        let own = pool.idle.iter().rposition(|(key, _)| key.as_ptr() == ptr);
        let all_made = pool.leased + pool.idle.len() >= SCRATCH_SETS;
        lease.counted = true;
        pool.leased += 1;
        match own {
            Some(index) => Some((pool.idle.remove(index), true)),
            None if all_made && !pool.idle.is_empty() => Some((pool.idle.remove(0), false)),
            None => None,
        }
    }).ok().flatten();
    lease.slot = Some(match slot {
        Some((slot, true)) => slot,
        Some(((_, mut scratch), false)) => {
            scratch.take_over(constraint);
            (Arc::downgrade(&constraint.data), scratch)
        }
        None => (Arc::downgrade(&constraint.data), Box::new(T::for_constraint(constraint))),
    });
    lease
}

#[inline]
pub(crate) fn commit_scratch(constraint: &Constraint) -> ScratchLease<CommitBuffers> {
    checkout_scratch(&COMMIT_SCRATCH, constraint)
}

#[inline]
pub(crate) fn mask_scratch(constraint: &Constraint) -> ScratchLease<MaskScratch> {
    checkout_scratch(&MASK_SCRATCH, constraint)
}

pub(crate) fn warm_scratch(constraint: &Constraint) {
    purge_dead_scratch(&COMMIT_SCRATCH);
    purge_dead_scratch(&MASK_SCRATCH);
    // Mask scratch first: its component masks may lease scratch and take over this commit slot.
    drop(mask_scratch(constraint));
    drop(commit_scratch(constraint));
}

/// Drops this thread's idle scratch of one constraint.
pub(crate) fn drop_scratch(constraint: &Constraint) {
    fn drop_slots<T: 'static>(pool: &'static ThreadScratch<T>, constraint: &Constraint) {
        let ptr = Arc::as_ptr(&constraint.data);
        let dropped = pool.try_with(|cell| {
            let Ok(mut pool) = cell.try_borrow_mut() else { return Vec::new(); };
            let (dropped, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut pool.idle).into_iter().partition(|(key, _)| key.as_ptr() == ptr);
            pool.idle = kept;
            dropped
        }).unwrap_or_default();
        drop(dropped);
    }
    drop_slots(&COMMIT_SCRATCH, constraint);
    drop_slots(&MASK_SCRATCH, constraint);
}

/// Drops idle slots of freed constraints, so that live ones keep theirs.
fn purge_dead_scratch<T: 'static>(pool: &'static ThreadScratch<T>) {
    let dead = pool.try_with(|cell| {
        let Ok(mut pool) = cell.try_borrow_mut() else { return Vec::new(); };
        let (dead, live): (Vec<_>, Vec<_>) = std::mem::take(&mut pool.idle).into_iter().partition(|(key, _)| key.strong_count() == 0);
        pool.idle = live;
        dead
    }).unwrap_or_default();
    drop(dead);
}

/// Cached fill_mask result, keyed on generation counter.
pub(crate) struct MaskCacheData {
    pub generation: u64,
    pub mask: Vec<u32>,
    /// The merged internal token dense bitmap used to compute this mask.
    /// Enables incremental updates when the state changes slightly.
    pub merged_dense: Vec<u64>,
}

/// A pointer-sized lazy per-sequence cache. The pointee is installed at most
/// once through a shared reference; clearing and reclamation require &mut self.
/// A populated cache uses the same Mutex as before, now beside its payload.
pub(crate) struct StateMaskCache {
    ptr: std::sync::atomic::AtomicPtr<Mutex<MaskCacheData>>,
}

impl StateMaskCache {
    pub(crate) const fn new() -> Self {
        Self { ptr: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }
    }

    /// A cache that never stores, for transient shadow states dropped after one mask.
    pub(crate) const fn scratch() -> Self {
        Self { ptr: std::sync::atomic::AtomicPtr::new(Self::SCRATCH) }
    }

    const SCRATCH: *mut Mutex<MaskCacheData> = std::ptr::dangling_mut();

    #[inline]
    fn cell(&self) -> Option<&Mutex<MaskCacheData>> {
        let ptr = self.ptr.load(std::sync::atomic::Ordering::Acquire);
        if ptr == Self::SCRATCH { return None; }
        // SAFETY: only a fully initialized Box is published (Release CAS).
        // Through &self it cannot be removed, replaced, or freed. The returned
        // borrow prevents obtaining the &mut self required to clear/drop it.
        unsafe { ptr.as_ref() }
    }

    #[inline]
    pub(crate) fn lock(&self) -> std::sync::LockResult<Option<std::sync::MutexGuard<'_, MaskCacheData>>> {
        match self.cell() {
            None => Ok(None),
            Some(cell) => cell.lock().map(Some)
                .map_err(|e| std::sync::PoisonError::new(Some(e.into_inner()))),
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self) -> std::sync::LockResult<Option<&mut MaskCacheData>> {
        // SAFETY: the unique borrow excludes concurrent shared access; the
        // pointer, if non-null, owns a live boxed Mutex.
        if *self.ptr.get_mut() == Self::SCRATCH { return Ok(None); }
        match unsafe { self.ptr.get_mut().as_mut() } {
            None => Ok(None),
            Some(cell) => cell.get_mut().map(Some)
                .map_err(|e| std::sync::PoisonError::new(Some(e.into_inner()))),
        }
    }

    pub(crate) fn store(&self, generation: u64, mask: &[u32], dense: &[u64]) {
        use std::sync::atomic::Ordering::{Acquire, AcqRel};
        if self.ptr.load(Acquire) == Self::SCRATCH { return; }
        let cell = match self.cell() {
            Some(cell) => cell,
            None => {
                let candidate = Box::into_raw(Box::new(Mutex::new(MaskCacheData {
                    generation, mask: mask.to_vec(), merged_dense: dense.to_vec(),
                })));
                match self.ptr.compare_exchange(std::ptr::null_mut(), candidate, AcqRel, Acquire) {
                    Ok(_) => return,
                    Err(existing) => {
                        // SAFETY: the failed CAS did not publish candidate; we
                        // retain sole ownership. The winner is fully initialized
                        // and cannot be freed while this shared borrow is live.
                        unsafe {
                            drop(Box::from_raw(candidate));
                            &*existing
                        }
                    }
                }
            }
        };
        let mut data = cell.lock().unwrap();
        data.generation = generation;
        data.mask.clear();
        data.mask.extend_from_slice(mask);
        data.merged_dense.clear();
        data.merged_dense.extend_from_slice(dense);
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if *self.ptr.get_mut() == Self::SCRATCH { return; }
        let ptr = std::mem::replace(self.ptr.get_mut(), std::ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: &mut self excludes all outstanding borrows/guards.
            // The pointer was produced by Box::into_raw and has one owner.
            unsafe { drop(Box::from_raw(ptr)); }
        }
    }
}

impl Drop for StateMaskCache {
    fn drop(&mut self) { self.clear(); }
}


pub(crate) struct MaskScratch {
    pub merged_dense: Vec<u64>,
    pub chain_merged_dense: Vec<u64>,
    pub output_buf: Vec<u32>,
    /// Reused by the single-path direct mask kernel when constructing the
    /// terminal-disallowed seed and non-precomputed intersections.
    pub single_path_aux_dense: Vec<u64>,
    /// Mutable single-TSID accumulator for the allocation-free direct kernel.
    pub single_path_acc_dense: Vec<u64>,
    /// Bounded live-state cache for indexed-DAG masking. Cached products are
    /// exact pure-function results keyed by retained immutable GSS nodes.
    pub indexed_dag_mask: crate::runtime::mask::IndexedDagMaskRuntime,
    /// Exact component initial states/masks, prepared outside mask timing. A
    /// composed projection frequently lands exactly at a component entry; in
    /// that case reuse the component's already-cached initial mask rather than
    /// invoking its uncached mask engine through a synthetic shadow state.
    pub first_parts: Arc<dyn FirstParts>,
}

/// Where a linked part starts, and its mask there.
pub(crate) type FirstPart = (ParserStateMap, Arc<[u32]>);

/// The first state and mask of each linked part. A trait object, because a crate
/// that shares a `Constraint` between threads would otherwise have to prove that
/// parser states are `Sync`, which takes more than Rust's default recursion limit.
pub(crate) trait FirstParts: std::fmt::Debug + Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe {
    fn get(&self, index: usize) -> Option<&FirstPart>;
}

impl FirstParts for Vec<FirstPart> {
    fn get(&self, index: usize) -> Option<&FirstPart> { self.as_slice().get(index) }
}

/// How many mask scratches this thread made, and how many of them it was making at once.
#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct ScratchesMade { all: usize, open: usize, nested: usize }

#[cfg(test)]
thread_local! {
    static MASK_SCRATCHES_MADE: std::cell::Cell<ScratchesMade> = std::cell::Cell::default();
}

#[cfg(test)]
fn count_mask_scratch(change: impl FnOnce(&mut ScratchesMade)) {
    let mut made = MASK_SCRATCHES_MADE.get();
    change(&mut made);
    MASK_SCRATCHES_MADE.set(made);
}

impl Scratch for MaskScratch {
    fn for_constraint(constraint: &Constraint) -> Self {
        #[cfg(test)]
        count_mask_scratch(|made| {
            made.all += 1;
            made.open += 1;
            made.nested = made.nested.max(made.open);
        });
        let dense_words = constraint.internal_token_dense_words;
        let first_parts = constraint.first_parts();
        #[cfg(test)]
        count_mask_scratch(|made| made.open -= 1);
        Self {
            merged_dense: Vec::with_capacity(dense_words),
            chain_merged_dense: Vec::with_capacity(dense_words),
            output_buf: Vec::with_capacity(constraint.body_mask_len()),
            // Allocate and touch these before any timed runtime operation. The
            // direct kernel clears/reuses them without changing capacity.
            single_path_aux_dense: vec![0; dense_words],
            single_path_acc_dense: vec![0; dense_words],
            indexed_dag_mask: crate::runtime::mask::IndexedDagMaskRuntime::default(),
            first_parts,
        }
    }

    fn take_over(&mut self, constraint: &Constraint) {
        let dense_words = constraint.internal_token_dense_words;
        for dense in [
            &mut self.merged_dense,
            &mut self.chain_merged_dense,
            &mut self.single_path_aux_dense,
            &mut self.single_path_acc_dense,
        ] {
            dense.clear();
            dense.reserve(dense_words);
        }
        self.output_buf.clear();
        self.output_buf.reserve(constraint.body_mask_len());
        self.indexed_dag_mask = Default::default();
        self.first_parts = constraint.first_parts();
    }
}

/// Exact admission facts retained for one structurally persistent parser GSS.
///
/// `gss` is a strong Arc-backed clone, so pointer identity cannot be recycled
/// while the entry exists. `tested`/`admitted` record pointwise exact terminal
/// admission. `boolean_queries` caches existential results for the common
/// single tokenizer-end-state case without forcing a full admitted-set closure.
#[derive(Debug, Clone)]
pub(crate) struct ParserAdmissionCacheEntry {
    pub(crate) gss: ParserGSS,
    pub(crate) tested: BitSet,
    pub(crate) admitted: BitSet,
    pub(crate) boolean_queries: SmallVec<[(BitSet, bool); 8]>,
}

/// Proven equality of the next-token vocabulary observation for two exact
/// lexer states under one parser-admitted terminal set. The proof itself is
/// parser-stack independent once the admitted set is fixed: before the first
/// finalization only these terminals are observable, and after an equal
/// admitted finalization both sides advance the same current GSS and reset to
/// the same lexer state.
#[derive(Debug, Clone)]
pub(crate) struct ParserRelativeMaskEqCacheEntry {
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) admitted: BitSet,
}

/// Reusable scratch buffers for `commit_bytes_impl`, retained between calls
/// to avoid repeated heap allocation.
#[derive(Debug)]
pub(crate) struct CommitBuffers {
    pub advance_result_cache: FxHashMap<(usize, u32), (ParserGSS, ParserGSS)>,
    pub semantic_frontier_keys: GssSemanticKeyInterner<u32, TerminalsDisallowed>,
    pub admission_cache: SmallVec<[ParserAdmissionCacheEntry; 8]>,
    pub parser_relative_mask_eq_cache: SmallVec<[ParserRelativeMaskEqCacheEntry; 8]>,
    pub pending_state: FxHashMap<u32, ParserGSS>,
    pub seen_matches: FxHashSet<(usize, u32)>,
    pub terminal_result_cache: FxHashMap<u32, ParserGSS>,
    pub exec_results: FxHashMap<u32, crate::automata::lexer::tokenizer::TokenizerExecResult>,
    pub small_exec_result: crate::automata::lexer::tokenizer::TokenizerExecResult,
    pub reusable_tokenizer_exec:
        crate::runtime::commit::tokenizer_scan::ReusableTokenizerExecScratch,
    pub prune_tokenizer_exec:
        crate::runtime::commit::tokenizer_scan::ReusableTokenizerExecScratch,
    // Read-only mask projections do not need the large commit-only bucket
    // arrays. Ordinary states still prepare them eagerly at construction;
    // owning them indirectly also keeps recursive mask/state frames small.
    pub small_queue: Option<Box<crate::runtime::commit::SmallCommitQueueScratch>>,
    // The fixed frontier arrays are large enough that embedding them here
    // makes several nested state-construction frames exceed a native musl
    // pthread stack. Retain one eagerly prepared allocation across commits.
    pub flat_frontier: Option<Box<crate::runtime::commit::FlatFrontierScratch>>,
    pub linear_stack_original: Vec<u32>,
    pub linear_stack_work: Vec<u32>,
    pub processing_queue: Vec<FxHashMap<u32, ParserGSS>>,
}

impl Default for CommitBuffers {
    fn default() -> Self {
        Self::with_flat_frontier_preallocation(256)
    }
}

impl CommitBuffers {
    /// Short-lived read-only mask projections never execute a token commit.
    /// Do not construct the speculative flat-commit GSS pool for each mask.
    /// Keep ordinary ConstraintState/commit allocation policy unchanged.
    pub(crate) fn for_mask_only_shadow() -> Self {
        Self::with_allocation_policy::<true>(0)
    }

    /// Finite recursive mask probes use exact queue/lexer advancement, not the
    /// speculative flat-commit pool. Other callers retain their existing pool.
    pub(crate) fn for_finite_recursive_mask() -> Self {
        Self::with_flat_frontier_preallocation(0)
    }

    fn with_flat_frontier_preallocation(preallocated_gss: usize) -> Self {
        Self::with_allocation_policy::<false>(preallocated_gss)
    }

    fn with_allocation_policy<const MASK_ONLY: bool>(preallocated_gss: usize) -> Self {
        Self {
            advance_result_cache: FxHashMap::default(),
            semantic_frontier_keys: GssSemanticKeyInterner::with_capacity(if MASK_ONLY { 0 } else { 256 }),
            admission_cache: SmallVec::new(),
            parser_relative_mask_eq_cache: SmallVec::new(),
            pending_state: FxHashMap::default(),
            seen_matches: FxHashSet::default(),
            terminal_result_cache: FxHashMap::default(),
            exec_results: FxHashMap::default(),
            small_exec_result: crate::automata::lexer::tokenizer::TokenizerExecResult {
                end_state: crate::automata::lexer::tokenizer::TokenizerStateSet::new(),
                matches: Vec::with_capacity(if MASK_ONLY { 0 } else { 8 }),
            },
            reusable_tokenizer_exec:
                crate::runtime::commit::tokenizer_scan::ReusableTokenizerExecScratch::with_capacity(if MASK_ONLY { 0 } else { 512 }),
            prune_tokenizer_exec:
                crate::runtime::commit::tokenizer_scan::ReusableTokenizerExecScratch::with_capacity(if MASK_ONLY { 0 } else { 512 }),
            small_queue: if MASK_ONLY { None } else {
                Some(crate::runtime::commit::SmallCommitQueueScratch::boxed())
            },
            flat_frontier: {
                static LAZY_MASK_STACKS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if MASK_ONLY && *LAZY_MASK_STACKS.get_or_init(|| {
                    crate::env::var("GLRMASK_LAZY_MASK_COMMIT_SCRATCH")
                        .map_or(true, |v| matches!(v.as_str(), "1" | "true"))
                }) {
                    None
                } else {
                    Some(crate::runtime::commit::FlatFrontierScratch::boxed_with_preallocated_gss(preallocated_gss))
                }
            },
            linear_stack_original: Vec::with_capacity(if MASK_ONLY { 0 } else { LINEAR_STACK_RESERVE }),
            linear_stack_work: Vec::with_capacity(if MASK_ONLY { 0 } else { LINEAR_STACK_RESERVE }),
            processing_queue: Vec::new(),
        }
    }

    const LARGEST_KEPT_CAPACITY: usize = 4096;

    /// The most entries that one of the growing tables has room for.
    fn largest_capacity(&self) -> usize {
        [
            self.semantic_frontier_keys.largest_capacity(),
            self.advance_result_cache.capacity(),
            self.pending_state.capacity(),
            self.seen_matches.capacity(),
            self.terminal_result_cache.capacity(),
            self.exec_results.capacity(),
            self.small_exec_result.matches.capacity(),
            self.reusable_tokenizer_exec.states.capacity(),
            self.reusable_tokenizer_exec.matches.capacity(),
            self.prune_tokenizer_exec.states.capacity(),
            self.prune_tokenizer_exec.matches.capacity(),
            self.linear_stack_original.capacity(),
            self.linear_stack_work.capacity(),
            self.processing_queue.capacity(),
            self.processing_queue.iter().map(FxHashMap::capacity).sum(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    fn preallocated_gss(constraint: &Constraint) -> usize {
        let ordinary_dynamic = constraint.uses_dynamic_runtime()
            && constraint.static_dynamic_overlay.is_none()
            && !constraint.table_has_ambiguity()
            && !constraint.tokenizer_has_epsilon_transitions;
        if ordinary_dynamic { 32 } else { 256 }
    }
}

impl Scratch for CommitBuffers {
    fn for_constraint(constraint: &Constraint) -> Self {
        Self::with_flat_frontier_preallocation(Self::preallocated_gss(constraint))
    }

    fn take_over(&mut self, constraint: &Constraint) {
        // One large step mustn't leave its memory to every later constraint. Growing
        // this far took longer than making a new set does.
        if self.largest_capacity() > Self::LARGEST_KEPT_CAPACITY {
            *self = Self::for_constraint(constraint);
            return;
        }
        // Every commit walks through this queue, which is as long as the longest one so far.
        self.processing_queue.truncate(64);
        self.reset_all();
        if let Some(frontier) = self.flat_frontier.as_mut() {
            // Computing a dynamic mask makes the GSS it looked at unfit for reuse, so dynamic
            // steps use spare ones up, and making new ones costs more than doing without.
            let spare = if constraint.uses_dynamic_runtime() { 0 } else { Self::preallocated_gss(constraint) };
            frontier.take_over(spare);
        }
    }
}

impl Clone for CommitBuffers {
    fn clone(&self) -> Self {
        // Don't clone scratch buffers — start fresh
        Self::default()
    }
}

impl CommitBuffers {
    pub fn clear_all(&mut self) {
        self.advance_result_cache.clear();
        self.semantic_frontier_keys.clear();
        self.pending_state.clear();
        self.seen_matches.clear();
        self.terminal_result_cache.clear();
        self.exec_results.clear();
        self.small_exec_result.end_state.clear();
        self.small_exec_result.matches.clear();
        self.reusable_tokenizer_exec.states.clear();
        self.reusable_tokenizer_exec.matches.clear();
        self.prune_tokenizer_exec.states.clear();
        self.prune_tokenizer_exec.matches.clear();
        if let Some(queue) = self.small_queue.as_mut() { queue.clear(); }
        if let Some(frontier) = self.flat_frontier.as_mut() { frontier.clear(); }
        self.linear_stack_original.clear();
        self.linear_stack_work.clear();
        for bucket in &mut self.processing_queue {
            bucket.clear();
        }
    }

    pub(crate) fn reset_all(&mut self) {
        self.clear_all();
        self.admission_cache.clear();
        self.parser_relative_mask_eq_cache.clear();
    }
}

/// The state of one generated sequence.
pub struct ConstraintState {
    pub(crate) markers: Option<Arc<crate::runtime::markers::MarkerState>>,
    pub(crate) constraint: Constraint,
    // Small live frontier; scratch and bounded commit algorithms retain their own capacity.
    pub(crate) state: ParserStateMap,
    /// Low 63 bits: commit generation; high bit: explicit end-token termination.
    /// The cache is cleared on generation rollover.
    pub(crate) epoch: u64,
    /// Cached fill_mask result: returned directly when state matches cached snapshot.
    /// Not cloned — clone starts with empty cache.
    pub(crate) mask_cache: StateMaskCache,
}

impl Clone for ConstraintState {

    fn clone(&self) -> Self {
        ConstraintState {
            markers: self.markers.clone(),
            constraint: self.constraint.clone(),
            state: self.state.clone(),
            epoch: self.epoch,
            mask_cache: StateMaskCache::new(),
        }
    }
}

impl std::fmt::Debug for ConstraintState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstraintState")
            .field("terminated", &self.terminated())
            .field("state_len", &self.state.len())
            .field("mask_cached", &self.mask_cache.lock().unwrap().is_some())
            .finish()
    }
}

impl ConstraintState {
    const TERMINATED_BIT: u64 = 1 << 63;
    const GENERATION_MASK: u64 = Self::TERMINATED_BIT - 1;

    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.epoch & Self::GENERATION_MASK
    }

    #[inline]
    pub(crate) fn terminated(&self) -> bool {
        self.epoch & Self::TERMINATED_BIT != 0
    }

    #[inline]
    pub(crate) fn advance_generation(&mut self, terminated: bool) {
        let next = self.epoch.wrapping_add(1) & Self::GENERATION_MASK;
        // An arbitrarily old cache must not become valid again after rollover.
        if next == 0 { self.mask_cache.clear(); }
        self.epoch = next | (u64::from(terminated) << 63);
    }

    pub(crate) fn copy_snapshot_from(&mut self, source: &ConstraintState) {
        assert!(Arc::ptr_eq(&self.constraint.data, &source.constraint.data));
        self.markers = source.markers.clone();
        self.state = source.state.clone();
        self.epoch = source.epoch;
        self.mask_cache.clear();
    }

    pub(crate) fn reserve_linear_stack_hot_path(&mut self) {
        // Runtime frontiers are commonly a small set of correlated tokenizer
        // continuations, each carrying one concrete parser stack. Detach and
        // reserve every such GSS before timed decoding so later branch updates
        // can reuse their storage in place. Non-linear entries simply decline.
        for gss in self.state.values_mut() {
            let _ = gss.reserve_single_segment_capacity(LINEAR_STACK_RESERVE);
        }
    }


    /// The bytes that must come next.
    pub fn forced_bytes(&self) -> Vec<u8> {
        crate::runtime::forced_bytes_for_states(std::slice::from_ref(self))
    }

    /// Whether the output so far could end here.
    pub fn is_accepting(&self) -> bool {
        if !self.constraint.end_tokens.is_empty() {
            return self.terminated();
        }
        frontier_is_accepting(&self.constraint, &self.state, self.terminated())
    }

    /// Whether the parser frontier is a complete grammar match, ignoring any
    /// end-token policy.
    pub(crate) fn frontier_complete(&self) -> bool {
        frontier_is_accepting(&self.constraint, &self.state, false)
    }

    #[cfg(feature = "internal-api")]
    pub(crate) fn frontier_shape(&self) -> (usize, usize, usize, usize, Vec<u32>) {
        let entries = &self.state.entries;
        let mut keys = Vec::new();
        let mut ptr_duplicates = 0;
        let mut equal_duplicates = 0;
        for (i, (key, gss)) in entries.iter().enumerate() {
            if keys.last() != Some(key) { keys.push(*key); }
            let previous = &entries[..i];
            if previous.iter().any(|(k, g)| k == key && gss.ptr_eq(g)) {
                ptr_duplicates += 1;
            } else if previous.iter().any(|(k, g)| k == key && gss == g) {
                equal_duplicates += 1;
            }
        }
        (entries.len(), keys.len(), ptr_duplicates, equal_duplicates,
         entries.iter().map(|(k, _)| *k).collect())
    }

    pub(crate) fn parser_root_count(&self) -> usize {
        self.state.values().map(|gss| gss.peek_values().len()).sum()
    }

    pub(crate) fn parser_path_count(&self, limit: usize) -> usize {
        self.state.values().map(|gss| gss.path_count_at_most(limit)).sum::<usize>().min(limit)
    }

    pub(crate) fn has_parser_ambiguity(&self) -> bool {
        self.parser_path_count(2) > 1
    }

    /// Return all flattened parser stacks for debugging.
    /// Each entry is (tokenizer_state, Vec<(stack_of_parser_states, disallowed_terminals)>).
    pub(crate) fn debug_parser_stacks(&self) -> Vec<(u32, Vec<(Vec<u32>, Vec<(u32, Vec<u32>)>)>)> {
        let mut grouped = std::collections::BTreeMap::<
            u32,
            Vec<(Vec<u32>, Vec<(u32, Vec<u32>)>)>,
        >::new();
        for (&ts, gss) in self.state.iter() {
            let stacks = gss
                .to_stacks(4_096)
                .expect("stack enumeration exceeded explicit limit");
            let out = grouped.entry(ts).or_default();
            for (stack, acc) in stacks {
                out.extend(acc.alternatives().iter().map(|set| {
                    let disallowed = set
                        .iter()
                        .map(|(key, values)| (*key, values.iter().copied().collect()))
                        .collect();
                    (stack.clone(), disallowed)
                }));
            }
        }
        for stacks in grouped.values_mut() {
            stacks.sort();
            stacks.dedup();
        }
        grouped.into_iter().collect()
    }

    /// Whether nothing more can be committed.
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        if self.terminated() {
            return true;
        }
        if self.state.is_empty() {
            return true;
        }
        // A complete body under an end-token root can still commit its end token.
        if !self.constraint.end_tokens.is_empty() && self.frontier_complete() {
            return false;
        }
        !self.state.iter().any(|(&tokenizer_state, gss)| {
            super::commit::entry_can_continue(&self.constraint, tokenizer_state, gss)
        })
    }

    #[cfg(any(test,feature="internal-api"))]
    #[doc(hidden)]
    pub fn forced_canonical_reference(&self)->Vec<u32> {
        super::commit::forcing_reference::force(std::slice::from_ref(self),None)
    }
    #[cfg(any(test,feature="internal-api"))]
    #[doc(hidden)]
    pub fn forced_token_ids_reference(&self)->Vec<u32> {
        super::commit::forcing_reference::force_token_ids(std::slice::from_ref(self),None)
    }

    #[cfg(any(test, feature="internal-api"))]
    pub(super) fn mask_for_forced(&self, dynamic: bool) -> Vec<u32> {
        if !self.constraint.end_tokens.is_empty() { return self.mask(); }
        if dynamic {
            let mut mask = vec![0u32; self.constraint.body_mask_len()];
            self.fill_mask_dynamic(&mut mask);
            mask
        } else { self.mask() }
    }

}

/// Whether the parser frontier completes the grammar, ignoring end-token policy.
pub(super) fn frontier_is_accepting(constraint: &Constraint, state: &ParserStateMap, terminated: bool) -> bool {
        if terminated { return true; }
        if constraint.uses_compact_segmented_parser_runtime() {
            let Some(root_reset) = constraint.recursive_tokenizer_reset_state(0) else {
                return false;
            };
            return state.values_for_key(root_reset).any(|stack| {
                !stack.is_empty()
                    && constraint
                        .compact_segmented_parser_is_finished(stack)
                        .unwrap_or(false)
            });
        }
        let product_initial = constraint.tokenizer.initial_state();
        let commit_initial = constraint.runtime_commit_initial_state();
        state
            .values_for_key(product_initial)
            .chain(
                (commit_initial != product_initial)
                    .then(|| state.values_for_key(commit_initial))
                    .into_iter()
                    .flatten(),
            )
            .any(|stack| {
                if let Some(parser) = &constraint.template_parser {
                    return parser.finished(stack);
                }
                !stack.is_empty()
                    && constraint
                        .sparse_direct_regular_gss_is_complete(stack)
                        .unwrap_or_else(|| {
                            if let Some(finished) =
                                constraint.compact_segmented_parser_is_finished(stack)
                            {
                                finished
                            } else if !constraint.parser_has_controls() {
                                stacks_finished(&constraint.table, stack)
                            } else {
                                stacks_finished_control_closed(&constraint.table, stack)
                            }
                        })
            })
    }


#[cfg(test)]
mod clone_and_scratch_tests {
    use super::*;
    use crate::{Grammar, Vocab};

    fn constraint(source: &str) -> Constraint {
        let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec()), (2, b"c".to_vec())]).unwrap();
        Constraint::compile(Grammar::glrm(source), &vocab).unwrap()
    }

    #[test]
    fn sequence_state_layout() {
        eprintln!("state={} frontier={} entry={} constraint={} markers={} cache={}",
            std::mem::size_of::<ConstraintState>(), std::mem::size_of::<ParserStateMap>(),
            std::mem::size_of::<(u32, ParserGSS)>(), std::mem::size_of::<Constraint>(),
            std::mem::size_of::<Option<Arc<crate::runtime::markers::MarkerState>>>(),
            std::mem::size_of::<StateMaskCache>());
    }

    #[test]
    fn packed_epoch_preserves_termination_and_invalidates_rollover() {
        let c = constraint("start root; nt root = 'a'+;");
        let mut state = c.start();
        state.epoch = ConstraintState::GENERATION_MASK;
        state.mask_cache.store(0, &[1], &[]);
        state.advance_generation(true);
        assert_eq!(state.generation(), 0);
        assert!(state.terminated());
        assert!(state.mask_cache.lock().unwrap().is_none());
        let mut clone = state.clone();
        assert!(clone.terminated());
        clone.advance_generation(false);
        assert_eq!(clone.generation(), 1);
        assert!(!clone.terminated());
        assert!(state.terminated());
        state.copy_snapshot_from(&clone);
        assert_eq!(state.generation(), 1);
        assert!(!state.terminated());
        #[cfg(target_pointer_width = "64")]
        assert!(std::mem::size_of::<ConstraintState>() <= 112);
    }

    #[test]
    fn compact_mask_cache_is_lazy_and_concurrent() {
        let mut cache = StateMaskCache::new();
        assert_eq!(std::mem::size_of::<StateMaskCache>(), std::mem::size_of::<*const ()>());
        assert!(cache.lock().unwrap().is_none());
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let (cache, start) = (&cache, &start);
                scope.spawn(move || {
                    start.wait();
                    cache.store(7, &[1, 2], &[3, 4]);
                    let guard = cache.lock().unwrap().unwrap();
                    assert_eq!((guard.generation, guard.mask.as_slice(), guard.merged_dense.as_slice()),
                        (7, &[1, 2][..], &[3, 4][..]));
                });
            }
        });
        cache.get_mut().unwrap().unwrap().generation = 8;
        cache.store(9, &[5], &[]);
        let guard = cache.lock().unwrap().unwrap();
        assert_eq!(guard.generation, 9);
        assert_eq!(guard.mask, [5]);
        assert!(guard.merged_dense.is_empty());
        drop(guard);
        cache.clear();
        assert!(cache.lock().unwrap().is_none());
        cache.store(10, &[6], &[]);
        assert_eq!(cache.lock().unwrap().unwrap().generation, 10);
    }

    #[test]
    fn scratch_mask_cache_never_stores() {
        let mut cache = StateMaskCache::scratch();
        cache.store(1, &[1], &[2]);
        assert!(cache.lock().unwrap().is_none());
        assert!(cache.get_mut().unwrap().is_none());
        cache.clear();
        assert!(cache.lock().unwrap().is_none());
    }

    /// Every level needs the first mask of the level below. Made afresh each
    /// time, 40 levels took two seconds to start and 56 levels half a minute.
    /// The mask of a level walks through all levels below it, so twice the
    /// levels may cost four times as much, but not a thousand times.
    #[test]
    fn starting_nested_modules_does_not_double_with_each_level() {
        use crate::{CompileOptions, MaskStrategy, Module};
        let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec())]).unwrap();
        for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
            let made = |levels: usize| {
                let mut module = Module::new(&Grammar::glrm("start s; nt s = 'a';"));
                for _ in 1..levels {
                    let mut outer = Module::new(&Grammar::glrm("extern grammar C; start s; nt s = C 'b';"));
                    outer.bind("C", module).unwrap();
                    module = outer;
                }
                let constraint = module.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy.clone())).unwrap();
                MASK_SCRATCHES_MADE.take();
                let state = constraint.start();
                let made = MASK_SCRATCHES_MADE.get();
                assert_eq!(state.mask(), [1]);
                made
            };
            let (few, many) = (made(12), made(24));
            assert!(many.all <= 8 * few.all, "12 levels {}, 24 levels {}", few.all, many.all);
            assert!(many.nested <= 2, "{} at once", many.nested);
        }
    }

    #[test]
    fn a_changed_constraint_makes_its_first_mask_again() {
        let original = constraint("start root; nt root = 'a'+;");
        assert_eq!(*original.first_mask(), original.start().mask()[..]);
        let mut changed = original.clone();
        assert!(changed.first_mask.get().is_some());
        changed.end_tokens = Arc::from([2u32]);
        assert!(changed.first_mask.get().is_none());
        assert!(original.first_mask.get().is_some());
    }

    #[test]
    fn constraint_mask_length_cache_is_shared_and_cow_invalidated() {
        let original = constraint("start root; nt root = 'a'+;");
        assert_eq!(std::mem::size_of::<Constraint>(), std::mem::size_of::<*const ()>());
        let old_len = original.mask_bit_len();
        let mut changed = original.clone();
        assert_eq!(changed.cached_mask_bit_len.get(), Some(&old_len));
        changed.end_tokens = Arc::from([99u32]);
        changed.rebuild_end_token_words();
        assert_eq!(changed.cached_mask_bit_len.get(), None);
        assert_eq!(changed.mask_bit_len(), 100);
        assert_eq!(original.mask_bit_len(), old_len);
        assert!(!Arc::ptr_eq(&original.data, &changed.data));
    }


    // Deliberately opt-in: use the same cached GPT-2 + padding vocabulary as
    // the clone investigation; no full corpus or timing matrix.
    #[test]
    #[ignore = "developer profile; set GLRMASK_FRONTIER_PROFILE_VOCAB to a token-hex file"]
    fn frontier_width_profile() {
        let path = crate::env::var_os("GLRMASK_FRONTIER_PROFILE_VOCAB").expect("token-hex path");
        let text = std::fs::read_to_string(path).unwrap();
        let entries: Vec<_> = text.lines().enumerate().map(|(id,line)| {
            let bytes = line.as_bytes().as_chunks::<2>().0.iter()
                .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(),16).unwrap())
                .collect::<Vec<_>>();
            (id as u32, bytes)
        }).collect();
        let mut byte_ids = [u32::MAX;256];
        for (id,bytes) in &entries {
            if let [b] = bytes.as_slice() {
                let slot = &mut byte_ids[*b as usize];
                if *slot == u32::MAX { *slot = *id; }
            }
        }
        assert!(byte_ids.iter().all(|&id| id != u32::MAX));
        let vocab = Vocab::new(entries).unwrap();
        let opts = crate::CompileOptions::default().mask_strategy(crate::MaskStrategy::FAST_COMPILE);
        let profile = |name: &str, compiled: &crate::Constraint, bytes: &[u8]| {
            let mut s = compiled.start();
            let mut histogram = std::collections::BTreeMap::new();
            *histogram.entry(s.state.len()).or_insert(0usize) += 1;
            for (i,b) in bytes.iter().enumerate().take(512) {
                assert!(s.commit_token(byte_ids[*b as usize]), "{name}: byte {i}");
                *histogram.entry(s.state.len()).or_insert(0) += 1;
            }
            eprintln!("FRONTIER {name} {histogram:?}");
        };
        let js = Grammar::from_glrm(include_str!("../programmatic_js/javascript.glrm")).unwrap()
            .compile_with(&vocab,opts.clone()).unwrap();
        for (name,bytes) in [
            ("js-dangling",include_bytes!("../../tests/data/javascript/16_dangling_else_and_nested_prefixes.js").as_slice()),
            ("js-deep",include_bytes!("../../tests/data/javascript/19_deep_nesting.js").as_slice()),
            ("js-comprehensive",include_bytes!("../../tests/data/javascript/22_comprehensive_integration.js").as_slice()),
        ] { profile(name,&js,bytes); }
        let nested = Grammar::from_json_schema(r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},"name":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}},"required":["id","name","tags"],"additionalProperties":false}}},"required":["items"],"additionalProperties":false}"#).unwrap()
            .compile_with(&vocab,opts.clone()).unwrap();
        profile("json-nested",&nested,br#"{"items": [{"id": 123, "name": "alpha", "tags": ["x", "y"]}, {"id": 456, "name": "beta", "tags": ["z"]}]}"#);
        let union = Grammar::from_json_schema(r#"{"type":"array","items":{"anyOf":[{"type":"string","pattern":"^ab[0-9]+$"},{"type":"string","pattern":"^abc.*$"},{"type":"object","properties":{"key":{"type":"string"},"value":{"type":"integer"}},"required":["key","value"],"additionalProperties":false},{"type":"integer"}]}}"#).unwrap()
            .compile_with(&vocab,opts).unwrap();
        profile("json-union",&union,br#"["ab123", "abcxyz", {"key": "word", "value": -12}, 42, "ab456"]"#);
    }


    #[test]
    fn scratch_checkout_is_reentrant_constraint_scoped_and_reusable() {
        let c = constraint("start root; nt root = 'a'+;");
        let other = constraint("start root; nt root = 'b'+;");
        let mut outer = commit_scratch(&c);
        outer.linear_stack_original.push(98765);
        let outer_ptr = &*outer as *const CommitBuffers;
        let inner = commit_scratch(&c);
        assert_ne!(outer_ptr, &*inner as *const CommitBuffers);
        assert!(inner.linear_stack_original.is_empty());
        let different = commit_scratch(&other);
        assert!(different.linear_stack_original.is_empty());
        drop(different);
        drop(inner);
        drop(outer);
        let mut reused = commit_scratch(&c);
        assert_eq!(outer_ptr, &*reused as *const CommitBuffers);
        assert_eq!(reused.linear_stack_original.pop(), Some(98765));
        drop(reused);
        let a = mask_scratch(&c);
        let b = mask_scratch(&c);
        assert!(!std::ptr::eq(&*a, &*b));
    }

    #[test]
    fn more_constraints_than_scratch_sets_take_turns_with_clean_sets() {
        let constraints: Vec<_> = (0..3 * SCRATCH_SETS).map(|_| constraint("start root; nt root = 'a'+;")).collect();
        let sets = || (COMMIT_SCRATCH.with_borrow(|pool| (pool.idle.len(), pool.leased)), MASK_SCRATCH.with_borrow(|pool| (pool.idle.len(), pool.leased)));
        for _ in 0..3 {
            for c in &constraints {
                let mut outer = commit_scratch(c);
                assert!(outer.linear_stack_original.is_empty());
                outer.linear_stack_original.push(98765);
                let mut inner = commit_scratch(c);
                assert!(inner.linear_stack_original.is_empty());
                inner.linear_stack_original.push(98765);
                let mut mask = mask_scratch(c);
                assert!(mask.output_buf.is_empty());
                mask.output_buf.push(98765);
            }
        }
        assert_eq!(sets(), ((SCRATCH_SETS, 0), (SCRATCH_SETS, 0)));
        // More at once than there are sets: all of them stay, and the next round finds them.
        for _ in 0..2 {
            let open: Vec<_> = constraints.iter().map(commit_scratch).collect();
            assert_eq!(sets().0, (0, constraints.len()));
            drop(open);
            assert_eq!(sets().0, (constraints.len(), 0));
        }
    }

    #[test]
    fn scratch_is_not_reused_after_unwind() {
        let c = constraint("start root; nt root = 'a'+;");
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut scratch = commit_scratch(&c);
            scratch.linear_stack_original.push(98765);
            panic!("simulated runtime unwind");
        }));
        assert!(failed.is_err());
        assert!(!commit_scratch(&c).linear_stack_original.contains(&98765));
        assert_eq!(COMMIT_SCRATCH.with_borrow(|pool| pool.leased), 0);
    }

    #[test]
    fn a_commit_scratch_that_grew_large_is_small_after_a_handover() {
        std::thread::spawn(|| {
            let constraints: Vec<_> = (0..=SCRATCH_SETS).map(|_| constraint("start root; nt root = 'a'+;")).collect();
            let growths: [fn(&mut CommitBuffers); 3] = [
                |set| set.seen_matches.reserve(100_000),
                |set| set.processing_queue.resize_with(100_000, Default::default),
                |set| set.processing_queue.resize_with(1_000, Default::default),
            ];
            for grow in growths {
                for constraint in &constraints[..SCRATCH_SETS] { grow(&mut commit_scratch(constraint)); }
                let set = commit_scratch(&constraints[SCRATCH_SETS]);
                assert!(set.largest_capacity() <= 4096, "room for {}", set.largest_capacity());
                assert!(set.processing_queue.len() <= 64);
            }
        }).join().unwrap();
    }

    /// Grammars, texts and vocabularies that have little in common take turns, and
    /// each gets the masks that it gets alone on a new thread.
    #[test]
    fn work_buffers_carry_nothing_from_one_constraint_to_the_next() {
        use crate::{CompileOptions, Expr, MaskStrategy, Module};
        const JAVASCRIPT: &str = include_str!("../programmatic_js/javascript.glrm");
        const SCHEMA: &str = r#"{"type":"object","properties":{"n":{"type":"number"},"s":{"type":"string","maxLength":9}},"required":["n","s"],"additionalProperties":false}"#;
        const WORDS: &str = r#"start start; ignore WS;
            pragma glrmask { lexer group ws = WS; lexer group a = A; lexer group b = B; lexer group c = C; }
            t WS = " "+; t A = "a"+; t B = "b"; t C = "c"; nt item = A | B | C; nt start = item item? item?;"#;
        let bytes = || (0..=255u8).map(|byte| (u32::from(byte), vec![byte]));
        let small = Vocab::new(bytes().collect::<Vec<_>>()).unwrap();
        let large = Vocab::new(bytes().chain((256..9000u32).map(|id| {
            (id, (0..4).map(|place| b" abcxyz{}()\"':;,=+01"[(id / 20u32.pow(place) % 20) as usize]).collect())
        })).collect::<Vec<_>>()).unwrap();
        let mut cases: Vec<(String, Constraint, &[u8])> = Vec::new();
        for (size, vocab) in [("small", &small), ("large", &large)] {
            let words = crate::grammar::ast::lower(&crate::grammar::glrm::from_glrm(WORDS).unwrap()).unwrap();
            let words = crate::compiler::pipeline::compile_owned_with_lexer_adaptive(words, vocab, false);
            assert!(words.tokenizer_has_epsilon_transitions);
            cases.push((format!("lexer groups, {size}"), words, b"aaa  b c"));
            for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
                let options = CompileOptions::default().mask_strategy(strategy.clone());
                let mut part = Module::new(&Grammar::json_schema(SCHEMA));
                part.precompile_with(vocab, options.clone()).unwrap();
                let mut host = Module::new(&Grammar::glrm("extern grammar E; start s; nt s = '(' E ')';"));
                host.bind("E", Expr::sequence([part.into(), Expr::literal(";")])).unwrap();
                let mut add = |name: &str, constraint: Constraint, text: &'static [u8]| {
                    cases.push((format!("{name}, {size}, {strategy:?}"), constraint, text));
                };
                add("linked", host.compile_with(vocab, options.clone()).unwrap().__into_inner(), br#"({"n": -1.25, "s": "abc"};)"#);
                for (name, grammar, text) in [
                    ("schema", Grammar::json_schema(SCHEMA), br#"{"n": -20.75, "s": "xyz  abc"}"#.as_slice()),
                    ("ambiguous", Grammar::glrm("start e; nt e = e '+' e | e e | 'x' | '(' e ')';"), b"xx+x(x+xx)+xxx".as_slice()),
                    ("JavaScript", Grammar::glrm(JAVASCRIPT), b"if(a)if(b);else x=(y,z)=>{return y+z;};label:while(0)f(1,'c');".as_slice()),
                ] {
                    add(name, grammar.compile_with(vocab, options.clone()).unwrap().__into_inner(), text);
                }
            }
        }
        assert!(cases.len() > 2 * SCRATCH_SETS);
        let step = |name: &str, state: &mut ConstraintState, byte: u8| {
            assert!(state.commit_token(u32::from(byte)), "{name}: {:?}", char::from(byte));
            (state.mask(), state.is_accepting(), state.has_parser_ambiguity())
        };
        let alone: Vec<Vec<_>> = cases.iter().map(|(name, constraint, text)| {
            std::thread::scope(|scope| scope.spawn(|| {
                let mut state = constraint.start();
                text.iter().map(|&byte| step(name, &mut state, byte)).collect()
            }).join().unwrap())
        }).collect();
        assert!(alone.iter().flatten().any(|(_, _, ambiguous)| *ambiguous));
        for round in 0..4 {
            // A remembered mask would hide a wrong one.
            crate::runtime::clear_mask_memos();
            let mut states: Vec<_> = cases.iter().map(|(_, constraint, _)| constraint.start()).collect();
            for at in 0..cases.iter().map(|(_, _, text)| text.len()).max().unwrap() {
                for place in 0..cases.len() {
                    // Other neighbours in every round.
                    let case = place * [1, 5, 7, 11][round] % cases.len();
                    let (name, _, text) = &cases[case];
                    let Some(&byte) = text.get(at) else { continue };
                    assert_eq!(step(name, &mut states[case], byte), alone[case][at], "{name}, round {round}, byte {at}");
                }
            }
        }
    }

    #[test]
    fn bulk_rekey_reuses_spilled_frontier_storage() {
        let c = constraint("start root; nt root = 'a'+;");
        let initial = c.start();
        let gss = initial.state.values().next().unwrap().clone();
        let mut frontier = ParserStateMap::singleton(0, gss.clone());
        let keys: Vec<u32> = (0..65).collect();
        assert!(frontier.replace_single_keys(&keys));
        assert!(frontier.entries.spilled());
        assert!(frontier.values().all(|value| value.ptr_eq(&gss)));
        let storage = frontier.entries.as_ptr();
        assert!(frontier.replace_uniform_gss_keys(&[100]));
        assert_eq!(frontier.entries.as_ptr(), storage);
        assert!(frontier.replace_single_keys(&keys));
        assert_eq!(frontier.entries.as_ptr(), storage);
        assert_eq!(frontier.keys().copied().collect::<Vec<_>>(), keys);
        assert!(frontier.values().all(|value| value.ptr_eq(&gss)));
        assert!(!frontier.replace_uniform_gss_keys(&[2, 1]));
        assert_eq!(frontier.keys().copied().collect::<Vec<_>>(), keys);
    }

    #[test]
    fn sequence_clone_shares_gss_nodes_but_not_frontier_storage() {
        let c = constraint("start root; nt root = 'a' ('b' | 'c');");
        let mut original = c.start();
        assert!(original.commit_token(0));
        let expected = original.mask();
        let mut accepted = original.clone();
        let mut rejected = original.clone();
        for ((a, b), d) in original.state.values().zip(accepted.state.values()).zip(rejected.state.values()) {
            assert!(a.ptr_eq(b) && a.ptr_eq(d));
        }
        assert!(!std::ptr::eq(&original.state, &accepted.state));
        assert!(accepted.commit_token(1));
        assert!(accepted.is_accepting());
        assert!(!rejected.commit_token(0));
        assert!(!rejected.is_accepting());
        assert!(rejected.is_terminated());
        assert!(rejected.mask().iter().all(|&word| word == 0));
        assert_eq!(original.mask(), expected);
        assert!(!original.is_accepting());
        assert!(original.commit_token(2));
        assert!(original.is_accepting());
    }
}
