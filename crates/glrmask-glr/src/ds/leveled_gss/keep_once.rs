//! A join that keeps every set of stacks once.
//!
//! The usual join knows two parts by their addresses. But every part it makes
//! has a new address, so on an ambiguous text it can meet the same stacks again
//! and again in new copies, and the copies can double with every token. So a
//! join that goes on for too long starts again here. Each part of both graphs,
//! and each part made on the way, is looked up by what it holds. Equal stacks
//! then have one address, and no two parts are joined twice.
//!
//! A deep stack is mostly a long run of values without a fork. A run stays one
//! part, wherever its segments are cut, and is opened only where two differ.

use super::join::{DEEP, PIECE};
use super::*;
use crate::ds::stack_vecs::dispatch::DynIter;

/// A value and what lies below it.
type Links<T, N> = SmallVec<[(T, Arc<N>); 2]>;

fn links_of<T: Clone + Eq + Hash, N>(children: &Children<T, N>) -> Links<T, N> {
    children.iter().flat_map(|(value, kids)| kids.values().map(|kid| (value.clone(), kid.clone()))).collect()
}

fn children_of<T: Clone + Eq + Hash, N>(links: Links<T, N>, depth: impl Fn(&Arc<N>) -> u32) -> Children<T, N> {
    let mut children = Children::new();
    for (value, kid) in links {
        match children.get_mut(&value) {
            Some(kids) => {
                kids.insert(depth(&kid), kid);
            }
            None => {
                children.insert(value, CompactOrdMap::unit(depth(&kid), kid));
            }
        }
    }
    children
}

/// The same for links in any order.
fn hash_of<K: Hash>(own: impl Hash, links: impl Iterator<Item = K>) -> u64 {
    fn one(key: impl Hash) -> u64 {
        let mut hasher = FxHasher::default();
        key.hash(&mut hasher);
        hasher.finish()
    }
    links.fold(one(own), |sum, link| sum.wrapping_add(one(link)))
}

fn same_links<T: Eq, N>(a: &Links<T, N>, b: &Links<T, N>, address: impl Fn(&Arc<N>) -> usize) -> bool {
    a.len() == b.len()
        && a.iter().all(|(value, kid)| b.iter().any(|(v, k)| v == value && address(k) == address(kid)))
}

/// The values of a part that has one part below it and no stack that ends
/// here, bottom first.
fn values_and_next<T: Clone + Eq + Hash>(node: &Arc<Lower<T>>) -> Option<(DynIter<'_, T>, &Arc<Lower<T>>)> {
    match &**node {
        Lower::Segment(segment) => Some((segment.values.iter(), &segment.next)),
        Lower::General { children, empty: false, .. } => {
            let (next, _) = node.chain_step()?;
            Some((DynIter::Slice(std::slice::from_ref(children.keys().next()?).iter()), next))
        }
        Lower::General { .. } => None,
    }
}

/// The values from one place in a run down to its fork.
struct Down<'a, T: Clone + Eq + Hash> {
    values: DynIter<'a, T>,
    /// The part below these values.
    next: &'a Arc<Lower<T>>,
}

impl<T: Clone + Eq + Hash> Clone for Down<'_, T> {
    fn clone(&self) -> Self {
        let DynIter::Slice(values) = &self.values;
        Self { values: DynIter::Slice(values.clone()), next: self.next }
    }
}

impl<'a, T: Clone + Eq + Hash> Down<'a, T> {
    fn from(node: &'a Arc<Lower<T>>) -> Self {
        Self { values: DynIter::Slice(Default::default()), next: node }
    }

    /// Whether both have the same `len` values next.
    fn same(mut self, mut other: Self, len: usize) -> bool {
        (0..len).all(|_| {
            let meet = self.values.len() == 0 && other.values.len() == 0;
            if meet && lower_node_id(self.next) == lower_node_id(other.next) {
                other = self.clone();
            }
            self.next() == other.next()
        })
    }
}

impl<'a, T: Clone + Eq + Hash> Iterator for Down<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<&'a T> {
        loop {
            if let Some(value) = self.values.next_back() {
                return Some(value);
            }
            (self.values, self.next) = values_and_next(self.next)?;
        }
    }
}

/// The values of a part down to the next fork: a part with several parts below
/// it, or where a stack ends. The hash says nothing about cuts between them.
struct Run<T: Clone + Eq + Hash> {
    len: usize,
    hash: u64,
    /// `BASE` to the power of `len`.
    power: u64,
    fork: Arc<Lower<T>>,
}

impl<T: Clone + Eq + Hash> Clone for Run<T> {
    fn clone(&self) -> Self {
        Self { fork: self.fork.clone(), ..*self }
    }
}

const BASE: u64 = 0x9e37_79b9_7f4a_7c15;
/// `BASE * INVERSE` is 1.
const INVERSE: u64 = {
    let (mut inverse, mut step) = (BASE, 0);
    while step < 5 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(BASE.wrapping_mul(inverse)));
        step += 1;
    }
    inverse
};

impl<T: Clone + Eq + Hash> Run<T> {
    fn digit(value: &T) -> u64 {
        let mut hasher = FxHasher::default();
        value.hash(&mut hasher);
        let hash = hasher.finish();
        (hash ^ hash >> 32).wrapping_mul(0xff51_afd7_ed55_8ccd)
    }

    fn push(&mut self, value: &T) {
        self.hash = self.hash.wrapping_add(Self::digit(value).wrapping_mul(self.power));
        self.power = self.power.wrapping_mul(BASE);
        self.len += 1;
    }

    fn pop(&mut self, value: &T) {
        self.power = self.power.wrapping_mul(INVERSE);
        self.hash = self.hash.wrapping_sub(Self::digit(value).wrapping_mul(self.power));
        self.len -= 1;
    }

    fn key(&self) -> (u64, usize, usize) {
        (self.hash, self.len, lower_node_id(&self.fork))
    }
}

/// Whether two parts below one value are joined. Deep ones only are when their
/// depths are the same.
fn fits(one: u32, other: u32) -> bool {
    one == other || one.max(other) <= DEEP
}

pub(super) fn segment_on<T: Clone + Eq + Hash>(values: Vec<T>, next: Arc<Lower<T>>) -> Arc<Lower<T>> {
    Arc::new(Lower::Segment(Arc::new(Segment {
        max_depth: next.max_depth() + values.len() as u32,
        segments_len: next.segments_len() + values.len(),
        values: SV::from_vec(values),
        next,
        rest: OnceLock::new(),
        known: Known::default(),
    })))
}

/// The first values of two runs as far as they are the same, bottom first.
fn shared_top<T: Clone + Eq + Hash>(a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Vec<T> {
    let same = Down::from(a).zip(Down::from(b)).take_while(|(one, other)| one == other);
    let mut shared: Vec<T> = same.map(|(value, _)| value.clone()).collect();
    shared.reverse();
    shared
}

/// A part that is kept, with its links.
type Kept<T, N> = (Arc<N>, Links<T, N>);

pub(super) struct KeepOnce<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> {
    /// What the parts of the two graphs became, by their address. The graphs
    /// hold on to them.
    lower: FxHashMap<usize, Arc<Lower<T>>>,
    upper: FxHashMap<usize, Arc<Upper<T, A>>>,
    /// The parts that are kept, by the hash of what they hold.
    kept_lower: FxHashMap<u64, SmallVec<[Kept<T, Lower<T>>; 1]>>,
    kept_runs: FxHashMap<(u64, usize, usize), SmallVec<[Arc<Lower<T>>; 1]>>,
    /// The runs of kept parts, by their addresses. The others are forks.
    runs: FxHashMap<usize, Run<T>>,
    kept_upper: FxHashMap<u64, SmallVec<[Kept<T, Upper<T, A>>; 1]>>,
    /// The joins of two kept parts, by their addresses.
    joined_lower: FxHashMap<(usize, usize), Arc<Lower<T>>>,
    joined_upper: FxHashMap<(usize, usize), Arc<Upper<T, A>>>,
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Default for KeepOnce<T, A> {
    fn default() -> Self {
        Self {
            lower: FxHashMap::default(),
            upper: FxHashMap::default(),
            kept_lower: FxHashMap::default(),
            kept_runs: FxHashMap::default(),
            runs: FxHashMap::default(),
            kept_upper: FxHashMap::default(),
            joined_lower: FxHashMap::default(),
            joined_upper: FxHashMap::default(),
        }
    }
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> KeepOnce<T, A> {
    /// The same stacks, with one child for each value, except for very deep ones.
    pub(super) fn keep(mut self, node: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        self.lower(node)
    }

    pub(super) fn merge_lower(mut self, a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        let (a, b) = (self.lower(a), self.lower(b));
        self.join_lower(&a, &b)
    }

    pub(super) fn merge_upper(mut self, a: &Arc<Upper<T, A>>, b: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        let (a, b) = (self.upper(a), self.upper(b));
        self.join_upper(&a, &b)
    }

    /// Keeps a graph. Without recursion, since a stack can be deeper than the
    /// thread's own.
    fn lower(&mut self, root: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        let mut todo = vec![root.clone()];
        while let Some(node) = todo.last().cloned() {
            let address = lower_node_id(&node);
            if self.lower.contains_key(&address) {
                todo.pop();
                continue;
            }
            count_work(); super::budget::stat(5, 1);
            let kept = if let Some((values, next)) = values_and_next(&node) {
                let Some(below) = self.lower.get(&lower_node_id(next)).cloned() else {
                    todo.push(next.clone());
                    continue;
                };
                let unchanged = lower_node_id(&below) == lower_node_id(next);
                self.keep_run(values, below, unchanged.then_some(&node))
            } else {
                let Lower::General { children, empty, .. } = &*node else { unreachable!("a segment has values") };
                let own = links_of(children);
                let before = todo.len();
                todo.extend(own.iter().map(|(_, kid)| kid).filter(|kid| !self.lower.contains_key(&lower_node_id(kid))).cloned());
                if todo.len() > before {
                    continue;
                }
                let mut below = Links::new();
                for (value, kid) in &own {
                    let kid = self.lower[&lower_node_id(kid)].clone();
                    self.add_lower(&mut below, value.clone(), kid);
                }
                let unchanged = same_links(&below, &own, lower_node_id);
                self.keep_lower(below, *empty, unchanged.then_some(&node))
            };
            self.lower.insert(address, kept);
            todo.pop();
        }
        self.lower[&lower_node_id(root)].clone()
    }

    fn run(&self, node: &Arc<Lower<T>>) -> Run<T> {
        let fork = || Run { len: 0, hash: 0, power: 1, fork: node.clone() };
        self.runs.get(&lower_node_id(node)).cloned().unwrap_or_else(fork)
    }

    fn known_run(&self, run: &Run<T>, values: &Down<'_, T>) -> Option<Arc<Lower<T>>> {
        let same = |kept: &&Arc<Lower<T>>| Down::from(kept).same(values.clone(), run.len);
        self.kept_runs.get(&run.key())?.iter().find(same).cloned()
    }

    fn add_run(&mut self, run: Run<T>, node: Arc<Lower<T>>) -> Arc<Lower<T>> {
        self.kept_runs.entry(run.key()).or_default().push(node.clone());
        self.runs.insert(lower_node_id(&node), run);
        node
    }

    /// The one part that holds these values on a kept part. `node` is such a
    /// part, if there is one already.
    fn keep_run(&mut self, values: DynIter<'_, T>, next: Arc<Lower<T>>, node: Option<&Arc<Lower<T>>>) -> Arc<Lower<T>> {
        let DynIter::Slice(values) = values;
        let mut run = self.run(&next);
        values.clone().for_each(|value| run.push(value));
        if let Some(kept) = self.known_run(&run, &Down { values: DynIter::Slice(values.clone()), next: &next }) {
            return kept;
        }
        let node = node.cloned().unwrap_or_else(|| segment_on(values.as_slice().to_vec(), next));
        self.add_run(run, node)
    }

    /// The kept part below the first `count` values of one.
    fn below(&mut self, node: &Arc<Lower<T>>, count: usize) -> Arc<Lower<T>> {
        let (mut run, mut rest) = (self.run(node), Down::from(node));
        rest.by_ref().take(count).for_each(|value| run.pop(value));
        self.keep_rest(run, rest)
    }

    /// Cuts a run at a multiple of `PIECE`, so that runs that differ only near
    /// the top share the rest.
    fn keep_rest(&mut self, run: Run<T>, rest: Down<'_, T>) -> Arc<Lower<T>> {
        if rest.values.len() == 0 {
            return rest.next.clone();
        }
        if let Some(kept) = self.known_run(&run, &rest) {
            return kept;
        }
        let DynIter::Slice(values) = &rest.values;
        let (mut values, mut next) = (values.as_slice(), rest.next.clone());
        let (bottom, cut) = (run.len - values.len(), run.len / PIECE * PIECE);
        if bottom < cut && cut < run.len {
            let (mut lower_run, mut lower) = (run.clone(), rest.clone());
            lower.by_ref().take(run.len - cut).for_each(|value| lower_run.pop(value));
            next = self.keep_rest(lower_run, lower);
            values = &values[cut - bottom..];
        }
        self.add_run(run, segment_on(values.to_vec(), next))
    }

    /// What a kept part holds.
    fn links(&mut self, node: &Arc<Lower<T>>) -> Links<T, Lower<T>> {
        match &**node {
            Lower::Segment(_) => smallvec![(node.segment_top_value().clone(), self.below(node, 1))],
            Lower::General { children, .. } => links_of(children),
        }
    }

    /// Adds a kept part. A value has one part below it, except for deep ones.
    fn add_lower(&mut self, below: &mut Links<T, Lower<T>>, value: T, kid: Arc<Lower<T>>) {
        match below.iter().position(|(v, other)| *v == value && fits(other.max_depth(), kid.max_depth())) {
            Some(i) => below[i].1 = self.join_lower(&below[i].1.clone(), &kid),
            None => below.push((value, kid)),
        }
    }

    /// The one part that holds these links. `node` is such a part, if there is
    /// one already.
    fn keep_lower(
        &mut self,
        below: Links<T, Lower<T>>,
        empty: bool,
        node: Option<&Arc<Lower<T>>>,
    ) -> Arc<Lower<T>> {
        if !empty && let [(value, next)] = below.as_slice() {
            return self.keep_run(DynIter::Slice(std::slice::from_ref(value).iter()), next.clone(), node);
        }
        let hash = hash_of(empty, below.iter().map(|(value, kid)| (value, lower_node_id(kid))));
        let known = self.kept_lower.entry(hash).or_default();
        if let Some((kept, _)) =
            known.iter().find(|(kept, own)| kept.empty() == empty && same_links(own, &below, lower_node_id))
        {
            return kept.clone();
        }
        let kept = node.cloned().unwrap_or_else(|| {
            let max_depth = below.iter().map(|(_, kid)| kid.max_depth() + 1).max().unwrap_or(0);
            let children = children_of(below.clone(), |kid| kid.max_depth());
            Arc::new(Lower::General { children, empty, max_depth, known: Known::default() })
        });
        known.push((kept.clone(), below));
        kept
    }

    fn join_lower(&mut self, a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        let (one, two) = (lower_node_id(a), lower_node_id(b));
        if one == two {
            return a.clone();
        }
        let pair = (one.min(two), one.max(two));
        if let Some(joined) = self.joined_lower.get(&pair) {
            return joined.clone();
        }
        count_work(); super::budget::stat(5, 1);
        let shared = if fits(a.max_depth().saturating_sub(1), b.max_depth().saturating_sub(1)) { shared_top(a, b) } else { Vec::new() };
        let joined = if shared.is_empty() {
            let mut below = self.links(a);
            for (value, kid) in self.links(b) {
                self.add_lower(&mut below, value, kid);
            }
            self.keep_lower(below, a.empty() || b.empty(), None)
        } else {
            let (a_rest, b_rest) = (self.below(a, shared.len()), self.below(b, shared.len()));
            let rest = self.join_lower(&a_rest, &b_rest);
            self.keep_run(DynIter::Slice(shared.iter()), rest, None)
        };
        self.joined_lower.insert(pair, joined.clone());
        joined
    }

    pub(super) fn whole(mut self, node: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        super::budget::stat(4, 1);
        self.upper(node)
    }

    /// The upper part of a graph is only as deep as its joins were.
    fn upper(&mut self, node: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        let address = Arc::as_ptr(node) as usize;
        if let Some(kept) = self.upper.get(&address) {
            return kept.clone();
        }
        count_work(); super::budget::stat(5, 1);
        let kept = match &**node {
            Upper::Interface(interface) => {
                let inner = self.lower(&interface.inner);
                self.keep_interface(inner, interface.acc.clone())
            }
            Upper::Branch(branch) => {
                let mut below = Links::new();
                for (value, kid) in links_of(&branch.children) {
                    let kid = self.upper(&kid);
                    self.add_upper(&mut below, value, kid);
                }
                self.keep_branch(below, branch.empty.clone())
            }
        };
        self.upper.insert(address, kept.clone());
        kept
    }

    fn add_upper(&mut self, below: &mut Links<T, Upper<T, A>>, value: T, kid: Arc<Upper<T, A>>) {
        match below.iter().position(|(v, other)| *v == value && fits(other.max_depth(), kid.max_depth())) {
            Some(i) => below[i].1 = self.join_upper(&below[i].1.clone(), &kid),
            None => below.push((value, kid)),
        }
    }

    fn keep_interface(&mut self, inner: Arc<Lower<T>>, acc: A) -> Arc<Upper<T, A>> {
        let known = self.kept_upper.entry(hash_of((&acc, lower_node_id(&inner)), std::iter::empty::<()>())).or_default();
        let same = |kept: &Upper<T, A>| match kept {
            Upper::Interface(kept) => lower_node_id(&kept.inner) == lower_node_id(&inner) && kept.acc == acc,
            Upper::Branch(_) => false,
        };
        if let Some((kept, _)) = known.iter().find(|(kept, _)| same(kept)) {
            return kept.clone();
        }
        let kept = new_interface(inner, acc);
        known.push((kept.clone(), Links::new()));
        kept
    }

    /// The one part that holds these links. Stacks that all have one
    /// accumulator need no branch.
    fn keep_branch(&mut self, below: Links<T, Upper<T, A>>, empty: Option<A>) -> Arc<Upper<T, A>> {
        let mut acc = empty.as_ref();
        let one = below.iter().all(|(_, kid)| match &**kid {
            Upper::Interface(kid) => *acc.get_or_insert(&kid.acc) == &kid.acc,
            Upper::Branch(_) => false,
        });
        if one && let Some(acc) = acc.cloned() {
            let mut inner = Links::new();
            for (value, kid) in &below {
                if let Upper::Interface(kid) = &**kid {
                    self.add_lower(&mut inner, value.clone(), kid.inner.clone());
                }
            }
            let inner = self.keep_lower(inner, empty.is_some(), None);
            return self.keep_interface(inner, acc);
        }
        let address = |kid: &Arc<Upper<T, A>>| Arc::as_ptr(kid) as usize;
        let hash = hash_of(&empty, below.iter().map(|(value, kid)| (value, address(kid))));
        let known = self.kept_upper.entry(hash).or_default();
        let same = |kept: &Upper<T, A>, own: &_| match kept {
            Upper::Branch(kept) => kept.empty == empty && same_links(own, &below, address),
            Upper::Interface(_) => false,
        };
        if let Some((kept, _)) = known.iter().find(|(kept, own)| same(kept, own)) {
            return kept.clone();
        }
        let kept = new_branch(children_of(below.clone(), |kid| kid.max_depth()), empty);
        known.push((kept.clone(), below));
        kept
    }

    /// What a part holds, as links of its own.
    fn open(&mut self, node: &Arc<Upper<T, A>>) -> (Links<T, Upper<T, A>>, Option<A>) {
        match &**node {
            Upper::Branch(branch) => (links_of(&branch.children), branch.empty.clone()),
            Upper::Interface(interface) => {
                let own = self.links(&interface.inner).into_iter();
                let own = own.map(|(value, kid)| (value, self.keep_interface(kid, interface.acc.clone())));
                (own.collect(), interface.inner.empty().then(|| interface.acc.clone()))
            }
        }
    }

    fn join_upper(&mut self, a: &Arc<Upper<T, A>>, b: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        let (one, two) = (Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize);
        if one == two {
            return a.clone();
        }
        let pair = (one.min(two), one.max(two));
        if let Some(joined) = self.joined_upper.get(&pair) {
            return joined.clone();
        }
        count_work(); super::budget::stat(5, 1);
        let joined = match (&**a, &**b) {
            (Upper::Interface(a), Upper::Interface(b)) => self.join_interfaces(a, b),
            _ => self.join_branches(a, b),
        };
        self.joined_upper.insert(pair, joined.clone());
        joined
    }

    fn join_branches(&mut self, a: &Arc<Upper<T, A>>, b: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        let ((mut below, empty), (more, other_empty)) = (self.open(a), self.open(b));
        for (value, kid) in more {
            self.add_upper(&mut below, value, kid);
        }
        self.keep_branch(below, merge_optional_acc(&empty, &other_empty))
    }

    fn join_interfaces(&mut self, a: &Interface<T, A>, b: &Interface<T, A>) -> Arc<Upper<T, A>> {
        if lower_node_id(&a.inner) == lower_node_id(&b.inner) {
            let acc = if b.acc.subsumes(&a.acc) {
                b.acc.clone()
            } else if a.acc.subsumes(&b.acc) {
                a.acc.clone()
            } else {
                a.acc.merge(&b.acc)
            };
            return self.keep_interface(a.inner.clone(), acc);
        }
        if a.acc == b.acc {
            let inner = self.join_lower(&a.inner, &b.inner);
            return self.keep_interface(inner, a.acc.merge(&b.acc));
        }
        // Long stacks often differ only far down.
        let shared = shared_top(&a.inner, &b.inner);
        let (a_rest, b_rest) = (self.below(&a.inner, shared.len()), self.below(&b.inner, shared.len()));
        let a = self.keep_interface(a_rest, a.acc.clone());
        let b = self.keep_interface(b_rest, b.acc.clone());
        let mut joined = if shared.is_empty() { self.join_branches(&a, &b) } else { self.join_upper(&a, &b) };
        for value in shared {
            joined = self.keep_branch(smallvec![(value, joined)], None);
        }
        joined
    }
}

#[cfg(any(test, feature = "count-work"))]
thread_local! {
    static WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one part of a graph that a join visits, in tests only.
#[inline(always)]
pub(super) fn count_work() {
    #[cfg(any(test, feature = "count-work"))]
    WORK.with(|work| work.set(work.get() + 1));
}

/// The parts of graphs that joins on this thread visited since the last call.
#[cfg(any(test, feature = "count-work"))]
pub fn take_work() -> u64 {
    WORK.with(|work| work.replace(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
    struct Guard(u32);

    impl Merge for Guard {
        fn merge(&self, other: &Self) -> Self {
            Self(self.0.max(other.0))
        }
    }

    type Stacks = LeveledGSS<u32, Guard>;

    fn listed(stacks: &Stacks) -> Vec<(Vec<u32>, Guard)> {
        let mut all = stacks.to_stacks(1 << 16).unwrap();
        all.sort();
        all
    }

    /// Every stack once. The usual join may keep one twice.
    fn united(stacks: impl Iterator<Item = (Vec<u32>, Guard)>) -> Vec<(Vec<u32>, Guard)> {
        let mut all = std::collections::BTreeMap::new();
        for (stack, guard) in stacks {
            all.entry(stack).and_modify(|known: &mut Guard| *known = known.merge(&guard)).or_insert(guard);
        }
        all.into_iter().collect()
    }

    fn kept_once(stacks: &Stacks) -> Stacks {
        LeveledGSS { inner: KeepOnce::default().upper(&stacks.inner) }
    }

    fn joined(a: &Stacks, b: &Stacks) -> Stacks {
        LeveledGSS { inner: KeepOnce::default().merge_upper(&a.inner, &b.inner) }
    }

    /// Every stack of `length` values out of 1 and 2, with nothing shared.
    fn copies(length: u32, guard: impl Fn(u32) -> u32) -> Stacks {
        fn below(length: u32) -> Arc<Lower<u32>> {
            if length == 0 {
                let known = Known::default();
                return Arc::new(Lower::General { children: CompactMap::new(), empty: true, max_depth: 0, known });
            }
            let mut children = Children::new();
            for value in [1, 2] {
                children.insert(value, CompactOrdMap::unit(length - 1, below(length - 1)));
            }
            Arc::new(Lower::General { children, empty: false, max_depth: length, known: Known::default() })
        }
        let mut children = Children::new();
        for value in [1, 2] {
            let part = new_interface(below(length - 1), Guard(guard(value)));
            children.insert(value, CompactOrdMap::unit(length - 1, part));
        }
        LeveledGSS { inner: new_branch(children, None) }
    }

    #[test]
    fn copies_become_one_and_the_stacks_stay() {
        for guards in [[0, 0], [0, 1]] {
            let all = copies(10, |value| guards[value as usize - 1]);
            let kept = kept_once(&all);
            assert_eq!(listed(&kept), listed(&all));
            assert!(all.node_count_at_most(1 << 16) > 1000);
            assert!(kept.node_count_at_most(1 << 16) <= 13, "{}", kept.node_count_at_most(1 << 16));
        }
    }

    #[test]
    fn a_graph_without_copies_is_left_alone() {
        let lower = |stacks: &Stacks| match &*stacks.inner {
            Upper::Interface(interface) => lower_node_id(&interface.inner),
            Upper::Branch(_) => panic!("one accumulator needs no branch"),
        };
        let all = kept_once(&copies(10, |_| 5));
        assert_eq!(lower(&kept_once(&all)), lower(&all));
        let one = Stacks::from_single_stack((0..100).collect(), Guard(3));
        assert_eq!(lower(&kept_once(&one)), lower(&one));
    }

    #[test]
    fn deep_stacks_need_no_recursion() {
        let mut deep = Stacks::from_single_stack(vec![7], Guard(0));
        for value in 0..20_000 {
            deep = deep.push(value % 5);
        }
        let kept = std::thread::scope(|scope| {
            let small = std::thread::Builder::new().stack_size(128 << 10);
            small.spawn_scoped(scope, || kept_once(&deep)).unwrap().join().unwrap()
        });
        assert_eq!(listed(&kept), listed(&deep));
    }

    /// Long runs that differ near the top or far down, cut in different places.
    #[test]
    fn long_runs_are_opened_only_where_they_differ() {
        let run = |values: &[u32], cuts: &[usize]| {
            let end = Arc::new(Lower::General { children: Children::new(), empty: true, max_depth: 0, known: Known::default() });
            let (mut node, mut from) = (end, 0);
            for &cut in cuts.iter().chain([&values.len()]) {
                node = segment_on(values[from..cut].to_vec(), node);
                from = cut;
            }
            LeveledGSS { inner: new_interface(node, Guard(0)) }
        };
        let changed = |at: usize, length: usize| {
            let mut values: Vec<u32> = (0..length as u32).map(|height| height % 7).collect();
            values[at] = 9;
            values
        };
        for (at, other, length) in [(990, 998, 1000), (3, 995, 1000), (3, 5, 700), (500, 640, 641), (0, 999, 1100)] {
            let (one, two) = (changed(at, 1000), changed(other, length));
            let same = joined(&run(&one, &[1, 600]), &run(&one, &[64, 65, 999]));
            assert_eq!(listed(&same), [(one.clone(), Guard(0))]);
            take_work();
            let both = joined(&run(&one, &[1, 600]), &run(&two, &[64, 65]));
            assert!(take_work() < 40);
            let mut expected = vec![(one, Guard(0)), (two, Guard(0))];
            expected.sort();
            assert_eq!(listed(&both), expected);
        }
    }

    /// Checks the join against lists of stacks, on small random graphs with
    /// shared parts, several accumulators and stacks of many lengths.
    #[test]
    fn joins_hold_the_stacks_of_both() {
        let mut seed = 7u32;
        let mut next = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % below
        };
        for _ in 0..400 {
            let mut parts: Vec<Stacks> = (0..3).map(|i| Stacks::from_single_stack(vec![i], Guard(next(3)))).collect();
            for _ in 0..12 {
                let one = parts[next(parts.len() as u32) as usize].clone();
                let two = parts[next(parts.len() as u32) as usize].clone();
                parts.push(match next(4) {
                    0 => one.push(next(3)),
                    1 => one.push(next(3)).push(next(3)),
                    2 => one.merge(&two),
                    _ => joined(&one.push(next(3)), &two),
                });
            }
            let (one, two) = (&parts[parts.len() - 1], &parts[parts.len() - 2]);
            let expected = united(listed(one).into_iter().chain(listed(two)));
            assert_eq!(listed(&joined(one, two)), expected);
            assert_eq!(united(listed(&one.merge(two)).into_iter()), expected);
        }
    }

    /// The same with long runs, which are equal, differ in one value, or are
    /// cut in other places.
    #[test]
    fn long_joins_hold_the_stacks_of_both() {
        let mut seed = 7u32;
        let mut next = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % below
        };
        for _ in 0..300 {
            let mut parts: Vec<Stacks> = (0..3).map(|i| Stacks::from_single_stack(vec![i], Guard(next(3)))).collect();
            for _ in 0..14 {
                let mut one = parts[next(parts.len() as u32) as usize].clone();
                let two = parts[next(parts.len() as u32) as usize].clone();
                let part = match next(4) {
                    0 => one.push(next(3)),
                    1 => joined(&one.push(next(3)), &two),
                    _ => {
                        let length = [31, 63, 64, 65, 129, 200][next(6) as usize];
                        // One other value, and a join on the way that cuts the run.
                        let (other, cut) = (next(2 * length), next(2 * length));
                        for i in 0..length {
                            one = one.push(if i == other { 9 } else { i % 3 });
                            if i == cut {
                                one = one.merge(&two);
                            }
                        }
                        one
                    }
                };
                if part.to_stacks(300).is_some() {
                    parts.push(part);
                }
            }
            let (one, two) = (&parts[parts.len() - 1], &parts[parts.len() - 2]);
            let expected = united(listed(one).into_iter().chain(listed(two)));
            assert_eq!(listed(&joined(one, two)), expected);
            assert_eq!(united(listed(&one.merge(two)).into_iter()), expected);
        }
    }
}
