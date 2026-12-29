//! Joining two graphs of stacks, and comparing them.
//!
//! Both walk two graphs side by side. Stacks share their lower parts, so one
//! pair of parts can be met along exponentially many ways: after a run of
//! dashes that may be read as `-` or `--`, there are two ways into every part.
//! So these walks remember the pairs they are done with. Almost all of them
//! are over in a few steps, and only longer ones start to remember.
//!
//! A value keeps one child if its children can be joined in a few steps. Else it
//! keeps one per depth: joining two depths may walk all the way down, and a long
//! nested text would pay that at every token. But two such children can hold the
//! same stacks, and then the copies can double with every token. So a join that
//! turns out long starts again, and leaves one child for each value. If it gets
//! very long, it starts once more and keeps every set of stacks once, see
//! `keep_once`.
//!
//! A careful join asks both parts what they know before it walks, and writes down
//! what it finds, see `known`. One is careful where a value had several children,
//! where a part knows something already, and where it is long.

use super::budget::{stat, KNOBS, add_new, new_left, at_most, give_up, spend};
use super::keep_once::{KeepOnce, count_work, segment_on};
use super::known::{known_join, knows, write_down};
use super::*;

/// The steps in which the children of one value are joined as soon as there are
/// two. Where every step does this, the next one knows most of it already. Where
/// it starts late, there is a lot to catch up on.
#[allow(dead_code)]
const EARLY: usize = 16;

/// The steps of a short walk.
const FEW: usize = 64;

/// Children of different depths are joined down to here, which bounds the
/// depth of the recursion.
pub(super) const DEEP: u32 = 2048;

/// The steps of a long walk. After that the join keeps every set of stacks
/// once, see `keep_once`.
const MANY: usize = 512;

/// A long walk cuts what is left of a segment where its height is a multiple of
/// this. Each step copies what is left, and a deep stack is one long segment.
pub(super) const PIECE: usize = 64;

pub(super) fn merge_lower<T>(a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Arc<Lower<T>>
where
    T: Clone + Eq + Hash,
{
    match merge_unless_very_long(a, b) {
        Some(joined) => joined,
        None if give_up() => a.clone(),
        None => { stat(4, 1); KeepOnce::<T, ()>::default().merge_lower(a, b) }
    }
}

/// Joins two parts, but gives up where the join gets very long.
fn merge_unless_very_long<T>(a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Option<Arc<Lower<T>>>
where
    T: Clone + Eq + Hash,
{
    let mut joins = LowerJoins::default();
    let joined = joins.join(a, b);
    stat(0, 1); stat(1, (joins.steps + joins.tried) as u64);
    spend(1 + joins.steps + joins.tried);
    if !joins.stopped {
        return Some(joined);
    }
    let mut joins = LowerJoins::long();
    let joined = joins.join(a, b);
    stat(2, 1); stat(3, (joins.steps + joins.tried) as u64);
    spend(1 + joins.steps + joins.tried);
    (!joins.stopped).then_some(joined)
}

/// Leaves one child of several, if that takes only a few steps.
pub(super) fn join_early<T: Clone + Eq + Hash>(kids: &mut CompactOrdMap<Arc<Lower<T>>>) -> bool {
    if kids.len() < 2 || new_left() == 0 || KNOBS.early == 0 || kids.keys().all(|&depth| depth < KNOBS.from) {
        return false;
    }
    let mut joins = LowerJoins { limit: if KNOBS.count > 0 { at_most(KNOBS.early) } else { KNOBS.early }, careful: true, ..Default::default() };
    let one = kids.values().cloned().reduce(|a, b| joins.join(&a, &b)).expect("several children");
    spend(1 + joins.steps + joins.tried);
    let take = !joins.stopped && joins.made <= KNOBS.new;
    if take {
        add_new(joins.made);
        stat(6, 1); stat(7, joins.made as u64);
        *kids = CompactOrdMap::unit(one.max_depth(), one);
    }
    take
}

/// Gives each value of a part with what is below it, in one part.
///
/// A value has one child for each depth, and on a very ambiguous text there can
/// be many, all the way down. Then each value here would take many long joins,
/// and so would each one below, for every way that leads there. So once a join
/// gets very long, the whole part is rebuilt with one child for each value.
pub(super) fn for_each_below<T: Clone + Eq + Hash>(
    node: &Arc<Lower<T>>,
    children: &Children<T, Lower<T>>,
    mut give: impl FnMut(&T, Arc<Lower<T>>),
) {
    let mut rebuilt = None;
    for (value, kids) in children.iter() {
        let mut kids = kids.values();
        let first = kids.next().expect("a value has a child").clone();
        let joined = match rebuilt {
            None => kids.try_fold(first, |a, b| merge_unless_very_long(&a, b)),
            Some(_) => None,
        };
        let below = joined.unwrap_or_else(|| {
            if give_up() {
                return children.get(value).and_then(|kids| kids.values().next()).expect("a value has a child").clone();
            }
            let rebuilt = rebuilt.get_or_insert_with(|| { stat(4, 1); KeepOnce::<T, ()>::default().keep(node) });
            match &**rebuilt {
                Lower::Segment(_) => rebuilt.segment_rest_arc(),
                Lower::General { children, .. } => {
                    // Several are left only where they are very deep.
                    let kids = children.get(value).expect("the same values").values().cloned();
                    kids.reduce(|a, b| merge_lower(&a, &b)).expect("a value has a child")
                }
            }
        });
        give(value, below);
    }
}

pub(super) fn merge_upper<T, A>(a: &Arc<Upper<T, A>>, b: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>>
where
    T: Clone + Eq + Hash,
    A: Merge + Clone + Eq + Hash,
{
    let mut joins = UpperJoins::default();
    let joined = joins.join(a, b);
    stat(0, 1); stat(1, (joins.lower.steps + joins.lower.tried) as u64);
    spend(1 + joins.lower.steps + joins.lower.tried);
    if !joins.lower.stopped {
        return joined;
    }
    let lower = LowerJoins::long();
    let mut joins = UpperJoins { done: FxHashMap::default(), lower };
    let joined = joins.join(a, b);
    stat(2, 1); stat(3, (joins.lower.steps + joins.lower.tried) as u64);
    spend(1 + joins.lower.steps + joins.lower.tried);
    if !joins.lower.stopped {
        return joined;
    }
    if give_up() {
        return a.clone();
    }
    stat(4, 1);
    KeepOnce::default().merge_upper(a, b)
}

/// Puts a changed node back among its siblings, under its new depth. A change
/// can bring two of them to the same depth, and then both must be kept.
pub(super) fn put_back<N>(
    kids: &mut CompactOrdMap<Arc<N>>,
    depth: u32,
    node: Arc<N>,
    join: impl FnOnce(&Arc<N>, &Arc<N>) -> Arc<N>,
) {
    let node = match kids.get(&depth) {
        Some(sibling) => join(sibling, &node),
        None => node,
    };
    kids.insert(depth, node);
}

/// Changes a node once, however many ways lead to it. `changed` holds what
/// nodes became, by their address before the change.
pub(super) fn change_once<N, R: Clone>(
    node: &Arc<N>,
    changed: &mut FxHashMap<usize, R>,
    change: impl FnOnce(&mut FxHashMap<usize, R>) -> R,
) -> R {
    if Arc::strong_count(node) == 1 {
        return change(changed);
    }
    let address = Arc::as_ptr(node) as usize;
    if let Some(known) = changed.get(&address) {
        return known.clone();
    }
    let result = change(changed);
    changed.insert(address, result.clone());
    result
}

/// Two joined parts and the result. Holding on to the parts keeps their
/// addresses from being used again.
type Joined<N> = [Arc<N>; 3];

/// Leaves one child for each value, whatever the depths of its children.
fn one_each<T: Clone + Eq + Hash, N>(
    children: &mut Children<T, N>,
    depth: impl Fn(&Arc<N>) -> u32,
    mut join: impl FnMut(&Arc<N>, &Arc<N>) -> Arc<N>,
) {
    let several = children.iter().filter(|(_, kids)| kids.len() > 1);
    let several: Vec<T> = several.map(|(value, _)| value.clone()).collect();
    for value in several {
        let kids = children.get(&value).expect("a value just seen");
        if kids.keys().any(|&depth| depth > DEEP) {
            continue;
        }
        let one = kids.values().cloned().reduce(|a, b| join(&a, &b)).expect("several children");
        children.insert(value, CompactOrdMap::unit(depth(&one), one));
    }
}

/// Joins the children of each value where they know the result, or nearly. This
/// reaches deeper than `one_each`, because it takes only a few steps.
fn join_known<T: Clone + Eq + Hash>(children: &mut Children<T, Lower<T>>) {
    let several = children.iter().filter(|(_, kids)| kids.len() > 1);
    let several: Vec<T> = several.map(|(value, _)| value.clone()).collect();
    for value in several {
        let mut kept = SmallVec::<[Arc<Lower<T>>; 4]>::new();
        for kid in children.get(&value).expect("a value just seen").values() {
            let known = (0..kept.len()).find_map(|at| Some((at, known_join(&kept[at], kid)?)));
            match known {
                Some((at, joined)) => kept[at] = joined,
                None => kept.push(kid.clone()),
            }
        }
        let mut kids: CompactOrdMap<_> = kept.into_iter().map(|kid| (kid.max_depth(), kid)).collect();
        if kids.keys().any(|&depth| depth > DEEP) {
            join_early(&mut kids);
        }
        children.insert(value, kids);
    }
}

/// Whether nothing was changed or added.
fn same_nodes<T: Clone + Eq + Hash, N>(
    new: &Children<T, N>,
    old: &Children<T, N>,
    same: impl Fn(&Arc<N>, &Arc<N>) -> bool,
) -> bool {
    new.len() == old.len()
        && new.iter().all(|(value, kids)| {
            old.get(value).is_some_and(|old| {
                kids.len() == old.len()
                    && kids.iter().zip(old.iter()).all(|((x, a), (y, b))| x == y && same(a, b))
            })
        })
}

struct LowerJoins<T: Clone + Eq + Hash> {
    steps: usize,
    made: usize,
    limit: usize,
    /// A walk that took too many steps. Its result means nothing.
    stopped: bool,
    /// The steps of joins that could be left out, whether this is one, and whether it was given up.
    tried: usize,
    trying: bool,
    failed: bool,
    /// Whether to leave one child for each value, to notice where one part holds
    /// the other, and to use and write down what the parts know.
    careful: bool,
    /// Whether to remember the pairs of this walk.
    long: bool,
    done: FxHashMap<(usize, usize), Joined<Lower<T>>>,
    /// Segments of a long walk and what is below their top value, by address.
    /// The segments don't keep it: they can live much longer than the walk.
    rests: FxHashMap<usize, [Arc<Lower<T>>; 2]>,
}

impl<T: Clone + Eq + Hash> Default for LowerJoins<T> {
    fn default() -> Self {
        Self {
            steps: 0,
            made: 0,
            limit: at_most(FEW),
            stopped: false,
            tried: 0,
            trying: false,
            failed: false,
            careful: false,
            long: false,
            done: FxHashMap::default(),
            rests: FxHashMap::default(),
        }
    }
}

impl<T: Clone + Eq + Hash> LowerJoins<T> {
    fn long() -> Self {
        Self { limit: at_most(MANY), careful: true, long: true, ..Default::default() }
    }

    /// Counts a step, and says whether to go on.
    fn go_on(&mut self) -> bool {
        if self.trying {
            self.tried += 1;
            self.failed |= self.tried > KNOBS.extra;
            return !self.failed && !self.stopped;
        }
        self.steps += 1;
        self.stopped |= self.steps > self.limit;
        !self.stopped
    }

    /// What is below the top value of a segment.
    fn rest(&mut self, node: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        let Lower::Segment(segment) = &**node else { panic!("only a segment has a rest") };
        let below = segment.next.segments_len();
        let height = segment.segments_len - 1;
        if !self.long || height == below {
            return node.segment_rest_arc();
        }
        let cut = || {
            let mut values = segment.values.to_vec();
            values.pop();
            let cut = height / PIECE * PIECE;
            let mut next = segment.next.clone();
            if below < cut && cut < height {
                let top = values.split_off(cut - below);
                next = segment_on(values, next);
                values = top;
            }
            [node.clone(), segment_on(values, next)]
        };
        self.rests.entry(lower_node_id(node)).or_insert_with(cut)[1].clone()
    }

    fn join(&mut self, a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        let pair = (lower_node_id(a), lower_node_id(b));
        if pair.0 == pair.1 {
            return a.clone();
        }
        let careful = self.careful || knows(a, b);
        if careful && let Some(joined) = known_join(a, b) {
            return joined;
        }
        if self.long && let Some([_, _, joined]) = self.done.get(&pair) {
            return joined.clone();
        }
        if !self.go_on() {
            return a.clone();
        }
        // What is below is joined carefully too.
        let before = std::mem::replace(&mut self.careful, careful);
        let joined = self.join_anew(a, b);
        if self.long {
            if !self.failed { self.done.insert(pair, [a.clone(), b.clone(), joined.clone()]); }
        }
        if self.careful && !self.stopped && !self.failed {
            write_down(a, b, &joined);
        }
        self.careful = before;
        joined
    }

    /// The join gets careful here where a value had several children.
    fn join_anew(&mut self, a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Arc<Lower<T>> {
        count_work();
        let mut children = match (&**a, &**b) {
            (Lower::Segment(s), Lower::Segment(t)) => {
                // The same values on the same rest are the same stacks.
                if Arc::ptr_eq(&s.next, &t.next) && s.values == t.values {
                    return a.clone();
                }
                let (value, other) = (a.segment_top_value(), b.segment_top_value());
                let (rest, other_rest) = (self.rest(a), self.rest(b));
                if value == other {
                    let joined = self.join(&rest, &other_rest);
                    if self.careful {
                        for (part, part_rest) in [(a, &rest), (b, &other_rest)] {
                            if lower_node_id(&joined) == lower_node_id(part_rest) {
                                return part.clone();
                            }
                        }
                    }
                    let rest = joined;
                    CompactMap::unit(value.clone(), CompactOrdMap::unit(rest.max_depth(), rest))
                } else {
                    let kids = CompactOrdMap::unit(rest.max_depth(), rest);
                    let mut children = CompactMap::unit(value.clone(), kids);
                    let kids = CompactOrdMap::unit(other_rest.max_depth(), other_rest);
                    children.insert(other.clone(), kids);
                    children
                }
            }
            (Lower::General { children, .. }, Lower::Segment(_)) => self.add_segment(children, b),
            (Lower::Segment(_), Lower::General { children, .. }) => self.add_segment(children, a),
            (Lower::General { children: a, .. }, Lower::General { children: b, .. }) => {
                merge_children(a, b, |a, b| self.join(a, b))
            }
        };
        let empty = a.empty() || b.empty();
        if self.careful {
            join_known(&mut children);
            if KNOBS.each == 3 && !self.long {
                self.one_each_if_short(&mut children);
            } else if self.long || KNOBS.each == 0 || KNOBS.each == 2 && new_left() > 0 {
                let before = self.made;
                one_each(&mut children, |node| node.max_depth(), |a, b| self.join(a, b));
                if KNOBS.each == 2 && !self.long { add_new(self.made - before); }
            } else if KNOBS.each == 1 {
                let several = children.iter().filter(|(_, kids)| kids.len() > 1);
                let several: Vec<T> = several.map(|(value, _)| value.clone()).collect();
                for value in several {
                    join_early(children.get_mut(&value).expect("a value just seen"));
                }
            }
        } else if KNOBS.each == 3 {
            self.careful |= self.one_each_if_short(&mut children);
        } else {
            let several = children.iter().filter(|(_, kids)| kids.len() > 1);
            let several: Vec<T> = several.map(|(value, _)| value.clone()).collect();
            for value in several {
                self.careful |= join_early(children.get_mut(&value).expect("a value just seen"));
            }
        }
        if self.careful {
            for node in [a, b] {
                if let Lower::General { children: old, .. } = &**node
                    && node.empty() == empty
                    && same_nodes(&children, old, |a, b| lower_node_id(a) == lower_node_id(b))
                {
                    return node.clone();
                }
            }
        }
        self.made += 1;
        new_lower(children, empty)
    }

    /// Leaves one child for a value where that takes only a few steps. All of
    /// these in one walk share the steps.
    fn one_each_if_short(&mut self, children: &mut Children<T, Lower<T>>) -> bool {
        let several = children.iter().filter(|(_, kids)| kids.len() > 1);
        let several: Vec<T> = several.map(|(value, _)| value.clone()).collect();
        let mut any = false;
        for value in several {
            if self.stopped || self.failed || self.tried >= KNOBS.extra || new_left() == 0 {
                break;
            }
            let kids = children.get(&value).expect("a value just seen");
            if kids.keys().any(|&depth| depth > DEEP) || kids.keys().all(|&depth| depth < KNOBS.from) {
                continue;
            }
            let (outer, careful, made) = (self.trying, self.careful, self.made);
            (self.trying, self.careful) = (true, true);
            let one = kids.values().cloned().reduce(|a, b| self.join(&a, &b)).expect("several children");
            (self.trying, self.careful) = (outer, careful);
            if self.failed || self.made - made > KNOBS.new {
                if !outer { self.failed = false; }
                continue;
            }
            if !outer { add_new(self.made - made); stat(6, 1); stat(7, (self.made - made) as u64); }
            children.insert(value, CompactOrdMap::unit(one.max_depth(), one));
            any = true;
        }
        any
    }

    fn add_segment(
        &mut self,
        children: &Children<T, Lower<T>>,
        segment: &Arc<Lower<T>>,
    ) -> Children<T, Lower<T>> {
        let (value, rest) = (segment.segment_top_value(), self.rest(segment));
        let mut kids = children.get(value).cloned().unwrap_or_else(CompactOrdMap::new);
        put_back(&mut kids, rest.max_depth(), rest, |sibling, rest| self.join(sibling, rest));
        let mut children = children.clone();
        children.insert(value.clone(), kids);
        children
    }
}

/// Whether two parts hold the same stacks, as far as one look can tell.
fn same_at_a_glance<T: Clone + Eq + Hash>(a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> bool {
    lower_node_id(a) == lower_node_id(b)
        || match (&**a, &**b) {
            (Lower::Segment(a), Lower::Segment(b)) => {
                a.values.last() == b.values.last()
                    && lower_node_id(&a.next) == lower_node_id(&b.next)
                    && a.values == b.values
            }
            _ => false,
        }
}

/// Takes off the values on top that two parts share: these, top first, and the
/// two rests. It ends where the rests look the same, which is mostly at once.
fn take_shared_top<T: Clone + Eq + Hash>(
    a: &Arc<Lower<T>>,
    b: &Arc<Lower<T>>,
) -> (Vec<T>, [Arc<Lower<T>>; 2]) {
    let mut shared = Vec::new();
    let mut rests = [a.clone(), b.clone()];
    while !same_at_a_glance(&rests[0], &rests[1]) {
        let below = if let (Lower::Segment(a), Lower::Segment(b)) = (&*rests[0], &*rests[1]) {
            let same = a.values.iter().rev().zip(b.values.iter().rev()).take_while(|(a, b)| a == b);
            let before = shared.len();
            shared.extend(same.map(|(value, _)| value.clone()));
            let taken = shared.len() - before;
            if taken == 0 {
                break;
            }
            rests.each_ref().map(|rest| match &**rest {
                Lower::Segment(segment) if 1 < taken && taken < segment.values.len() => {
                    let left = segment.values.len() - taken;
                    segment_on(segment.values.iter().take(left).cloned().collect(), segment.next.clone())
                }
                Lower::Segment(segment) if taken == segment.values.len() => segment.next.clone(),
                _ => rest.segment_rest_arc(),
            })
        } else {
            let tops = rests.each_ref().map(nonempty_deterministic_top_step);
            let [Some((value, a)), Some((other, b))] = tops else { break };
            if value != other {
                break;
            }
            shared.push(value);
            [a, b]
        };
        rests = below;
    }
    (shared, rests)
}

struct UpperJoins<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> {
    done: FxHashMap<(usize, usize), Vec<Joined<Upper<T, A>>>>,
    /// Also counts the steps up here.
    lower: LowerJoins<T>,
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Default for UpperJoins<T, A> {
    fn default() -> Self {
        Self { done: FxHashMap::default(), lower: LowerJoins::default() }
    }
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> UpperJoins<T, A> {
    fn join(&mut self, a: &Arc<Upper<T, A>>, b: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        if Arc::ptr_eq(a, b) {
            return a.clone();
        }
        if !self.lower.long {
            return if self.lower.go_on() { self.join_anew(a, b) } else { a.clone() };
        }
        // Interfaces are mostly made on the way, so their own address says
        // nothing. They are known by the part they hold and its accumulator.
        fn address<T, A>(node: &Upper<T, A>) -> usize
        where
            T: Clone + Eq + Hash,
            A: Merge + Clone + Eq + Hash,
        {
            match node {
                Upper::Branch(branch) => Arc::as_ptr(branch) as usize,
                Upper::Interface(interface) => lower_node_id(&interface.inner),
            }
        }
        fn matches<T, A>(known: &Upper<T, A>, node: &Upper<T, A>) -> bool
        where
            T: Clone + Eq + Hash,
            A: Merge + Clone + Eq + Hash,
        {
            match (known, node) {
                (Upper::Interface(known), Upper::Interface(node)) => known.acc == node.acc,
                (Upper::Branch(_), Upper::Branch(_)) => true,
                _ => false,
            }
        }
        let pair = (address(a), address(b));
        let known = self.done.get(&pair).and_then(|known| {
            known.iter().find(|[left, right, _]| matches(left, a) && matches(right, b))
        });
        if let Some([_, _, joined]) = known {
            return joined.clone();
        }
        if !self.lower.go_on() {
            return a.clone();
        }
        let joined = self.join_anew(a, b);
        self.done.entry(pair).or_default().push([a.clone(), b.clone(), joined.clone()]);
        joined
    }

    fn join_anew(&mut self, a: &Arc<Upper<T, A>>, b: &Arc<Upper<T, A>>) -> Arc<Upper<T, A>> {
        count_work();
        match (&**a, &**b) {
            (Upper::Interface(a), Upper::Interface(b)) => self.join_interfaces(a, b),
            (Upper::Branch(a), Upper::Branch(b)) => self.join_branches(a, b),
            (Upper::Branch(branch), Upper::Interface(interface))
            | (Upper::Interface(interface), Upper::Branch(branch)) => {
                self.join_branches(branch, &interface_to_upperbranch(interface))
            }
        }
    }

    fn join_branches(
        &mut self,
        a: &Arc<UpperBranch<T, A>>,
        b: &Arc<UpperBranch<T, A>>,
    ) -> Arc<Upper<T, A>> {
        if Arc::ptr_eq(a, b) {
            return Arc::new(Upper::Branch(a.clone()));
        }
        let mut children = merge_children(&a.children, &b.children, |a, b| self.join(a, b));
        let empty = merge_optional_acc(&a.empty, &b.empty);
        if self.lower.long {
            one_each(&mut children, |node| node.max_depth(), |a, b| self.join(a, b));
            for branch in [a, b] {
                if branch.empty == empty && same_nodes(&children, &branch.children, Arc::ptr_eq) {
                    return Arc::new(Upper::Branch(branch.clone()));
                }
            }
        }
        try_promote(&Arc::new(Upper::Branch(Arc::new(UpperBranch {
            children,
            empty,
            max_depth: a.max_depth.max(b.max_depth),
        }))))
    }

    fn join_interfaces(
        &mut self,
        a: &Arc<Interface<T, A>>,
        b: &Arc<Interface<T, A>>,
    ) -> Arc<Upper<T, A>> {
        if same_at_a_glance(&a.inner, &b.inner) {
            if b.acc.subsumes(&a.acc) {
                return Arc::new(Upper::Interface(b.clone()));
            }
            if a.acc.subsumes(&b.acc) {
                return Arc::new(Upper::Interface(a.clone()));
            }
            return new_interface(a.inner.clone(), a.acc.merge(&b.acc));
        }
        if a.acc == b.acc {
            return new_interface(self.lower.join(&a.inner, &b.inner), a.acc.merge(&b.acc));
        }
        let (mut shared, [a_rest, b_rest]) = take_shared_top(&a.inner, &b.inner);
        if shared.is_empty() {
            let (a, b) = (interface_to_upperbranch(a), interface_to_upperbranch(b));
            return self.join_branches(&a, &b);
        }
        let a = Arc::new(Interface { inner: a_rest, acc: a.acc.clone() });
        let b = Arc::new(Interface { inner: b_rest, acc: b.acc.clone() });
        let joined = self.join_interfaces(&a, &b);
        shared.reverse();
        if let Upper::Interface(joined) = &*joined {
            let inner = new_segment(SV::from_vec(shared), joined.inner.clone());
            return new_interface(inner, joined.acc.clone());
        }
        shared.into_iter().fold(joined, |below, value| {
            let kids = CompactOrdMap::unit(below.max_depth(), below);
            new_branch(CompactMap::unit(value, kids), None)
        })
    }
}

impl<T: Clone + Eq + Hash> PartialEq for Lower<T> {
    fn eq(&self, other: &Self) -> bool {
        Comparison::of(|comparison| comparison.lower(self, other))
    }
}

impl<T: Clone + Eq + Hash> Eq for Lower<T> {}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> PartialEq for Upper<T, A> {
    fn eq(&self, other: &Self) -> bool {
        Comparison::of(|comparison| comparison.upper(self, other))
    }
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Eq for Upper<T, A> {}

/// One comparison of two graphs. It stops at the first difference, so all the
/// pairs it is done with are the same.
struct Comparison {
    steps: usize,
    /// More steps end it, in a step that is given up then.
    limit: usize,
    same: FxHashSet<(usize, usize)>,
}

impl Comparison {
    fn of(compare: impl FnOnce(&mut Self) -> bool) -> bool {
        let mut comparison = Self { steps: 0, limit: at_most(usize::MAX), same: FxHashSet::default() };
        let same = compare(&mut comparison);
        spend(comparison.steps);
        same
    }

    fn shared(&mut self, a: usize, b: usize, compare: impl FnOnce(&mut Self) -> bool) -> bool {
        if a == b {
            return true;
        }
        self.steps += 1;
        if self.steps > self.limit {
            return false;
        }
        if self.steps <= FEW {
            return compare(self);
        }
        if self.same.contains(&(a, b)) {
            return true;
        }
        let same = compare(self);
        if same {
            self.same.insert((a, b));
        }
        same
    }

    fn lower<T: Clone + Eq + Hash>(&mut self, a: &Lower<T>, b: &Lower<T>) -> bool {
        match (a, b) {
            (Lower::Segment(a), Lower::Segment(b)) => {
                Arc::ptr_eq(a, b)
                    || a.max_depth == b.max_depth
                        && a.segments_len == b.segments_len
                        && a.values == b.values
                        && self.lower_nodes(&a.next, &b.next)
            }
            (
                Lower::General { children: a, empty: a_empty, max_depth: a_depth, .. },
                Lower::General { children: b, empty: b_empty, max_depth: b_depth, .. },
            ) => {
                a_empty == b_empty
                    && a_depth == b_depth
                    && same_children(a, b, |a, b| self.lower_nodes(a, b))
            }
            _ => false,
        }
    }

    fn lower_nodes<T: Clone + Eq + Hash>(&mut self, a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> bool {
        self.shared(lower_node_id(a), lower_node_id(b), |this| this.lower(a, b))
    }

    fn upper<T, A>(&mut self, a: &Upper<T, A>, b: &Upper<T, A>) -> bool
    where
        T: Clone + Eq + Hash,
        A: Merge + Clone + Eq + Hash,
    {
        match (a, b) {
            (Upper::Interface(a), Upper::Interface(b)) => {
                Arc::ptr_eq(a, b) || a.acc == b.acc && self.lower_nodes(&a.inner, &b.inner)
            }
            (Upper::Branch(a), Upper::Branch(b)) => {
                Arc::ptr_eq(a, b)
                    || a.max_depth == b.max_depth
                        && a.empty == b.empty
                        && same_children(&a.children, &b.children, |a, b| {
                            let (a_id, b_id) = (Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize);
                            self.shared(a_id, b_id, |this| this.upper(a, b))
                        })
            }
            _ => false,
        }
    }
}

/// What `==` says of two maps of children, with `same` to compare the nodes.
fn same_children<T: Clone + Eq + Hash, N>(
    a: &Children<T, N>,
    b: &Children<T, N>,
    mut same: impl FnMut(&Arc<N>, &Arc<N>) -> bool,
) -> bool {
    let mut same_kids = |a: &CompactOrdMap<Arc<N>>, b: &CompactOrdMap<Arc<N>>| {
        a.len() == b.len()
            && a.iter().zip(b.iter()).all(|((a_depth, a), (b_depth, b))| {
                a_depth == b_depth && same(a, b)
            })
    };
    a.len() == b.len()
        && match (a, b) {
            (CompactMap::Inline(a), CompactMap::Inline(b)) => {
                a.iter().zip(b).all(|((x, a), (y, b))| x == y && same_kids(a, b))
            }
            (CompactMap::Large(large), CompactMap::Large(_)) => {
                a.ptr_eq(b) || large.iter().all(|(x, a)| b.get(x).is_some_and(|b| same_kids(a, b)))
            }
            _ => false,
        }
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

    /// All stacks of ones and twos that add up to `sum`, on two stacks with
    /// the guards of `ends`: every part is shared by two others.
    fn ladder(ends: [u32; 2], sum: usize) -> Stacks {
        let end = |value| Stacks::from_single_stack(vec![7, value], Guard(ends[value as usize]));
        let mut below = [end(0), end(1)];
        for _ in 0..sum {
            let next = below[1].push(1).merge(&below[0].push(2));
            below = [below[1].clone(), next];
        }
        below[1].clone()
    }

    fn listed(stacks: &Stacks) -> Vec<(Vec<u32>, Guard)> {
        let mut all = stacks.to_stacks(1 << 16).unwrap();
        all.sort();
        all
    }

    fn joined(parts: &[&Stacks]) -> Vec<(Vec<u32>, Guard)> {
        let mut all = std::collections::BTreeMap::new();
        for (stack, guard) in parts.iter().flat_map(|part| listed(part)) {
            all.entry(stack).and_modify(|known: &mut Guard| *known = known.merge(&guard)).or_insert(guard);
        }
        all.into_iter().collect()
    }

    /// Prefix operators `-` and `--` on a run of dashes: the stacks are only
    /// `7 6 .. 6 9` and `7 6 .. 6 8`, but every one is reached in many ways.
    #[test]
    fn stacks_reached_in_many_ways_are_kept_once() {
        for guards in [[0, 0], [0, 1]] {
            let end = |value: u32, guard| Stacks::from_single_stack(vec![7, value], Guard(guards[guard]));
            let mut runs = [end(9, 0), end(6, 0).push(9).merge(&end(8, 1))];
            for length in 2..=300u32 {
                let one = runs[1].popn(1).push(6).push(9);
                let two = runs[0].popn(1).push(6).push(8);
                runs = [runs[1].clone(), one.merge(&two)];
                assert!(runs[1].node_count_at_most(1 << 16) < 20 * length as usize + 200, "{length}");
                if length < 14 {
                    let mut all: Vec<_> = listed(&runs[1]).into_iter().map(|(stack, _)| stack).collect();
                    all.dedup();
                    assert!(all.iter().all(|stack| stack[0] == 7 && stack.len() <= length as usize + 2), "{length} {all:?}");
                    assert!(all.len() <= 2 * length as usize);
                }
            }
        }
    }

    /// The bound is on ways to walk, not on time: at 200 there are more than
    /// 10^40, so a walk that forgets what it has seen never ends.
    #[test]
    fn long_ladders_are_walked_once() {
        for ends in [[0, 0], [0, 1]] {
            for sum in [3, 12, 200] {
                let (one, two) = (ladder(ends, sum), ladder(ends, sum));
                assert!(one == two);
                assert!(one != ladder([ends[0], 2], sum));
                assert!(one != two.push(1));
                let (more, less) = (ladder(ends, sum + 1), ladder([1, 1], sum));
                let results = [one.merge(&two), one.merge(&more), more.merge(&less), one.merge(&more.popn(1))];
                if sum < 20 {
                    assert_eq!(listed(&results[0]), listed(&one));
                    assert_eq!(listed(&results[1]), joined(&[&one, &more]));
                    assert_eq!(listed(&results[2]), joined(&[&more, &less]));
                }
                let changed = one.apply(|guard| Guard(guard.0 + 5));
                let pruned = one.apply_and_prune(|guard| (guard.0 == 0).then_some(Guard(3)));
                let kept = one.apply_and_prune_no_promote(|guard| (guard.0 == 0).then_some(Guard(3)));
                let (parts, _) = one.apply_transform_and_decompose(|guard| (guard.0 == 0).then_some(Guard(3)));
                if sum < 20 {
                    let only = |keep: fn(u32) -> bool, guard: fn(u32) -> u32| {
                        let all = listed(&one).into_iter().filter(|(_, own)| keep(own.0));
                        all.map(|(stack, own)| (stack, Guard(guard(own.0)))).collect::<Vec<_>>()
                    };
                    assert_eq!(listed(&changed), only(|_| true, |own| own + 5));
                    assert_eq!(listed(&pruned), only(|own| own == 0, |_| 3));
                    assert_eq!(listed(&kept), listed(&pruned));
                    let parts: Vec<_> = parts.iter().map(|(top, rest)| rest.push(*top)).collect();
                    assert_eq!(joined(&parts.iter().collect::<Vec<_>>()), listed(&pruned));
                }
            }
        }
    }

    /// A number that is an integer too leads to the same stack twice, with two
    /// guards. Joining them must not walk down: the stack is as deep as the text.
    #[test]
    fn two_guards_on_one_deep_stack_are_joined_at_once() {
        let deep = Stacks::from_single_stack((0..1000).collect(), Guard(0));
        let (one, two) = (deep.push(7), deep.apply(|_| Guard(1)).push(7));
        let both = one.merge(&two);
        assert_eq!(both.single_interface_lower_id(), one.single_interface_lower_id());
        assert_eq!(listed(&both), joined(&[&one, &two]));

        // Built apart, or with something else further down.
        let apart = |bottom: u32, guard| {
            Stacks::from_single_stack(std::iter::once(bottom).chain(1..1000).collect(), Guard(guard))
        };
        let (one, two, other) = (apart(0, 0), apart(0, 1), apart(9, 1));
        assert_eq!(listed(&one.merge(&two)), joined(&[&one, &two]));
        assert_eq!(listed(&one.merge(&other)), joined(&[&one, &other]));
        assert_eq!(listed(&one.push(3).merge(&two.push(4))), joined(&[&one.push(3), &two.push(4)]));
        assert_eq!(listed(&one.merge(&two.push(999))), joined(&[&one, &two.push(999)]));
    }

    /// A tag that may stay open: 1, 2 and 3 are open tags, 10 to 13 what is
    /// inside of them, and 0 is the start.
    fn inside(stacks: &Stacks) -> Stacks {
        stacks.peek_values().into_iter().fold(Stacks::empty(), |all, top| {
            let own = stacks.isolate(Some(top));
            all.merge(&if top < 10 { own.push(10 + top) } else { own })
        })
    }

    /// Reads a tag: opening ones are 1 to 3, closing ones 11 to 13.
    fn read_tag(stacks: &Stacks, tag: u32) -> Stacks {
        let open = (1..=3).filter(|tag| stacks.peek_values().contains(tag));
        let all = open.fold(stacks.clone(), |all, tag| all.merge(&inside(&stacks.pop_top_value(&tag))));
        if tag < 10 {
            return all.push(tag);
        }
        let below = |stacks: &Stacks, top| {
            if stacks.peek_values().contains(&top) { stacks.pop_top_value(&top) } else { Stacks::empty() }
        };
        inside(&below(&all, tag - 10).merge(&below(&below(&all, tag), tag - 10)))
    }

    /// The same for one stack.
    fn read_tag_alone(stack: &[u32], tag: u32) -> Vec<Vec<u32>> {
        let inside = |stack: &[u32]| match stack[stack.len() - 1] {
            top if top < 10 => [stack, &[10 + top]].concat(),
            _ => stack.to_vec(),
        };
        let mut all = vec![stack.to_vec()];
        if let [below @ .., 1..=3] = stack {
            all.push(inside(below));
        }
        let read = all.iter().filter_map(|stack| match &stack[..] {
            _ if tag < 10 => Some([stack, &[tag][..]].concat()),
            [below @ .., open] if open + 10 == tag => Some(inside(below)),
            [below @ .., open, top] if open + 10 == tag && *top == tag => Some(inside(below)),
            _ => None,
        });
        read.collect()
    }

    /// The most parts that were joined for one tag of a text.
    fn most_work(text: impl Iterator<Item = u32>) -> u64 {
        let mut stacks = Stacks::from_single_stack(vec![0], Guard(0));
        let step = |tag| {
            super::super::keep_once::take_work();
            stacks = read_tag(&stacks, tag);
            assert!(!stacks.is_empty());
            super::super::keep_once::take_work()
        };
        text.map(step).max().unwrap()
    }

    /// Every step may read an open tag as closed or not, so the stacks are all
    /// that leave some of them out. They must not cost more in a longer text.
    #[test]
    fn tags_that_may_stay_open_take_as_long_in_a_long_text() {
        let mut seed = 7u64;
        let mut random = move |below: u32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % u64::from(below)) as u32
        };
        for guards in 0..40 {
            let mut stacks = Stacks::from_single_stack(vec![0], Guard(guards));
            let mut alone = std::collections::BTreeSet::from([vec![0]]);
            for _ in 0..12 {
                let tag = if random(3) == 0 { 11 + random(3) } else { 1 + random(3) };
                stacks = read_tag(&stacks, tag);
                alone = alone.iter().flat_map(|stack| read_tag_alone(stack, tag)).collect();
                let all = listed(&stacks).into_iter().map(|(stack, _)| stack).collect();
                assert_eq!(alone, all);
                if alone.is_empty() {
                    break;
                }
            }
        }

        let texts: [&dyn Fn(usize) -> u32; 6] = [
            &|_| 1,
            &|at| 1 + (at % 3) as u32,
            &|at| [1, 2, 1, 11][at % 4],
            &|at| [1, 3, 1, 11][at % 4],
            &|at| if at < 2000 { 1 + (at % 2) as u32 } else { 11 },
            &|at| if at < 2500 { 2 } else { [1, 1, 3, 11][at % 4] },
        ];
        for (number, text) in texts.iter().enumerate() {
            let most = most_work((0..3000).map(text));
            assert!(most < 250, "text {number}: {most} parts");
        }

        // A closing tag also closes up to eight later ones that stayed open.
        let mut open = Vec::new();
        let most = most_work((0..1500).map(|_| {
            if open.is_empty() || random(5) > 1 {
                open.push(1 + random(3));
                return open[open.len() - 1];
            }
            let at = open.len() - 1 - random(open.len().min(9) as u32) as usize;
            10 + open.drain(at..).next().unwrap()
        }));
        assert!(most < 1000, "random text: {most} parts");
    }

    /// Two children of one value are kept apart by their depth. When the
    /// deepest stacks of one are dropped, it may become as deep as the other.
    #[test]
    fn dropping_stacks_keeps_the_others() {
        let stacks = [
            (vec![1, 2, 3, 4, 9], Guard(0)),
            (vec![5, 4, 9], Guard(1)),
            (vec![6, 9], Guard(2)),
            (vec![7, 8, 9], Guard(1)),
            (vec![8, 9], Guard(3)),
        ];
        let deep = Stacks::from_stacks(&stacks[..2]);
        let shallow = Stacks::from_stacks(&stacks[2..]);
        let all = deep.merge(&shallow);
        for dropped in 0..4 {
            let mut expected: Vec<_> = stacks.iter().filter(|(_, own)| own.0 != dropped).cloned().collect();
            expected.sort();
            let keep = |own: &Guard| (own.0 != dropped).then_some(*own);
            assert_eq!(listed(&all.apply_and_prune(keep)), expected);
            assert_eq!(listed(&all.apply_and_prune_no_promote(keep)), expected);
            let (parts, _) = all.apply_transform_and_decompose(keep);
            let parts: Vec<_> = parts.iter().map(|(top, rest)| rest.push(*top)).collect();
            assert_eq!(joined(&parts.iter().collect::<Vec<_>>()), expected);
        }
    }
}
