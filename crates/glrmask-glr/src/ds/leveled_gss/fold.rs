//! Turning a graph of stacks into another representation and back, each part once.
use super::*;

/// The other representation: a value of `S` stands for a set of stacks.
pub trait StackFold<T, S> {
    /// The stacks of `below` with `value` on top.
    fn push(&mut self, value: &T, below: S) -> S;

    /// The stacks of every child with its value on top, and the stack without
    /// values if `empty`. A value may come more than once.
    fn gather(&mut self, children: &mut Vec<(T, S)>, empty: bool) -> S;
}

/// The other representation, when its sets are to become a graph of stacks.
pub trait StackSource<T, S> {
    /// The value on top of every stack of a set, and the stacks below it. `None`
    /// if there are several, or if the set holds the stack without values.
    fn only(&self, set: S) -> Option<(T, S)>;

    /// Call `f` with every top value, each once, and the stacks below it. Returns
    /// whether the set holds the stack without values.
    fn cells(&self, set: S, f: impl FnMut(T, S));

    /// Whether the set holds the stack without values.
    fn has_empty(&self, set: S) -> bool;
}

/// Which node a set was made from or became, so that every part is made once and
/// what did not change stays the node it was.
pub struct Nodes<T: Clone + Eq + Hash, S> {
    known: FxHashMap<usize, S>,
    nodes: Vec<Arc<Lower<T>>>,
    /// For each set a place in `nodes`, and how many values of that segment count
    /// from below. All of them for `usize::MAX`.
    made: FxHashMap<S, (usize, usize)>,
}

impl<T: Clone + Eq + Hash, S: Copy + Eq + Hash> Default for Nodes<T, S> {
    fn default() -> Self {
        Self { known: FxHashMap::default(), nodes: Vec::new(), made: FxHashMap::default() }
    }
}

impl<T: Clone + Eq + Hash, S: Copy + Eq + Hash> Nodes<T, S> {
    /// Forget everything.
    pub fn clear(&mut self) {
        self.known.clear();
        self.nodes.clear();
        self.made.clear();
    }

    fn add(&mut self, set: S, node: Arc<Lower<T>>) {
        self.made.insert(set, (self.nodes.len(), usize::MAX));
        self.nodes.push(node);
    }

    fn get(&mut self, set: S) -> Option<Arc<Lower<T>>> {
        let &(at, count) = self.made.get(&set)?;
        let node = &self.nodes[at];
        let Lower::Segment(segment) = &**node else { return Some(node.clone()) };
        if count >= segment.values.len() {
            return Some(node.clone());
        }
        let left_out = segment.values.len() - count;
        let part = Arc::new(Lower::Segment(Arc::new(Segment {
            values: segment.values.take(count),
            next: segment.next.clone(),
            max_depth: segment.max_depth - left_out as u32,
            segments_len: segment.segments_len - left_out,
            rest: OnceLock::new(),
            known: Known::default(),
        })));
        self.add(set, part.clone());
        Some(part)
    }
}

/// Told about every set that a node becomes.
trait Keep<T: Clone + Eq + Hash, S> {
    fn node(&mut self, _: &Arc<Lower<T>>, _: S) {}
    /// The lowest values of a segment, without those above.
    fn part(&mut self, _: S, _: usize) {}
}

impl<T: Clone + Eq + Hash, S> Keep<T, S> for () {}

/// The part of [`Nodes`] that a fold fills.
struct Kept<'a, T: Clone + Eq + Hash, S> {
    nodes: &'a mut Vec<Arc<Lower<T>>>,
    made: &'a mut FxHashMap<S, (usize, usize)>,
}

impl<T: Clone + Eq + Hash, S: Copy + Eq + Hash> Keep<T, S> for Kept<'_, T, S> {
    fn node(&mut self, node: &Arc<Lower<T>>, set: S) {
        self.made.insert(set, (self.nodes.len(), usize::MAX));
        self.nodes.push(node.clone());
    }

    fn part(&mut self, set: S, count: usize) {
        self.made.entry(set).or_insert((self.nodes.len(), count));
    }
}

type Parts<S> = SmallVec<[(usize, S); 2]>;

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> LeveledGSS<T, A> {
    /// The stacks of each accumulator, as [`Self::partition_by_accumulator`]
    /// gives them.
    ///
    /// The graph can stand for exponentially many stacks, and taking it apart
    /// value by value makes new nodes where alternatives meet, so that nothing
    /// says any more which parts are the same. Here every node is folded once.
    ///
    /// `known` holds the nodes met, by address. It can be used for other graphs
    /// as well, for as long as all of them stay alive.
    pub fn fold<S: Copy>(
        &self, known: &mut FxHashMap<usize, S>, to: &mut impl StackFold<T, S>,
    ) -> SmallVec<[(A, S); 1]> {
        self.fold_with(known, to, &mut ())
    }

    fn fold_with<S: Copy>(
        &self, known: &mut FxHashMap<usize, S>, to: &mut impl StackFold<T, S>,
        keep: &mut impl Keep<T, S>,
    ) -> SmallVec<[(A, S); 1]> {
        if let Upper::Interface(interface) = &*self.inner {
            if interface.inner.children_is_empty() && !interface.inner.empty() {
                return SmallVec::new();
            }
            let set = fold_lower(&interface.inner, known, to, keep);
            return smallvec![(interface.acc.clone(), set)];
        }
        let mut accumulators = Vec::new();
        let mut upper = FxHashMap::default();
        let parts = fold_upper(&self.inner, &mut accumulators, &mut upper, known, to, keep);
        parts.into_iter().map(|(index, set)| (accumulators[index].clone(), set)).collect()
    }

    /// [`Self::fold`] for stacks that all have one accumulator, `None` for others.
    /// `nodes` remembers the nodes met, for [`Self::unfold`].
    pub fn fold_keeping<S: Copy + Eq + Hash>(
        &self, nodes: &mut Nodes<T, S>, to: &mut impl StackFold<T, S>,
    ) -> Option<(A, S)> {
        let Nodes { known, nodes, made } = nodes;
        let mut parts = self.fold_with(known, to, &mut Kept { nodes, made });
        if parts.len() == 1 { parts.pop() } else { None }
    }

    /// The stacks of a set that is not empty, all with one accumulator.
    pub fn unfold<S: Copy + Eq + Hash>(
        set: S, accumulator: A, nodes: &mut Nodes<T, S>, from: &impl StackSource<T, S>,
    ) -> Self {
        Self { inner: new_interface(unfold_lower(set, nodes, from), accumulator) }
    }
}

fn unfold_lower<T: Clone + Eq + Hash, S: Copy + Eq + Hash>(
    set: S, nodes: &mut Nodes<T, S>, from: &impl StackSource<T, S>,
) -> Arc<Lower<T>> {
    let mut values = Vec::new();
    let mut below = set;
    let next = loop {
        if let Some(node) = nodes.get(below) {
            break node;
        }
        if let Some((value, rest)) = from.only(below) {
            values.push(value);
            below = rest;
            continue;
        }
        let mut cells = SmallVec::<[(T, S); 8]>::new();
        from.cells(below, |value, below| cells.push((value, below)));
        let mut children = CompactMap::new();
        for (value, below) in cells {
            let child = unfold_lower(below, nodes, from);
            children.insert(value, CompactOrdMap::unit(child.max_depth(), child));
        }
        let max_depth = max_depth_from_children(&children, |child| child.max_depth());
        let empty = from.has_empty(below);
        let node = Arc::new(Lower::General { children, empty, max_depth, known: Known::default() });
        nodes.add(below, node.clone());
        break node;
    };
    if values.is_empty() {
        return next;
    }
    values.reverse();
    let node = Arc::new(Lower::Segment(Arc::new(Segment {
        max_depth: next.max_depth() + values.len() as u32,
        segments_len: next.segments_len() + values.len(),
        values: SV::from_vec(values),
        next,
        rest: OnceLock::new(),
        known: Known::default(),
    })));
    nodes.add(set, node.clone());
    node
}

fn fold_lower<T: Clone + Eq + Hash, S: Copy>(
    node: &Arc<Lower<T>>, known: &mut FxHashMap<usize, S>, to: &mut impl StackFold<T, S>,
    keep: &mut impl Keep<T, S>,
) -> S {
    let shared = Arc::strong_count(node) > 1
        || matches!(&**node, Lower::Segment(segment) if Arc::strong_count(segment) > 1);
    let id = lower_node_id(node);
    if shared && let Some(&set) = known.get(&id) {
        return set;
    }
    let set = match &**node {
        Lower::Segment(segment) => {
            let mut set = fold_lower(&segment.next, known, to, keep);
            for (index, value) in segment.values.iter().enumerate() {
                set = to.push(value, set);
                if index + 1 < segment.values.len() {
                    keep.part(set, index + 1);
                }
            }
            set
        }
        Lower::General { children, empty, .. } => {
            let mut parts = Vec::with_capacity(children.len());
            for (value, below) in children.iter() {
                for below in below.values() {
                    parts.push((value.clone(), fold_lower(below, known, to, keep)));
                }
            }
            to.gather(&mut parts, *empty)
        }
    };
    keep.node(node, set);
    if shared {
        known.insert(id, set);
    }
    set
}

fn fold_upper<T, A, S>(
    node: &Arc<Upper<T, A>>, accumulators: &mut Vec<A>, upper: &mut FxHashMap<usize, Parts<S>>,
    known: &mut FxHashMap<usize, S>, to: &mut impl StackFold<T, S>, keep: &mut impl Keep<T, S>,
) -> Parts<S>
where
    T: Clone + Eq + Hash,
    A: Merge + Clone + Eq + Hash,
    S: Copy,
{
    let mut number = |accumulator: &A| {
        accumulators.iter().position(|known| known == accumulator).unwrap_or_else(|| {
            accumulators.push(accumulator.clone());
            accumulators.len() - 1
        })
    };
    let branch = match &**node {
        Upper::Interface(interface) => {
            if interface.inner.children_is_empty() && !interface.inner.empty() {
                return SmallVec::new();
            }
            let index = number(&interface.acc);
            return smallvec![(index, fold_lower(&interface.inner, known, to, keep))];
        }
        Upper::Branch(branch) => branch,
    };
    let id = Arc::as_ptr(node) as usize;
    if let Some(parts) = upper.get(&id) {
        return parts.clone();
    }
    let empty = branch.empty.as_ref().map(number);
    let mut children = SmallVec::<[(usize, Vec<(T, S)>); 2]>::new();
    children.extend(empty.map(|index| (index, Vec::new())));
    for (value, below) in branch.children.iter() {
        for below in below.values() {
            for (index, set) in fold_upper(below, accumulators, upper, known, to, keep) {
                match children.iter_mut().find(|(known, _)| *known == index) {
                    Some((_, children)) => children.push((value.clone(), set)),
                    None => children.push((index, vec![(value.clone(), set)])),
                }
            }
        }
    }
    let parts = children
        .into_iter()
        .map(|(index, mut children)| (index, to.gather(&mut children, empty == Some(index))))
        .collect::<Parts<S>>();
    upper.insert(id, parts.clone());
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The other representation is a plain list, and counts the work.
    #[derive(Default)]
    struct Listed {
        sets: Vec<Vec<Vec<u32>>>,
        steps: usize,
    }

    impl StackFold<u32, usize> for Listed {
        fn push(&mut self, value: &u32, below: usize) -> usize {
            self.gather(&mut vec![(*value, below)], false)
        }

        fn gather(&mut self, children: &mut Vec<(u32, usize)>, empty: bool) -> usize {
            self.steps += 1;
            let mut stacks = if empty { vec![Vec::new()] } else { Vec::new() };
            for &mut (value, below) in children {
                stacks.extend(self.sets[below].iter().map(|stack| {
                    let mut stack = stack.clone();
                    stack.push(value);
                    stack
                }));
            }
            stacks.sort();
            stacks.dedup();
            self.sets.push(stacks);
            self.sets.len() - 1
        }
    }

    fn check(gss: &LeveledGSS<u32, ()>) {
        let mut listed = Listed::default();
        let parts = gss.fold(&mut FxHashMap::default(), &mut listed);
        let mut expected = gss
            .to_stacks(usize::MAX)
            .unwrap()
            .into_iter()
            .map(|(stack, ())| stack)
            .collect::<Vec<_>>();
        expected.sort();
        expected.dedup();
        let got = parts.first().map_or(Vec::new(), |&((), set)| listed.sets[set].clone());
        assert_eq!(got, expected);
    }

    #[test]
    fn folds_to_the_same_stacks() {
        check(&LeveledGSS::empty());
        let mut random = 1u32;
        let mut below = |limit: u32| {
            random = random.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            (random >> 10) % limit
        };
        for _ in 0..200 {
            let stacks = (0..1 + below(12))
                .map(|_| ((0..below(6)).map(|_| below(3)).collect::<Vec<_>>(), ()))
                .collect::<Vec<_>>();
            check(&LeveledGSS::from_stacks(&stacks));
        }
    }

    /// Numbered sets: the values on top with what is below, and whether the
    /// stack without values is there.
    #[derive(Default)]
    struct Numbered(Vec<(Vec<(u32, usize)>, bool)>);

    impl StackFold<u32, usize> for Numbered {
        fn push(&mut self, value: &u32, below: usize) -> usize {
            self.gather(&mut vec![(*value, below)], false)
        }

        fn gather(&mut self, children: &mut Vec<(u32, usize)>, empty: bool) -> usize {
            children.sort();
            children.dedup();
            let set = (std::mem::take(children), empty);
            self.0.iter().position(|known| *known == set).unwrap_or_else(|| {
                self.0.push(set);
                self.0.len() - 1
            })
        }
    }

    impl StackSource<u32, usize> for Numbered {
        fn only(&self, set: usize) -> Option<(u32, usize)> {
            match &self.0[set] {
                (cells, false) if cells.len() == 1 => Some(cells[0]),
                _ => None,
            }
        }

        fn cells(&self, set: usize, mut f: impl FnMut(u32, usize)) {
            self.0[set].0.iter().for_each(|&(value, below)| f(value, below));
        }

        fn has_empty(&self, set: usize) -> bool {
            self.0[set].1
        }
    }

    #[test]
    fn unfolds_to_the_nodes_it_was_folded_from() {
        let two = LeveledGSS::<u32, ()>::from_stacks(&[(vec![1, 2, 3], ()), (vec![1, 4, 5], ())]);
        let gss = two.push(6).push(7).push(8);
        let (mut nodes, mut sets) = (Nodes::default(), Numbered::default());
        let ((), set) = gss.fold_keeping(&mut nodes, &mut sets).unwrap();
        let inner = |gss: &LeveledGSS<u32, ()>| match &*gss.inner {
            Upper::Interface(interface) => interface.inner.clone(),
            Upper::Branch(_) => panic!("one accumulator"),
        };
        let same = LeveledGSS::unfold(set, (), &mut nodes, &sets);
        assert!(Arc::ptr_eq(&inner(&same), &inner(&gss)));

        // Part of a segment, with another value on it, and the two together.
        let six = sets.only(sets.only(set).unwrap().1).unwrap().1;
        let nine = sets.push(&9, six);
        let both = sets.gather(&mut vec![(8, sets.only(set).unwrap().1), (9, six)], true);
        let pushed = LeveledGSS::unfold(nine, (), &mut nodes, &sets);
        assert_eq!(pushed.to_stacks(9), two.push(6).push(9).to_stacks(9));
        let both = LeveledGSS::unfold(both, (), &mut nodes, &sets);
        assert_eq!(both.max_depth(), 6);
        assert_eq!(both.to_stacks(9).unwrap().len(), 5);
    }

    #[test]
    fn unfolds_to_the_same_stacks() {
        let mut random = 7u32;
        let mut below = |limit: u32| {
            random = random.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            (random >> 10) % limit
        };
        let sorted = |gss: &LeveledGSS<u32, ()>| {
            let mut stacks = gss.to_stacks(usize::MAX).unwrap();
            stacks.sort();
            stacks.dedup();
            stacks
        };
        for _ in 0..200 {
            let stacks = (0..1 + below(12))
                .map(|_| ((0..below(6)).map(|_| below(3)).collect::<Vec<_>>(), ()))
                .collect::<Vec<_>>();
            let gss = LeveledGSS::from_stacks(&stacks);
            let mut sets = Numbered::default();
            let ((), set) = gss.fold_keeping(&mut Nodes::default(), &mut sets).unwrap();
            // From new nodes only.
            let again = LeveledGSS::unfold(set, (), &mut Nodes::default(), &sets);
            assert_eq!(sorted(&again), sorted(&gss));
            assert_eq!(again.max_depth(), gss.max_depth());
        }
    }

    /// Runs of 60 parts, each one value or two: far too many stacks to list.
    #[test]
    fn folds_shared_parts_once() {
        #[derive(Default)]
        struct Steps(usize);
        impl StackFold<u32, ()> for Steps {
            fn push(&mut self, _: &u32, (): ()) {
                self.0 += 1;
            }
            fn gather(&mut self, children: &mut Vec<(u32, ())>, _: bool) {
                self.0 += children.len();
            }
        }
        let mut last = [LeveledGSS::from_stacks(&[(vec![0], ())]), LeveledGSS::empty()];
        for _ in 0..60 {
            let next = last[0].push(1).merge(&last[1].push(2).push(3));
            last = [next, last[0].clone()];
        }
        let mut steps = Steps::default();
        last[0].fold(&mut FxHashMap::default(), &mut steps);
        assert!(steps.0 < 2000, "{}", steps.0);
    }
}
