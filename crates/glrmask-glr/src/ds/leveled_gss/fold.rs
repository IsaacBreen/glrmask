//! Turning a graph of stacks into another representation, each part once.
use super::*;

/// The other representation: a value of `S` stands for a set of stacks.
pub trait StackFold<T, S> {
    /// The stacks of `below` with `value` on top.
    fn push(&mut self, value: &T, below: S) -> S;

    /// The stacks of every child with its value on top, and the stack without
    /// values if `empty`. A value may come more than once.
    fn gather(&mut self, children: &mut Vec<(T, S)>, empty: bool) -> S;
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
        if let Upper::Interface(interface) = &*self.inner {
            if interface.inner.children_is_empty() && !interface.inner.empty() {
                return SmallVec::new();
            }
            return smallvec![(interface.acc.clone(), fold_lower(&interface.inner, known, to))];
        }
        let mut accumulators = Vec::new();
        let mut upper = FxHashMap::default();
        let parts = fold_upper(&self.inner, &mut accumulators, &mut upper, known, to);
        parts.into_iter().map(|(index, set)| (accumulators[index].clone(), set)).collect()
    }
}

fn fold_lower<T: Clone + Eq + Hash, S: Copy>(
    node: &Arc<Lower<T>>, known: &mut FxHashMap<usize, S>, to: &mut impl StackFold<T, S>,
) -> S {
    let shared = Arc::strong_count(node) > 1
        || matches!(&**node, Lower::Segment(segment) if Arc::strong_count(segment) > 1);
    let id = lower_node_id(node);
    if shared && let Some(&set) = known.get(&id) {
        return set;
    }
    let set = match &**node {
        Lower::Segment(segment) => {
            let below = fold_lower(&segment.next, known, to);
            segment.values.iter().fold(below, |below, value| to.push(value, below))
        }
        Lower::General { children, empty, .. } => {
            let mut parts = Vec::with_capacity(children.len());
            for (value, below) in children.iter() {
                for below in below.values() {
                    parts.push((value.clone(), fold_lower(below, known, to)));
                }
            }
            to.gather(&mut parts, *empty)
        }
    };
    if shared {
        known.insert(id, set);
    }
    set
}

fn fold_upper<T, A, S>(
    node: &Arc<Upper<T, A>>, accumulators: &mut Vec<A>, upper: &mut FxHashMap<usize, Parts<S>>,
    known: &mut FxHashMap<usize, S>, to: &mut impl StackFold<T, S>,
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
            return smallvec![(index, fold_lower(&interface.inner, known, to))];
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
            for (index, set) in fold_upper(below, accumulators, upper, known, to) {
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
