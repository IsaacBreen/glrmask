//! Walking down a graph of stacks without taking it apart.
use super::*;
use crate::ds::stack_vecs::dispatch::DynIter;

/// The stacks below one or more values, in a graph of stacks.
///
/// A graph can stand for exponentially many stacks, but it has few places. So a
/// walk that goes on from each place only once is short, and it makes no nodes.
pub struct Place<'a, T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> {
    part: Part<'a, T, A>,
    /// The values of a segment that are above this place.
    above: usize,
}

enum Part<'a, T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> {
    Branch(&'a Arc<UpperBranch<T, A>>),
    Lower(&'a Arc<Lower<T>>),
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Clone for Part<'_, T, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Copy for Part<'_, T, A> {}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Clone for Place<'_, T, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Copy for Place<'_, T, A> {}

/// The same for the same place, while the graph lives.
pub type PlaceId = (usize, usize);

impl<T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> LeveledGSS<T, A> {
    /// All stacks of the graph.
    pub fn place(&self) -> Place<'_, T, A> {
        Place::upper(&self.inner)
    }
}

impl<'a, T: Clone + Eq + Hash, A: Merge + Clone + Eq + Hash> Place<'a, T, A> {
    fn upper(node: &'a Upper<T, A>) -> Self {
        match node {
            Upper::Branch(branch) => Self { part: Part::Branch(branch), above: 0 },
            Upper::Interface(interface) => Self::lower(&interface.inner),
        }
    }

    fn lower(node: &'a Arc<Lower<T>>) -> Self {
        Self { part: Part::Lower(node), above: 0 }
    }

    pub fn id(&self) -> PlaceId {
        let address = match self.part {
            Part::Branch(branch) => Arc::as_ptr(branch) as usize,
            Part::Lower(node) => lower_node_id(node),
        };
        (address, self.above)
    }

    /// Each value on top here, with the stacks below it. A value may come more
    /// than once.
    pub fn for_each(&self, mut f: impl FnMut(&'a T, Self)) {
        match self.part {
            Part::Branch(branch) => {
                for (value, kids) in branch.children.iter() {
                    kids.values().for_each(|kid| f(value, Self::upper(kid)));
                }
            }
            Part::Lower(node) => match &**node {
                Lower::General { children, .. } => {
                    for (value, kids) in children.iter() {
                        kids.values().for_each(|kid| f(value, Self::lower(kid)));
                    }
                }
                Lower::Segment(segment) => {
                    let DynIter::Slice(values) = segment.values.iter();
                    let last = values.len() - 1 - self.above;
                    let below = Self { above: self.above + 1, ..*self };
                    f(&values.as_slice()[last], if last > 0 { below } else { Self::lower(&segment.next) });
                }
            },
        }
    }
}
