//! What a set of stacks knows of others, so that a join needn't walk.
//!
//! Where every tag may stay open, a set of stacks grows with each token and holds
//! the one before. Its parts do so too, all the way down, and a join that finds
//! this out by walking takes longer with every token. Two things prevent that:
//!
//! - A set knows which set it grew from. A few steps tell whether one is an
//!   earlier state of the other.
//! - A set remembers its last join. The next token often joins the same two sets
//!   again, one level further down. And a set that holds the result holds both.
//!
//! Only careful joins write this down, see `join`, so most texts pay nothing.

use std::sync::{Mutex, MutexGuard, Weak};

use super::*;

/// A state of a growing set. `jump` leads to an earlier one, so that any earlier
/// state is found in a logarithmic number of steps. Without one it is the first.
struct Version {
    before: Option<Arc<Version>>,
    jump: Option<Arc<Version>>,
    age: u32,
}

impl Version {
    fn first() -> Arc<Self> {
        Arc::new(Self { before: None, jump: None, age: 0 })
    }

    fn after(before: &Arc<Self>) -> Arc<Self> {
        let jump = before.jump();
        let same = before.age - jump.age == jump.age - jump.jump().age;
        let jump = if same { jump.jump() } else { before };
        Arc::new(Self { before: Some(before.clone()), jump: Some(jump.clone()), age: before.age + 1 })
    }

    fn jump(self: &Arc<Self>) -> &Arc<Self> {
        self.jump.as_ref().unwrap_or(self)
    }

    /// Whether this is `later` or an earlier state of the same set.
    fn is_in(self: &Arc<Self>, mut later: &Arc<Self>) -> bool {
        while let Some(before) = &later.before
            && later.age > self.age
        {
            later = if later.jump().age < self.age { before } else { later.jump() };
        }
        Arc::ptr_eq(self, later)
    }
}

impl Drop for Version {
    /// A long history is dropped in a loop. Recursion would overflow the stack.
    fn drop(&mut self) {
        drop(self.jump.take());
        let mut before = self.before.take();
        while let Some(mut version) = before.and_then(Arc::into_inner) {
            drop(version.jump.take());
            before = version.before.take();
        }
    }
}

/// A part that may be gone. While this exists, its address isn't used again.
enum Seen<T: Clone + Eq + Hash> {
    General(Weak<Lower<T>>),
    Segment(Weak<Segment<T>>),
}

impl<T: Clone + Eq + Hash> Seen<T> {
    fn of(node: &Arc<Lower<T>>) -> Self {
        match &**node {
            Lower::General { .. } => Self::General(Arc::downgrade(node)),
            Lower::Segment(segment) => Self::Segment(Arc::downgrade(segment)),
        }
    }

    fn is(&self, node: &Arc<Lower<T>>) -> bool {
        let address = match self {
            Self::General(seen) => seen.as_ptr() as usize,
            Self::Segment(seen) => seen.as_ptr() as usize,
        };
        address == lower_node_id(node)
    }

    fn get(&self) -> Option<Arc<Lower<T>>> {
        match self {
            Self::General(seen) => seen.upgrade(),
            Self::Segment(seen) => seen.upgrade().map(|segment| Arc::new(Lower::Segment(segment))),
        }
    }
}

struct Facts<T: Clone + Eq + Hash> {
    version: Mutex<Option<Arc<Version>>>,
    /// The other part of the last join, and the result.
    last: Mutex<Option<[Seen<T>; 2]>>,
}

/// What a part knows of others. A copy knows nothing, as it may be changed.
pub(super) struct Known<T: Clone + Eq + Hash>(OnceLock<Box<Facts<T>>>);

impl<T: Clone + Eq + Hash> Default for Known<T> {
    fn default() -> Self {
        Self(OnceLock::new())
    }
}

impl<T: Clone + Eq + Hash> Clone for Known<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T: Clone + Eq + Hash> Known<T> {
    fn facts(&self) -> &Facts<T> {
        self.0.get_or_init(|| Box::new(Facts { version: Mutex::new(None), last: Mutex::new(None) }))
    }

    fn version(&self) -> Arc<Version> {
        locked(&self.facts().version).get_or_insert_with(Version::first).clone()
    }

    /// Writes down that this holds an older set. It can only say so of one. It
    /// takes the one with the longer history, until something grew from this.
    fn holds(&self, older: &Arc<Version>) {
        let mut version = locked(&self.facts().version);
        let free = version.as_ref().is_none_or(|own| Arc::strong_count(own) == 1 && own.age <= older.age);
        if free {
            *version = Some(Version::after(older));
        }
    }

    pub(super) fn is_nothing(&self) -> bool {
        self.0.get().is_none()
    }

    /// To call before stacks are added to this very part.
    pub(super) fn grows(&mut self) {
        let facts = self.0.take();
        let version = facts.and_then(|facts| facts.version.into_inner().unwrap_or_else(|version| version.into_inner()));
        if let Some(version) = version {
            self.holds(&version);
        }
    }
}

fn locked<V>(value: &Mutex<V>) -> MutexGuard<'_, V> {
    value.lock().unwrap_or_else(|value| value.into_inner())
}

fn known<T: Clone + Eq + Hash>(node: &Lower<T>) -> &Known<T> {
    match node {
        Lower::General { known, .. } => known,
        Lower::Segment(segment) => &segment.known,
    }
}

fn facts<T: Clone + Eq + Hash>(node: &Lower<T>) -> Option<&Facts<T>> {
    known(node).0.get().map(|facts| &**facts)
}

/// Whether one of two parts knows something, so that their join should too.
pub(super) fn knows<T: Clone + Eq + Hash>(a: &Lower<T>, b: &Lower<T>) -> bool {
    if KNOBS.known == 0 { return false; }
    facts(a).is_some() || facts(b).is_some()
}

/// Whether `later` is known to have grown from `node`.
fn grew_into<T: Clone + Eq + Hash>(node: &Lower<T>, later: &Lower<T>) -> bool {
    let version = |node| locked(&facts(node)?.version).clone();
    matches!((version(node), version(later)), (Some(version), Some(later)) if version.is_in(&later))
}

/// The join of two parts, if they know it.
pub(super) fn known_join<T: Clone + Eq + Hash>(a: &Arc<Lower<T>>, b: &Arc<Lower<T>>) -> Option<Arc<Lower<T>>> {
    if KNOBS.known == 0 { return None; }
    if KNOBS.pairs > 0 { spend(KNOBS.pairs); }
    if grew_into(a, b) {
        return Some(b.clone());
    }
    if grew_into(b, a) {
        return Some(a.clone());
    }
    [(a, b), (b, a)].into_iter().find_map(|(part, other)| {
        let last = locked(&facts(part)?.last);
        let [partner, joined] = last.as_ref()?;
        if partner.is(other) {
            return joined.get();
        }
        let held = joined.is(other) || joined.get().is_some_and(|joined| grew_into(&joined, other));
        held.then(|| other.clone())
    })
}

/// Writes down that `a` and `b` give `joined`, which may be one of them.
pub(super) fn write_down<T: Clone + Eq + Hash>(a: &Arc<Lower<T>>, b: &Arc<Lower<T>>, joined: &Arc<Lower<T>>) {
    if KNOBS.known == 0 { return; }
    let id = lower_node_id(joined);
    let parts = [(a, b), (b, a)];
    if let Some((_, less)) = parts.iter().find(|(all, _)| lower_node_id(all) == id) {
        known(joined).holds(&known(less).version());
    } else {
        let [one, other] = [a, b].map(|part| known(part).version());
        known(joined).holds(if one.age < other.age { &other } else { &one });
    }
    for (part, other) in parts {
        let last = [Seen::of(other), Seen::of(joined)];
        *locked(&known(part).facts().last) = Some(last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earlier_states_are_found() {
        let mut versions = vec![(Version::first(), vec![0])];
        for new in 1..300usize {
            // Mostly the newest grows, sometimes an older one.
            let from = if new % 7 == 0 { new * 31 % versions.len() } else { new - 1 };
            let (before, mut earlier) = versions[from].clone();
            earlier.push(new);
            versions.push((Version::after(&before), earlier));
        }
        for (new, (later, earlier)) in versions.iter().enumerate() {
            for (old, (version, _)) in versions.iter().enumerate() {
                assert_eq!(version.is_in(later), earlier.contains(&old), "{old} {new}");
            }
        }
    }

    #[test]
    fn a_long_history_can_be_dropped() {
        let mut version = Version::first();
        for _ in 0..1_000_000 {
            version = Version::after(&version);
        }
        drop(version);
    }

    #[test]
    fn deep_parts_can_be_dropped() {
        let mut part = Arc::new(Lower::<u32>::nothing());
        for at in 0..500_000 {
            let below = part;
            part = if at % 3 == 0 {
                super::super::keep_once::segment_on(vec![1], below.clone())
            } else {
                let children = CompactMap::unit(1, CompactOrdMap::unit(below.max_depth(), below.clone()));
                Arc::new(Lower::General { children, empty: true, max_depth: at + 1, known: Known::default() })
            };
            write_down(&part, &below, &part);
        }
        drop(part);
    }
}
