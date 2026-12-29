//! A step on the graph that is given up where it takes too long.
//!
//! What the parts know keeps most joins short. Where it doesn't, a step can take
//! far longer than the same step on numbered sets of stacks, see `by_sets`. How
//! long shows only on the way. Joins and comparisons of parts are counted.

use std::cell::Cell;

/// KNOBS="early=16,new=9": switches of this check.
pub struct Knobs { pub early: usize, pub new: usize, pub each: usize, pub from: u32, pub tries: usize, pub count: usize, pub known: usize, pub pairs: usize, pub longnew: usize, pub step: usize, pub tidy: usize, pub tidyonce: usize, pub extra: usize, pub rest: usize }
pub static KNOBS: std::sync::LazyLock<Knobs> = std::sync::LazyLock::new(|| {
    let all = std::env::var("KNOBS").unwrap_or_default();
    let get = |name: &str, or: usize| all.split(',').find_map(|k| k.strip_prefix(name)?.strip_prefix('=')?.parse().ok()).unwrap_or(or);
    Knobs { early: get("early", 16), new: get("new", usize::MAX), each: get("each", 0), from: get("from", 0) as u32, tries: get("tries", 64), count: get("count", 0), known: get("known", 1), pairs: get("pairs", 0), longnew: get("longnew", usize::MAX), step: get("step", usize::MAX), tidy: get("tidy", 0), tidyonce: get("tidyonce", 0), extra: get("extra", 16), rest: get("rest", usize::MAX) }
});

/// No limit.
const NONE: usize = usize::MAX;

thread_local! {
    /// What joins and comparisons may still take. With 0 left, the step is given up.
    static LEFT: Cell<usize> = const { Cell::new(NONE) };
}

/// Of this thread: short joins, their steps, long joins, their steps, very long ones, the nodes they touch, early joins taken, new parts of early joins, tries, tries given up.
pub const STATS: [&str; 10] = ["short", "steps", "long", "steps", "once", "nodes", "early", "new", "tries", "failed"];
thread_local! { static COUNTS: Cell<[u64; 10]> = const { Cell::new([0; 10]) }; }
pub fn stat(at: usize, more: u64) { let mut all = COUNTS.get(); all[at] += more; COUNTS.set(all); let (s, o) = WORKED.get(); WORKED.set((s + if at == 1 || at == 3 { more as usize } else { 0 }, o + (at == 4) as usize)); }
pub fn take_stats() -> [u64; 10] { COUNTS.replace([0; 10]) }

thread_local! {
    /// The parts that early joins may still add in this parser step.
    static NEW_LEFT: Cell<usize> = Cell::new(KNOBS.rest);
}
thread_local! { static WORKED: Cell<(usize, usize)> = const { Cell::new((0, 0)) }; }
pub struct Step(());
impl Drop for Step { fn drop(&mut self) { NEW_LEFT.set(KNOBS.rest); } }
#[must_use]
pub fn begin_step() -> Step { NEW_LEFT.set(KNOBS.step); WORKED.set((0, 0)); Step(()) }
/// Whether the joins since `begin_step` took more than the limit, or one was very long.
pub fn untidy() -> bool { let (steps, once) = WORKED.replace((0, 0)); KNOBS.tidy > 0 && steps > KNOBS.tidy || KNOBS.tidyonce > 0 && once >= KNOBS.tidyonce }
pub(super) fn new_left() -> usize { NEW_LEFT.get() }
pub(super) fn add_new(parts: usize) { let left = NEW_LEFT.get(); if left != NONE { NEW_LEFT.set(left.saturating_sub(parts)); } }

/// The result of `step`, unless its joins and comparisons take more than `steps`
/// steps together. From there on a join returns one of its parts and nothing is
/// the same, so `step` ends soon.
pub fn within<R>(steps: usize, step: impl FnOnce() -> R) -> Option<R> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            LEFT.set(NONE);
        }
    }
    let _reset = Reset;
    LEFT.set(steps);
    let result = step();
    stat(8, 1);
    if given_up() {
        stat(9, 1);
        #[cfg(any(test, feature = "count-work"))]
        GIVEN_UP.set(GIVEN_UP.get() + 1);
        return None;
    }
    Some(result)
}

#[cfg(any(test, feature = "count-work"))]
thread_local! {
    static GIVEN_UP: Cell<u64> = const { Cell::new(0) };
}

/// How many steps were given up on this thread since the last call.
#[cfg(any(test, feature = "count-work"))]
pub fn take_given_up() -> u64 {
    GIVEN_UP.replace(0)
}

pub fn given_up() -> bool {
    LEFT.get() == 0
}

/// The steps for a join or comparison that would stop after `most`.
pub(super) fn at_most(most: usize) -> usize {
    LEFT.get().min(most)
}

/// To call after each join or comparison.
pub fn spend(steps: usize) {
    let left = LEFT.get();
    if left != NONE {
        LEFT.set(left.saturating_sub(steps));
    }
}

/// To call before a walk without a limit of its own: whether to leave it out.
pub fn give_up() -> bool {
    let limited = LEFT.get() != NONE;
    if limited {
        LEFT.set(0);
    }
    limited
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_given_up_when_nothing_is_left() {
        assert_eq!(within(10, || spend(9)), Some(()));
        assert_eq!(within(10, || spend(10)), None);
        assert_eq!(within(10, || (at_most(64), at_most(4), given_up())), Some((10, 4, false)));
        assert_eq!(within(10, give_up), None);
        assert_eq!(take_given_up(), 2);
        // Without a limit nothing is given up, also after a panic.
        assert!(std::panic::catch_unwind(|| within(10, || panic!("on purpose"))).is_err());
        spend(1 << 40);
        assert!(!give_up() && !given_up() && at_most(64) == 64);
    }
}
