//! Limits for one step of the parser on the graph.
//!
//! What the parts know keeps most joins short. Where it doesn't, a step can take
//! far longer than the same step on numbered sets of stacks, see `by_sets`. How
//! long shows only on the way. So joins and comparisons of parts are counted, and
//! the step is given up where it takes too long, see `within`.
//!
//! Joins that could be left out bring new parts, see `join`. A step may add only
//! a few, see `limited`. Then a graph grows slowly even where these don't pay.

use std::cell::Cell;

/// No limit.
const NONE: usize = usize::MAX;

thread_local! {
    /// What joins and comparisons may still take. With 0 left, the step is given up.
    static LEFT: Cell<usize> = const { Cell::new(NONE) };
}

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
    if given_up() {
        #[cfg(any(test, feature = "count-work"))]
        GIVEN_UP.set(GIVEN_UP.get() + 1);
        return None;
    }
    Some(result)
}

/// The parts that a step may add by joins that could be left out. With 8, two of
/// six ambiguous grammars weren't always settled after a few thousand tokens.
const ADDED: usize = 16;

thread_local! {
    /// What is left of `ADDED`. Between steps no parts are added: a mask throws
    /// its parts away.
    static MORE: Cell<usize> = const { Cell::new(0) };
}

/// One step of the parser, with a limit for the parts that it may add.
pub fn limited<R>(step: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            MORE.set(0);
        }
    }
    let _reset = Reset;
    MORE.set(ADDED);
    step()
}

/// Whether a join that could be left out may add parts.
pub(super) fn may_add() -> bool {
    MORE.get() > 0
}

/// To call after such a join.
pub(super) fn added(parts: usize) {
    MORE.set(MORE.get().saturating_sub(parts));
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
pub(super) fn spend(steps: usize) {
    let left = LEFT.get();
    if left != NONE {
        LEFT.set(left.saturating_sub(steps));
    }
}

/// Counts what a step does for one top state or one way to reduce, and says
/// whether to go on.
pub fn goes_on() -> bool {
    spend(1);
    !given_up()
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
