pub(crate) mod flat;
pub(crate) mod ast;
pub(crate) mod exact_subtraction_lowering;
pub(crate) mod expr_nfa;
pub(crate) mod factoring;
pub(crate) mod glrm;
pub(crate) mod named_simplify;
pub(crate) mod terminal_choice_promotion;

pub(crate) mod right_linear;

/// Whether work may go to other threads of a Rayon pool. When `GLRMASK_COMPILE_THREADS` is set,
/// only a build may: anybody else would start Rayon's global pool beside the build's threads.
pub fn may_share_work_here() -> bool {
    !glrmask_invariant::env::compile_threads_are_set() || rayon::current_thread_index().is_some()
}

#[cfg(all(test, feature = "internal-api"))]
mod marker_tests;
#[cfg(test)]
mod language_tests;
