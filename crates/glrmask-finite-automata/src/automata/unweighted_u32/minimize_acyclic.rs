//! Minimization for acyclic unweighted DFAs.
//!
//! Uses reverse-topological signature-based merging under the crate's
//! partial-DFA semantics: missing transitions are treated as transitions to
//! a shared implicit rejecting sink. Processing in reverse-topological order
//! guarantees that children are classified before their parents.

use rustc_hash::FxHashMap;

use super::dfa::DFA;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StateSignature {
    is_accepting: bool,
    /// (label, equivalence-class of target)
    transitions: Vec<(i32, usize)>,
}

fn reverse_topological_order(dfa: &DFA) -> Vec<usize> {
    fn dfs(state_id: usize, dfa: &DFA, visited: &mut [bool], order: &mut Vec<usize>) {
        if visited[state_id] {
            return;
        }
        visited[state_id] = true;
        for &target in dfa.states[state_id].transitions.values() {
            let target = target as usize;
            if target < dfa.states.len() {
                dfs(target, dfa, visited, order);
            }
        }
        order.push(state_id);
    }

    let mut visited = vec![false; dfa.states.len()];
    let mut order = Vec::new();
    dfs(dfa.start_state as usize, dfa, &mut visited, &mut order);
    order
}

fn state_signature(
    state_id: usize,
    dfa: &DFA,
    class_of_state: &[usize],
    dead_class: usize,
) -> StateSignature {
    let state = &dfa.states[state_id];
    let transitions = state
        .transitions
        .iter()
        .filter_map(|(&label, &target)| {
            let target_class = class_of_state
                .get(target as usize)
                .copied()
                .unwrap_or(dead_class);
            (target_class != dead_class).then_some((label, target_class))
        })
        .collect();

    StateSignature {
        is_accepting: state.is_accepting,
        transitions,
    }
}

fn build_minimized_acyclic_dfa(
    dfa: &DFA,
    class_of_state: &[usize],
    class_representatives: &[Option<usize>],
    dead_class: usize,
) -> DFA {
    if class_of_state[dfa.start_state as usize] == dead_class {
        return DFA::new();
    }

    // Class IDs are allocated consecutively in reverse topological order, so
    // the old map-and-sort path always mapped class n to output state n - 1.
    let num_classes = class_representatives.len().saturating_sub(1);

    let mut minimized = DFA::new();
    minimized.states = vec![super::dfa::DFAState::default(); num_classes];
    minimized.start_state = (class_of_state[dfa.start_state as usize] - 1) as u32;

    for (class_id, representative) in class_representatives.iter().enumerate().skip(1) {
        let repr_state_id =
            representative.expect("every non-dead acyclic DFA class has a representative");
        let repr = &dfa.states[repr_state_id];
        let out_state = class_id - 1;
        minimized.states[out_state].is_accepting = repr.is_accepting;
        minimized.states[out_state].transitions = repr
            .transitions
            .iter()
            .filter_map(|(&label, &target)| {
                let target_class = class_of_state
                    .get(target as usize)
                    .copied()
                    .unwrap_or(dead_class);
                if target_class == dead_class {
                    None
                } else {
                    Some((label, (target_class - 1) as u32))
                }
            })
            .collect();
    }

    minimized
}

/// Reindex an already-minimized acyclic DFA into the exact state order used by
/// [`minimize_acyclic`].
///
/// `minimize_acyclic` assigns class IDs in reverse DFS topological order.  When
/// every reachable state is already a distinct non-dead equivalence class, the
/// signature/interner pass is unnecessary: this reindexing is its only effect.
/// Callers must guarantee that the input is minimal and has no explicit dead
/// state (the normal output of `minimize_acyclic` satisfies both conditions).
#[derive(Debug, Clone)]
pub struct AcyclicDfaReindex {
    /// Original state IDs in the exact order assigned by `minimize_acyclic`.
    pub old_states_in_new_order: Vec<usize>,
    /// New state ID for each original state, or `u32::MAX` for unreachable
    /// states omitted by the partial-DFA representation.
    pub new_state_of_old: Vec<u32>,
    pub start_state: u32,
}

/// Compute the exact reindexing performed by [`reindex_minimized_acyclic_dfa`]
/// without copying transition maps.
pub fn reindex_minimized_acyclic_order(dfa: &DFA) -> AcyclicDfaReindex {
    debug_assert!(
        dfa.compute_is_acyclic(),
        "reindex_minimized_acyclic_order: input DFA is cyclic"
    );
    if dfa.states.is_empty() {
        return AcyclicDfaReindex {
            old_states_in_new_order: Vec::new(),
            new_state_of_old: Vec::new(),
            start_state: 0,
        };
    }

    debug_assert!(dfa
        .states
        .iter()
        .all(|state| state.is_accepting || !state.transitions.is_empty()));

    let topo = reverse_topological_order(dfa);
    let mut state_map = vec![u32::MAX; dfa.states.len()];
    for (new_state, &old_state) in topo.iter().enumerate() {
        state_map[old_state] = new_state as u32;
    }

    AcyclicDfaReindex {
        start_state: state_map[dfa.start_state as usize],
        old_states_in_new_order: topo,
        new_state_of_old: state_map,
    }
}

pub fn reindex_minimized_acyclic_dfa(dfa: &DFA) -> DFA {
    let reindex = reindex_minimized_acyclic_order(dfa);
    if reindex.old_states_in_new_order.is_empty() {
        return dfa.clone();
    }

    let mut reindexed = DFA::new();
    reindexed.states = vec![super::dfa::DFAState::default(); reindex.old_states_in_new_order.len()];
    reindexed.start_state = reindex.start_state;
    for (new_state, &old_state) in reindex.old_states_in_new_order.iter().enumerate() {
        let old = &dfa.states[old_state];
        reindexed.states[new_state].is_accepting = old.is_accepting;
        reindexed.states[new_state].transitions = old
            .transitions
            .iter()
            .filter_map(|(&label, &target)| {
                let mapped_target = reindex
                    .new_state_of_old
                    .get(target as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                (mapped_target != u32::MAX).then_some((label, mapped_target))
            })
            .collect();
    }
    reindexed
}

/// A DFA passed to an acyclic-only algorithm contains a reachable cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CyclicAcyclicInput {
    pub states: usize,
}

impl std::fmt::Display for CyclicAcyclicInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "acyclic DFA minimization requires an acyclic input, but the reachable graph has a cycle ({} states)",
            self.states,
        )
    }
}

impl std::error::Error for CyclicAcyclicInput {}

/// Minimize an acyclic unweighted DFA by merging states with identical
/// signatures (acceptance + transition map modulo equivalence class).
///
/// Panics if the input is cyclic, in every profile. Use
/// [`try_minimize_acyclic`] at a boundary that can return a typed decline.
pub fn minimize_acyclic(dfa: &DFA) -> DFA {
    assert!(
        dfa.compute_is_acyclic(),
        "minimize_acyclic: input DFA is cyclic"
    );
    minimize_acyclic_unchecked(dfa)
}

/// Fallible form of [`minimize_acyclic`]. A cyclic template graph is an
/// unsupported shape, not an invariant violation, so callers that can return
/// an error must not depend on a debug-only assertion.
pub fn try_minimize_acyclic(dfa: &DFA) -> Result<DFA, CyclicAcyclicInput> {
    if !dfa.compute_is_acyclic() {
        return Err(CyclicAcyclicInput {
            states: dfa.states.len(),
        });
    }
    Ok(minimize_acyclic_unchecked(dfa))
}

fn minimize_acyclic_unchecked(dfa: &DFA) -> DFA {
    if dfa.states.is_empty() {
        return dfa.clone();
    }

    let profile = glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
        && dfa.states.len() >= 1024;
    let total_started = profile.then(glrmask_invariant::Instant::now);
    let topo_started = profile.then(glrmask_invariant::Instant::now);
    let topo = reverse_topological_order(dfa);
    let topo_ms = topo_started
        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);

    const DEAD_CLASS: usize = 0;
    let dead_signature = StateSignature {
        is_accepting: false,
        transitions: Vec::new(),
    };

    let mut signature_to_class = FxHashMap::<StateSignature, usize>::default();
    signature_to_class.insert(dead_signature.clone(), DEAD_CLASS);
    let mut class_of_state = vec![DEAD_CLASS; dfa.states.len()];
    let mut class_representatives = vec![None];
    let mut next_class_id = 1usize;

    let classify_started = profile.then(glrmask_invariant::Instant::now);
    for &state_id in &topo {
        let signature = state_signature(
            state_id,
            dfa,
            &class_of_state,
            DEAD_CLASS,
        );

        let class_id = if let Some(&existing) = signature_to_class.get(&signature) {
            existing
        } else {
            let new_id = next_class_id;
            next_class_id += 1;
            signature_to_class.insert(signature, new_id);
            class_representatives.push(Some(state_id));
            new_id
        };
        class_of_state[state_id] = class_id;
    }
    let classify_ms = classify_started
        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0);

    let build_started = profile.then(glrmask_invariant::Instant::now);
    let minimized = build_minimized_acyclic_dfa(
        dfa,
        &class_of_state,
        &class_representatives,
        DEAD_CLASS,
    );
    if let Some(total_started) = total_started {
        eprintln!(
            "[glrmask/profile][minimize_acyclic] states={} transitions={} classes={} topo_ms={:.3} classify_ms={:.3} build_ms={:.3} total_ms={:.3}",
            dfa.states.len(),
            dfa.states.iter().map(|state| state.transitions.len()).sum::<usize>(),
            class_representatives.len().saturating_sub(1),
            topo_ms,
            classify_ms,
            build_started.map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0),
            total_started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    minimized
}

#[cfg(test)]
mod tests {
    use super::{CyclicAcyclicInput, minimize_acyclic, try_minimize_acyclic};
    use crate::automata::unweighted_u32::dfa::DFA;

    #[test]
    fn checked_minimization_rejects_cycles_without_relying_on_debug_assertions() {
        let mut dfa = DFA::new();
        let state = dfa.add_state();
        dfa.set_accepting(state, true);
        dfa.add_transition(state, 1, state);

        assert_eq!(
            try_minimize_acyclic(&dfa),
            Err(CyclicAcyclicInput { states: 2 }),
            "the checked API must reject a cyclic graph in optimized profiles",
        );
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            minimize_acyclic(&dfa)
        }));
        assert!(unwind.is_err(), "the infallible API must fail loudly, not mis-minimize");
    }

    #[test]
    fn merges_equal_accepting_leaves_in_class_id_order() {
        let mut dfa = DFA::new();
        let left = dfa.add_state();
        let right = dfa.add_state();
        dfa.add_transition(0, 1, left);
        dfa.add_transition(0, 2, right);
        dfa.set_accepting(left, true);
        dfa.set_accepting(right, true);

        let minimized = minimize_acyclic(&dfa);

        assert_eq!(minimized.start_state, 1);
        assert_eq!(minimized.states.len(), 2);
        assert!(minimized.states[0].is_accepting);
        assert_eq!(minimized.states[1].transitions.get(&1), Some(&0));
        assert_eq!(minimized.states[1].transitions.get(&2), Some(&0));
    }

    #[test]
    fn removes_transitions_to_implicit_dead_class() {
        let mut dfa = DFA::new();
        let accepting = dfa.add_state();
        let dead = dfa.add_state();
        dfa.add_transition(0, 1, accepting);
        dfa.add_transition(0, 2, dead);
        dfa.set_accepting(accepting, true);

        let minimized = minimize_acyclic(&dfa);

        assert_eq!(minimized.start_state, 1);
        assert_eq!(minimized.states.len(), 2);
        assert_eq!(minimized.states[1].transitions.get(&1), Some(&0));
        assert_eq!(minimized.states[1].transitions.get(&2), None);
    }
}
