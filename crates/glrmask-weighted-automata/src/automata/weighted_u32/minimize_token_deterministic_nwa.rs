//! Exact minimization for acyclic token-deterministic weighted NWAs.
//!
//! Branches carrying one grammar label may have different targets, but their
//! weights are disjoint on every live token. This is deterministic over
//! `(label, token)` and does not require subset construction. The minimizer
//! works directly with that relation, retaining multiple target branches when
//! a quotient cannot safely collapse them.

use std::collections::BTreeMap;
use glrmask_invariant::Instant;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use super::nwa::{Label, NWA};
use crate::ds::weight::{Weight, WeightAddressPin};
use crate::GlrMaskError;

const UNMAPPED: u32 = u32::MAX;

fn profile_enabled() -> bool {
    glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
        || glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE_SUMMARY").is_some()
        || glrmask_invariant::env::var_os("GLRMASK_PROFILE_TOKEN_NWA_MINIMIZE").is_some()
}

fn topo_order(nwa: &NWA) -> Option<Vec<usize>> {
    let n = nwa.states().len();
    let mut indegree = vec![0usize; n];
    for state in nwa.states() {
        if !state.epsilons.is_empty() {
            return None;
        }
        for branches in state.transitions.values() {
            for (target, _) in branches {
                let target = *target as usize;
                if target >= n {
                    return None;
                }
                indegree[target] += 1;
            }
        }
    }
    let mut queue: Vec<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(state, &degree)| (degree == 0).then_some(state))
        .collect();
    let mut head = 0usize;
    let mut result = Vec::with_capacity(n);
    while head < queue.len() {
        let state_id = queue[head];
        head += 1;
        result.push(state_id);
        for branches in nwa.states()[state_id].transitions.values() {
            for (target, _) in branches {
                let target = *target as usize;
                indegree[target] -= 1;
                if indegree[target] == 0 {
                    queue.push(target);
                }
            }
        }
    }
    (result.len() == n).then_some(result)
}

fn reachable_from_starts(nwa: &NWA) -> Vec<bool> {
    let mut reachable = vec![false; nwa.states().len()];
    let mut stack = nwa.start_states().to_vec();
    while let Some(state_id) = stack.pop() {
        let state_id = state_id as usize;
        if state_id >= reachable.len() || reachable[state_id] {
            continue;
        }
        reachable[state_id] = true;
        for branches in nwa.states()[state_id].transitions.values() {
            stack.extend(branches.iter().map(|(target, _)| *target));
        }
    }
    reachable
}

#[derive(Default)]
struct PushProfile {
    branch_intersections: usize,
    push_noop_hits: usize,
    subset_checks: usize,
    subset_hits: usize,
    subset_ms: f64,
    intersection_cache_hits: usize,
    intersection_cache_misses: usize,
    reachable_parts: usize,
    unique_reachable_parts: usize,
    union_ms: f64,
}

#[inline]
fn weight_id(weight: &Weight) -> usize {
    weight.ptr_key()
}

/// Intersections by the addresses of their operands, which each entry pins.
type IntersectionCache = FxHashMap<(usize, usize), (Weight, [WeightAddressPin; 2])>;

fn cached_intersection(
    cache: &mut IntersectionCache,
    left: &Weight,
    right: &Weight,
    profile: &mut PushProfile,
) -> Weight {
    profile.branch_intersections += 1;
    if left.is_empty() || right.is_empty() {
        return Weight::empty();
    }
    if left.is_full() {
        return right.clone();
    }
    if right.is_full() || left.storage_ptr_eq(right) {
        profile.push_noop_hits += 1;
        return left.clone();
    }
    let subset_started_at = Instant::now();
    profile.subset_checks += 1;
    if left.is_subset(right) {
        profile.subset_hits += 1;
        profile.subset_ms += subset_started_at.elapsed().as_secs_f64() * 1000.0;
        return left.clone();
    }
    profile.subset_ms += subset_started_at.elapsed().as_secs_f64() * 1000.0;
    let left_id = weight_id(left);
    let right_id = weight_id(right);
    let key = if left_id <= right_id { (left_id, right_id) } else { (right_id, left_id) };
    if let Some((existing, _)) = cache.get(&key) {
        profile.intersection_cache_hits += 1;
        return existing.clone();
    }
    profile.intersection_cache_misses += 1;
    let result = left.intersection(right);
    cache.insert(key, (result.clone(), [left.pin_address(), right.pin_address()]));
    result
}

fn union_unique_weights(parts: impl IntoIterator<Item = Weight>, profile: &mut PushProfile) -> Weight {
    let mut unique = FxHashSet::<usize>::default();
    let mut weights = Vec::<Weight>::new();
    for weight in parts {
        if weight.is_empty() {
            continue;
        }
        profile.reachable_parts += 1;
        if unique.insert(weight_id(&weight)) {
            profile.unique_reachable_parts += 1;
            weights.push(weight);
        }
    }
    let started_at = Instant::now();
    let result = Weight::union_all(weights.iter());
    profile.union_ms += started_at.elapsed().as_secs_f64() * 1000.0;
    result
}

fn push_weights(nwa: &mut NWA, topo: &[usize]) -> (Vec<Weight>, PushProfile) {
    let mut reachable = vec![Weight::empty(); nwa.states().len()];
    let mut intersection_cache = IntersectionCache::default();
    let mut profile = PushProfile::default();
    for &state_id in topo.iter().rev() {
        let state = &mut nwa.states_mut()[state_id];
        let mut parts = Vec::with_capacity(
            state.transitions.values().map(Vec::len).sum::<usize>() + usize::from(state.final_weight.is_some()),
        );
        if let Some(final_weight) = &state.final_weight
            && !final_weight.is_empty() {
                parts.push(final_weight.clone());
            }
        for branches in state.transitions.values_mut() {
            for (target, weight) in branches.iter_mut() {
                let pushed = cached_intersection(
                    &mut intersection_cache,
                    weight,
                    &reachable[*target as usize],
                    &mut profile,
                );
                *weight = pushed;
                if !weight.is_empty() {
                    parts.push(weight.clone());
                }
            }
            branches.retain(|(_, weight)| !weight.is_empty());
        }
        state.transitions.retain(|_, branches| !branches.is_empty());
        reachable[state_id] = union_unique_weights(parts, &mut profile);
    }
    (reachable, profile)
}

fn raw_needed_weight(state: &super::nwa::NWAState, profile: &mut PushProfile) -> Weight {
    let mut parts = Vec::with_capacity(
        state.transitions.values().map(Vec::len).sum::<usize>() + usize::from(state.final_weight.is_some()),
    );
    if let Some(final_weight) = &state.final_weight {
        parts.push(final_weight.clone());
    }
    for branches in state.transitions.values() {
        parts.extend(branches.iter().map(|(_, weight)| weight.clone()));
    }
    union_unique_weights(parts, profile)
}

fn has_raw_needed_weight(state: &super::nwa::NWAState) -> bool {
    state.final_weight.as_ref().is_some_and(|weight| !weight.is_empty())
        || state
            .transitions
            .values()
            .any(|branches| branches.iter().any(|(_, weight)| !weight.is_empty()))
}

fn heights(nwa: &NWA, topo: &[usize]) -> Vec<usize> {
    let mut heights = vec![0usize; nwa.states().len()];
    for &state_id in topo.iter().rev() {
        heights[state_id] = nwa.states()[state_id]
            .transitions
            .values()
            .flatten()
            .map(|(target, _)| heights[*target as usize] + 1)
            .max()
            .unwrap_or(0);
    }
    heights
}

type BranchProfile = BTreeMap<(Label, u32), Weight>;

fn branch_profile(nwa: &NWA, state_id: usize, old_to_new: &[u32]) -> BranchProfile {
    let mut profile = BTreeMap::new();
    for (&label, branches) in &nwa.states()[state_id].transitions {
        for (target, weight) in branches {
            let mapped_target = old_to_new[*target as usize];
            if mapped_target == UNMAPPED || weight.is_empty() {
                continue;
            }
            profile
                .entry((label, mapped_target))
                .and_modify(|existing: &mut Weight| *existing = existing.union(weight))
                .or_insert_with(|| weight.clone());
        }
    }
    profile
}

fn final_weight_matches(
    left: Option<&Weight>,
    right: Option<&Weight>,
    domain: &Weight,
) -> bool {
    let left = left.map(|weight| weight.intersection(domain)).unwrap_or_else(Weight::empty);
    let right = right.map(|weight| weight.intersection(domain)).unwrap_or_else(Weight::empty);
    left == right
}

fn profiles_match_on_domain(left: &BranchProfile, right: &BranchProfile, domain: &Weight) -> bool {
    let mut left_iter = left.iter().peekable();
    let mut right_iter = right.iter().peekable();
    loop {
        match (left_iter.peek(), right_iter.peek()) {
            (None, None) => return true,
            (Some((left_key, left_weight)), Some((right_key, right_weight))) => {
                if left_key == right_key {
                    if left_weight.intersection(domain) != right_weight.intersection(domain) {
                        return false;
                    }
                    left_iter.next();
                    right_iter.next();
                } else if left_key < right_key {
                    if !left_weight.is_disjoint(domain) {
                        return false;
                    }
                    left_iter.next();
                } else {
                    if !right_weight.is_disjoint(domain) {
                        return false;
                    }
                    right_iter.next();
                }
            }
            (Some((_, left_weight)), None) => {
                if !left_weight.is_disjoint(domain) {
                    return false;
                }
                left_iter.next();
            }
            (None, Some((_, right_weight))) => {
                if !right_weight.is_disjoint(domain) {
                    return false;
                }
                right_iter.next();
            }
        }
    }
}

/// Below this, `eliminate_acyclic_epsilons` stays on the thread it is called on.
const PARALLEL_EPSILON_MIN_TRANSITIONS: usize = 4_096;

/// Remove epsilon edges from an acyclic weighted NWA by folding each state's
/// weighted epsilon closure into its final weight and labelled outgoing edges.
/// The result accepts exactly the same weighted labelled language.
pub fn eliminate_acyclic_epsilons(nwa: &NWA) -> Result<NWA, GlrMaskError> {
    let n = nwa.states().len();
    let mut indegree = vec![0usize; n];
    for state in nwa.states() {
        for (target, _) in &state.epsilons {
            let target = *target as usize;
            if target >= n {
                return Err(GlrMaskError::Compilation("epsilon target out of range".into()));
            }
            indegree[target] += 1;
        }
        for branches in state.transitions.values() {
            for (target, _) in branches {
                let target = *target as usize;
                if target >= n {
                    return Err(GlrMaskError::Compilation("transition target out of range".into()));
                }
                indegree[target] += 1;
            }
        }
    }
    let mut queue = Vec::<usize>::with_capacity(n);
    for (state_id, &degree) in indegree.iter().enumerate() {
        if degree == 0 {
            queue.push(state_id);
        }
    }
    let mut head = 0usize;
    let mut topo = Vec::with_capacity(n);
    while head < queue.len() {
        let state_id = queue[head];
        head += 1;
        topo.push(state_id);
        let state = &nwa.states()[state_id];
        for target in state
            .epsilons
            .iter()
            .map(|(target, _)| *target)
            .chain(
                state
                    .transitions
                    .values()
                    .flatten()
                    .map(|(target, _)| *target),
            )
        {
            let target = target as usize;
            indegree[target] -= 1;
            if indegree[target] == 0 {
                queue.push(target);
            }
        }
    }
    if topo.len() != n {
        return Err(GlrMaskError::Compilation(
            "epsilon elimination requires an acyclic NWA".into(),
        ));
    }

    #[inline]
    fn intersect_cached(
        cache: &mut FxHashMap<(usize, usize), Weight>,
        left: &Weight,
        right: &Weight,
    ) -> Weight {
        if left.is_empty() || right.is_empty() {
            return Weight::empty();
        }
        if left.is_full() {
            return right.clone();
        }
        if right.is_full() || left.storage_ptr_eq(right) {
            return left.clone();
        }
        let left_id = weight_id(left);
        let right_id = weight_id(right);
        let key = if left_id <= right_id {
            (left_id, right_id)
        } else {
            (right_id, left_id)
        };
        if let Some(existing) = cache.get(&key) {
            return existing.clone();
        }
        let result = left.intersection(right);
        cache.insert(key, result.clone());
        result
    }

    // Once a target is expanded it contains its complete epsilon-free
    // behaviour, so an epsilon edge can be folded by composing its weight
    // directly with that target. This avoids building a closure map and then
    // walking the same closure again during materialization.
    let expand = |state_id: usize,
                  states: &[super::nwa::NWAState],
                  intersection_cache: &mut FxHashMap<(usize, usize), Weight>| {
        let source = &nwa.states()[state_id];
        let mut final_parts = SmallVec::<[Weight; 4]>::new();
        if let Some(final_weight) = &source.final_weight
            && !final_weight.is_empty() {
                final_parts.push(final_weight.clone());
            }
        let mut branch_parts =
            BTreeMap::<(Label, u32), SmallVec<[Weight; 2]>>::new();
        for (&label, branches) in &source.transitions {
            for (target, weight) in branches {
                if !weight.is_empty() {
                    branch_parts
                        .entry((label, *target))
                        .or_default()
                        .push(weight.clone());
                }
            }
        }

        for (target, epsilon_weight) in &source.epsilons {
            if epsilon_weight.is_empty() {
                continue;
            }
            let expanded_target = &states[*target as usize];
            if let Some(final_weight) = &expanded_target.final_weight {
                let contribution =
                    intersect_cached(intersection_cache, epsilon_weight, final_weight);
                if !contribution.is_empty() {
                    final_parts.push(contribution);
                }
            }
            for (&label, branches) in &expanded_target.transitions {
                for (branch_target, branch_weight) in branches {
                    let contribution =
                        intersect_cached(intersection_cache, epsilon_weight, branch_weight);
                    if !contribution.is_empty() {
                        branch_parts
                            .entry((label, *branch_target))
                            .or_default()
                            .push(contribution);
                    }
                }
            }
        }

        let final_weight = Weight::union_all(final_parts.iter());
        let mut expanded = super::nwa::NWAState::default();
        if !final_weight.is_empty() {
            expanded.final_weight = Some(final_weight);
        }
        for ((label, target), parts) in branch_parts {
            let weight = Weight::union_all(parts.iter());
            if !weight.is_empty() {
                expanded
                    .transitions
                    .entry(label)
                    .or_default()
                    .push((target, weight));
            }
        }
        expanded
    };

    // A layer holds the states whose epsilon targets are all in earlier layers.
    let mut layer_of = vec![0usize; n];
    let mut layers = Vec::<Vec<usize>>::new();
    for &state_id in topo.iter().rev() {
        let targets = nwa.states()[state_id].epsilons.iter();
        let layer = targets.map(|(target, _)| layer_of[*target as usize] + 1).max().unwrap_or(0);
        layer_of[state_id] = layer;
        if layer == layers.len() {
            layers.push(Vec::new());
        }
        layers[layer].push(state_id);
    }

    let mut states = vec![super::nwa::NWAState::default(); n];
    let parallel = nwa.num_transitions() >= PARALLEL_EPSILON_MIN_TRANSITIONS
        && rayon::current_num_threads() > 1;
    let mut intersection_cache = FxHashMap::default();
    for layer in layers {
        if parallel && layer.len() > 1 {
            let expanded = layer
                .par_iter()
                .map_init(FxHashMap::default, |cache, &state_id| expand(state_id, &states, cache))
                .collect::<Vec<_>>();
            for (state_id, state) in layer.into_iter().zip(expanded) {
                states[state_id] = state;
            }
        } else {
            for state_id in layer {
                states[state_id] = expand(state_id, &states, &mut intersection_cache);
            }
        }
    }

    Ok(NWA::from_parts(states, nwa.start_states().to_vec()))
}

/// Check the exact structural precondition required by the direct NWA quotient:
/// no epsilon edges and pairwise-disjoint token weights for branches sharing a label.
pub fn is_token_deterministic_epsilon_free(nwa: &NWA) -> bool {
    for state in nwa.states() {
        if !state.epsilons.is_empty() { return false; }
        for branches in state.transitions.values() {
            for i in 0..branches.len() {
                for j in (i + 1)..branches.len() {
                    if !branches[i].1.is_disjoint(&branches[j].1) { return false; }
                }
            }
        }
    }
    true
}

/// Minimize an acyclic NWA that is deterministic over `(label, token)`.
///
/// The output retains that property. It intentionally does not introduce a
/// product state just to make the next target independent of the token.
pub fn minimize_token_deterministic_nwa_owned(mut nwa: NWA) -> Result<NWA, GlrMaskError> {
    let input_states = nwa.states().len();
    let input_transitions = nwa.num_transitions();
    let total_started_at = Instant::now();
    let Some(topo) = topo_order(&nwa) else {
        return Err(GlrMaskError::Compilation(
            "token-deterministic NWA minimization requires an acyclic epsilon-free automaton".into(),
        ));
    };
    let reachable = reachable_from_starts(&nwa);
    let skip_push = glrmask_invariant::env::var_os("GLRMASK_EXPERIMENTAL_ASSUME_TOKEN_NWA_TRIMMED").is_some();
    let push_started_at = Instant::now();
    let (mut needed, mut push_profile) = if skip_push {
        (vec![None; nwa.states().len()], PushProfile::default())
    } else {
        let (weights, profile) = push_weights(&mut nwa, &topo);
        (weights.into_iter().map(Some).collect(), profile)
    };
    let push_ms = push_started_at.elapsed().as_secs_f64() * 1000.0;
    let heights = heights(&nwa, &topo);
    let max_height = heights.iter().copied().max().unwrap_or(0);
    let mut by_height = vec![Vec::<usize>::new(); max_height + 1];
    for (state_id, &height) in heights.iter().enumerate() {
        let is_live = if skip_push {
            has_raw_needed_weight(&nwa.states()[state_id])
        } else {
            needed[state_id]
                .as_ref()
                .is_some_and(|weight| !weight.is_empty())
        };
        if reachable[state_id] && is_live {
            by_height[height].push(state_id);
        }
    }

    let mut old_to_new = vec![UNMAPPED; nwa.states().len()];
    let mut output = NWA::new(0, 0);
    let mut color_ms_total = 0.0;

    for candidates in by_height {
        if candidates.is_empty() {
            continue;
        }
        let (profiles, groups) = if candidates.len() == 1 {
            (vec![BTreeMap::new(); nwa.states().len()], vec![vec![candidates[0]]])
        } else {
            if skip_push {
                for &state_id in &candidates {
                    needed[state_id] = Some(raw_needed_weight(&nwa.states()[state_id], &mut push_profile));
                }
            }
            let profile_started_at = Instant::now();
            let mut profiles = vec![BTreeMap::new(); nwa.states().len()];
            for &state_id in &candidates {
                profiles[state_id] = branch_profile(&nwa, state_id, &old_to_new);
            }
            let profile_ms = profile_started_at.elapsed().as_secs_f64() * 1000.0;

            let color_started_at = Instant::now();
            let mut groups = Vec::<Vec<usize>>::new();
            for &candidate in &candidates {
                let mut placed = false;
                for group in &mut groups {
                    if group.iter().all(|&member| {
                        let left = needed[candidate].as_ref().expect("candidate domain must exist");
                        let right = needed[member].as_ref().expect("member domain must exist");
                        let domain = left.intersection(right);
                        domain.is_empty()
                            || (final_weight_matches(
                                nwa.states()[candidate].final_weight.as_ref(),
                                nwa.states()[member].final_weight.as_ref(),
                                &domain,
                            ) && profiles_match_on_domain(
                                &profiles[candidate],
                                &profiles[member],
                                &domain,
                            ))
                    }) {
                        group.push(candidate);
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    groups.push(vec![candidate]);
                }
            }
            let color_ms = color_started_at.elapsed().as_secs_f64() * 1000.0;
            color_ms_total += profile_ms + color_ms;
            (profiles, groups)
        };
        let _ = profiles;

        for group in groups {
            let new_state = output.add_state();
            for &old_state in &group {
                old_to_new[old_state] = new_state;
            }
        }

        // All outgoing targets have lower height and therefore are already
        // mapped. Aggregate compatible source branches by `(label, target)`.
        // Recover groups by scanning the old-to-new relation once per state.
        // the old-to-new relation once per state in this height bucket.
        let mut members_by_new = BTreeMap::<u32, Vec<usize>>::new();
        for &old_state in &candidates {
            members_by_new.entry(old_to_new[old_state]).or_default().push(old_state);
        }
        for (new_state, members) in members_by_new {
            let mut final_parts = Vec::<Weight>::new();
            let mut branch_parts = BTreeMap::<(Label, u32), Vec<Weight>>::new();
            for old_state in members {
                if let Some(weight) = &nwa.states()[old_state].final_weight {
                    final_parts.push(weight.clone());
                }
                for (&label, source_branches) in &nwa.states()[old_state].transitions {
                    for (target, weight) in source_branches {
                        let target = old_to_new[*target as usize];
                        debug_assert_ne!(target, UNMAPPED);
                        branch_parts.entry((label, target)).or_default().push(weight.clone());
                    }
                }
            }
            let final_weight = Weight::union_all(final_parts.iter());
            if !final_weight.is_empty() {
                output.set_final_weight(new_state, final_weight);
            }
            for ((label, target), parts) in branch_parts {
                let weight = Weight::union_all(parts.iter());
                if !weight.is_empty() {
                    output.add_transition(new_state, label, target, weight);
                }
            }
        }
    }

    let starts: Vec<u32> = nwa
        .start_states()
        .iter()
        .filter_map(|start| {
            let mapped = old_to_new.get(*start as usize).copied().unwrap_or(UNMAPPED);
            (mapped != UNMAPPED).then_some(mapped)
        })
        .collect();
    output.set_start_states(starts);

    if profile_enabled() {
        eprintln!(
            "[glrmask/profile][token_deterministic_nwa_minimize] input_states={} input_transitions={} push_skipped={} push_ms={:.3} push_branch_intersections={} push_noop_hits={} push_subset_checks={} push_subset_hits={} push_subset_ms={:.3} push_intersection_cache_hits={} push_intersection_cache_misses={} push_reachable_parts={} push_unique_reachable_parts={} push_union_ms={:.3} color_ms={:.3} output_states={} output_transitions={} total_ms={:.3}",
            input_states,
            input_transitions,
            skip_push,
            push_ms,
            push_profile.branch_intersections,
            push_profile.push_noop_hits,
            push_profile.subset_checks,
            push_profile.subset_hits,
            push_profile.subset_ms,
            push_profile.intersection_cache_hits,
            push_profile.intersection_cache_misses,
            push_profile.reachable_parts,
            push_profile.unique_reachable_parts,
            push_profile.union_ms,
            color_ms_total,
            output.num_states(),
            output.num_transitions(),
            total_started_at.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(output)
}

/// Exact quotient for a token-deterministic NWA whose state weights are
/// confined to pairwise-disjoint source token domains.
///
/// `state_sources[state]` is `Some(source)` for a source-local state and
/// `None` for a mixed state (normally the combined start). States from
/// distinct sources can share one quotient state at the same height because
/// no token can reach both alternatives. A group never contains two states
/// from the same source, so no unproven within-source equivalence is assumed.
pub fn quotient_disjoint_source_nwa_owned(
    nwa: NWA,
    state_sources: &[Option<usize>],
) -> Result<NWA, GlrMaskError> {
    if state_sources.len() != nwa.states().len() {
        return Err(GlrMaskError::Compilation(
            "token-deterministic NWA source metadata length mismatch".into(),
        ));
    }
    let input_states = nwa.states().len();
    let input_transitions = nwa.num_transitions();
    let total_started_at = Instant::now();
    let profile_part_counts = glrmask_invariant::env::var_os("GLRMASK_PROFILE_TOKEN_NWA_QUOTIENT_PARTS").is_some();
    let Some(topo) = topo_order(&nwa) else {
        return Err(GlrMaskError::Compilation(
            "source-domain token NWA quotient requires an acyclic epsilon-free automaton".into(),
        ));
    };
    let reachable = reachable_from_starts(&nwa);
    let heights = heights(&nwa, &topo);
    let max_height = heights.iter().copied().max().unwrap_or(0);
    let mut by_height = vec![Vec::<usize>::new(); max_height + 1];
    for (state_id, &height) in heights.iter().enumerate() {
        if reachable[state_id] {
            by_height[height].push(state_id);
        }
    }

    let mut old_to_new = vec![UNMAPPED; nwa.states().len()];
    let mut output = NWA::new(0, 0);
    let mut group_count = 0usize;
    let mut merged_state_count = 0usize;
    let mut grouping_ms = 0.0;
    let mut reconstruction_ms = 0.0;
    let mut branch_part_count = 0usize;
    let mut branch_part_histogram = [0usize; 8];
    let mut branch_part_overflow = 0usize;

    for candidates in by_height {
        if candidates.is_empty() {
            continue;
        }
        let grouping_started_at = Instant::now();
        let mut groups = Vec::<(Vec<usize>, FxHashSet<usize>, bool)>::new();
        for candidate in candidates {
            match state_sources[candidate] {
                None => {
                    // A mixed-domain state cannot be merged merely from source
                    // disjointness. Keep it isolated unless a later general
                    // quotient proves more.
                    groups.push((vec![candidate], FxHashSet::default(), true));
                }
                Some(source) => {
                    let mut placed = false;
                    for (members, sources, has_mixed) in &mut groups {
                        if !*has_mixed && !sources.contains(&source) {
                            sources.insert(source);
                            members.push(candidate);
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        let mut sources = FxHashSet::default();
                        sources.insert(source);
                        groups.push((vec![candidate], sources, false));
                    }
                }
            }
        }

        grouping_ms += grouping_started_at.elapsed().as_secs_f64() * 1000.0;
        let reconstruction_started_at = Instant::now();
        for (members, _, _) in &groups {
            let new_state = output.add_state();
            for &old_state in members {
                old_to_new[old_state] = new_state;
            }
            merged_state_count += members.len();
        }

        for (members, _, _) in groups {
            let new_state = old_to_new[members[0]];
            if members.len() == 1 {
                let state = &nwa.states()[members[0]];
                if let Some(final_weight) = &state.final_weight
                    && !final_weight.is_empty() {
                        output.set_final_weight(new_state, final_weight.clone());
                    }
                for (&label, source_branches) in &state.transitions {
                    branch_part_count += source_branches.len();
                    if source_branches.len() == 1 {
                        let (target, weight) = &source_branches[0];
                        let target = old_to_new[*target as usize];
                        debug_assert_ne!(target, UNMAPPED);
                        if profile_part_counts {
                            branch_part_histogram[1] += 1;
                        }
                        if !weight.is_empty() {
                            output.add_transition(new_state, label, target, weight.clone());
                        }
                        continue;
                    }

                    let mut mapped = SmallVec::<[(u32, &Weight); 8]>::new();
                    for (target, weight) in source_branches {
                        let target = old_to_new[*target as usize];
                        debug_assert_ne!(target, UNMAPPED);
                        mapped.push((target, weight));
                    }
                    mapped.sort_unstable_by_key(|(target, _)| *target);
                    let mut start = 0usize;
                    while start < mapped.len() {
                        let target = mapped[start].0;
                        let mut end = start + 1;
                        while end < mapped.len() && mapped[end].0 == target {
                            end += 1;
                        }
                        let parts = &mapped[start..end];
                        let part_count = parts.len();
                        if profile_part_counts {
                            if let Some(count) = branch_part_histogram.get_mut(part_count) {
                                *count += 1;
                            } else {
                                branch_part_overflow += 1;
                            }
                        }
                        let weight = if part_count == 1 {
                            parts[0].1.clone()
                        } else if part_count >= 3 {
                            Weight::union_all_direct(parts.iter().map(|(_, weight)| *weight))
                        } else {
                            Weight::union_all(parts.iter().map(|(_, weight)| *weight))
                        };
                        if !weight.is_empty() {
                            output.add_transition(new_state, label, target, weight);
                        }
                        start = end;
                    }
                }
                group_count += 1;
                continue;
            }

            let mut final_parts = SmallVec::<[Weight; 4]>::new();
            let mut branch_parts = FxHashMap::<(Label, u32), SmallVec<[Weight; 4]>>::default();
            for old_state in members {
                if let Some(weight) = &nwa.states()[old_state].final_weight {
                    final_parts.push(weight.clone());
                }
                for (&label, source_branches) in &nwa.states()[old_state].transitions {
                    for (target, weight) in source_branches {
                        let target = old_to_new[*target as usize];
                        debug_assert_ne!(target, UNMAPPED);
                        branch_parts.entry((label, target)).or_default().push(weight.clone());
                        branch_part_count += 1;
                    }
                }
            }
            if profile_part_counts {
                for parts in branch_parts.values() {
                    if let Some(count) = branch_part_histogram.get_mut(parts.len()) {
                        *count += 1;
                    } else {
                        branch_part_overflow += 1;
                    }
                }
            }
            let final_weight = Weight::union_all(final_parts.iter());
            if !final_weight.is_empty() {
                output.set_final_weight(new_state, final_weight);
            }
            for ((label, target), parts) in branch_parts {
                let weight = if parts.len() >= 3 {
                    Weight::union_all_direct(parts.iter())
                } else {
                    Weight::union_all(parts.iter())
                };
                if !weight.is_empty() {
                    output.add_transition(new_state, label, target, weight);
                }
            }
            group_count += 1;
        }
        reconstruction_ms += reconstruction_started_at.elapsed().as_secs_f64() * 1000.0;
    }

    let starts: Vec<u32> = nwa
        .start_states()
        .iter()
        .filter_map(|start| {
            let mapped = old_to_new.get(*start as usize).copied().unwrap_or(UNMAPPED);
            (mapped != UNMAPPED).then_some(mapped)
        })
        .collect();
    output.set_start_states(starts);

    if profile_part_counts {
        eprintln!(
            "[glrmask/profile][token_nwa_source_quotient_parts] one={} two={} three={} four={} five={} six={} seven={} overflow={}",
            branch_part_histogram[1],
            branch_part_histogram[2],
            branch_part_histogram[3],
            branch_part_histogram[4],
            branch_part_histogram[5],
            branch_part_histogram[6],
            branch_part_histogram[7],
            branch_part_overflow,
        );
    }

    if profile_enabled() {
        eprintln!(
            "[glrmask/profile][token_deterministic_nwa_source_quotient] input_states={} input_transitions={} groups={} merged_states={} branch_parts={} grouping_ms={:.3} reconstruction_ms={:.3} output_states={} output_transitions={} total_ms={:.3}",
            input_states,
            input_transitions,
            group_count,
            merged_state_count,
            branch_part_count,
            grouping_ms,
            reconstruction_ms,
            output.num_states(),
            output.num_transitions(),
            total_started_at.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use range_set_blaze::RangeSetBlaze;

    use super::*;
    use crate::weighted_u32::determinize::determinize;
    use crate::weighted_u32::equivalence::find_difference;

    fn tokens(values: &[u32]) -> Weight {
        Weight::from_per_tsid_token_sets(std::iter::once((
            0,
            RangeSetBlaze::from_iter(values.iter().copied().map(|value| value..=value)),
        )))
    }

    #[test]
    fn acyclic_epsilon_elimination_preserves_weighted_language() {
        let mut nwa = NWA::new(0, 0);
        let start = nwa.add_state();
        let mid = nwa.add_state();
        let tail = nwa.add_state();
        let direct = nwa.add_state();
        nwa.set_start_states(vec![start]);

        // Token 1 reaches label 7 through an epsilon prefix. Token 2 uses a
        // direct labelled branch. The epsilon branch itself has a wider domain
        // than the labelled suffix so composition must intersect the weights.
        nwa.add_epsilon(start, mid, tokens(&[0, 1]));
        nwa.add_transition(mid, 7, tail, tokens(&[1, 3]));
        nwa.set_final_weight(tail, tokens(&[1, 3]));
        nwa.add_transition(start, 7, direct, tokens(&[2]));
        nwa.set_final_weight(direct, tokens(&[2]));

        // Add a second epsilon path to the same labelled residual so epsilon
        // path weights must union before/while materializing the transition.
        let alt = nwa.add_state();
        nwa.add_epsilon(start, alt, tokens(&[3]));
        nwa.add_transition(alt, 7, tail, tokens(&[3]));

        let reference = determinize(&nwa).unwrap();
        let eliminated = eliminate_acyclic_epsilons(&nwa).unwrap();
        assert!(eliminated
            .states()
            .iter()
            .all(|state| state.epsilons.is_empty()));
        let candidate = determinize(&eliminated).unwrap();
        assert_eq!(find_difference(&reference, &candidate).unwrap(), None);
    }

    #[test]
    fn epsilon_elimination_is_the_same_on_every_thread() {
        let mut random = 0x9e37_79b9u32;
        let mut below = |bound: u32| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (random >> 8) % bound
        };
        const STATES: u32 = 60;
        let mut nwa = NWA::new(0, 0);
        for _ in 0..STATES {
            nwa.add_state();
        }
        nwa.set_start_states(vec![0]);
        for from in 0..STATES - 1 {
            let mut edge = |labels: u32| {
                let to = from + 1 + below(STATES - 1 - from);
                let weight = tokens(&[below(12), below(12), below(12)]);
                (below(labels) as i32, to, weight)
            };
            for _ in 0..90 {
                let (label, to, weight) = edge(40);
                nwa.add_transition(from, label, to, weight);
            }
            for _ in 0..from % 4 {
                let (_, to, weight) = edge(1);
                nwa.add_epsilon(from, to, weight);
            }
            if from % 3 == 0 {
                nwa.set_final_weight(from, tokens(&[from % 12, 3]));
            }
        }
        nwa.set_final_weight(STATES - 1, tokens(&[0, 1, 2, 3, 4, 5]));
        assert!(nwa.num_transitions() >= PARALLEL_EPSILON_MIN_TRANSITIONS);
        let build = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| eliminate_acyclic_epsilons(&nwa)).unwrap()
        };
        let (alone, together) = (build(1), build(4));
        assert_eq!(alone.start_states(), together.start_states());
        for (left, right) in alone.states().iter().zip(together.states()) {
            assert!(right.epsilons.is_empty());
            assert_eq!(left.final_weight, right.final_weight);
            assert_eq!(left.transitions, right.transitions);
        }
    }

    #[test]
    fn merges_equal_token_deterministic_leaves_exactly() {
        let mut nwa = NWA::new(0, 0);
        let start = nwa.add_state();
        let left = nwa.add_state();
        let right = nwa.add_state();
        nwa.set_start_states(vec![start]);
        nwa.add_transition(start, 7, left, tokens(&[0]));
        nwa.add_transition(start, 7, right, tokens(&[1]));
        nwa.set_final_weight(left, tokens(&[0]));
        nwa.set_final_weight(right, tokens(&[1]));

        let original = determinize(&nwa).unwrap();
        let minimized = minimize_token_deterministic_nwa_owned(nwa).unwrap();
        let minimized_determinized = determinize(&minimized).unwrap();

        assert_eq!(minimized.num_states(), 2);
        assert_eq!(find_difference(&original, &minimized_determinized).unwrap(), None);
    }
}
