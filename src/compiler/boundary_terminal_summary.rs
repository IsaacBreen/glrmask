//! Read-only exact support aggregation for acyclic weighted automata.
//!
//! At each vertex, union incoming path weights only after all predecessors
//! have been visited. Distributivity of intersection over union gives exactly
//! the original forward recurrence. In particular, TSID/token correlations
//! survive each edge intersection; projecting tokens before that is unsound.
use crate::automata::weighted_u32::dwa::DWA;
use crate::compiler::stages::equiv_types::InternalIdMap;
use crate::ds::weight::{ScopedWeightOpCache, Weight};
use smallvec::SmallVec;
use std::{collections::{BTreeSet, VecDeque}, time::Instant};

// The accumulator layout is a resource policy, not a second graph
// algorithm. Keep only one weight per pending vertex on large graphs;
// bounded graphs can defer fan-in unions until the vertex is visited.
enum Pending {
    Batched(Vec<SmallVec<[Weight; 1]>>),
    Eager(Vec<Weight>),
}
impl Pending {
    fn add(&mut self, q: usize, weight: Weight, ops: &mut ScopedWeightOpCache) {
        if weight.is_empty() { return; }
        match self {
            Self::Batched(rows) => rows[q].push(weight),
            Self::Eager(rows) => rows[q] = ops.union(&rows[q], &weight),
        }
    }
    fn take(&mut self, q: usize, ops: &mut ScopedWeightOpCache) -> Weight {
        match self {
            Self::Batched(rows) => ops.union_all(std::mem::take(&mut rows[q]).iter()),
            Self::Eager(rows) => std::mem::replace(&mut rows[q], Weight::empty()),
        }
    }
}

pub(super) fn accepted_weight(dwa: &DWA, prefer_batch: bool) -> Option<Weight> {
    const MAX_STATES: usize = 100_000;
    const MAX_EDGES: usize = 1_000_000;
    let n = dwa.states().len();
    if n == 0 || dwa.start_state() as usize >= n { return None; }
    let mut degree = vec![0usize; n];
    let mut edges = 0usize;
    for state in dwa.states() {
        edges = edges.checked_add(state.transitions.len())?;
        for &(target, _) in state.transitions.values() {
            *degree.get_mut(target as usize)? += 1;
        }
    }
    let mut queue: VecDeque<_> = degree.iter().enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i)).collect();
    // Index n is the union of all accepting path coefficients, not a
    // graph vertex. It uses the same accumulator as a regular fan-in.
    let mut incoming = if prefer_batch && n <= MAX_STATES && edges <= MAX_EDGES {
        Pending::Batched(vec![SmallVec::new(); n+1])
    } else {
        Pending::Eager(vec![Weight::empty(); n+1])
    };
    let mut ops = ScopedWeightOpCache::default();
    incoming.add(dwa.start_state() as usize, Weight::all(), &mut ops);
    let mut visited = 0;
    while let Some(q) = queue.pop_front() {
        visited += 1;
        let current = incoming.take(q, &mut ops);
        let state = &dwa.states()[q];
        if !current.is_empty() && let Some(weight) = &state.final_weight {
            let support = ops.intersection(&current, weight);
            incoming.add(n, support, &mut ops);
        }
        for &(target, ref weight) in state.transitions.values() {
            let target = target as usize;
            if !current.is_empty() {
                let support = ops.intersection(&current, weight);
                incoming.add(target, support, &mut ops);
            }
            degree[target] -= 1;
            if degree[target] == 0 { queue.push_back(target); }
        }
    }
    // No partial result may escape for a cyclic graph.
    if visited != n { return None; }
    Some(incoming.take(n, &mut ops))
}

pub(super) fn accepted_tokens(dwa: &DWA, id_map: &InternalIdMap, prefer_batch: bool) -> BTreeSet<u32> {
    let profile = crate::env::var_os("GLRMASK_PROFILE_COMPOSE").is_some();
    let started = profile.then(Instant::now);
    let accepted = accepted_weight(dwa, prefer_batch).expect("accepted-token summary expects acyclic DWA");
    let support_ms = started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
    if prefer_batch && crate::env::var_os("GLRMASK_VALIDATE_BOUNDARY_BATCHED_TOKEN_SUPPORT").is_some() {
        let reference = super::constraint_compose::accepted_weight_support(dwa);
        assert_eq!(accepted, reference, "batched terminal summary changed correlated TSID/token support");
        eprintln!("[glrmask/validate][boundary_batched_token_support] exact_full_weight=true states={}", dwa.num_states());
    }
    let originals=project_accepted_tokens(&accepted,id_map);
    if let Some(t) = started {
        let stage = if prefer_batch {"boundary_batched_token_support"} else {"accepted_token_support"};
        eprintln!("[glrmask/profile][{stage}] states={} edges={} tokens={} support_ms={support_ms:.3} total_ms={:.3}",
            dwa.num_states(), dwa.num_transitions(), originals.len(), t.elapsed().as_secs_f64()*1000.0);
    }
    originals
}

/// Project only AFTER correlated support has been proved by its producer.
/// This is the unchanged existing raw-TSID/token mapping loop.
pub(super) fn project_accepted_tokens(accepted:&Weight,id_map:&InternalIdMap)->BTreeSet<u32>{
    let groups = &id_map.vocab_tokens.internal_to_originals;
    let mut originals = BTreeSet::new();
    for (_, tokens) in accepted.raw_range_values() {
        for range in tokens.ranges() {
            let lo = *range.start() as usize;
            if lo >= groups.len() { continue; }
            let hi = (*range.end() as usize).min(groups.len() - 1);
            for ids in &groups[lo..=hi] { originals.extend(ids.iter().copied()); }
        }
    }
    originals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::automata::weighted_u32::dwa::DWAState;
    use crate::ds::weight::shared_rangeset;
    use range_set_blaze::RangeSetBlaze;
    fn finite(tsid: u32, token: u32) -> Weight {
        Weight::from_per_tsid_shared([(tsid, shared_rangeset(RangeSetBlaze::from_iter([token])))])
    }
    // Independent literal path enumeration, with no topological joins.
    fn reference(dwa: &DWA, q: usize, prefix: &Weight) -> Weight {
        let state = &dwa.states()[q];
        let mut out = state.final_weight.as_ref().map_or_else(Weight::empty,
            |w| prefix.intersection(w));
        for &(target, ref edge) in state.transitions.values() {
            let next = prefix.intersection(edge);
            if !next.is_empty() {
                out = out.union(&reference(dwa, target as usize, &next));
            }
        }
        out
    }
    #[test]
    fn correlated_coordinates_must_survive_intersection() {
        let mut rows = vec![DWAState::default(); 3];
        rows[0].transitions.insert(7, (1, finite(0, 5)));
        rows[1].transitions.insert(8, (2, finite(1, 5)));
        rows[2].final_weight = Some(Weight::all());
        let graph = DWA::from_parts(rows, 0);
        assert_eq!(accepted_weight(&graph, true), Some(Weight::empty()));
        assert_eq!(accepted_weight(&graph, false), Some(Weight::empty()));
    }
    #[test]
    fn generated_dags_match_full_reference_support_and_do_not_mutate_graph() {
        let mut seed = 0x3471_6935_0519u64;
        fn random(seed: &mut u64) -> u64 { *seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1); *seed >> 32 }
        let mut palette = vec![Weight::empty(), Weight::all()];
        for q in [0,1,7,65,4096] { for t in [0,1,9,257,90001] { palette.push(finite(q,t)); } }
        palette.push(Weight::union_all(palette[2..].iter()));
        for case in 0..512 {
            let n = 1 + random(&mut seed) as usize % 20;
            let mut rows=vec![DWAState::default();n];
            for (q,row) in rows.iter_mut().enumerate() {
                if !random(&mut seed).is_multiple_of(3) { row.final_weight=Some(palette[random(&mut seed)as usize%palette.len()].clone()); }
                if q+1<n { for label in 0..(random(&mut seed)%8) as i32 {
                    let target = q+1+random(&mut seed)as usize%(n-q-1);
                    row.transitions.insert(label,(target as u32,palette[random(&mut seed)as usize%palette.len()].clone()));
                }}
            }
            let start=random(&mut seed)as usize%n;
            let graph=DWA::from_parts(rows,start as u32);
            let before=bincode::serialize(&graph).unwrap();
            let expected=reference(&graph,start,&Weight::all());
            assert_eq!(accepted_weight(&graph,true),Some(expected.clone()),"case {case}");
            assert_eq!(accepted_weight(&graph,false),Some(expected),"case {case}");
            assert_eq!(bincode::serialize(&graph).unwrap(),before,"mutated case {case}");
        }
    }
    #[test]
    fn cyclic_and_invalid_graphs_decline() {
        let mut rows=vec![DWAState::default();2];
        rows[0].transitions.insert(1,(1,Weight::all()));
        rows[1].transitions.insert(2,(0,Weight::all()));
        assert!(accepted_weight(&DWA::from_parts(rows,0),true).is_none());
        assert!(accepted_weight(&DWA::from_parts(Vec::new(),0),true).is_none());
        assert!(accepted_weight(&DWA::from_parts(vec![DWAState::default()],1),true).is_none());
    }
}
