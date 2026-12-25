//! Mapped artifacts and the generic weight-level operations that preserve their ID maps.

mod compaction;
mod reconcile;

use std::collections::BTreeMap;

use crate::automata::weighted_u32::dwa::DWA;
use crate::automata::weighted_u32::nwa::NWA;
use crate::automata::weighted_u32::terminal_automaton::TerminalAutomaton;
use crate::equiv_types::InternalIdMap;
use crate::ds::weight::Weight;

pub use compaction::{CompactPlan, CompactReport, InternedRangeCounts};
#[cfg(feature = "internal-api")]
pub use reconcile::remap_weights_with_maps;

pub fn common_internal_id_map(inputs: &[&InternalIdMap]) -> InternalIdMap {
    reconcile::build_common_internal_id_map(inputs)
}

/// Gives the same map as `common_internal_id_map(&[first, second])`, but doesn't
/// build it if one of the two already has all its classes.
pub fn common_internal_id_map_of_pair(
    first: &InternalIdMap,
    second: &InternalIdMap,
) -> InternalIdMap {
    reconcile::common_internal_id_map_of_pair(first, second)
}

/// Gives the common map of all maps in `order` and `last`, numbered in this
/// order. `merged` is the map that merging the automata of `order` gave. It saves
/// finding their common classes again; its own numbers don't matter. If it was
/// made from more than two maps, classes may be missing: they are then built here.
pub fn common_internal_id_map_in_order<const N: usize>(
    order: [Option<&InternalIdMap>; N],
    merged: &InternalIdMap,
    last: &InternalIdMap,
) -> InternalIdMap {
    reconcile::common_internal_id_map_in_order(order, merged, last)
}

pub trait WeightRefs {
    fn weight_refs(&self) -> Vec<&Weight>;
    fn weight_refs_mut(&mut self) -> Vec<&mut Weight>;
}

impl WeightRefs for DWA {
    fn weight_refs(&self) -> Vec<&Weight> {
        let mut weights = Vec::new();
        for state in self.states() {
            if let Some(final_weight) = state.final_weight.as_ref() {
                weights.push(final_weight);
            }
            for (_, weight) in state.transitions.values() {
                weights.push(weight);
            }
        }
        weights
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        let mut weights = Vec::new();
        for state in self.states_mut() {
            if let Some(final_weight) = state.final_weight.as_mut() {
                weights.push(final_weight);
            }
            for (_, weight) in state.transitions.values_mut() {
                weights.push(weight);
            }
        }
        weights
    }
}

impl WeightRefs for NWA {
    fn weight_refs(&self) -> Vec<&Weight> {
        let mut weights = Vec::new();
        for state in self.states() {
            if let Some(weight) = state.final_weight.as_ref() {
                weights.push(weight);
            }
            for branches in state.transitions.values() {
                for (_, weight) in branches {
                    weights.push(weight);
                }
            }
            for (_, weight) in &state.epsilons {
                weights.push(weight);
            }
        }
        weights
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        let mut weights = Vec::new();
        for state in self.states_mut() {
            if let Some(weight) = state.final_weight.as_mut() {
                weights.push(weight);
            }
            for branches in state.transitions.values_mut() {
                for (_, weight) in branches {
                    weights.push(weight);
                }
            }
            for (_, weight) in &mut state.epsilons {
                weights.push(weight);
            }
        }
        weights
    }
}

impl WeightRefs for TerminalAutomaton {
    fn weight_refs(&self) -> Vec<&Weight> {
        match self {
            Self::Dwa(dwa) => dwa.weight_refs(),
            Self::TokenDeterministicNwa(nwa) | Self::EpsilonNwa(nwa) => nwa.weight_refs(),
        }
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        match self {
            Self::Dwa(dwa) => dwa.weight_refs_mut(),
            Self::TokenDeterministicNwa(nwa) | Self::EpsilonNwa(nwa) => nwa.weight_refs_mut(),
        }
    }
}

impl<K: Ord> WeightRefs for BTreeMap<K, Weight> {
    fn weight_refs(&self) -> Vec<&Weight> {
        self.values().collect()
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        self.values_mut().collect()
    }
}

impl<K: Ord> WeightRefs for BTreeMap<K, Vec<Weight>> {
    fn weight_refs(&self) -> Vec<&Weight> {
        self.values().flat_map(|weights| weights.iter()).collect()
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        self.values_mut()
            .flat_map(|weights| weights.iter_mut())
            .collect()
    }
}

impl<A, B> WeightRefs for (A, B)
where
    A: WeightRefs,
    B: WeightRefs,
{
    fn weight_refs(&self) -> Vec<&Weight> {
        let mut weights = self.0.weight_refs();
        weights.extend(self.1.weight_refs());
        weights
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        let mut weights = self.0.weight_refs_mut();
        weights.extend(self.1.weight_refs_mut());
        weights
    }
}

impl<A, B, C> WeightRefs for (A, B, C)
where
    A: WeightRefs,
    B: WeightRefs,
    C: WeightRefs,
{
    fn weight_refs(&self) -> Vec<&Weight> {
        let mut weights = self.0.weight_refs();
        weights.extend(self.1.weight_refs());
        weights.extend(self.2.weight_refs());
        weights
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        let mut weights = self.0.weight_refs_mut();
        weights.extend(self.1.weight_refs_mut());
        weights.extend(self.2.weight_refs_mut());
        weights
    }
}

impl<T> WeightRefs for [T]
where
    T: WeightRefs,
{
    fn weight_refs(&self) -> Vec<&Weight> {
        let mut weights = Vec::new();
        for item in self.iter() {
            weights.extend(item.weight_refs());
        }
        weights
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        let mut weights = Vec::new();
        for item in self.iter_mut() {
            weights.extend(item.weight_refs_mut());
        }
        weights
    }
}

impl<T> WeightRefs for Vec<T>
where
    T: WeightRefs,
{
    fn weight_refs(&self) -> Vec<&Weight> {
        self.as_slice().weight_refs()
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        self.as_mut_slice().weight_refs_mut()
    }
}

impl<T> WeightRefs for &mut T
where
    T: WeightRefs + ?Sized,
{
    fn weight_refs(&self) -> Vec<&Weight> {
        (**self).weight_refs()
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        (**self).weight_refs_mut()
    }
}

impl<T> WeightRefs for Box<T>
where
    T: WeightRefs + ?Sized,
{
    fn weight_refs(&self) -> Vec<&Weight> {
        (**self).weight_refs()
    }

    fn weight_refs_mut(&mut self) -> Vec<&mut Weight> {
        (**self).weight_refs_mut()
    }
}

#[derive(Debug, Clone)]
pub struct MappedArtifact<T: WeightRefs> {
    artifact: T,
    id_map: InternalIdMap,
}

impl<T: WeightRefs> MappedArtifact<T> {
    /// Invariant: `artifact` IDs are expressed in the internal spaces described by `id_map`.
    pub fn new(artifact: T, id_map: InternalIdMap) -> Self {
        Self { artifact, id_map }
    }

    pub fn artifact(&self) -> &T {
        &self.artifact
    }

    pub fn artifact_mut(&mut self) -> &mut T {
        &mut self.artifact
    }

    pub fn id_map(&self) -> &InternalIdMap {
        &self.id_map
    }

    pub fn parts_mut(&mut self) -> (&mut T, &mut InternalIdMap) {
        (&mut self.artifact, &mut self.id_map)
    }

    pub fn into_parts(self) -> (T, InternalIdMap) {
        (self.artifact, self.id_map)
    }

    pub fn into_artifact(self) -> T {
        self.artifact
    }

    pub fn compact_dimensions_with_stats(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction(true, true);
        self.apply_compaction_plan_with_stats(&plan)
    }

    pub fn compact_dimensions(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction(true, true);
        self.apply_compaction_plan(&plan)
    }

    pub fn compact_dimensions_fast_with_stats(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction(false, true);
        self.apply_compaction_plan_with_stats(&plan)
    }

    /// Fast exact compaction for local L1 artifacts. When token compaction
    /// does not merge any TSIDs, preserve their existing order so the already
    /// planned token-remapped weights can be reused directly.
    pub fn compact_dimensions_fast_l1_with_stats(&mut self) -> CompactReport {
        // L1's preceding exact state quotient is a complete row distinction
        // proof for this terminal relation. Exact token merging preserves every
        // differing row bit, so a later TSID merge cannot succeed.
        //
        // Keep the exact token classes in first-occurrence order. For an L1
        // terminal relation that order follows the byte-sorted vocabulary's
        // local lexer topology; the generic sketch layout both costs extra work
        // and can split those local runs into more token ranges.
        let plan = self.plan_dimensions_compaction_with_options(false, false, true, true);
        self.apply_compaction_plan_with_stats(&plan)
    }

    pub fn compact_dimensions_fast(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction(false, true);
        self.apply_compaction_plan(&plan)
    }

    pub fn compact_dimensions_fast_l1(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction_with_options(false, false, true, true);
        self.apply_compaction_plan(&plan)
    }

    pub fn compact_dimensions_merge_only_fast_with_stats(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction(false, false);
        self.apply_compaction_plan_with_stats(&plan)
    }

    pub fn compact_dimensions_merge_only_fast(&mut self) -> CompactReport {
        let plan = self.plan_dimensions_compaction(false, false);
        self.apply_compaction_plan(&plan)
    }

    /// Renumbers both id spaces so that the ids of the weights form fewer ranges.
    /// Merges no ids.
    pub fn order_ids(&mut self) {
        let (artifact, id_map) = self.parts_mut();
        compaction::order_ids_of_weight_refs(&mut artifact.weight_refs_mut(), id_map);
    }

    pub fn plan_dimensions_compaction(
        &self,
        allow_expensive_layout: bool,
        use_default_layout: bool,
    ) -> CompactPlan {
        self.plan_dimensions_compaction_with_options(
            allow_expensive_layout,
            use_default_layout,
            false,
            false,
        )
    }

    fn plan_dimensions_compaction_with_options(
        &self,
        allow_expensive_layout: bool,
        use_default_layout: bool,
        keep_unmerged_tsid_identity: bool,
        tsids_proven_irredundant: bool,
    ) -> CompactPlan {
        let weights = self.artifact.weight_refs();
        compaction::plan_compaction_for_weight_refs(
            &weights,
            &self.id_map,
            allow_expensive_layout,
            use_default_layout,
            keep_unmerged_tsid_identity,
            tsids_proven_irredundant,
        )
    }

    pub fn apply_compaction_plan_with_stats(
        &mut self,
        plan: &CompactPlan,
    ) -> CompactReport {
        self.apply_compaction_plan_collecting_stats(plan, true)
    }

    pub fn apply_compaction_plan(&mut self, plan: &CompactPlan) -> CompactReport {
        self.apply_compaction_plan_collecting_stats(plan, false)
    }

    fn apply_compaction_plan_collecting_stats(
        &mut self,
        plan: &CompactPlan,
        collect_profile_stats: bool,
    ) -> CompactReport {
        let (artifact, id_map) = self.parts_mut();
        let mut weights = artifact.weight_refs_mut();
        compaction::apply_compaction_plan_to_weight_refs(
            &mut weights,
            id_map,
            collect_profile_stats,
            plan,
        )
    }

    pub fn interned_range_counts(&mut self) -> InternedRangeCounts {
        count_interned_ranges_for_weights(self.artifact.weight_refs())
    }

    pub fn num_interned_ranges(&mut self) -> usize {
        self.interned_range_counts().total_ranges()
    }

    pub fn reconcile_with<U>(&mut self, other: &mut MappedArtifact<U>) -> InternalIdMap
    where
        U: WeightRefs,
    {
        if same_internal_id_maps(self.id_map(), other.id_map()) {
            return self.id_map().clone();
        }
        let (left_artifact, left_id_map) = self.parts_mut();
        let (right_artifact, right_id_map) = other.parts_mut();
        let mut left_weights = left_artifact.weight_refs_mut();
        let mut right_weights = right_artifact.weight_refs_mut();
        reconcile::reconcile_weight_id_maps(
            &mut left_weights,
            left_id_map,
            &mut right_weights,
            right_id_map,
        );
        left_id_map.clone()
    }

    /// Remap this artifact into an already-computed exact common refinement.
    ///
    /// The supplied map must refine this artifact's current coordinates. This
    /// avoids rediscovering the same common partition when another concurrent
    /// stage has already certified it.
    pub fn remap_into_existing_common(mut self, common_id_map: &InternalIdMap) -> Self {
        if same_internal_id_maps(self.id_map(), common_id_map) {
            return self;
        }
        debug_assert!(
            reconcile::internal_id_map_refines(common_id_map, self.id_map()),
            "precomputed common ID map must refine the artifact's local map",
        );
        let (artifact, id_map) = self.parts_mut();
        let mut weights = artifact.weight_refs_mut();
        reconcile::remap_weights_into_existing_common(&mut weights, id_map, common_id_map);
        *id_map = common_id_map.clone();
        self
    }

    /// Reconcile into the exact common refinement even when one map already
    /// refines the other. Input order controls the composite class ordering;
    /// callers use this when preserving the first artifact's locality matters
    /// more than avoiding a remap of the second artifact.
    pub fn pair_forced_common<U>(
        mut self,
        mut other: MappedArtifact<U>,
    ) -> MappedArtifact<(T, U)>
    where
        U: WeightRefs,
    {
        if same_internal_id_maps(self.id_map(), other.id_map()) {
            let (left_artifact, id_map) = self.into_parts();
            return MappedArtifact::new((left_artifact, other.into_artifact()), id_map);
        }
        let common_id_map = {
            let (left_artifact, left_id_map) = self.parts_mut();
            let (right_artifact, right_id_map) = other.parts_mut();
            let mut left_weights = left_artifact.weight_refs_mut();
            let mut right_weights = right_artifact.weight_refs_mut();
            reconcile::reconcile_weight_id_maps_into_forced_common(
                &mut left_weights,
                left_id_map,
                &mut right_weights,
                right_id_map,
            )
        };
        MappedArtifact::new((self.into_artifact(), other.into_artifact()), common_id_map)
    }

}

impl<T, U> From<(MappedArtifact<T>, MappedArtifact<U>)> for MappedArtifact<(T, U)>
where
    T: WeightRefs,
    U: WeightRefs,
{
    fn from((mut left, mut right): (MappedArtifact<T>, MappedArtifact<U>)) -> Self {
        if same_internal_id_maps(left.id_map(), right.id_map()) {
            let (left_artifact, id_map) = left.into_parts();
            let right_artifact = right.into_artifact();
            return MappedArtifact::new((left_artifact, right_artifact), id_map);
        }

        let common_id_map = {
            let (left_artifact, left_id_map) = left.parts_mut();
            let (right_artifact, right_id_map) = right.parts_mut();
            let mut left_weights = left_artifact.weight_refs_mut();
            let mut right_weights = right_artifact.weight_refs_mut();
            reconcile::reconcile_weight_id_maps_into_common(
                &mut left_weights,
                left_id_map,
                &mut right_weights,
                right_id_map,
            )
        };
        MappedArtifact::new((left.into_artifact(), right.into_artifact()), common_id_map)
    }
}

fn same_internal_id_maps(left: &InternalIdMap, right: &InternalIdMap) -> bool {
    left.tokenizer_states.original_to_internal == right.tokenizer_states.original_to_internal
        && left.vocab_tokens.original_to_internal == right.vocab_tokens.original_to_internal
}

impl<A, B> MappedArtifact<(A, B)>
where
    A: WeightRefs,
    B: WeightRefs,
{
    pub fn split_pair(self) -> (MappedArtifact<A>, MappedArtifact<B>) {
        let ((left, right), id_map) = self.into_parts();
        (
            MappedArtifact::new(left, id_map.clone()),
            MappedArtifact::new(right, id_map),
        )
    }
}

impl<T> MappedArtifact<Vec<T>>
where
    T: WeightRefs,
{
    pub fn reconcile_vec(inputs: Vec<MappedArtifact<T>>) -> MappedArtifact<Vec<T>> {
        assert!(!inputs.is_empty(), "MappedArtifact::reconcile_vec called with empty inputs");

        let mut iter = inputs.into_iter();
        let first = iter.next().unwrap();
        let (first_artifact, first_id_map) = first.into_parts();
        let mut acc = MappedArtifact::new(vec![first_artifact], first_id_map);

        for next in iter {
            let mut next = next;
            let common_id_map = acc.reconcile_with(&mut next);
            let (artifacts, id_map) = acc.parts_mut();
            artifacts.push(next.into_artifact());
            *id_map = common_id_map;
        }

        acc
    }

    /// Reconcile artifacts over a deliberately sparse tokenizer-state domain.
    /// Raw states unmapped by every input remain unmapped in the common map.
    /// Ordinary compilation intentionally uses [`Self::reconcile_vec`], where
    /// tokenizer coverage is global; boundary-scoped compilation uses this
    /// variant so out-of-component raw states cannot re-enter through the
    /// reconciler as an artificial `u32::MAX` class.
    pub fn reconcile_vec_preserving_unmapped_tokenizer(
        mut inputs: Vec<MappedArtifact<T>>,
    ) -> MappedArtifact<Vec<T>> {
        assert!(
            !inputs.is_empty(),
            "MappedArtifact::reconcile_vec_preserving_unmapped_tokenizer called with empty inputs"
        );
        let common = {
            let maps = inputs.iter().map(MappedArtifact::id_map).collect::<Vec<_>>();
            reconcile::build_common_internal_id_map_preserving_unmapped_tokenizer(&maps)
        };
        let mut artifacts = Vec::with_capacity(inputs.len());
        for mut input in inputs.drain(..) {
            if !same_internal_id_maps(input.id_map(), &common) {
                let (artifact, local) = input.parts_mut();
                let mut weights = artifact.weight_refs_mut();
                reconcile::remap_weights_into_existing_common(&mut weights, local, &common);
                *local = common.clone();
            }
            artifacts.push(input.into_artifact());
        }
        MappedArtifact::new(artifacts, common)
    }

    pub fn split_vec(self) -> Vec<MappedArtifact<T>> {
        let (artifacts, id_map) = self.into_parts();
        artifacts
            .into_iter()
            .map(|artifact| MappedArtifact::new(artifact, id_map.clone()))
            .collect()
    }
}

impl InternedRangeCounts {
    pub fn total_ranges(self) -> usize {
        self.tsid_ranges + self.token_ranges
    }
}

pub fn count_interned_ranges_for_weights<'a>(
    weights: impl IntoIterator<Item = &'a Weight>,
) -> InternedRangeCounts {
    let weight_refs: Vec<&Weight> = weights.into_iter().collect();
    compaction::count_interned_ranges_for_weight_refs(&weight_refs)
}
