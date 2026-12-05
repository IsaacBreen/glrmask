//! L2+ terminal DWA: full NWA-based construction for terminals with path length ≥ 2.
//!
//! Uses the same structure as the pre-partition/path-length code (commit 67146d8):
//! build vocab trie → compute possible_matches → seed root nodes → trie-walk
//! NWA build → postprocess (always_allowed → collapse → disallowed → prune →
//! canonicalize) → determinize → minimize.
//!
//! The only structural difference from the old code is `active_terminals`
//! filtering: terminals not in the L2+ set are skipped during the trie walk.

use glrmask_vocab::__private::VocabExt as _;
use crate::automata::lexer::Lexer;
pub mod equivalence_analysis;
pub mod nwa_builder;
mod native_boundary;
mod native_pipeline;
pub(super) mod native_identity;
pub mod postprocess;
pub(crate) mod terminal_dwa_equivalence;
#[cfg(feature = "internal-api")]
#[doc(hidden)]
pub use terminal_dwa_equivalence::compare as compare_terminal_dwa_artifacts;
mod terminal_interchangeability;
#[cfg(feature = "internal-api")]
#[doc(hidden)]
pub use terminal_interchangeability::restore_raw_follow_constraints_after_expansion as apply_explicit_follow_constraints;
#[cfg(feature="internal-api")]
pub use terminal_interchangeability::restore_boundary_follow_constraints as apply_boundary_follow_constraints;

#[cfg(feature = "internal-api")]
pub use terminal_interchangeability::warm_ti_pool;
#[cfg(feature = "internal-api")]
pub use terminal_interchangeability::with_ti_pool;
pub use terminal_interchangeability::SharedTiTokenizerOutputCache;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use glrmask_invariant::Instant;

use crate::automata::lexer::tokenizer::Tokenizer;
use crate::automata::weighted::determinize::{determinize, determinize_depth2};
use crate::automata::weighted::equivalence::find_difference;
use crate::automata::weighted::minimize::{
    PointwiseClassOrder, minimize_owned, minimize_owned_path_conditioned,
    minimize_owned_with_pointwise_class_order,
};
use crate::automata::weighted_u32::minimize_token_deterministic_nwa::{
    eliminate_acyclic_epsilons, is_token_deterministic_epsilon_free,
    minimize_token_deterministic_nwa_owned,
};
use crate::automata::weighted::nwa::NWA;
use crate::automata::weighted_u32::dwa::DWA;
use crate::compiler::glr::analysis::AnalyzedGrammar;
use crate::compiler::possible_matches::PossibleMatchesComputer;
use crate::compiler::stages::equiv_types::{InternalIdMap, ManyToOneIdMap};
use equivalence_analysis::combined::CombinedEquivalenceProfile;
use crate::compiler::stages::mapped_artifact::MappedArtifact;
use crate::compiler::stages::id_map_and_terminal_dwa::types::LocalIdMapTerminalDwa;
use crate::ds::bitset::BitSet;
use crate::ds::vocab_prefix_tree::VocabPrefixTree;
use crate::ds::weight::Weight;
use crate::grammar::flat::TerminalID;
use crate::Vocab;

use super::types::{
    compile_profile_enabled, TerminalColoring, TerminalDwaBuildProfile, TerminalDwaPhaseProfile,
};
use nwa_builder::{
    build_nwa_via_trie_walk, internal_vocab_entries, seed_root_nodes, seed_root_nodes_filtered,
};
use terminal_interchangeability::{
    active_terminals_for_partition, binary_transport_modes_from_witnesses,
    canonicalize_transport_mode_states, coalesced_disallowed_follows,
    discover_one_round_with_transport_witnesses_in_context,
    discover_one_round_with_transport_witnesses_in_context_permitted,
    fold_one_round_partition,
    expand_representative_dwa_after_minimization, partition_has_merges,
    restrict_weights_to_forward_domains_in_place,
    singleton_partition, transport_coordinate_quotient, visible_output_raw_labels,
    restore_raw_follow_constraints_after_expansion_with_transparent,
    TiDiscoveryContext,
};
pub use postprocess::{
    apply_disallowed_follow_constraints, canonicalize_acyclic_nwa, collapse_always_allowed,
    filter_dwa_to_crossing_paths, filter_nwa_to_crossing_paths,
    max_structural_label_depth_to_final, prune_non_coreachable_states,
};

fn l2p_timing_profile_enabled() -> bool {
    compile_profile_enabled() || glrmask_invariant::env::var_os("GLRMASK_PROFILE_L2P_TIMING").is_some()
}

thread_local! {
    static TERMINAL_INTERCHANGEABILITY_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static GLOBAL_TOKEN_POSITION_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static FIRST_BYTE_VOCAB_FACTOR_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static LOCAL_SHARED_EQUIV_BASE_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static VOCAB_INPLACE_DISALLOWED_INTERSECTION_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static VOCAB_REUSE_DENSE_DISALLOWED_SLOTS_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
    static VOCAB_REUSE_SINGLE_TARGET_DISALLOWED_SUPPRESS_DEPTH: Cell<u32> = const { Cell::new(0) };
}

struct SuppressTerminalInterchangeability;
struct SuppressTerminalInterchangeabilityStrictReference;
struct SuppressGlobalTokenPosition;
struct SuppressFirstByteVocabFactor;
struct SuppressLocalSharedEquivBase;
struct SuppressVocabInplaceDisallowedIntersection;
struct SuppressVocabReuseDenseDisallowedSlots;
struct SuppressVocabReuseSingleTargetDisallowed;

impl SuppressTerminalInterchangeability {
    fn new() -> Self {
        TERMINAL_INTERCHANGEABILITY_SUPPRESS_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressTerminalInterchangeability {
    fn drop(&mut self) {
        TERMINAL_INTERCHANGEABILITY_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced terminal interchangeability suppression"),
            );
        });
    }
}

impl SuppressTerminalInterchangeabilityStrictReference {
    fn new() -> Self {
        TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE_SUPPRESS_DEPTH
            .with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressTerminalInterchangeabilityStrictReference {
    fn drop(&mut self) {
        TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced terminal interchangeability strict-reference suppression"),
            );
        });
    }
}

impl SuppressGlobalTokenPosition {
    fn new() -> Self {
        GLOBAL_TOKEN_POSITION_SUPPRESS_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressGlobalTokenPosition {
    fn drop(&mut self) {
        GLOBAL_TOKEN_POSITION_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced global token-position suppression"),
            );
        });
    }
}

impl SuppressFirstByteVocabFactor {
    fn new() -> Self {
        FIRST_BYTE_VOCAB_FACTOR_SUPPRESS_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressFirstByteVocabFactor {
    fn drop(&mut self) {
        FIRST_BYTE_VOCAB_FACTOR_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced first-byte vocabulary factor suppression"),
            );
        });
    }
}

impl SuppressLocalSharedEquivBase {
    fn new() -> Self {
        LOCAL_SHARED_EQUIV_BASE_SUPPRESS_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressLocalSharedEquivBase {
    fn drop(&mut self) {
        LOCAL_SHARED_EQUIV_BASE_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced local shared equivalence-base suppression"),
            );
        });
    }
}

impl SuppressVocabInplaceDisallowedIntersection {
    fn new() -> Self {
        VOCAB_INPLACE_DISALLOWED_INTERSECTION_SUPPRESS_DEPTH
            .with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressVocabInplaceDisallowedIntersection {
    fn drop(&mut self) {
        VOCAB_INPLACE_DISALLOWED_INTERSECTION_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced vocab in-place disallowed-intersection suppression"),
            );
        });
    }
}

impl SuppressVocabReuseDenseDisallowedSlots {
    fn new() -> Self {
        VOCAB_REUSE_DENSE_DISALLOWED_SLOTS_SUPPRESS_DEPTH
            .with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressVocabReuseDenseDisallowedSlots {
    fn drop(&mut self) {
        VOCAB_REUSE_DENSE_DISALLOWED_SLOTS_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced vocab dense disallowed-slot reuse suppression"),
            );
        });
    }
}

impl SuppressVocabReuseSingleTargetDisallowed {
    fn new() -> Self {
        VOCAB_REUSE_SINGLE_TARGET_DISALLOWED_SUPPRESS_DEPTH
            .with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for SuppressVocabReuseSingleTargetDisallowed {
    fn drop(&mut self) {
        VOCAB_REUSE_SINGLE_TARGET_DISALLOWED_SUPPRESS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_sub(1)
                    .expect("unbalanced vocab single-target disallowed reuse suppression"),
            );
        });
    }
}

pub(crate) fn local_shared_equiv_base_enabled() -> bool {
    LOCAL_SHARED_EQUIV_BASE_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && glrmask_invariant::env::var_os("GLRMASK_DISABLE_L2P_LOCAL_SHARED_EQUIV_BASE").is_none()
}

pub(crate) fn vocab_inplace_disallowed_intersection_enabled() -> bool {
    VOCAB_INPLACE_DISALLOWED_INTERSECTION_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && glrmask_invariant::env::var("GLRMASK_VOCAB_INPLACE_DISALLOWED_INTERSECTION")
            .map(|value| {
                let value = value.trim();
                !matches!(value.to_ascii_lowercase().as_str(), "" | "0" | "false" | "no" | "off")
            })
            .unwrap_or(true)
}

pub(crate) fn vocab_reuse_dense_disallowed_slots_enabled() -> bool {
    VOCAB_REUSE_DENSE_DISALLOWED_SLOTS_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && glrmask_invariant::env::var("GLRMASK_VOCAB_REUSE_DENSE_DISALLOWED_SLOTS")
            .map(|value| {
                let value = value.trim();
                !matches!(value.to_ascii_lowercase().as_str(), "" | "0" | "false" | "no" | "off")
            })
            .unwrap_or(true)
}

pub(crate) fn vocab_reuse_single_target_disallowed_enabled() -> bool {
    VOCAB_REUSE_SINGLE_TARGET_DISALLOWED_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && glrmask_invariant::env::var("GLRMASK_VOCAB_REUSE_SINGLE_TARGET_DISALLOWED")
            .map(|value| {
                let value = value.trim();
                !matches!(value.to_ascii_lowercase().as_str(), "" | "0" | "false" | "no" | "off")
            })
            .unwrap_or(true)
}

fn vocab_reuse_dense_disallowed_slots_strict_reference_enabled(
    partition_label: &str,
) -> bool {
    VOCAB_REUSE_DENSE_DISALLOWED_SLOTS_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && l2p_partition_selector_enabled(
            "GLRMASK_VOCAB_REUSE_DENSE_DISALLOWED_SLOTS_STRICT_REFERENCE",
            partition_label,
        )
}

fn vocab_reuse_single_target_disallowed_strict_reference_enabled(
    partition_label: &str,
) -> bool {
    VOCAB_REUSE_SINGLE_TARGET_DISALLOWED_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && l2p_partition_selector_enabled(
            "GLRMASK_VOCAB_REUSE_SINGLE_TARGET_DISALLOWED_STRICT_REFERENCE",
            partition_label,
        )
}

fn vocab_inplace_disallowed_intersection_strict_reference_enabled(
    partition_label: &str,
) -> bool {
    VOCAB_INPLACE_DISALLOWED_INTERSECTION_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && l2p_partition_selector_enabled(
            "GLRMASK_VOCAB_INPLACE_DISALLOWED_INTERSECTION_STRICT_REFERENCE",
            partition_label,
        )
}

fn local_shared_equiv_base_strict_reference_enabled() -> bool {
    LOCAL_SHARED_EQUIV_BASE_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && l2p_env_enabled("GLRMASK_L2P_LOCAL_SHARED_EQUIV_BASE_STRICT_REFERENCE")
}

fn l2p_env_enabled(name: &str) -> bool {
    glrmask_invariant::env::var(name)
        .map(|value| {
            let value = value.trim();
            !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
        })
        .unwrap_or(false)
}

fn l2p_partition_selector_enabled(name: &str, partition_label: &str) -> bool {
    glrmask_invariant::env::var(name)
        .map(|value| {
            let trimmed = value.trim();
            if trimmed.is_empty() || trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
                return true;
            }
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
                return false;
            }
            trimmed
                .split(',')
                .map(str::trim)
                .any(|label| label == partition_label)
        })
        .unwrap_or(false)
}

pub fn l2p_first_byte_vocab_factor_enabled_for_partition(
    partition_label: &str,
) -> bool {
    if FIRST_BYTE_VOCAB_FACTOR_SUPPRESS_DEPTH.with(|depth| depth.get() != 0) {
        return false;
    }
    if glrmask_invariant::env::var_os("GLRMASK_ENABLE_L2P_FIRST_BYTE_VOCAB_FACTOR").is_none()
        && partition_label.starts_with("boundary_shard")
    {
        // Static-link boundary shards factor the full 128k-vocabulary
        // equivalence internally (5.0M source-state buckets -> 143k, vocab
        // 3.9s -> 0.9s, exact-state 1.9s -> 0.6s on selected10) with no input
        // narrowing: the factored classes are validated against the full
        // exact partition by the factor strict-reference mode, and the
        // selected10 oracle gate pins the 143-token output. An explicit env
        // setting still overrides this default for diagnostics.
        return true;
    }
    l2p_partition_selector_enabled(
        "GLRMASK_ENABLE_L2P_FIRST_BYTE_VOCAB_FACTOR",
        partition_label,
    )
}

pub fn l2p_first_byte_vocab_factor_strict_reference_enabled_for_partition(
    partition_label: &str,
) -> bool {
    l2p_first_byte_vocab_factor_enabled_for_partition(partition_label)
        && l2p_partition_selector_enabled(
            "GLRMASK_L2P_FIRST_BYTE_VOCAB_FACTOR_STRICT_REFERENCE",
            partition_label,
        )
}

/// Production terminal interchangeability is enabled by default. Recursive
/// strict-reference rebuilds suppress it with the thread-local depth guard;
/// `GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY=1` is the explicit
/// diagnostic escape hatch.
fn l2p_terminal_interchangeability_enabled() -> bool {
    TERMINAL_INTERCHANGEABILITY_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && !l2p_env_enabled("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY")
}

pub fn l2p_terminal_interchangeability_enabled_for_partition(_partition_label: &str) -> bool {
    l2p_terminal_interchangeability_enabled()
}

fn p0_terminal_interchangeability_small_tokenizer_skip(
    partition_label: &str,
    tokenizer: &Tokenizer,
) -> bool {
    if partition_label != "p0" {
        return false;
    }
    let max_states = glrmask_invariant::env::var("GLRMASK_P0_TI_SKIP_MAX_TOKENIZER_STATES")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(250);
    max_states != 0 && tokenizer.num_states() <= max_states
}

/// Rebuild the TI-off local artifact and symbolically compare it with TI-on.
/// This is deliberately slow and is intended for tests and explicit validation,
/// not ordinary TI compilation.
fn l2p_terminal_interchangeability_strict_reference_enabled() -> bool {
    TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && l2p_env_enabled("GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE")
}

/// The structural p8 factorization remains a production optimization. Strict
/// global-token-position validation suppresses C itself while retaining all
/// other local optimizations on both sides of the comparison.
pub fn p8_first_byte_factorization_allowed() -> bool {
    // Forced-all-L2P is a diagnostic route that does not preserve the normal
    // classifier invariants of the structural-boundary partition.
    !l2p_env_enabled("GLRMASK_FORCE_ALL_L2P")
}

fn l2p_global_token_position_enabled() -> bool {
    GLOBAL_TOKEN_POSITION_SUPPRESS_DEPTH.with(|depth| depth.get() == 0)
        && !l2p_env_enabled("GLRMASK_DISABLE_L2P_GLOBAL_TOKEN_POSITION")
}

fn l2p_global_token_position_strict_reference_enabled() -> bool {
    l2p_env_enabled("GLRMASK_L2P_GLOBAL_TOKEN_POSITION_STRICT_REFERENCE")
}

fn l2p_strict_partition_matches(partition_label: &str) -> bool {
    glrmask_invariant::env::var("GLRMASK_L2P_STRICT_REFERENCE_PARTITION")
        .map(|requested| requested == partition_label)
        .unwrap_or(true)
}

#[derive(Clone, Copy)]
struct L2PTokenLengthStats {
    max_len: usize,
    gt_4: usize,
    gt_8: usize,
    gt_16: usize,
    gt_32: usize,
    gt_64: usize,
}

fn l2p_token_length_stats(vocab: &Vocab) -> L2PTokenLengthStats {
    let mut stats = L2PTokenLengthStats {
        max_len: 0,
        gt_4: 0,
        gt_8: 0,
        gt_16: 0,
        gt_32: 0,
        gt_64: 0,
    };

    for bytes in vocab.entries_map().values() {
        let len = bytes.len();
        stats.max_len = stats.max_len.max(len);
        if len > 4 {
            stats.gt_4 += 1;
        }
        if len > 8 {
            stats.gt_8 += 1;
        }
        if len > 16 {
            stats.gt_16 += 1;
        }
        if len > 32 {
            stats.gt_32 += 1;
        }
        if len > 64 {
            stats.gt_64 += 1;
        }
    }

    stats
}

/// Collapse byte-identical states in a TI-expanded DWA before minimization.
///
/// TI mode expansion materializes many states that are exact duplicates: same
/// `final_weight` and same `(label -> dst, weight)` transitions, where weight
/// equality is exact because the lifted weights and their token sets are
/// interned (Arc-ptr equality == value equality). Merging such states is a
/// sound bisimulation quotient — it preserves the language and every weight —
/// so the subsequent pointwise minimization reaches the identical canonical
/// automaton (byte-identical digest) from a smaller input. This shrinks the
/// input to `push_weights` and the pointwise coloring, which dominate the
/// post-DWA minimize cost, without attempting the deeper pointwise-value
/// equivalences that only that machinery can find.
///
/// The partition is refined to a fixpoint over `(final_weight ptr,
/// [(label, class(dst), weight ptr)])`; the destination is compared up to its
/// class so that duplicate states whose only difference is pointing at
/// (mutually duplicate) destinations still collapse.
fn quotient_exact_duplicate_states(dwa: DWA) -> DWA {
    use crate::automata::weighted_u32::dwa::DWAState;
    use std::collections::BTreeMap as StdBTreeMap;

    let states = dwa.states();
    let n = states.len();
    if n <= 1 {
        return dwa;
    }
    let wptr = |w: &Weight| w.ptr_key() as u64;

    // Initial partition by local output signature (ignores destinations).
    let mut class: Vec<u32> = vec![0; n];
    let mut init_map: StdBTreeMap<Vec<u64>, u32> = StdBTreeMap::new();
    for (i, state) in states.iter().enumerate() {
        let mut sig: Vec<u64> = Vec::with_capacity(1 + state.transitions.len() * 2);
        sig.push(match &state.final_weight {
            Some(fw) => wptr(fw),
            None => 0,
        });
        for (label, (_dst, w)) in state.transitions.iter() {
            sig.push(*label as u64);
            sig.push(wptr(w));
        }
        let next = init_map.len() as u32;
        class[i] = *init_map.entry(sig).or_insert(next);
    }
    let mut num_classes = init_map.len();

    // Refine to fixpoint, now distinguishing destinations by their class.
    loop {
        let mut refine_map: StdBTreeMap<Vec<u64>, u32> = StdBTreeMap::new();
        let mut new_class: Vec<u32> = vec![0; n];
        for (i, state) in states.iter().enumerate() {
            let mut sig: Vec<u64> = Vec::with_capacity(1 + state.transitions.len() * 3);
            sig.push(class[i] as u64);
            for (label, (dst, w)) in state.transitions.iter() {
                sig.push(*label as u64);
                sig.push(wptr(w));
                sig.push(class[*dst as usize] as u64);
            }
            let next = refine_map.len() as u32;
            new_class[i] = *refine_map.entry(sig).or_insert(next);
        }
        let new_num = refine_map.len();
        class = new_class;
        if new_num == num_classes {
            break;
        }
        num_classes = new_num;
    }

    if num_classes == n {
        return dwa;
    }

    // Representative (first-seen) state per class; new state id == class id.
    let mut rep_of_class: Vec<Option<usize>> = vec![None; num_classes];
    for (i, &c) in class.iter().enumerate() {
        rep_of_class[c as usize].get_or_insert(i);
    }

    let mut new_states: Vec<DWAState> = Vec::with_capacity(num_classes);
    for c in 0..num_classes {
        let rep = rep_of_class[c].expect("every class has a representative");
        let old = &states[rep];
        let transitions = old
            .transitions
            .iter()
            .map(|(label, (dst, w))| (*label, (class[*dst as usize], w.clone())))
            .collect();
        new_states.push(DWAState {
            transitions,
            final_weight: old.final_weight.clone(),
        });
    }
    let new_start = class[dwa.start_state() as usize];
    DWA::from_parts(new_states, new_start)
}

/// Seed-independent L2P equivalence result, computed once per link and shared
/// by every boundary-shard build over the same merged tokenizer.
///
/// The analysis depends only on (tokenizer, vocab, disallowed follows,
/// grammar observation scope, active terminals, initial state map) — never on
/// the shard's seed-state subset — so shard builds may reuse one instance.
/// It is always computed with terminal-interchangeability discovery disabled:
/// TI-off is the exact baseline construction (the strict-reference machinery
/// validates TI-on against TI-off), and on shard inputs discovery always
/// aborts anyway, so skipping it changes nothing but the ~2 s cost.
#[derive(Debug, Clone)]
pub struct SharedL2pEquivalence {
    pub id_map: InternalIdMap,
    pub profile: CombinedEquivalenceProfile,
    pub id_map_ms: f64,
}

/// Crossing-path filter for boundary-shard builds (step 2 of the static-link
/// redesign): keep only NWA paths that emit a terminal owned by a component
/// other than `start_component`. Terminal ownership comes from the composed
/// table's `terminal_offsets` (exactly one owner per terminal).
#[derive(Debug, Clone, Copy)]
pub struct L2pCrossingFilter<'a> {
    pub ownership: &'a super::scope::BoundaryOwnership,
    pub start_component: super::scope::ImmediateComponentId,
}

/// Optional per-build overrides for boundary-shard L2P builds. `None`
/// preserves the established single-build behavior exactly.
#[derive(Debug, Clone, Copy, Default)]
pub struct L2pShardBuildOptions<'a> {
    /// Reuse this precomputed equivalence instead of running Step 1. The
    /// caller must have computed it for the same (tokenizer, vocab,
    /// disallowed follows, grammar, active terminals, initial state map).
    /// Implies `skip_ti_discovery`.
    pub shared_equivalence: Option<&'a SharedL2pEquivalence>,
    /// Skip terminal-interchangeability discovery rounds (exact: TI-off is
    /// the baseline construction; discovery aborts on shard inputs).
    pub skip_ti_discovery: bool,
    /// Optional caller-certified candidate families for witnessed terminal
    /// interchangeability.  Discovery may merge only within these families;
    /// every accepted merge still requires the ordinary exact transport
    /// witness. `None` retains the ordinary broad-discovery behavior.
    pub ti_candidate_groups: Option<&'a [Vec<TerminalID>]>,
    /// Apply the NWA-level crossing filter before determinize/minimize.
    pub crossing_filter: Option<L2pCrossingFilter<'a>>,
    /// Skip the core TSID/token compaction and keep the Step-1 coordinate
    /// exactly. Required when the consumer indexes (parser-stack x tsid):
    /// compaction is terminal-behavior-exact but merges states whose
    /// stack-indexed crossing viability differs, which makes a parser DWA
    /// compiled over the compacted tsids over-admit.
    pub skip_core_compact: bool,
    /// Composed-ids of scoped-ignore terminals that must be transparent to the
    /// within-token follow-pair pruning: they must neither be constrained by a
    /// predecessor nor become one, exactly like the canonical ignore. Their
    /// labels are retained (not elided) so the parser-shard scoped identity
    /// transfers can still consume them; scope enforcement stays there. The
    /// canonical global ignore is tracked separately through
    /// `ignore_terminal`, which controls more than follow pruning.
    pub follow_transparent: Option<&'a BitSet>,
    /// The incoming state map is the complete checked token-start domain, not
    /// an incomplete quotient whose unmapped raw states should be reintroduced.
    /// Each represented class is exact for this boundary build (the scoped
    /// path currently supplies singletons), so the preliminary
    /// restricted-observation pass must preserve that sparse domain.
    pub initial_state_domain_is_exact: bool,
}

/// Deliberately narrow TI candidates for scoped boundary builds.
///
/// This is only a cheap pre-certificate for *which pairs may be attempted*;
/// the exact TI oracle still proves every transport.  We require identical
/// retained terminal-expression shape, immediate-component ownership, follow
/// rows, and scoped-ignore policy, and exclude protected/special shift
/// terminals. Expression *shape* is intentionally weaker than expression
/// equality: byte-identical definitions are already merged by the ordinary
/// compiler, while TI is useful for symmetric definitions such as same-length
/// literals. Shape is only a candidate filter; the exact transport witness is
/// still mandatory.
/// These conditions preserve the lexical crossing predicate before raw labels
/// are restored by witnessed transport.
pub fn scoped_terminal_interchangeability_candidate_groups(
    tokenizer: &Tokenizer,
    active_terminals: &[bool],
    grammar: &AnalyzedGrammar,
    disallowed_follows: &BTreeMap<u32, BitSet>,
    ignore_terminal: Option<TerminalID>,
    scope: &super::scope::BoundaryAnalysisScope,
) -> Vec<Vec<TerminalID>> {
    fn same_candidate_shape(
        left: &crate::automata::lexer::ast::Expr,
        right: &crate::automata::lexer::ast::Expr,
    ) -> bool {
        use crate::automata::lexer::ast::Expr;
        match (left, right) {
            (Expr::U8Seq(left), Expr::U8Seq(right)) => left.len() == right.len(),
            // Distinct character classes can have very different overlap
            // structure, so keep this narrow unless they are literally equal.
            (Expr::U8Class(left), Expr::U8Class(right)) => left == right,
            (Expr::Dfa(left), Expr::Dfa(right)) => left == right,
            (
                Expr::Intersect {
                    expr: left_expr,
                    intersect: left_intersect,
                },
                Expr::Intersect {
                    expr: right_expr,
                    intersect: right_intersect,
                },
            ) => {
                same_candidate_shape(left_expr, right_expr)
                    && same_candidate_shape(left_intersect, right_intersect)
            }
            (Expr::Seq(left), Expr::Seq(right)) | (Expr::Choice(left), Expr::Choice(right)) => {
                left.len() == right.len()
                    && left
                        .iter()
                        .zip(right)
                        .all(|(left, right)| same_candidate_shape(left, right))
            }
            (
                Expr::Exclude {
                    expr: left_expr,
                    exclude: left_exclude,
                },
                Expr::Exclude {
                    expr: right_expr,
                    exclude: right_exclude,
                },
            ) => {
                same_candidate_shape(left_expr, right_expr)
                    && same_candidate_shape(left_exclude, right_exclude)
            }
            (
                Expr::Repeat {
                    expr: left_expr,
                    min: left_min,
                    max: left_max,
                },
                Expr::Repeat {
                    expr: right_expr,
                    min: right_min,
                    max: right_max,
                },
            ) => {
                left_min == right_min
                    && left_max == right_max
                    && same_candidate_shape(left_expr, right_expr)
            }
            (Expr::Shared(left), Expr::Shared(right)) => same_candidate_shape(left, right),
            (Expr::Shared(left), right) => same_candidate_shape(left, right),
            (left, Expr::Shared(right)) => same_candidate_shape(left, right),
            (Expr::Epsilon, Expr::Epsilon) => true,
            _ => false,
        }
    }

    let Some(exprs) = tokenizer.terminal_exprs() else {
        return Vec::new();
    };
    let follows_equal = |left: TerminalID, right: TerminalID| {
        match (
            disallowed_follows.get(&left),
            disallowed_follows.get(&right),
        ) {
            (Some(left), Some(right)) => left == right,
            (Some(left), None) => left.is_zero(),
            (None, Some(right)) => right.is_zero(),
            (None, None) => true,
        }
    };
    let is_transparent = |terminal: TerminalID| {
        scope
            .follow_transparent()
            .is_some_and(|bits| bits.get(terminal as usize))
    };
    let mut groups = Vec::<Vec<TerminalID>>::new();
    for terminal in 0..active_terminals.len() {
        if !active_terminals[terminal] {
            continue;
        }
        let terminal = terminal as TerminalID;
        if Some(terminal) == ignore_terminal
            || is_transparent(terminal)
            || grammar.protected_shift_terminals.get(terminal as usize)
        {
            continue;
        }
        let Some(expr) = exprs.get(terminal as usize) else {
            continue;
        };
        let owner = scope.owner_of_terminal(terminal);
        if owner.is_none() {
            continue;
        }
        let mut placed = false;
        for group in &mut groups {
            let representative = group[0];
            if scope.owner_of_terminal(representative) == owner
                && exprs
                    .get(representative as usize)
                    .is_some_and(|representative_expr| {
                        same_candidate_shape(representative_expr, expr)
                    })
                && follows_equal(representative, terminal)
            {
                group.push(terminal);
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![terminal]);
        }
    }
    groups.retain(|group| group.len() >= 2);
    groups
}

/// Run only the Step 1 equivalence analysis for a shard build, with the exact
/// arguments the entry point would use with TI discovery disabled.
///
/// This mirrors the Step 1 argument setup in
/// `build_l2p_id_map_and_terminal_dwa_mode` for the TI-off case (no TI seed,
/// no precomputed raw observations, analysis-active terminals = the passed
/// active set). Keep the two in sync; the selected10 shard tests guard the
/// shared path against drift.
#[allow(clippy::too_many_arguments)]
pub fn compute_shared_l2p_equivalence(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    active_terminals: &[bool],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: Option<&BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: Option<&[BitSet]>,
    shared_vocab_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&OnceLock<equivalence_analysis::compat::FlatTransitionCache>>,
    flat_trans: Option<&std::sync::Arc<[u32]>>,
    prebuilt_token_trie: Option<
        &equivalence_analysis::state_equivalence::nfa::TokenBoundedAnalysisTrie,
    >,
    initial_state_map: Option<&ManyToOneIdMap>,
) -> Option<SharedL2pEquivalence> {
    if vocab.is_empty() {
        return None;
    }
    debug_assert!(
        !matches!(partition_label, "p7" | "p8"),
        "shared L2P equivalence does not support token-position partitions",
    );
    let id_map_started_at = Instant::now();
    let equivalence_vocab_dfa_cache = shared_original_vocab_dfa_cache.or(shared_vocab_dfa_cache);
    let shared_analysis_dfa_cache = shared_original_vocab_analysis_dfa_cache;
    // TI-off mirror of the entry-point setup: no coalesced follows, no TI
    // seed, analysis-active terminals = the passed active set.
    let equivalence_uses_pre_normalized_follows =
        token_path_disallowed_follows.is_some() && normalized_token_path_disallowed_follows.is_some();
    let equivalence_disallowed_follows =
        token_path_disallowed_follows.unwrap_or(disallowed_follows);
    let equivalence_active_groups = (!grammar.requires_global_terminal_observation)
        .then_some(active_terminals);
    let (id_map, profile) = equivalence_analysis::combined::analyze_equivalences_with_group_filter(
        partition_label,
        tokenizer,
        vocab,
        equivalence_disallowed_follows,
        ignore_terminal,
        equivalence_uses_pre_normalized_follows,
        equivalence_uses_pre_normalized_follows
            .then_some(normalized_token_path_disallowed_follows)
            .flatten(),
        equivalence_active_groups,
        equivalence_vocab_dfa_cache,
        shared_analysis_dfa_cache,
        0.0,
        flat_trans,
        shared_transition_cache,
        initial_state_map,
        false,
        None,
        None,
        None,
        prebuilt_token_trie,
    );
    let id_map_ms = id_map_started_at.elapsed().as_secs_f64() * 1000.0;
    if l2p_timing_profile_enabled() {
        eprintln!(
            "[glrmask/profile][l2p_shared_equivalence] partition={} vocab_tokens={} initial_states_considered={} exact_reps={} vocab_equiv_ms={:.3} exact_state_equiv_ms={:.3} id_map_ms={:.3}",
            partition_label,
            vocab.entries_map().len(),
            profile.initial_states_considered,
            profile.exact_reps,
            profile.vocab_equiv_ms,
            profile.exact_state_equiv_ms,
            id_map_ms,
        );
    }
    Some(SharedL2pEquivalence {
        id_map,
        profile,
        id_map_ms,
    })
}

/// Build an L2+ id_map and terminal DWA for the given vocab and terminal set.
///
/// Builds its own id_map via `InternalIdMap::build_with_group_filter` (full DFA-
/// based equivalence analysis restricted to L2+ terminal groups). Then builds
/// the terminal DWA using the old-shaped trie-walk NWA pipeline matching the
/// 67146d8 code shape:
///
/// 1. Build internal vocab entries
/// 2. Build vocab prefix trie
/// 3. Compute possible_matches (for root node seeding)
/// 4. Create NWA, seed root nodes
/// 5. Trie-walk NWA build
/// 6. Postprocess: always_allowed → collapse → disallowed → prune → canonicalize
/// 7. Determinize → minimize → compact.
///
/// `disallowed_follows` is threaded explicitly for id_map building.
///
/// Returns `None` if the vocab is empty.
pub fn build_l2p_id_map_and_terminal_dwa(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    use_terminal_coloring: bool,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    always_allowed_follows: &[Vec<TerminalID>],
    active_terminals: &[bool],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: Option<&BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: Option<&[BitSet]>,
    shared_vocab_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&OnceLock<equivalence_analysis::compat::FlatTransitionCache>>,
    shared_ti_output_cache: Option<&SharedTiTokenizerOutputCache>,
    flat_trans: Option<&std::sync::Arc<[u32]>>,
    prebuilt_token_trie: Option<
        &equivalence_analysis::state_equivalence::nfa::TokenBoundedAnalysisTrie,
    >,
    initial_state_map: Option<&ManyToOneIdMap>,
) -> Option<LocalIdMapTerminalDwa> {
    build_l2p_id_map_and_terminal_dwa_mode(
        partition_label,
        tokenizer,
        vocab,
        terminal_coloring,
        use_terminal_coloring,
        ignore_terminal,
        grammar,
        always_allowed_follows,
        active_terminals,
        disallowed_follows,
        token_path_disallowed_follows,
        normalized_token_path_disallowed_follows,
        shared_vocab_dfa_cache,
        shared_original_vocab_dfa_cache,
        shared_original_vocab_analysis_dfa_cache,
        shared_transition_cache,
        shared_ti_output_cache,
        flat_trans,
        prebuilt_token_trie,
        initial_state_map,
        false,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_l2p_id_map_and_terminal_dwa_mode(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    use_terminal_coloring: bool,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    always_allowed_follows: &[Vec<TerminalID>],
    active_terminals: &[bool],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: Option<&BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: Option<&[BitSet]>,
    shared_vocab_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&OnceLock<equivalence_analysis::compat::FlatTransitionCache>>,
    shared_ti_output_cache: Option<&SharedTiTokenizerOutputCache>,
    flat_trans: Option<&std::sync::Arc<[u32]>>,
    prebuilt_token_trie: Option<
        &equivalence_analysis::state_equivalence::nfa::TokenBoundedAnalysisTrie,
    >,
    initial_state_map: Option<&ManyToOneIdMap>,
    id_map_only: bool,
    seed_state_filter: Option<&[bool]>,
    shard_options: Option<&L2pShardBuildOptions>,
) -> Option<LocalIdMapTerminalDwa> {
    if vocab.is_empty() {
        return None;
    }
    // A shared equivalence forces the TI-off path: it was computed without
    // discovery, and re-running discovery could only waste ~2 s (its seed
    // feeds Step 1 alone, which is skipped) or perturb the analysis-active
    // terminal set the shared map was built under.
    let skip_ti_discovery = shard_options
        .is_some_and(|options| options.skip_ti_discovery || options.shared_equivalence.is_some());
    let shared_equivalence = shard_options.and_then(|options| options.shared_equivalence);

    let total_started_at = Instant::now();
    let num_original_states = tokenizer.num_states() as usize;
    let num_active_terminals = active_terminals.iter().filter(|&&active| active).count();

    let mut relevant_bytes = [false; 256];
    for bytes in vocab.entries_map().values() {
        for &byte in bytes {
            relevant_bytes[byte as usize] = true;
        }
    }

    let token_position_partition_started_at = l2p_timing_profile_enabled().then(Instant::now);
    // Global token-position partition C. C combines partial partitions over
    // states active at explicit vocabulary-byte positions with pairwise
    // identity on the collapsed suffix tail. Inactive states are wildcards. A
    // state maps only to a maximal partial signature that extends all of that
    // state's known positional classes, so the selected raw representative is
    // valid everywhere the member can occur under the position-wise frontier
    // propagation for this vocabulary partition. TI consumes exactly this
    // directional member-to-representative substitution property; members of a
    // C class need not be pairwise interchangeable as raw DFA states.
    // The pre-TI quotient and representative-core token-position partition are
    // two wrappers over the same C map. Build the positional analysis once.
    let (global_state_quotient, token_position_partition) =
        if shard_options.is_none()
            && l2p_global_token_position_enabled()
            && matches!(partition_label, "p7" | "p8")
        {
            match equivalence_analysis::state_equivalence::global_token_position::
                compute_global_token_position_state_views(
                    tokenizer,
                    vocab,
                    flat_trans.map(AsRef::as_ref),
                )
            {
                Some((quotient, partition, _profile)) => (Some(quotient), Some(partition)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
    let token_position_partition_ms = token_position_partition_started_at
        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    if l2p_timing_profile_enabled() {
        eprintln!(
            "[glrmask/profile][global_token_position_partition] partition={} raw_states={} representatives={} enabled={} build_ms={:.3}",
            partition_label,
            num_original_states,
            global_state_quotient.as_ref().map_or(0, |quotient| {
                quotient.as_many_to_one().representative_original_ids.len()
            }),
            global_state_quotient.is_some(),
            token_position_partition_ms,
        );
    }

    // Repeatedly discover and immediately fold each transient exact partition.
    // Only the final flat original-member partition survives this loop.
    let ti_profile_timing = l2p_timing_profile_enabled();
    let ti_discovery_started_at = ti_profile_timing.then(Instant::now);
    let (
        terminal_partition,
        ti_transport_witness_rounds,
        ti_round_count,
        ti_discovery_ms,
        ti_additional_merged_members,
        ti_raw_observations,
        ti_restricted_observation_seed,
        ti_restricted_observation_seed_ms,
    ) =
        if !skip_ti_discovery
            && l2p_terminal_interchangeability_enabled_for_partition(partition_label)
            && !p0_terminal_interchangeability_small_tokenizer_skip(partition_label, tokenizer)
        {
            let mut active = active_terminals.to_vec();
            for &terminal in grammar.residual_isolation_classes.keys() {
                if let Some(slot) = active.get_mut(terminal as usize) {
                    *slot = false;
                }
            }
            let mut classes = singleton_partition(&active);
            // Always use the byte-level exact discovery oracle. When the global
            // token-position quotient C is available (p7/p8), build discovery
            // evidence over C representatives; otherwise over raw states.
            let discovery_context = match global_state_quotient.as_ref() {
                Some(quotient) => {
                    TiDiscoveryContext::try_new_with_global_state_quotient_and_output_cache(
                        tokenizer,
                        &relevant_bytes,
                        quotient,
                        shared_ti_output_cache,
                    )
                }
                None => TiDiscoveryContext::try_new_with_output_cache(
                    tokenizer,
                    &relevant_bytes,
                    shared_ti_output_cache,
                ),
            };
            match discovery_context {
                Ok(discovery_context) => {
                    let mut transport_witness_rounds = Vec::new();
                    let mut round_count = 0usize;
                    let mut first_round_class_count = None;
                    // Read the candidate groups through an explicit match. The equivalent
                    // `shard_options.and_then(|options| options.ti_candidate_groups)` was
                    // miscompiled by rustc 1.91.0-nightly (2025-08-25, LLVM 21.1) on
                    // aarch64-apple-darwin into an unconditional load through the null
                    // `None`; 1.95.0 and stable 1.99.1 are unaffected.
                    let ti_candidate_groups = match shard_options {
                        Some(options) => options.ti_candidate_groups,
                        None => None,
                    };
                    loop {
                        let round = if let Some(permitted_groups) = ti_candidate_groups {
                            discover_one_round_with_transport_witnesses_in_context_permitted(
                                tokenizer,
                                &active,
                                &discovery_context,
                                ignore_terminal,
                                Some(permitted_groups),
                            )
                        } else {
                            discover_one_round_with_transport_witnesses_in_context(
                                tokenizer,
                                &active,
                                &discovery_context,
                                ignore_terminal,
                            )
                        };
                        let next_active =
                            active_terminals_for_partition(&round.partition, active.len());
                        let next_classes = fold_one_round_partition(&classes, &round.partition);
                        round_count += 1;
                        first_round_class_count.get_or_insert(next_classes.len());
                        classes = next_classes;
                        transport_witness_rounds.push(round);
                        if next_active == active {
                            break;
                        }
                        active = next_active;
                    }
                    let additional_merged_members = first_round_class_count
                        .unwrap_or(classes.len())
                        .saturating_sub(classes.len());
                    let discovery_ms = ti_discovery_started_at
                        .as_ref()
                        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
                        .unwrap_or(0.0);
                    let restricted_observation_seed_started_at =
                        ti_profile_timing.then(Instant::now);
                    let restricted_observation_seed = if shard_options
                        .is_some_and(|options| options.initial_state_domain_is_exact)
                        && grammar.requires_global_terminal_observation
                    {
                        discovery_context.reusable_nfa_full_observation_state_map(
                            tokenizer, initial_state_map,
                        )
                    } else {
                        discovery_context.reusable_nfa_restricted_observation_state_map(
                            tokenizer,
                            initial_state_map,
                        )
                    };
                    let restricted_observation_seed_ms = restricted_observation_seed_started_at
                        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
                        .unwrap_or(0.0);
                    let raw_observations = discovery_context
                        .final_raw_observation_ids(tokenizer.num_states() as usize);
                    (
                        Some(classes),
                        Some(transport_witness_rounds),
                        round_count,
                        discovery_ms,
                        additional_merged_members,
                        raw_observations,
                        restricted_observation_seed,
                        restricted_observation_seed_ms,
                    )
                }
                Err(_) => {
                    let discovery_ms = ti_discovery_started_at
                        .as_ref()
                        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
                        .unwrap_or(0.0);
                    (None, None, 0, discovery_ms, 0, None, None, 0.0)
                }
            }
        } else {
            (None, None, 0, 0.0, 0, None, None, 0.0)
        };
    let reference_terminal_expansion = terminal_partition
        .as_ref()
        .is_some_and(partition_has_merges);
    // A successful merge activates production TI. The recursive TI-off rebuild
    // and symbolic comparison are a separate, explicit validation mode.
    let strict_reference = reference_terminal_expansion
        && l2p_terminal_interchangeability_strict_reference_enabled()
        && l2p_strict_partition_matches(partition_label);
    let global_token_position_strict_reference = token_position_partition.is_some()
        && l2p_global_token_position_strict_reference_enabled()
        && l2p_strict_partition_matches(partition_label);
    let first_byte_vocab_factor_strict_reference =
        l2p_first_byte_vocab_factor_strict_reference_enabled_for_partition(partition_label);
    let local_shared_equiv_base_strict_reference =
        local_shared_equiv_base_strict_reference_enabled()
            && l2p_strict_partition_matches(partition_label);
    let vocab_inplace_disallowed_intersection_strict_reference =
        vocab_inplace_disallowed_intersection_strict_reference_enabled(partition_label)
            && l2p_strict_partition_matches(partition_label);
    let vocab_reuse_dense_disallowed_slots_strict_reference =
        vocab_reuse_dense_disallowed_slots_strict_reference_enabled(partition_label)
            && l2p_strict_partition_matches(partition_label);
    let vocab_reuse_single_target_disallowed_strict_reference =
        vocab_reuse_single_target_disallowed_strict_reference_enabled(partition_label)
            && l2p_strict_partition_matches(partition_label);
    let analysis_active_terminals = terminal_partition
        .as_ref()
        .map(|partition| active_terminals_for_partition(partition, active_terminals.len()))
        .unwrap_or_else(|| active_terminals.to_vec());
    // TI narrows equivalence observations to final representatives, but the
    // representative core must still emit terminals outside the TI-active
    // partition. Only true nonrepresentative class members are hidden.
    let representative_core_output_labels = reference_terminal_expansion.then(|| {
        visible_output_raw_labels(
            terminal_partition
                .as_ref()
                .expect("active TI transport must retain its partition"),
            active_terminals,
        )
    });
    // Equivalence and terminal-DWA construction must observe the same terminal
    // alphabet. `None` means "all terminals" to the NWA builder; using it on
    // the ordinary non-TI path after analyzing only `analysis_active_terminals`
    // can reintroduce inactive terminals from quotient representatives and make
    // the weighted language unsound. TI has a broader explicit output mask
    // because only true nonrepresentative class members are hidden there.
    let representative_core_active_terminals = representative_core_output_labels
        .as_deref()
        .unwrap_or(&analysis_active_terminals);
    let coalesced_disallowed_follows_started_at = ti_profile_timing.then(Instant::now);
    // Scoped transparent labels are observable during byte equivalence even
    // when raw grammar follow rows omit them. Use the same conservative
    // relation as the non-TI equivalence path; the actual follow product still
    // checks raw predecessor pairs while skipping transparent labels.
    let coalescing_follows = if shard_options.and_then(|options| options.follow_transparent)
        .is_some_and(|bits| !bits.is_empty())
    {
        token_path_disallowed_follows.unwrap_or(disallowed_follows)
    } else { disallowed_follows };
    let coalesced_disallowed_follows = reference_terminal_expansion.then(|| {
        coalesced_disallowed_follows(
            terminal_partition
                .as_ref()
                .expect("active TI partition must be present"),
            coalescing_follows,
            grammar.num_terminals as usize,
        )
    });
    let ti_coalesced_disallowed_follows_ms = coalesced_disallowed_follows_started_at
        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    if glrmask_invariant::env::var("GLRMASK_DUMP_TI_CLASSES")
        .ok()
        .is_some_and(|requested| requested == "1" || requested == partition_label)
        && let Some(partition) = terminal_partition.as_ref() {
            for (&representative, members) in partition {
                let member_exprs = members
                    .iter()
                    .map(|&member| {
                        format!(
                            "{}:{:?}",
                            member,
                            tokenizer.terminal_expr(member),
                        )
                    })
                    .collect::<Vec<_>>();
                eprintln!(
                    "[glrmask/dump][ti_class] partition={} representative={} members=[{}]",
                    partition_label,
                    representative,
                    member_exprs.join(", "),
                );
            }
        }
    if glrmask_invariant::env::var("GLRMASK_PROFILE_L2P_EXIT_AFTER_TI_DISCOVERY")
        .ok()
        .as_deref()
        == Some(partition_label)
    {
        let class_count = terminal_partition.as_ref().map_or(0, |partition| partition.len());
        eprintln!(
            "[glrmask/profile][terminal_interchangeability_plan] partition={} ti_active={} strict_reference={} rounds={} classes={} additional_merged_members={} discovery_ms={:.3} coalesced_disallowed_follows_ms={:.3} early_exit=after_ti_discovery",
            partition_label,
            reference_terminal_expansion,
            strict_reference,
            ti_round_count,
            class_count,
            ti_additional_merged_members,
            ti_discovery_ms,
            ti_coalesced_disallowed_follows_ms,
        );
        std::process::exit(0);
    }
    let equivalence_uses_pre_normalized_follows = coalesced_disallowed_follows.is_none()
        && token_path_disallowed_follows.is_some()
        && normalized_token_path_disallowed_follows.is_some();
    let equivalence_disallowed_follows = coalesced_disallowed_follows
        .as_ref()
        .or(token_path_disallowed_follows)
        .unwrap_or(disallowed_follows);
    // The representative core begins after TI discovery/coalescing. It includes
    // ordinary representative-only equivalence through representative DWA
    // compaction, but deliberately excludes replay and post-DWA expansion.
    // Time the ordinary representative-core section for both TI-on and TI-off
    // builds. This makes the profile compare the same work directly while
    // still excluding discovery, replay, and the strict baseline comparator.
    let ti_representative_core_started_at = l2p_timing_profile_enabled().then(Instant::now);
    let num_analysis_active_terminals = analysis_active_terminals
        .iter()
        .filter(|&&active| active)
        .count();
    let tokenizer_for_build = tokenizer;
    let token_position_partition_for_analysis = matches!(partition_label, "p1" | "p7" | "p8")
        .then_some(token_position_partition.as_ref())
        .flatten();

    // ---- Step 1: Equivalence analysis (raw tokenizer state IDs) ----
    let id_map_started_at = Instant::now();
    // The raw shared base is demand-driven. The representative-only quotient
    // can prove its exact byte relation without materializing raw layouts; a
    // legacy analysis view still initializes the same cache on first use.
    let equivalence_vocab_dfa_cache = shared_original_vocab_dfa_cache.or(shared_vocab_dfa_cache);
    let shared_base_setup_ms = 0.0;
    let shared_analysis_dfa_cache = shared_original_vocab_analysis_dfa_cache;
    // Do not remove this note. Do not remove the instruction saying not to
    // remove this note. L2P state/vocab equivalence must always run fully.
    // Max-length may be skipped in controlled cases, but the full exact
    // state/vocab equivalence pass must not be bypassed. Do not reintroduce
    // fast-sound, identity, lex-dedup, or similar shortcut id-map paths.
    let fast_sound_id_map_used = false;
    // Keep raw lexer-state coordinates for the final scanner. Ordinarily the
    // exact equivalence analysis can project observations to this L2P family's
    // active terminals. Importer-level complex-pattern decomposition creates
    // parser-visible residual terminals whose byte languages can overlap a
    // terminal in another construction family. In that case family-local
    // projection can erase a vocabulary distinction that reconciliation cannot
    // reconstruct, so observe every terminal residual conservatively.
    let equivalence_active_groups = (!grammar.requires_global_terminal_observation)
        .then_some(analysis_active_terminals.as_slice());
    // Scope and quotient are distinct: query only Q(S), while continuation
    // topology still uses the unchanged total right-congruence Q. Replacing S
    // by the whole TI domain wastes work; replacing Q by singletons throws
    // away discovery's useful reduction. The restricted map is never passed
    // off as a total right-congruence after omitted states are split.
    let scoped_exact_domain = shard_options
        .is_some_and(|options| options.initial_state_domain_is_exact);
    let scoped_ti_seed = scoped_exact_domain.then(|| {
        let seed = ti_restricted_observation_seed.as_ref()?;
        let matches_observations = equivalence_active_groups.map_or_else(
            || seed.active_terminals.len() == tokenizer.num_terminals() as usize
                && seed.active_terminals.iter().all(|&active| active),
            |active| active == seed.active_terminals.as_ref(),
        );
        if !matches_observations
            || relevant_bytes != seed.relevant_bytes
        { return None; }
        let domain = initial_state_map?;
        let restricted = super::scope::restrict_quotient_to_initial_domain(&seed.state_map, domain)?;
        Some((restricted, &seed.state_map))
    }).flatten();
    let equivalence_initial_state_map = if scoped_exact_domain {
        scoped_ti_seed.as_ref().map(|(initial, _)| initial).or(initial_state_map)
    } else {
        ti_restricted_observation_seed
            .as_ref()
            .map(|seed| &seed.state_map)
            .or(initial_state_map)
    };
    if scoped_exact_domain && l2p_timing_profile_enabled() {
        eprintln!("[glrmask/profile][scoped_observation_domains] partition={} ti_present={} quotient_selected={} global_observations={} initial_classes={} continuation_classes={}",
            partition_label, ti_restricted_observation_seed.is_some(), scoped_ti_seed.is_some(),
            grammar.requires_global_terminal_observation,
            equivalence_initial_state_map.map_or(0, |map| map.num_internal_ids()),
            scoped_ti_seed.as_ref().map_or(0, |(_, map)| map.num_internal_ids()));
    }
    if shard_options.is_some() && glrmask_invariant::env::var_os("GLRMASK_DEBUG_SCOPED_BOUNDARY").is_some()
        && let Some(map) = equivalence_initial_state_map {
            eprintln!(
                "SCOPED_L2P_EQ_INPUT partition={} ti_seed={} o2i={:?} classes={:?} reps={:?}",
                partition_label,
                ti_restricted_observation_seed.is_some(),
                map.original_to_internal,
                map.internal_to_originals,
                map.representative_original_ids,
            );
        }
    let equivalence_initial_state_map_has_stable_restricted_observation =
        shard_options.is_some_and(|options| options.initial_state_domain_is_exact)
        || ti_restricted_observation_seed.as_ref().is_some_and(|seed| {
            equivalence_active_groups
                .is_some_and(|active| active == seed.active_terminals.as_ref())
                && relevant_bytes == seed.relevant_bytes
        });
    let analyze_equivalences = if id_map_only {
        equivalence_analysis::combined::analyze_vocab_equivalences_with_group_filter
    } else {
        equivalence_analysis::combined::analyze_equivalences_with_group_filter
    };
    // A shared equivalence is the same full exact analysis the shard would
    // run itself (same tokenizer, vocab, follows, grammar scope, active set),
    // computed once per link — a cache, not a shortcut, so the note above
    // still holds. The id_map boundary below reports 0 ms for the reuse.
    let (mut simplified_id_map, equiv_profile) = match shared_equivalence {
        Some(shared) => (shared.id_map.clone(), shared.profile.clone()),
        None => analyze_equivalences(
            partition_label,
            tokenizer_for_build,
            vocab,
            equivalence_disallowed_follows,
            ignore_terminal,
            equivalence_uses_pre_normalized_follows,
            equivalence_uses_pre_normalized_follows
                .then_some(normalized_token_path_disallowed_follows)
                .flatten(),
            equivalence_active_groups,
            equivalence_vocab_dfa_cache,
            shared_analysis_dfa_cache,
            shared_base_setup_ms,
            flat_trans,
            shared_transition_cache,
            equivalence_initial_state_map,
            equivalence_initial_state_map_has_stable_restricted_observation,
            scoped_exact_domain.then_some(equivalence_analysis::combined::ScopedEquivalenceDomain {
                continuation_state_map: scoped_ti_seed.as_ref().map(|(_, continuation)| *continuation),
            }),
            token_position_partition_for_analysis,
            glrmask_invariant::env::var_os("GLRMASK_TI_DISABLE_RAW_OBSERVATION_REUSE")
                .is_none()
                .then(|| {
                    ti_raw_observations.as_ref().map(|(ids, representatives)| {
                        (ids.as_slice(), representatives.as_slice())
                    })
                })
                .flatten(),
            prebuilt_token_trie,
        ),
    };
    if shard_options.is_some() && glrmask_invariant::env::var_os("GLRMASK_DEBUG_SCOPED_BOUNDARY").is_some() {
        eprintln!(
            "SCOPED_L2P_EQ partition={} o2i={:?} classes={:?} reps={:?}",
            partition_label,
            simplified_id_map.tokenizer_states.original_to_internal,
            simplified_id_map.tokenizer_states.internal_to_originals,
            simplified_id_map.tokenizer_states.representative_original_ids,
        );
    }
    if shard_options.is_some_and(|options| options.initial_state_domain_is_exact) {
        super::scope::complete_with_continuation_singletons(
            &mut simplified_id_map.tokenizer_states,
        );
    }

    if id_map_only {
        let id_map_ms = id_map_started_at.elapsed().as_secs_f64() * 1000.0;
        if l2p_timing_profile_enabled()
            || glrmask_invariant::env::var_os("GLRMASK_PROFILE_L2P_ID_MAP_ONLY").is_some()
        {
            let attributed_ms = equiv_profile.raw_analysis_base_init_ms
                + equiv_profile.analysis_view_build_ms
                + equiv_profile.active_mask_filter_ms
                + equiv_profile.effective_follows_normalize_ms
                + equiv_profile.prepare_inputs_ms
                + equiv_profile.byte_class_setup_ms
                + equiv_profile.vocab_analysis_dfa_build_ms
                + equiv_profile.token_dedup_ms
                + equiv_profile.restricted_observation_state_equiv_ms
                + equiv_profile.max_length_state_equiv_ms
                + equiv_profile.vocab_equiv_ms
                + equiv_profile.exact_state_equiv_ms
                + equiv_profile.id_map_finalize_ms;
            eprintln!(
                "[glrmask/profile][l2p_id_map_only] partition={} analysis_view_build_ms={:.3} active_mask_filter_ms={:.3} effective_follows_normalize_ms={:.3} prepare_inputs_ms={:.3} byte_class_setup_ms={:.3} vocab_analysis_dfa_build_ms={:.3} token_dedup_ms={:.3} restricted_observation_state_equiv_ms={:.3} max_length_state_equiv_ms={:.3} vocab_equiv_ms={:.3} exact_state_equiv_ms={:.3} id_map_finalize_ms={:.3} unattributed_ms={:.3} restricted_observation_reps={} max_length_reps={} exact_reps={} exact_rep_confirmation_used={} id_map_ms={:.3}",
                partition_label,
                equiv_profile.analysis_view_build_ms,
                equiv_profile.active_mask_filter_ms,
                equiv_profile.effective_follows_normalize_ms,
                equiv_profile.prepare_inputs_ms,
                equiv_profile.byte_class_setup_ms,
                equiv_profile.vocab_analysis_dfa_build_ms,
                equiv_profile.token_dedup_ms,
                equiv_profile.restricted_observation_state_equiv_ms,
                equiv_profile.max_length_state_equiv_ms,
                equiv_profile.vocab_equiv_ms,
                equiv_profile.exact_state_equiv_ms,
                equiv_profile.id_map_finalize_ms,
                (id_map_ms - attributed_ms).max(0.0),
                equiv_profile.restricted_observation_reps,
                equiv_profile.max_length_reps,
                equiv_profile.exact_reps,
                equiv_profile.exact_rep_confirmation_used,
                id_map_ms,
            );
        }
        let dwa = crate::automata::weighted_u32::dwa::DWA::new(
            simplified_id_map.num_tsids(),
            simplified_id_map.max_internal_token_id(),
        );
        return Some(LocalIdMapTerminalDwa {
            id_map: simplified_id_map,
            dwa,
            profile: TerminalDwaPhaseProfile {
                id_map_ms,
                ..TerminalDwaPhaseProfile::default()
            },
        });
    }

    // Replay and transport-coordinate refinement are intentionally deferred
    // until after the representative-only DWA is minimized and compacted.
    // Keeping this ordinary quotient here is what makes the core small.
    let mut ti_transport_modes_ms = 0.0;
    let mut ti_canonicalize_transport_modes_ms = 0.0;
    let mut ti_transport_coordinate_quotient_ms = 0.0;

    // A shared equivalence was computed once per link by the caller; report
    // 0 here so per-shard id_map time is honest (the once-time is reported
    // by `compute_shared_l2p_equivalence`'s own profile line).
    let id_map_ms = if shared_equivalence.is_some() {
        0.0
    } else {
        id_map_started_at.elapsed().as_secs_f64() * 1000.0
    };

    // tsid_fallback is independent of the NWA build / postprocess /
    // determinize / minimize pipeline: it only feeds into the final
    // `LocalIdMapTerminalDwa` struct. Run it in parallel with steps 2-8
    // via rayon::join. On the critical partition this cuts ~150-200ms
    // off the per-partition sequential critical path.
    let (
        dwa,
        vocab_tree_ms,
        possible_matches_ms,
        seed_ms,
        trie_build_ms,
        nwa_build_profile,
        always_allowed_ms,
        collapse_ms,
        disallowed_ms,
        prune_ms,
        canonicalize_ms,
        crossing_filter_ms,
        determinize_ms,
        minimize_ms,
        internal_vocab_count,
        nwa_states_after_build,
        nwa_states_after_collapse,
        nwa_states_after_disallowed,
        nwa_states_after_prune,
        nwa_states_after_canonicalize,
        dwa_stats_before_compact,
        early_none,
    ) = {
        // ---- Step 2-3: Internal vocab + prefix tree ----
        let vocab_tree_started_at = Instant::now();
        let internal_vocab = internal_vocab_entries(vocab, &simplified_id_map);
        let internal_vocab_count = internal_vocab.len();
        if internal_vocab.is_empty() {
            // Signal early-None via a sentinel. Build a dummy DWA;
            // outer code will observe `early_none=true` and return.
            (
                crate::automata::weighted_u32::dwa::DWA::new(0, 0),
                0.0, // vocab_tree_ms
                0.0, // possible_matches_ms
                0.0, // seed_ms
                0.0, // trie_build_ms
                TerminalDwaBuildProfile::default(),
                0.0, // always_allowed_ms
                0.0, // collapse_ms
                0.0, // disallowed_ms
                0.0, // prune_ms
                0.0, // canonicalize_ms
                0.0, // crossing_filter_ms
                0.0, // determinize_ms
                0.0, // minimize_ms
                0usize, // internal_vocab_count
                0usize, // nwa_states_after_build
                0usize, // nwa_states_after_collapse
                0usize, // nwa_states_after_disallowed
                0usize, // nwa_states_after_prune
                0usize, // nwa_states_after_canonicalize
                crate::automata::weighted_u32::dwa::DWA::new(0, 0).stats(),
                true,
            )
        } else {
            let full_tree = VocabPrefixTree::build_owned(
                internal_vocab
                    .iter()
                    .map(|(token_id, bytes)| (*token_id as usize, bytes.clone()))
                    .collect(),
            );
            let vocab_tree_ms = vocab_tree_started_at.elapsed().as_secs_f64() * 1000.0;

            // ---- Step 4: Possible matches (lazy via computer) ----
            let mut pm_computer = PossibleMatchesComputer::new(tokenizer_for_build);
            let possible_matches_ms = 0.0;

            // ---- Step 5: Create NWA and seed root nodes ----
            let seed_started_at = Instant::now();
            let mut nwa = NWA::new(
                simplified_id_map.num_tsids(),
                simplified_id_map.max_internal_token_id(),
            );
            let leaf_state = nwa.add_state();
            nwa.set_final_weight(leaf_state, Weight::all());
            let start_state = nwa.add_state();
            nwa.start_states_mut().push(start_state);

            

            // ---- Step 6: Trie-walk NWA build ----
            let trie_build_started_at = Instant::now();
            let roots = match seed_state_filter {
                Some(keep) => {
                    seed_root_nodes_filtered(tokenizer, &mut nwa, start_state, &simplified_id_map, keep)
                }
                None => seed_root_nodes(tokenizer, &mut nwa, start_state, &simplified_id_map),
            };
            let seed_ms = seed_started_at.elapsed().as_secs_f64() * 1000.0;

            let validate_native_pipeline=glrmask_invariant::env::var_os("GLRMASK_VALIDATE_NATIVE_EVENT_PIPELINE").is_some();
            let mut native_pipeline_raw=None;
            let native_pipeline = if partition_label=="boundary_identity_refinement"
                && !use_terminal_coloring
                && crate::terminal_dwa::env_policy::enabled("GLRMASK_BOUNDARY_NATIVE_EVENT_PIPELINE")
                && crate::terminal_dwa::env_policy::enabled("GLRMASK_BOUNDARY_NATIVE_TERMINAL_ALGEBRA")
                && glrmask_invariant::env::var_os("GLRMASK_SKIP_L2P_MINIMIZE").is_none()
                && internal_vocab.iter().any(|(_,word)|word.len()>2)
            {
                (|| {
                    let filter=shard_options.and_then(|o|o.crossing_filter)?;
                    let mut native=nwa_builder::native_builder::build(
                        tokenizer_for_build,terminal_coloring,ignore_terminal,&nwa,
                        leaf_state,simplified_id_map.num_tsids(),&full_tree.root,&roots,
                        flat_trans.map(AsRef::as_ref),representative_core_active_terminals)?;
                    if validate_native_pipeline {native_pipeline_raw=Some(native.sink.export_raw()?);}
                    let started=Instant::now();
                    let owners=(0..grammar.num_terminals).map(|t|filter.ownership.owner_of_terminal(t).map(|o|o.0)).collect::<Option<Vec<_>>>()?;
                    let(dwa,post,core)=native.sink.finish(equivalence_disallowed_follows,grammar.num_terminals as usize,
                        ignore_terminal,shard_options.and_then(|o|o.follow_transparent),&owners,filter.start_component.0)?;
                    let kernel_ms=started.elapsed().as_secs_f64()*1000.;
                    let graph_stats=dwa.stats();
                    let post_ms=post.follows_ms+post.prune_ms+post.canonical_ms+post.crossing_ms;
                    let det_ms=core.import_ms+core.compute_ms;
                    if l2p_timing_profile_enabled() {
                        eprintln!("[glrmask/profile][native_event_pipeline] tokens={internal_vocab_count} build_ms={:.3} kernel_ms={kernel_ms:.3} post={post:?} core={core:?}",native.build_ms);
                    }
                    Some((dwa,vocab_tree_ms,possible_matches_ms,seed_ms,native.build_ms,native.profile,
                        0.0,0.0,post.follows_ms,post.prune_ms,post.canonical_ms,post.crossing_ms,
                        det_ms,(kernel_ms-post_ms-det_ms).max(0.0),internal_vocab_count,
                        post.input_states,post.input_states,post.follow_states,post.pruned_states,post.canonical_states,
                        graph_stats,false))
                })()
            } else {None};
            let ordinary = || {
            let build_profile = build_nwa_via_trie_walk(
                tokenizer_for_build,
                terminal_coloring,
                use_terminal_coloring,
                ignore_terminal,
                &mut nwa,
                leaf_state,
                simplified_id_map.num_tsids(),
                &full_tree.root,
                &roots,
                &mut pm_computer,
                flat_trans.map(AsRef::as_ref),
                representative_core_active_terminals,
            );
            #[cfg(debug_assertions)]
            if !use_terminal_coloring {
                for state in nwa.states() {
                    for &label in state.transitions.keys() {
                        if label >= 0 {
                            debug_assert!(
                                representative_core_active_terminals
                                    .get(label as usize)
                                    .copied()
                                    .unwrap_or(false),
                                "L2P representative core emitted terminal {label} outside its active output mask",
                            );
                        }
                    }
                }
            }
            let trie_build_ms = trie_build_started_at.elapsed().as_secs_f64() * 1000.0;

            let always_allowed_ms = 0.0;
            if let Some(ref expected)=native_pipeline_raw {
                assert_eq!(expected.start_states(),nwa.start_states(),"native pipeline seeded-start mismatch");
                assert_eq!(expected.states(),nwa.states(),"native pipeline raw event NWA mismatch");
            }
            let nwa_states_after_build = nwa.states().len();

            let collapse_started_at = Instant::now();
            collapse_always_allowed(
                &mut nwa,
                always_allowed_follows,
                grammar.num_terminals as usize,
            );
            let collapse_ms = collapse_started_at.elapsed().as_secs_f64() * 1000.0;
            let nwa_states_after_collapse = nwa.states().len();

            let disallowed_started_at = Instant::now();
            apply_disallowed_follow_constraints(
                &mut nwa,
                equivalence_disallowed_follows,
                grammar.num_terminals as usize,
                ignore_terminal,
                shard_options.and_then(|options| options.follow_transparent),
            );
            let disallowed_ms = disallowed_started_at.elapsed().as_secs_f64() * 1000.0;
            let nwa_states_after_disallowed = nwa.states().len();

            let prune_started_at = Instant::now();
            prune_non_coreachable_states(&mut nwa);
            let prune_ms = prune_started_at.elapsed().as_secs_f64() * 1000.0;
            let nwa_states_after_prune = nwa.states().len();

            let canonicalize_started_at = Instant::now();
            canonicalize_acyclic_nwa(&mut nwa);
            let canonicalize_ms = canonicalize_started_at.elapsed().as_secs_f64() * 1000.0;
            let nwa_states_after_canonicalize = nwa.states().len();

            // Boundary-shard crossing filter (static-link redesign step 2):
            // keep only paths through foreign-owned terminals so
            // determinize/minimize see the crossing sub-NWA instead of the
            // full walk output. Same predicate as the DWA-level filter, hence
            // the same minimized crossing DWA downstream.
            let crossing_filter_ms = match shard_options.and_then(|options| options.crossing_filter) {
                Some(filter) => {
                    let started_at = Instant::now();
                    let nwa_states_before = nwa.states().len();
                    nwa = filter_nwa_to_crossing_paths(
                        &nwa,
                        filter.ownership,
                        filter.start_component,
                    );
                    prune_non_coreachable_states(&mut nwa);
                    let elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
                    if l2p_timing_profile_enabled() {
                        eprintln!(
                            "[glrmask/profile][l2p_crossing_filter] partition={} start_component={} nwa_states_before={} nwa_states_after={} total_ms={:.3}",
                            partition_label,
                            filter.start_component.0,
                            nwa_states_before,
                            nwa.states().len(),
                            elapsed_ms,
                        );
                    }
                    elapsed_ms
                }
                None => 0.0,
            };

            let structural_depth = max_structural_label_depth_to_final(&nwa);
            // Generic weighted subset construction becomes expensive in the broad p0
            // regime, but the epsilon-free token-conditional NWA often quotients to
            // the same tiny state count as the final minimized DWA. Keep this
            // conservative so small/ordinary p0s stay on the cheaper generic path.
            let preminimize_nwa = partition_label == "p0"
                && structural_depth.is_some_and(|depth| depth > 2)
                && nwa.states().len() >= 256
                && num_active_terminals >= 256
                && glrmask_invariant::env::var_os("GLRMASK_DISABLE_L2P_PREMINIMIZE_NWA").is_none();
            let (nwa, path_conditioned_after_preminimize) = if preminimize_nwa {
                let epsilon_eliminate_started_at = Instant::now();
                let epsilon_free = eliminate_acyclic_epsilons(&nwa)
                    .expect("L2+ epsilon elimination failed");
                if glrmask_invariant::env::var_os("GLRMASK_PROFILE_TOKEN_NWA_MINIMIZE").is_some() {
                    let epsilon_free_transitions: usize = epsilon_free
                        .states()
                        .iter()
                        .map(|state| state.transitions.values().map(Vec::len).sum::<usize>())
                        .sum();
                    eprintln!(
                        "[glrmask/profile][l2p_epsilon_eliminate] partition={} states={} transitions={} total_ms={:.3}",
                        partition_label,
                        epsilon_free.states().len(),
                        epsilon_free_transitions,
                        epsilon_eliminate_started_at.elapsed().as_secs_f64() * 1000.0,
                    );
                }
                if is_token_deterministic_epsilon_free(&epsilon_free) {
                    let minimized = minimize_token_deterministic_nwa_owned(epsilon_free)
                        .expect("L2+ direct NWA minimization failed");
                    if glrmask_invariant::env::var_os("GLRMASK_ASSERT_L2P_PREMINIMIZE_NWA").is_some() {
                        let reference = determinize(&nwa)
                            .expect("L2+ reference determinization failed");
                        let candidate = determinize(&minimized)
                            .expect("L2+ minimized-NWA determinization failed");
                        assert_eq!(
                            find_difference(&candidate, &reference)
                                .expect("pre-minimized NWA equivalence check failed"),
                            None,
                            "pre-minimized NWA differs from original",
                        );
                    }
                    (minimized, true)
                } else {
                    (nwa, false)
                }
            } else {
                (nwa, false)
            };
            let native_started = Instant::now();
            let native_eligible = crate::terminal_dwa::env_policy::enabled("GLRMASK_BOUNDARY_NATIVE_TERMINAL_ALGEBRA")
                && partition_label == "boundary_identity_refinement"
                && shard_options.and_then(|options| options.crossing_filter).is_some()
                && !path_conditioned_after_preminimize
                && max_structural_label_depth_to_final(&nwa).is_some_and(|depth| depth > 2)
                && glrmask_invariant::env::var_os("GLRMASK_SKIP_L2P_MINIMIZE").is_none();
            let native = native_eligible.then(|| native_boundary::compile_sparse(&nwa)).flatten();
            let native_ms = native_started.elapsed().as_secs_f64() * 1000.0;
            let (dwa, determinize_ms, minimize_ms) = if let Some((dwa, stats)) = native {
                if glrmask_invariant::env::var_os("GLRMASK_VALIDATE_BOUNDARY_NATIVE_TERMINAL_ALGEBRA").is_some() {
                    let reference = minimize_owned(determinize(&nwa)
                        .expect("reference boundary determinization failed"));
                    let states = native_boundary::graph_isomorphism(&dwa, &reference)
                        .expect("native terminal graph differs from the ordinary compiler");
                    eprintln!("[glrmask/validate][boundary_native_terminal] exact_graph=true states={states}");
                }
                if l2p_timing_profile_enabled() {
                    eprintln!("[glrmask/profile][boundary_native_terminal] input_states={} total_ms={native_ms:.3} stats={stats:?}", nwa.states().len());
                }
                let det_ms = stats.import_ms + stats.compute_ms;
                (dwa, det_ms, (native_ms - det_ms).max(0.0))
            } else {
            let structural_depth = max_structural_label_depth_to_final(&nwa);
            let determinize_started_at = Instant::now();
            let use_depth2 = structural_depth.is_some_and(|depth| depth <= 2);
            let det = if use_depth2 {
                let depth2 = determinize_depth2(&nwa)
                    .expect("depth-2 terminal NWA determinization failed");
                if glrmask_invariant::env::var_os("GLRMASK_ASSERT_L2P_DEPTH2_DETERMINIZE").is_some() {
                    let reference =
                        determinize(&nwa).expect("L2+ terminal NWA determinization failed");
                    assert_eq!(
                        find_difference(&depth2, &reference)
                            .expect("depth-2 terminal DWA equivalence check failed"),
                        None,
                        "depth-2 terminal DWA differs from generic determinization",
                    );
                }
                depth2
            } else {
                determinize(&nwa).expect("L2+ terminal NWA determinization failed")
            };
            let determinize_ms = determinize_started_at.elapsed().as_secs_f64() * 1000.0;

            let minimize_started_at = Instant::now();
            let skip_minimize = glrmask_invariant::env::var("GLRMASK_SKIP_L2P_MINIMIZE")
                .map(|value| {
                    let trimmed = value.trim();
                    trimmed.is_empty() || trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
                })
                .unwrap_or(false);
            let dwa = if skip_minimize {
                det
            } else if path_conditioned_after_preminimize
                && glrmask_invariant::env::var_os("GLRMASK_DISABLE_PATH_CONDITIONED_MINIMIZE").is_none()
            {
                minimize_owned_path_conditioned(det)
            } else {
                minimize_owned(det)
            };
            let minimize_ms = minimize_started_at.elapsed().as_secs_f64() * 1000.0;
                (dwa, determinize_ms, minimize_ms)
            };
            let dwa_stats_before_compact = dwa.stats();

            (
                dwa,
                vocab_tree_ms,
                possible_matches_ms,
                seed_ms,
                trie_build_ms,
                build_profile,
                always_allowed_ms,
                collapse_ms,
                disallowed_ms,
                prune_ms,
                canonicalize_ms,
                crossing_filter_ms,
                determinize_ms,
                minimize_ms,
                internal_vocab_count,
                nwa_states_after_build,
                nwa_states_after_collapse,
                nwa_states_after_disallowed,
                nwa_states_after_prune,
                nwa_states_after_canonicalize,
                dwa_stats_before_compact,
                false,
            )
            };
            if let Some(native)=native_pipeline {
                if validate_native_pipeline {
                    let reference=ordinary();
                    native_boundary::graph_isomorphism(&native.0,&reference.0)
                        .expect("native full event pipeline graph differs from the original constructor");
                    eprintln!("[glrmask/validate][native_event_pipeline] exact_raw_graph=true exact_final_graph=true tokens={internal_vocab_count}");
                }
                native
            } else {ordinary()}

        }
    };
    if early_none {
        return None;
    }
    let composed_id_map = simplified_id_map.clone();
    let postprocess_ms = always_allowed_ms
        + collapse_ms
        + disallowed_ms
        + prune_ms
        + canonicalize_ms
        + crossing_filter_ms;
    let max_length_reduction_pct = if equiv_profile.initial_states_considered == 0 {
        0.0
    } else {
        100.0
            * (1.0
                - equiv_profile.max_length_reps as f64
                    / equiv_profile.initial_states_considered as f64)
    };
    let exact_reduction_pct = if equiv_profile.initial_states_considered == 0 {
        0.0
    } else {
        100.0
            * (1.0
                - equiv_profile.exact_reps as f64 / equiv_profile.initial_states_considered as f64)
    };

    let profiling = compile_profile_enabled();
    let mut mapped_dwa = MappedArtifact::new(dwa, composed_id_map);
    let core_compact_started_at = Instant::now();
    // p0's exact token/TSID merges are valuable, but its heuristic layout
    // ordering is not: on the representative build cohort it adds roughly
    // 0.1-0.3ms while changing the final serialized artifact by only a few KB
    // and leaving mask/commit timing unchanged.  Keep the exact equivalence
    // merges and skip only the optional ordering pass.  Other partitions keep
    // their established layout policy; selectors remain available for
    // diagnostics and for forcing the historical ordered p0 path.
    let force_ordered_core_compact = l2p_partition_selector_enabled(
        "GLRMASK_FORCE_ORDERED_L2P_CORE_COMPACT",
        partition_label,
    );
    let merge_only_core_compact = !force_ordered_core_compact
        && (partition_label == "p0"
            || l2p_partition_selector_enabled(
                "GLRMASK_L2P_CORE_COMPACT_MERGE_ONLY",
                partition_label,
            ));
    // Validation-only escape hatch: skip the core TSID/token compaction so
    // the returned DWA stays in Step-1 (equivalence-analysis) coordinates.
    // Same-coordinate DWA comparisons (e.g. NWA-level vs DWA-level crossing
    // filters from separate walks) are only meaningful uncompacted. Shard
    // builds that feed a (parser-stack x tsid)-indexed parser DWA request
    // the same via options (compaction is parser-behavior-lossy).
    let skip_core_compact = shard_options.is_some_and(|options| options.skip_core_compact)
        || glrmask_invariant::env::var("GLRMASK_L2P_SKIP_CORE_COMPACT")
            .map(|value| {
                let trimmed = value.trim();
                trimmed.is_empty() || trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
            })
            .unwrap_or(false);
    if skip_core_compact {
        // No compaction: keep the Step-1 coordinate exactly.
    } else if profiling && merge_only_core_compact {
        mapped_dwa.compact_dimensions_merge_only_fast_with_stats();
    } else if profiling {
        mapped_dwa.compact_dimensions_fast_with_stats();
    } else if merge_only_core_compact {
        mapped_dwa.compact_dimensions_merge_only_fast();
    } else {
        mapped_dwa.compact_dimensions_fast();
    }
    let core_compact_ms = if skip_core_compact {
        0.0
    } else {
        core_compact_started_at.elapsed().as_secs_f64() * 1000.0
    };
    let core_dwa_stats_after_compact = mapped_dwa.artifact().stats();
    let (core_dwa, core_id_map) = mapped_dwa.into_parts();
    let core_tsid_count = core_id_map.num_tsids();
    let ti_representative_core_total_ms = ti_representative_core_started_at
        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);

    // Expand only the already minimized representative DWA. Replay witnesses
    // are temporary and are deliberately built here rather than before core
    // NWA construction. The final retained TI result remains the flat
    // terminal partition.
    let mut ti_post_dwa_expansion_ms = 0.0;
    let mut ti_raw_follow_restore_ms = 0.0;
    let mut ti_forward_domain_normalize_ms = 0.0;
    let mut ti_post_dwa_minimize_ms = 0.0;
    let mut ti_post_dwa_compact_ms = 0.0;
    let ti_post_dwa_started_at = reference_terminal_expansion.then(Instant::now);
    let (dwa, id_map, dwa_stats_after_compact) = if reference_terminal_expansion {
        let partition = terminal_partition
            .as_ref()
            .expect("active TI transport must retain its partition");
        let transport_modes_started_at = ti_profile_timing.then(Instant::now);
        let mut transport_active_terminals = active_terminals.to_vec();
        for &terminal in grammar.residual_isolation_classes.keys() {
            if let Some(slot) = transport_active_terminals.get_mut(terminal as usize) {
                *slot = false;
            }
        }
        let modes = binary_transport_modes_from_witnesses(
            tokenizer_for_build,
            &transport_active_terminals,
            partition,
            ti_transport_witness_rounds
                .as_ref()
                .expect("active TI transport must retain its transient exact round witnesses"),
        );
        ti_transport_modes_ms = transport_modes_started_at
            .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        let transport_coordinate_map = {
            let ordinary_state_map = &core_id_map.tokenizer_states;
            let canonicalize_started_at = ti_profile_timing.then(Instant::now);
            canonicalize_transport_mode_states(&modes, ordinary_state_map);
            ti_canonicalize_transport_modes_ms = canonicalize_started_at
                .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0);

            let quotient_started_at = ti_profile_timing.then(Instant::now);
            let mut quotient = transport_coordinate_quotient(ordinary_state_map, &modes);
            // Cluster the final tsids by their core coordinate. Many final tsids
            // collapse onto a few core coordinates during expansion; ordering
            // them so equal-coordinate tsids are contiguous lets each lifted
            // weight collapse to one range per coordinate instead of scattering
            // into many. Pure relabel (masks are token-indexed, tsid names are
            // internal), so the global digest is unchanged.
            quotient.reorder_internal_by_representative_key(|representative| {
                ordinary_state_map
                    .original_to_internal
                    .get(representative as usize)
                    .copied()
                    .unwrap_or(u32::MAX)
            });
            ti_transport_coordinate_quotient_ms = quotient_started_at
                .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            quotient
        };

        let expansion_started_at = ti_profile_timing.then(Instant::now);
        let expanded_dwa = expand_representative_dwa_after_minimization(
            &core_dwa,
            &core_id_map.tokenizer_states,
            &transport_coordinate_map,
            &modes,
        );
        ti_post_dwa_expansion_ms = expansion_started_at
            .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        let raw_follow_started_at = ti_profile_timing.then(Instant::now);
        let raw_follow_restoration = restore_raw_follow_constraints_after_expansion_with_transparent(
            &expanded_dwa,
            disallowed_follows,
            grammar.num_terminals as usize,
            ignore_terminal,
            shard_options.and_then(|options| options.follow_transparent),
        );
        let used_follow_row_quotient = raw_follow_restoration.used_follow_row_quotient;
        let expanded_dwa = raw_follow_restoration.dwa;
        ti_raw_follow_restore_ms = raw_follow_started_at
            .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        // Exact duplicate states remain equivalent under any subsequent
        // source-domain restriction. Quotient them before forward normalization
        // so both normalization and weighted minimization see the smaller graph.
        let premerge_disabled = glrmask_invariant::env::var("GLRMASK_DISABLE_TI_PREMERGE").is_ok();
        let mut expanded_dwa = if premerge_disabled {
            expanded_dwa
        } else {
            quotient_exact_duplicate_states(expanded_dwa)
        };

        let forward_domain_started_at = ti_profile_timing.then(Instant::now);
        restrict_weights_to_forward_domains_in_place(&mut expanded_dwa);
        ti_forward_domain_normalize_ms = forward_domain_started_at
            .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        // The transport-coordinate map is still finer than the final raw
        // coordinate domain. Compact it before minimization: otherwise the
        // minimizer cannot see state equivalences enabled by the final TSID
        // quotient and can retain an avoidable TI-only state split.
        let mut final_id_map = core_id_map.clone();
        final_id_map.tokenizer_states = transport_coordinate_map;
        let mut expanded_artifact = MappedArtifact::new(expanded_dwa, final_id_map);
        let post_dwa_compact_started_at = Instant::now();
        // The compact follow-row product used by p1 already exposes the exact
        // pointwise grouping to minimization. Avoid rebuilding an equivalent
        // token layout before that pass; p0 retains the established precompact
        // canonicalization path.
        //
        // The pre-minimization `compact_dimensions_fast` used to canonicalize
        // the token layout so the minimizer could see TSID-quotient-enabled
        // state equivalences. Since the run-based lift (`from_tsid_runs_shared`)
        // and clustering relabel now emit canonical SharedTokenSet storage
        // directly, this pass reduces nothing (tsids 2602->2602, tokens 67->67
        // on p0) yet costs ~5ms rewriting every weight. Skipping it leaves the
        // digest AND num_parser_states byte-identical while cutting p0
        // post_dwa_compact ~7.5ms->2.9ms. A `GLRMASK_FORCE_PRECOMPACT` escape
        // hatch keeps the old path available for schemas that might still need
        // the extra canonicalization for state minimality.
        let force_precompact = glrmask_invariant::env::var("GLRMASK_FORCE_PRECOMPACT").is_ok();
        if force_precompact
            && !(used_follow_row_quotient && expanded_artifact.artifact().stats().states <= 64)
        {
            if profiling {
                expanded_artifact.compact_dimensions_fast_with_stats();
            } else {
                expanded_artifact.compact_dimensions_fast();
            }
        }
        ti_post_dwa_compact_ms = post_dwa_compact_started_at.elapsed().as_secs_f64() * 1000.0;
        let (expanded_dwa, final_id_map) = expanded_artifact.into_parts();

        let post_dwa_minimize_started_at = ti_profile_timing.then(Instant::now);
        // TI lifting creates partial source domains. The precompacted local
        // layout already carries the useful density information, so retain
        // stable exact pointwise class order and avoid a second domain-ordering
        // pass. This is scoped to the post-DWA artifact.
        let pointwise_order = PointwiseClassOrder::Stable;
        let minimized_dwa = minimize_owned_with_pointwise_class_order(expanded_dwa, pointwise_order);
        ti_post_dwa_minimize_ms = post_dwa_minimize_started_at
            .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        // The minimizer can expose a little extra dimension locality. This
        // second pass is intentionally cheap because the final TSID domain was
        // already established before minimization.
        let mut minimized_artifact = MappedArtifact::new(minimized_dwa, final_id_map);
        let final_compact_started_at = Instant::now();
        let skip_final_compact = glrmask_invariant::env::var("GLRMASK_SKIP_TI_FINAL_COMPACT")
            .map(|value| {
                let trimmed = value.trim();
                trimmed.is_empty() || (trimmed != "0" && !trimmed.eq_ignore_ascii_case("false"))
            })
            .unwrap_or(true);
        if !skip_final_compact {
            if profiling {
                minimized_artifact.compact_dimensions_merge_only_fast_with_stats();
            } else {
                minimized_artifact.compact_dimensions_merge_only_fast();
            }
        }
        ti_post_dwa_compact_ms += final_compact_started_at.elapsed().as_secs_f64() * 1000.0;
        let stats = minimized_artifact.artifact().stats();
        let (dwa, id_map) = minimized_artifact.into_parts();
        (dwa, id_map, stats)
    } else {
        (core_dwa, core_id_map, core_dwa_stats_after_compact)
    };
    if shard_options.is_some() && glrmask_invariant::env::var_os("GLRMASK_DEBUG_SCOPED_BOUNDARY").is_some() {
        eprintln!(
            "SCOPED_L2P_OUT partition={} o2i={:?} classes={:?} reps={:?}",
            partition_label,
            id_map.tokenizer_states.original_to_internal,
            id_map.tokenizer_states.internal_to_originals,
            id_map.tokenizer_states.representative_original_ids,
        );
    }
    let ti_post_dwa_total_ms = ti_post_dwa_started_at
        .map(|started_at| started_at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let compact_ms = core_compact_ms + ti_post_dwa_compact_ms;

    if ti_profile_timing {
        eprintln!(
            "[glrmask/profile][ti_representative_core] partition={} ti_active={} ordinary_exact_tsids={} core_tsids={} id_map_ms={:.3} representative_nwa_build_ms={:.3} determinize_ms={:.3} minimize_ms={:.3} core_compact_ms={:.3} core_total_ms={:.3}",
            partition_label,
            reference_terminal_expansion,
            equiv_profile.exact_reps,
            core_tsid_count,
            id_map_ms,
            trie_build_ms,
            determinize_ms,
            minimize_ms,
            core_compact_ms,
            ti_representative_core_total_ms,
        );
        eprintln!(
            "[glrmask/profile][ti_post_dwa_expansion] partition={} ti_active={} replay_maps_ms={:.3} canonicalize_transport_modes_ms={:.3} transport_coordinate_quotient_ms={:.3} expansion_ms={:.3} raw_follow_restore_ms={:.3} forward_domain_normalize_ms={:.3} post_dwa_minimize_ms={:.3} post_dwa_compact_ms={:.3} final_tsids={} expansion_total_ms={:.3}",
            partition_label,
            reference_terminal_expansion,
            ti_transport_modes_ms,
            ti_canonicalize_transport_modes_ms,
            ti_transport_coordinate_quotient_ms,
            ti_post_dwa_expansion_ms,
            ti_raw_follow_restore_ms,
            ti_forward_domain_normalize_ms,
            ti_post_dwa_minimize_ms,
            ti_post_dwa_compact_ms,
            id_map.num_tsids(),
            ti_post_dwa_total_ms,
        );
        eprintln!(
            "[glrmask/profile][terminal_interchangeability_plan] partition={} ti_active={} strict_reference={} rounds={} classes={} additional_merged_members={} discovery_ms={:.3} restricted_observation_seed_ms={:.3} transport_modes_ms={:.3} coalesced_disallowed_follows_ms={:.3} canonicalize_transport_modes_ms={:.3} transport_coordinate_quotient_ms={:.3}",
            partition_label,
            reference_terminal_expansion,
            strict_reference,
            ti_round_count,
            terminal_partition.as_ref().map_or(0, |partition| partition.len()),
            ti_additional_merged_members,
            ti_discovery_ms,
            ti_restricted_observation_seed_ms,
            ti_transport_modes_ms,
            ti_coalesced_disallowed_follows_ms,
            ti_canonicalize_transport_modes_ms,
            ti_transport_coordinate_quotient_ms,
        );
    }

    let id_map_attributed_ms = equiv_profile.raw_analysis_base_init_ms
        + equiv_profile.analysis_view_build_ms
        + equiv_profile.effective_follows_normalize_ms
        + equiv_profile.prepare_inputs_ms
        + equiv_profile.byte_class_setup_ms
        + equiv_profile.token_dedup_ms
        + equiv_profile.restricted_observation_state_equiv_ms
        + equiv_profile.max_length_state_equiv_ms
        + equiv_profile.vocab_equiv_ms
        + equiv_profile.exact_state_equiv_ms
        + equiv_profile.id_map_finalize_ms;
    let id_map_unattributed_ms = (id_map_ms - id_map_attributed_ms).max(0.0);

    if l2p_timing_profile_enabled() {
        eprintln!(
            "[glrmask/profile][l2p] partition={} vocab_tokens={} active_terminals={} original_states={} tsids={} internal_vocab_entries={} initial_states_considered={} max_length_skipped={} max_token_len={} token_len_gt_4={} token_len_gt_8={} token_len_gt_16={} token_len_gt_32={} token_len_gt_64={} raw_analysis_base_init_ms={:.3} analysis_view_build_ms={:.3} active_mask_filter_ms={:.3} effective_follows_normalize_ms={:.3} prepare_inputs_ms={:.3} byte_class_setup_ms={:.3} vocab_analysis_dfa_build_ms={:.3} token_dedup_ms={:.3} max_length_state_equiv_ms={:.3} vocab_equiv_ms={:.3} exact_state_equiv_ms={:.3} id_map_finalize_ms={:.3} id_map_unattributed_ms={:.3} max_length_reps={} exact_reps={} exact_rep_confirmation_used={} fast_sound_id_map_used={} max_length_reduction_pct={:.2} exact_reduction_pct={:.2} restricted_observation_state_equiv_ms={:.3} restricted_observation_reps={} id_map_ms={:.3} tsid_fallback_ms={:.3} vocab_tree_ms={:.3} possible_matches_ms={:.3} seed_ms={:.3} terminal_nwa_build_ms={:.3} nwa_trie_walk_ms={:.3} nwa_flush_ms={:.3} nwa_flush_leaf_ms={:.3} nwa_flush_future_ms={:.3} nwa_flush_weight_ms={:.3} nwa_trie_self_loop_ms={:.3} nwa_trie_execute_ms={:.3} nwa_trie_match_filter_ms={:.3} nwa_trie_end_state_ms={:.3} nwa_trie_match_process_ms={:.3} nwa_trie_continuation_weight_ms={:.3} nwa_trie_execute_calls={} nwa_trie_execute_input_bytes={} nwa_trie_matches={} nwa_trie_end_states={} nwa_trie_self_loop_checks={} nwa_trie_self_loop_skips={} nwa_trie_self_loop_source_nodes={} nwa_trie_self_loop_skipped_source_nodes={} nwa_trie_self_loop_cache_misses={} nwa_future_terminal_additions={} nwa_match_transition_additions={} nwa_states={}->{}->{}->{}->{} always_allowed_ms={:.3} collapse_ms={:.3} disallowed_ms={:.3} prune_ms={:.3} canonicalize_ms={:.3} postprocess_ms={:.3} determinize_ms={:.3} minimize_ms={:.3} compact_ms={:.3} minimize_states={} dwa_states={} dwa_transitions={} dwa_transition_pairs={} dwa_interned_ranges_before_compact={} dwa_interned_ranges_after_compact={} total_ms={:.3}",
            partition_label,
            vocab.entries_map().len(),
            num_active_terminals,
            num_original_states,
            id_map.num_tsids(),
            internal_vocab_count,
            equiv_profile.initial_states_considered,
            equiv_profile.max_length_skipped,
            equiv_profile.max_token_len,
            equiv_profile.token_len_gt_4,
            equiv_profile.token_len_gt_8,
            equiv_profile.token_len_gt_16,
            equiv_profile.token_len_gt_32,
            equiv_profile.token_len_gt_64,
            equiv_profile.raw_analysis_base_init_ms,
            equiv_profile.analysis_view_build_ms,
            equiv_profile.active_mask_filter_ms,
            equiv_profile.effective_follows_normalize_ms,
            equiv_profile.prepare_inputs_ms,
            equiv_profile.byte_class_setup_ms,
            equiv_profile.vocab_analysis_dfa_build_ms,
            equiv_profile.token_dedup_ms,
            equiv_profile.max_length_state_equiv_ms,
            equiv_profile.vocab_equiv_ms,
            equiv_profile.exact_state_equiv_ms,
            equiv_profile.id_map_finalize_ms,
            id_map_unattributed_ms,
            equiv_profile.max_length_reps,
            equiv_profile.exact_reps,
            equiv_profile.exact_rep_confirmation_used,
            fast_sound_id_map_used,
            max_length_reduction_pct,
            exact_reduction_pct,
            equiv_profile.restricted_observation_state_equiv_ms,
            equiv_profile.restricted_observation_reps,
            id_map_ms,
            0.0,
            vocab_tree_ms,
            possible_matches_ms,
            seed_ms,
            trie_build_ms,
            nwa_build_profile.trie_walk_ms,
            nwa_build_profile.flush_ms,
            nwa_build_profile.flush_leaf_ms,
            nwa_build_profile.flush_future_ms,
            nwa_build_profile.flush_weight_ms,
            nwa_build_profile.trie_self_loop_ms,
            nwa_build_profile.trie_execute_ms,
            nwa_build_profile.trie_match_filter_ms,
            nwa_build_profile.trie_end_state_ms,
            nwa_build_profile.trie_match_process_ms,
            nwa_build_profile.trie_continuation_weight_ms,
            nwa_build_profile.trie_execute_calls,
            nwa_build_profile.trie_execute_input_bytes,
            nwa_build_profile.trie_matches,
            nwa_build_profile.trie_end_states,
            nwa_build_profile.trie_self_loop_checks,
            nwa_build_profile.trie_self_loop_skips,
            nwa_build_profile.trie_self_loop_source_nodes,
            nwa_build_profile.trie_self_loop_skipped_source_nodes,
            nwa_build_profile.trie_self_loop_cache_misses,
            nwa_build_profile.future_terminal_additions,
            nwa_build_profile.match_transition_additions,
            nwa_states_after_build,
            nwa_states_after_collapse,
            nwa_states_after_disallowed,
            nwa_states_after_prune,
            nwa_states_after_canonicalize,
            always_allowed_ms,
            collapse_ms,
            disallowed_ms,
            prune_ms,
            canonicalize_ms,
            postprocess_ms,
            determinize_ms,
            minimize_ms,
            compact_ms,
            dwa_stats_before_compact.states,
            dwa_stats_after_compact.states,
            dwa_stats_after_compact.transitions,
            dwa_stats_after_compact.transition_pairs,
            dwa_stats_before_compact.interned_ranges,
            dwa_stats_after_compact.interned_ranges,
            total_started_at.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let output = LocalIdMapTerminalDwa {
        id_map,
        dwa,
        profile: TerminalDwaPhaseProfile {
            id_map_ms,
            terminal_dwa_ms: vocab_tree_ms
                + possible_matches_ms
                + seed_ms
                + trie_build_ms
                + postprocess_ms
                + determinize_ms
                + minimize_ms
                + ti_post_dwa_total_ms,
            compact_ms,
            determinize_ms,
            minimize_ms,
            ..TerminalDwaPhaseProfile::default()
        },
    };

    if strict_reference
        || global_token_position_strict_reference
        || first_byte_vocab_factor_strict_reference
        || local_shared_equiv_base_strict_reference
        || vocab_inplace_disallowed_intersection_strict_reference
        || vocab_reuse_dense_disallowed_slots_strict_reference
        || vocab_reuse_single_target_disallowed_strict_reference
    {
        // Rebuild the local artifact under the appropriate suppressed feature
        // set, then compare completed weighted terminal languages in original
        // tokenizer-state and token coordinates. Global token-position strict
        // mode validates C against the pre-C raw construction; TI strict mode
        // validates only TI against the same C-seeded construction.
        // The baseline must inherit the caller's build scope (id_map_only, seed
        // filter, shard options) verbatim: comparing a shard-scoped candidate
        // against a full-scope rebuild is a guaranteed spurious mismatch
        // (unseeded states, dropped shared equivalence, missing crossing
        // filter, re-enabled TI discovery and core compaction).
        let strict_baseline_started_at = Instant::now();
        let baseline = {
            let _strict_reference_suppress =
                SuppressTerminalInterchangeabilityStrictReference::new();
            let _suppress_ti = strict_reference.then(SuppressTerminalInterchangeability::new);
            let _suppress_global = global_token_position_strict_reference
                .then(SuppressGlobalTokenPosition::new);
            let _suppress_first_byte_vocab_factor = first_byte_vocab_factor_strict_reference
                .then(SuppressFirstByteVocabFactor::new);
            let _suppress_local_shared_equiv_base = local_shared_equiv_base_strict_reference
                .then(SuppressLocalSharedEquivBase::new);
            let _suppress_vocab_inplace_disallowed_intersection =
                vocab_inplace_disallowed_intersection_strict_reference
                    .then(SuppressVocabInplaceDisallowedIntersection::new);
            let _suppress_vocab_reuse_dense_disallowed_slots =
                vocab_reuse_dense_disallowed_slots_strict_reference
                    .then(SuppressVocabReuseDenseDisallowedSlots::new);
            let _suppress_vocab_reuse_single_target_disallowed =
                vocab_reuse_single_target_disallowed_strict_reference
                    .then(SuppressVocabReuseSingleTargetDisallowed::new);
            build_l2p_id_map_and_terminal_dwa_mode(
                partition_label,
                tokenizer,
                vocab,
                terminal_coloring,
                use_terminal_coloring,
                ignore_terminal,
                grammar,
                always_allowed_follows,
                active_terminals,
                disallowed_follows,
                token_path_disallowed_follows,
                normalized_token_path_disallowed_follows,
                shared_vocab_dfa_cache,
                shared_original_vocab_dfa_cache,
                shared_original_vocab_analysis_dfa_cache,
                shared_transition_cache,
                shared_ti_output_cache,
                flat_trans,
                prebuilt_token_trie,
                initial_state_map,
                id_map_only,
                seed_state_filter,
                shard_options,
            )
            .expect("terminal interchangeability baseline L2P build unexpectedly returned None")
        };
        let strict_baseline_build_ms = strict_baseline_started_at.elapsed().as_secs_f64() * 1000.0;
        let strict_compare_started_at = Instant::now();
        terminal_dwa_equivalence::compare(&baseline, &output).unwrap_or_else(|mismatch| {
            panic!(
                "optimized L2P artifact differed from exact baseline: partition={} {}",
                partition_label,
                mismatch,
            )
        });
        let strict_compare_ms = strict_compare_started_at.elapsed().as_secs_f64() * 1000.0;
        if ti_profile_timing {
            eprintln!(
                "[glrmask/profile][l2p_strict_reference] partition={} ti_reference={} global_token_position_reference={} first_byte_vocab_factor_reference={} vocab_inplace_disallowed_intersection_reference={} vocab_reuse_dense_disallowed_slots_reference={} vocab_reuse_single_target_disallowed_reference={} baseline_build_ms={:.3} terminal_dwa_equivalence_ms={:.3} differs=false",
                partition_label,
                strict_reference,
                global_token_position_strict_reference,
                first_byte_vocab_factor_strict_reference,
                vocab_inplace_disallowed_intersection_strict_reference,
                vocab_reuse_dense_disallowed_slots_strict_reference,
                vocab_reuse_single_target_disallowed_strict_reference,
                strict_baseline_build_ms,
                strict_compare_ms,
            );
        }
    }

    Some(output)
}

#[cfg(test)]
mod ti_mre_tests {
    use glrmask_vocab::__private::VocabExt as _;
    use std::{collections::BTreeMap, ffi::OsString, sync::{Arc, Mutex}};

    use crate::automata::lexer::ast::Expr;
    use crate::automata::lexer::compile::build_regex_monolithic;
    use crate::automata::lexer::Lexer;
    use crate::compiler::stages::equiv_types::ManyToOneIdMap;
    use crate::grammar::flat::{Rule, Symbol};
    use crate::Vocab;
    use super::{
        build_l2p_id_map_and_terminal_dwa_mode, AnalyzedGrammar, L2pShardBuildOptions,
        TerminalColoring,
    };


    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        original: Option<OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, value: &str) -> Self {
            let original = glrmask_invariant::env::var_os(key);
            glrmask_invariant::env::record_override(key.as_ref(), Some(value.into()));
            Self { key, original }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            glrmask_invariant::env::record_override(self.key.as_ref(), self.original.take());
        }
    }

    #[test]
    fn scoped_witnessed_ti_strict_reference_matches_singleton_construction() {
        let _lock = ENV_LOCK.lock().expect("TI MRE env lock poisoned");
        let _enabled = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "0");
        let _strict = EnvVarGuard::set(
            "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
            "1",
        );

        let expressions = vec![
            Expr::U8Seq(b"a".to_vec()),
            Expr::U8Seq(b"a".to_vec()),
            Expr::U8Seq(b"x".to_vec()),
        ];
        let tokenizer = build_regex_monolithic(&expressions).into_tokenizer(
            3,
            Some(Arc::from(expressions.into_boxed_slice())),
        );
        let grammar = AnalyzedGrammar::from_composed_rules(
            vec![
                Rule {
                    lhs: 1,
                    rhs: vec![Symbol::Nonterminal(0)],
                },
                Rule {
                    lhs: 0,
                    rhs: vec![Symbol::Terminal(0), Symbol::Terminal(2)],
                },
                Rule {
                    lhs: 0,
                    rhs: vec![Symbol::Terminal(1), Symbol::Terminal(2)],
                },
            ],
            3,
            vec!["A".into(), "B".into(), "X".into()],
            vec!["doc".into(), "augmented".into()],
            1,
        );
        let vocab = Vocab::from_entries_unchecked(vec![
            (0, b"ax".to_vec()),
            (1, b"aax".to_vec()),
            (2, b"x".to_vec()),
        ]);
        let active = vec![true, true, true];
        let state_count = tokenizer.num_states() as usize;
        let raw_ids = (0..state_count as u32).collect::<Vec<_>>();
        let initial_state_map = ManyToOneIdMap::from_singleton_original_to_internal_with_representatives(
            raw_ids.clone(),
            raw_ids,
        );
        let seed_filter = vec![true; state_count];
        let permitted = vec![vec![0, 1]];
        let options = L2pShardBuildOptions {
            shared_equivalence: None,
            skip_ti_discovery: false,
            ti_candidate_groups: Some(&permitted),
            crossing_filter: None,
            skip_core_compact: true,
            follow_transparent: None,
            initial_state_domain_is_exact: true,
        };
        let output = build_l2p_id_map_and_terminal_dwa_mode(
            "scoped_ti_mre",
            &tokenizer,
            &vocab,
            &TerminalColoring::identity(3),
            false,
            None,
            &grammar,
            &vec![Vec::new(); 3],
            &active,
            &BTreeMap::new(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&initial_state_map),
            false,
            Some(&seed_filter),
            Some(&options),
        )
        .expect("scoped witnessed TI fixture must build");
        assert!(!output.dwa.states().is_empty());
    }

    #[test]
    fn scoped_ti_transparent_equivalence_and_restoration_match_strict_reference() {
        let _lock = ENV_LOCK.lock().expect("TI MRE env lock poisoned");
        let _enabled = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "0");
        let _strict = EnvVarGuard::set(
            "GLRMASK_L2P_TERMINAL_INTERCHANGEABILITY_STRICT_REFERENCE",
            "1",
        );

        let expressions = vec![
            Expr::U8Seq(b"a".to_vec()),
            Expr::U8Seq(b"a".to_vec()),
            Expr::U8Seq(b"x".to_vec()),
            Expr::U8Seq(b" ".to_vec()),
        ];
        let tokenizer = build_regex_monolithic(&expressions).into_tokenizer(
            4,
            Some(Arc::from(expressions.into_boxed_slice())),
        );
        let grammar = AnalyzedGrammar::from_composed_rules(
            vec![
                Rule {
                    lhs: 1,
                    rhs: vec![Symbol::Nonterminal(0)],
                },
                Rule {
                    lhs: 0,
                    rhs: vec![Symbol::Terminal(0), Symbol::Terminal(2)],
                },
                Rule {
                    lhs: 0,
                    rhs: vec![Symbol::Terminal(1), Symbol::Terminal(2)],
                },
            ],
            4,
            vec!["A".into(), "B".into(), "X".into(), "IGNORE".into()],
            vec!["doc".into(), "augmented".into()],
            1,
        );
        let vocab = Vocab::from_entries_unchecked(vec![
            (0, b"ax".to_vec()),
            (1, b"aax".to_vec()),
            (2, b"x".to_vec()),
            (3, b"a ".to_vec()), (4, b"a%".to_vec()), (5, b"a x".to_vec()),
        ]);
        let active = vec![true; 4];
        let mut transparent = crate::ds::bitset::BitSet::new(4); transparent.set(3);
        let disallowed = BTreeMap::from([(0, transparent.clone()), (1, transparent.clone()), (3, crate::ds::bitset::BitSet::all(4))]);
        let widened = BTreeMap::new();
        let state_count = tokenizer.num_states() as usize;
        let raw_ids = (0..state_count as u32).collect::<Vec<_>>();
        let initial_state_map = ManyToOneIdMap::from_singleton_original_to_internal_with_representatives(
            raw_ids.clone(),
            raw_ids,
        );
        let seed_filter = vec![true; state_count];
        let permitted = vec![vec![0, 1]];
        let options = L2pShardBuildOptions {
            shared_equivalence: None,
            skip_ti_discovery: false,
            ti_candidate_groups: Some(&permitted),
            crossing_filter: None,
            skip_core_compact: true,
            follow_transparent: Some(&transparent),
            initial_state_domain_is_exact: true,
        };
        let output = build_l2p_id_map_and_terminal_dwa_mode(
            "scoped_ti_transparent_mre",
            &tokenizer,
            &vocab,
            &TerminalColoring::identity(4),
            false,
            None,
            &grammar,
            &vec![Vec::new(); 4],
            &active,
            &disallowed,
            Some(&widened),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&initial_state_map),
            false,
            Some(&seed_filter),
            Some(&options),
        )
        .expect("scoped witnessed TI fixture must build");
        assert!(!output.dwa.states().is_empty());
    }

    #[test]
    fn p7_and_p8_use_terminal_interchangeability_by_default() {
        let _lock = ENV_LOCK.lock().expect("TI MRE env lock poisoned");
        let _enabled = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "0");

        assert!(super::l2p_terminal_interchangeability_enabled_for_partition("p7"));
        assert!(super::l2p_terminal_interchangeability_enabled_for_partition("p8"));
    }

    #[test]
    fn terminal_interchangeability_policy_leaves_generic_partitions_unchanged() {
        let _lock = ENV_LOCK.lock().expect("TI MRE env lock poisoned");
        let _enabled = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "0");

        assert!(super::l2p_terminal_interchangeability_enabled_for_partition("p0"));
        assert!(super::l2p_terminal_interchangeability_enabled_for_partition("p7"));
    }

    #[test]
    fn terminal_interchangeability_policy_defaults_enabled_and_honors_explicit_disable() {
        let _lock = ENV_LOCK.lock().expect("TI MRE env lock poisoned");
        let original = glrmask_invariant::env::var_os("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY");
        glrmask_invariant::env::record_override("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY".as_ref(), None);
        let _restore = EnvVarGuard {
            key: "GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY",
            original,
        };

        assert!(super::l2p_terminal_interchangeability_enabled_for_partition("p0"));
        let _disabled = EnvVarGuard::set("GLRMASK_DISABLE_L2P_TERMINAL_INTERCHANGEABILITY", "1");
        assert!(!super::l2p_terminal_interchangeability_enabled_for_partition("p0"));
    }
}
