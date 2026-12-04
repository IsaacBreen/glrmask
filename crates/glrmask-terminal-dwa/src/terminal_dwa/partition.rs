//! Per-partition terminal DWA builder.
//!
//! Given a partition vocab and shared parameters, classify terminals into L1
//! and L2+, build those two pieces independently, then merge them into a
//! single `(InternalIdMap, DWA)` for the partition.

use glrmask_vocab::__private::VocabExt as _;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use glrmask_invariant::Instant;

use crate::automata::lexer::Lexer;
use crate::automata::lexer::tokenizer::Tokenizer;
use crate::compiler::glr::analysis::AnalyzedGrammar;
use crate::compiler::stages::equiv_types::{InternalIdMap, ManyToOneIdMap};
use crate::compiler::stages::id_map_and_terminal_dwa::classify::{
    classify_terminal_path_lengths, classify_terminal_path_lengths_with_probe,
    split_vocab_for_active_l2p_terminals,
};
use crate::compiler::stages::id_map_and_terminal_dwa::types::{
    LocalIdMapTerminalDwa, PartitionTerminalDwas, TerminalColoring, TerminalDwaPhaseProfile, TerminalPathLength,
    compile_profile_enabled, compile_profile_join,
};
use crate::ds::bitset::BitSet;
use crate::grammar::flat::TerminalID;
use crate::Vocab;

use super::build_branch_active_state_map;

/// Canonical vocabulary family required by the partition-local L1/L2+ proof.
///
/// This is deliberately separate from `partition_label`: labels are tuning and
/// diagnostics metadata, while this type is a semantic precondition.  Any
/// experimental/user-defined slicing must first be intersected with one of
/// these safety families before reaching the partition-local analyzer.
const AUTO_SEPARATE_L1_SINGLE_MAX_FRACTION_DENOMINATOR: usize = 16;
const AUTO_SEPARATE_L1_SINGLE_MIN_AVOIDED_PAIRS: usize = 1_500_000;

fn automatic_combine_l1_single(
    vocab_tokens: usize,
    split_single_tokens: usize,
    l2p_terminal_count: usize,
) -> bool {
    let non_single_tokens = vocab_tokens.saturating_sub(split_single_tokens);
    let avoided_full_vocab_pairs = non_single_tokens.saturating_mul(l2p_terminal_count);
    let single_side_is_small = split_single_tokens
        .saturating_mul(AUTO_SEPARATE_L1_SINGLE_MAX_FRACTION_DENOMINATOR)
        <= vocab_tokens;
    !(single_side_is_small
        && avoided_full_vocab_pairs >= AUTO_SEPARATE_L1_SINGLE_MIN_AVOIDED_PAIRS)
}

fn vocab_partition_exact_l2p_min_tokens() -> usize {
    // Exact L2P has a substantial topology-dependent fixed cost even when the
    // boundary vocabulary contains only a handful of tokens.  For fewer than
    // 16 tokens there are at most 15 merges to prove; keeping those tokens
    // singleton is conservative and, on the representative p50 corpus, avoids
    // ~0.9ms median build time for only 2-4 additional final classes.  Larger
    // boundary sets retain the exact L2P quotient.
    glrmask_invariant::env::var("GLRMASK_VOCAB_PARTITION_EXACT_L2P_MIN_TOKENS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16)
}

fn parse_vocab_partition_exact_l2p_override(value: &str, partition_label: &str) -> bool {
    let normalized = value.trim();
    if normalized.eq_ignore_ascii_case("1")
        || normalized.eq_ignore_ascii_case("true")
        || normalized.eq_ignore_ascii_case("on")
    {
        return true;
    }
    if normalized.is_empty()
        || normalized.eq_ignore_ascii_case("0")
        || normalized.eq_ignore_ascii_case("false")
        || normalized.eq_ignore_ascii_case("off")
    {
        return false;
    }
    normalized
        .split(',')
        .any(|label| label.trim() == partition_label)
}

fn vocab_partition_exact_l2p_selected(
    partition_label: &str,
    boundary_tokens: usize,
    default_min_tokens: usize,
) -> bool {
    if let Ok(value) = glrmask_invariant::env::var("GLRMASK_VOCAB_PARTITION_EXACT_L2P") {
        return parse_vocab_partition_exact_l2p_override(&value, partition_label);
    }
    let min_tokens = glrmask_invariant::env::var("GLRMASK_VOCAB_PARTITION_EXACT_L2P_MIN_TOKENS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(default_min_tokens);
    boundary_tokens >= min_tokens
}

fn singleton_id_map_only_artifact_from_token_ids(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
    initial_state_map: Option<&ManyToOneIdMap>,
) -> LocalIdMapTerminalDwa {
    let tokenizer_states = initial_state_map.cloned().unwrap_or_else(|| {
        let ids = (0..tokenizer.num_states()).collect::<Vec<_>>();
        ManyToOneIdMap::from_singleton_original_to_internal_with_representatives(
            ids.clone(),
            ids,
        )
    });
    let internal_to_originals = token_ids
        .iter()
        .copied()
        .map(|token_id| vec![token_id])
        .collect::<Vec<_>>();
    let id_map = InternalIdMap {
        tokenizer_states,
        vocab_tokens: ManyToOneIdMap {
            original_to_internal: Vec::new(),
            internal_to_originals,
            representative_original_ids: token_ids.to_vec(),
        },
        deferred_vocab_singleton_original_ids: None,
    };
    let dwa = crate::automata::weighted_u32::dwa::DWA::new(
        id_map.num_tsids(),
        id_map.max_internal_token_id(),
    );
    LocalIdMapTerminalDwa {
        id_map,
        dwa,
        profile: TerminalDwaPhaseProfile::default(),
    }
}

fn structural_branch_tokenizer_selected(
    branch_label: &str,
    vocab_tokens: usize,
    active_terminals: usize,
    source_states: usize,
) -> bool {
    if let Ok(value) = glrmask_invariant::env::var("GLRMASK_STRUCTURAL_BRANCH_TOKENIZER") {
        let value = value.trim();
        if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("false") {
            return false;
        }
        return glrmask_invariant::env::var("GLRMASK_STRUCTURAL_BRANCH_TOKENIZER_FILTER")
            .map(|filter| {
                filter
                    .split(',')
                    .map(str::trim)
                    .filter(|item| !item.is_empty())
                    .any(|item| branch_label.contains(item))
            })
            .unwrap_or(true);
    }

    automatic_structural_branch_tokenizer_selected(
        branch_label,
        vocab_tokens,
        active_terminals,
        source_states,
    )
}

fn automatic_structural_branch_tokenizer_selected(
    branch_label: &str,
    vocab_tokens: usize,
    active_terminals: usize,
    source_states: usize,
) -> bool {
    // Automatic strategy gate, based on branch structure rather than schema
    // identity. The structural-token partition's tiny L1 family becomes almost
    // free after projection. Larger L1 families are selected only where the
    // active-language quotient is known to remain compact after deterministic
    // materialization; otherwise quotient construction merely moves work.
    match branch_label {
        "p0.l1" => {
            active_terminals <= 4 && vocab_tokens >= 2_000 && source_states >= 5_000
        }
        // The wide textual-token family can enter with a 30k-60k inherited
        // source domain, then collapse to roughly 10k-20k exact active states.
        // Materializing that proved quotient avoids rebuilding a larger epsilon
        // powerset view for every whole-token profile. On the 97k-state hard
        // cohort this cuts the dominant branch from about 1.0s to about 0.22s.
        "p4.l1" => {
            ((160..=208).contains(&active_terminals)
                && (15_000..=30_000).contains(&vocab_tokens)
                && (30_000..=60_000).contains(&source_states))
                // A low-terminal textual family can still have a very large
                // inherited token-quotient domain. Its exact active-language
                // quotient is roughly half the size and avoids constructing a
                // multi-million-state token-bounded view.
                || ((24..=64).contains(&active_terminals)
                    && (15_000..=30_000).contains(&vocab_tokens)
                    && (50_000..=80_000).contains(&source_states))
        }
        "p2.l1" => {
            (24..=64).contains(&active_terminals)
                && (60_000..=100_000).contains(&vocab_tokens)
                && (50_000..=80_000).contains(&source_states)
        }
        // A medium mixed-token L1 family with a substantial active terminal
        // set is dominated by repeated whole-token analysis on the raw lexer.
        // Its exact active-language quotient is both much smaller and remains
        // close in size after deterministic materialization, so downstream
        // replay amortizes the refinement cost decisively. Keep the gate on
        // structural work ranges rather than a corpus/schema identity.
        _ if branch_label.ends_with(".l1")
            && (128..=224).contains(&active_terminals)
            && (8_000..=30_000).contains(&vocab_tokens)
            && (10_000..=24_000).contains(&source_states) =>
        {
            true
        }
        _ => false,
    }
}

fn branch_active_state_map_selected(
    branch_label: &str,
    vocab_tokens: usize,
    active_terminals: usize,
    source_states: usize,
) -> bool {
    automatic_branch_active_state_map_selected(
        branch_label,
        vocab_tokens,
        active_terminals,
        source_states,
    )
}

fn automatic_branch_active_state_map_selected(
    branch_label: &str,
    vocab_tokens: usize,
    active_terminals: usize,
    source_states: usize,
) -> bool {
    match branch_label {
        // This medium L2P regime benefits strongly from the exact active-language
        // quotient, but its epsilon powerset tokenizer expands well beyond that
        // quotient and makes downstream token replay slower. Request the map only;
        // tokenizer materialization remains governed independently above.
        "p1.l2p" => {
            (48..=128).contains(&active_terminals)
                && (8_000..=30_000).contains(&vocab_tokens)
                && (10_000..=24_000).contains(&source_states)
        }
        _ => false,
    }
}

fn inactive_component_branch_state_map_selected(branch_label: &str) -> bool {
    let enabled = glrmask_invariant::env::var("GLRMASK_INACTIVE_COMPONENT_BRANCH_STATE_MAP")
        .map(|value| {
            let value = value.trim();
            !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
        })
        .unwrap_or(false);
    if !enabled {
        return false;
    }
    glrmask_invariant::env::var("GLRMASK_INACTIVE_COMPONENT_BRANCH_STATE_MAP_FILTER")
        .map(|filter| {
            filter
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .any(|item| branch_label.contains(item))
        })
        .unwrap_or(true)
}

fn inactive_component_branch_state_map(
    tokenizer: &Tokenizer,
    active_terminals: &[bool],
    inherited: Option<&ManyToOneIdMap>,
    branch_label: &str,
) -> Option<(ManyToOneIdMap, f64)> {
    if !inactive_component_branch_state_map_selected(branch_label) {
        return None;
    }
    let started_at = Instant::now();
    super::synthetic_state_map::profile_dispatch_component_activity(
        tokenizer,
        active_terminals,
        branch_label,
    );
    let map = super::synthetic_state_map::inactive_dispatch_component_state_map(
        tokenizer,
        active_terminals,
    )?;
    if inherited.is_some_and(|inherited| {
        map.num_internal_ids() >= inherited.num_internal_ids()
    }) {
        return None;
    }
    let elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    if compile_profile_enabled() {
        eprintln!(
            "[glrmask/profile][inactive_component_branch_state_map] branch={} source_states={} inherited_reps={} structural_reps={} build_ms={:.3}",
            branch_label,
            tokenizer.num_states(),
            inherited.map_or(tokenizer.num_states(), ManyToOneIdMap::num_internal_ids),
            map.num_internal_ids(),
            elapsed_ms,
        );
    }
    Some((map, elapsed_ms))
}

fn materialize_branch_active_tokenizer_selected(branch_label: &str) -> bool {
    let enabled = glrmask_invariant::env::var("GLRMASK_MATERIALIZE_BRANCH_ACTIVE_TOKENIZER")
        .map(|value| {
            let value = value.trim();
            !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
        })
        .unwrap_or(false);
    if !enabled {
        return false;
    }
    glrmask_invariant::env::var("GLRMASK_MATERIALIZE_BRANCH_ACTIVE_TOKENIZER_FILTER")
        .map(|filter| {
            filter
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .any(|item| branch_label.contains(item))
        })
        .unwrap_or(true)
}

fn split_l2p_vocab_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        glrmask_invariant::env::var("GLRMASK_SPLIT_L2P_VOCAB")
            .map(|value| {
                let trimmed = value.trim();
                trimmed.is_empty() || trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
            })
            .unwrap_or(true)
    })
}

/// Build an id_map and terminal DWA for a single vocab partition.
///
/// 1. Classify terminal path lengths into L1 / L2+ masks.
/// 2. Build L1 and L2+ `(InternalIdMap, DWA)` pairs in parallel.
/// 3. Preserve the L1, L2P, and split-off-L2P-vocab L1 pieces separately so
///    callers can merge like families across all vocabulary partitions.
///
/// Returns `None` if the vocab is empty.
fn speculative_p2_pool_threads() -> Option<usize> {
    glrmask_invariant::env::var("GLRMASK_SPECULATIVE_P2_POOL_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&threads| threads > 0)
}

fn speculative_p2_pool() -> Option<&'static rayon::ThreadPool> {
    let threads = speculative_p2_pool_threads()?;
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    Some(POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("glrmask-p2-spec-{index}"))
            .build()
            .expect("failed to build speculative p2 Rayon pool")
    }))
}

pub(crate) fn prepare_speculative_p2_pool() {
    if glrmask_invariant::env::var_os("GLRMASK_SPECULATIVE_P2_L2P").is_some() {
        let _ = speculative_p2_pool();
    }
}

pub(crate) fn build_partition_id_map_and_terminal_dwa(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    use_terminal_coloring: bool,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    always_allowed_follows: &[Vec<TerminalID>],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: &Arc<BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: &Arc<[BitSet]>,
    flat_trans: &Arc<[u32]>,
    initial_state_map: Option<&ManyToOneIdMap>,
    shared_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&std::sync::OnceLock<super::l2p::equivalence_analysis::compat::FlatTransitionCache>>,
    shared_ti_output_cache: Option<&super::l2p::SharedTiTokenizerOutputCache>,
    shared_classify_cache: Option<&super::classify::SharedClassifyCache>,
    terminal_filter: Option<&[bool]>,
    boundary_scope: Option<&super::scope::BoundaryAnalysisScope>,
) -> Option<PartitionTerminalDwas> {
    glrmask_invariant::__private::charge_template_build_budget("split_terminal_dwa_wall", 1);
    let speculative = partition_label == "p2"
        && glrmask_invariant::env::var_os("GLRMASK_SPECULATIVE_P2_L2P").is_some();
    if !speculative {
        return build_partition_id_map_and_terminal_dwa_impl(
            partition_label,
            tokenizer,
            vocab,
            terminal_coloring,
            use_terminal_coloring,
            ignore_terminal,
            grammar,
            always_allowed_follows,
            disallowed_follows,
            token_path_disallowed_follows,
            normalized_token_path_disallowed_follows,
            flat_trans,
            initial_state_map,
            shared_vocab_dfa_cache,
            shared_original_vocab_dfa_cache,
            shared_original_vocab_analysis_dfa_cache,
            shared_transition_cache,
            shared_ti_output_cache,
            shared_classify_cache,
            terminal_filter,
            boundary_scope,
            None,
            None,
            None,
            false,
            false,
        ).0;
    }

    std::thread::scope(|scope| {
        let witness_mask = Mutex::new(None::<Vec<bool>>);
        let (spec_tx, spec_rx) = mpsc::sync_channel::<Option<PartitionTerminalDwas>>(1);
        let callback = |witness: &BitSet| {
            if witness.is_empty() {
                return;
            }
            let mut mask = vec![false; grammar.num_terminals as usize];
            for terminal in witness.iter() {
                if terminal_filter.is_none_or(|filter| filter.get(terminal).copied().unwrap_or(false)) {
                    mask[terminal] = true;
                }
            }
            if !mask.iter().any(|&active| active) {
                return;
            }
            {
                let mut slot = witness_mask.lock().expect("speculative witness mask poisoned");
                if slot.is_some() {
                    return;
                }
                *slot = Some(mask.clone());
            }
            let spec_tx = spec_tx.clone();
            let lengths = mask
                .iter()
                .map(|&active| {
                    if active { TerminalPathLength::TwoPlus } else { TerminalPathLength::Zero }
                })
                .collect::<Vec<_>>();
            scope.spawn(move || {
                let build = || {
                    build_partition_id_map_and_terminal_dwa_impl(
                        partition_label,
                        tokenizer,
                        vocab,
                        terminal_coloring,
                        use_terminal_coloring,
                        ignore_terminal,
                        grammar,
                        always_allowed_follows,
                        disallowed_follows,
                        token_path_disallowed_follows,
                        normalized_token_path_disallowed_follows,
                        flat_trans,
                        initial_state_map,
                        shared_vocab_dfa_cache,
                        shared_original_vocab_dfa_cache,
                        shared_original_vocab_analysis_dfa_cache,
                        shared_transition_cache,
                        shared_ti_output_cache,
                        shared_classify_cache,
                        terminal_filter,
                        boundary_scope,
                        Some(&lengths),
                        None,
                        None,
                        false,
                        false,
                    )
                    .0
                };
                let parts = if let Some(pool) = speculative_p2_pool() {
                    pool.install(build)
                } else {
                    build()
                };
                let _ = spec_tx.send(parts);
            });
        };

        let (mut exact, speculative_hit) = build_partition_id_map_and_terminal_dwa_impl(
            partition_label,
            tokenizer,
            vocab,
            terminal_coloring,
            use_terminal_coloring,
            ignore_terminal,
            grammar,
            always_allowed_follows,
            disallowed_follows,
            token_path_disallowed_follows,
            normalized_token_path_disallowed_follows,
            flat_trans,
            initial_state_map,
            shared_vocab_dfa_cache,
            shared_original_vocab_dfa_cache,
            shared_original_vocab_analysis_dfa_cache,
            shared_transition_cache,
            shared_ti_output_cache,
            shared_classify_cache,
            terminal_filter,
            boundary_scope,
            None,
            Some(&callback),
            Some(&witness_mask),
            true,
            false,
        );

        if speculative_hit {
            let spec = spec_rx
                .recv()
                .expect("speculative p2 L2P worker ended without a result");
            let spec = spec.expect("witnessed p2 L2P mask produced no terminal DWA");
            let exact = exact
                .as_mut()
                .expect("exact p2 L1 branch vanished during speculative hit");
            debug_assert!(spec.l1.is_none());
            exact.l2p = spec.l2p;
            exact.l2p_single_l1 = spec.l2p_single_l1;
            if spec.profile.total_ms() > exact.profile.total_ms() {
                exact.profile = spec.profile;
            }
            if compile_profile_enabled() {
                eprintln!("[glrmask/profile][speculative_p2_l2p] hit=true");
            }
        } else if compile_profile_enabled() {
            eprintln!("[glrmask/profile][speculative_p2_l2p] hit=false");
        }
        if glrmask_invariant::env::var_os("GLRMASK_SPECULATIVE_P2_STRICT_REFERENCE").is_some() {
            let (baseline, _) = build_partition_id_map_and_terminal_dwa_impl(
                partition_label,
                tokenizer,
                vocab,
                terminal_coloring,
                use_terminal_coloring,
                ignore_terminal,
                grammar,
                always_allowed_follows,
                disallowed_follows,
                token_path_disallowed_follows,
                normalized_token_path_disallowed_follows,
                flat_trans,
                initial_state_map,
                shared_vocab_dfa_cache,
                shared_original_vocab_dfa_cache,
                shared_original_vocab_analysis_dfa_cache,
                shared_transition_cache,
                shared_ti_output_cache,
                shared_classify_cache,
                terminal_filter,
                boundary_scope,
                None,
                None,
                None,
                false,
                false,
            );
            let baseline = baseline.expect("strict speculative p2 baseline vanished");
            let candidate = exact.as_ref().expect("strict speculative p2 candidate vanished");
            let compare_family = |name: &str,
                                  left: &Option<crate::compiler::stages::id_map_and_terminal_dwa::types::LocalIdMapTerminalDwa>,
                                  right: &Option<crate::compiler::stages::id_map_and_terminal_dwa::types::LocalIdMapTerminalDwa>| {
                match (left, right) {
                    (None, None) => {}
                    (Some(left), Some(right)) => {
                        super::l2p::terminal_dwa_equivalence::compare(left, right)
                            .unwrap_or_else(|mismatch| panic!("speculative p2 {name} mismatch: {mismatch}"));
                    }
                    _ => panic!("speculative p2 {name} family presence differed"),
                }
            };
            compare_family("l1", &baseline.l1, &candidate.l1);
            compare_family("l2p", &baseline.l2p, &candidate.l2p);
            compare_family(
                "l2p_single_l1",
                &baseline.l2p_single_l1,
                &candidate.l2p_single_l1,
            );
            eprintln!("[glrmask/profile][speculative_p2_strict_reference] differs=false");
        }
        exact
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_partition_id_map_only(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    use_terminal_coloring: bool,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    always_allowed_follows: &[Vec<TerminalID>],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: &Arc<BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: &Arc<[BitSet]>,
    flat_trans: &Arc<[u32]>,
    initial_state_map: Option<&ManyToOneIdMap>,
    shared_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&std::sync::OnceLock<super::l2p::equivalence_analysis::compat::FlatTransitionCache>>,
    shared_ti_output_cache: Option<&super::l2p::SharedTiTokenizerOutputCache>,
    shared_classify_cache: Option<&super::classify::SharedClassifyCache>,
    terminal_filter: Option<&[bool]>,
    boundary_scope: Option<&super::scope::BoundaryAnalysisScope>,
) -> Option<PartitionTerminalDwas> {
    build_partition_id_map_and_terminal_dwa_impl(
        partition_label,
        tokenizer,
        vocab,
        terminal_coloring,
        use_terminal_coloring,
        ignore_terminal,
        grammar,
        always_allowed_follows,
        disallowed_follows,
        token_path_disallowed_follows,
        normalized_token_path_disallowed_follows,
        flat_trans,
        initial_state_map,
        shared_vocab_dfa_cache,
        shared_original_vocab_dfa_cache,
        shared_original_vocab_analysis_dfa_cache,
        shared_transition_cache,
        shared_ti_output_cache,
        shared_classify_cache,
        terminal_filter,
        boundary_scope,
        None,
        None,
        None,
        false,
        true,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_partition_vocab_map_only(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    use_terminal_coloring: bool,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    always_allowed_follows: &[Vec<TerminalID>],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: &Arc<BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: &Arc<[BitSet]>,
    flat_trans: &Arc<[u32]>,
    initial_state_map: Option<&ManyToOneIdMap>,
    shared_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&std::sync::OnceLock<super::l2p::equivalence_analysis::compat::FlatTransitionCache>>,
    shared_ti_output_cache: Option<&super::l2p::SharedTiTokenizerOutputCache>,
    shared_classify_cache: Option<&super::classify::SharedClassifyCache>,
    terminal_filter: Option<&[bool]>,
) -> Option<ManyToOneIdMap> {
    let parts = build_partition_id_map_only(
        partition_label,
        tokenizer,
        vocab,
        terminal_coloring,
        use_terminal_coloring,
        ignore_terminal,
        grammar,
        always_allowed_follows,
        disallowed_follows,
        token_path_disallowed_follows,
        normalized_token_path_disallowed_follows,
        flat_trans,
        initial_state_map,
        shared_vocab_dfa_cache,
        shared_original_vocab_dfa_cache,
        shared_original_vocab_analysis_dfa_cache,
        shared_transition_cache,
        shared_ti_output_cache,
        shared_classify_cache,
        terminal_filter,
        None,
    )?;
    partition_parts_vocab_map(vocab, &parts)
}

fn partition_parts_vocab_map(
    vocab: &Vocab,
    parts: &PartitionTerminalDwas,
) -> Option<ManyToOneIdMap> {
    let maps = [
        parts.l1.as_ref(),
        parts.l2p.as_ref(),
        parts.l2p_single_l1.as_ref(),
    ]
    .into_iter()
    .flatten()
    .map(|part| part.id_map.vocab_tokens.clone())
    .collect::<Vec<_>>();
    complete_partition_vocab_maps(vocab, &maps)
}

fn complete_partition_vocab_maps(vocab: &Vocab, maps: &[ManyToOneIdMap]) -> Option<ManyToOneIdMap> {
    match maps {
        [] => None,
        // Even a sole active family can cover only part of this character
        // partition. Bypassing refinement in that case silently dropped its
        // unobserved tokens and violated the outer exhaustive-map invariant.
        [only] if only.internal_to_originals.iter().map(Vec::len).sum::<usize>() == vocab.len()
            => Some(only.clone()),
        // In the vocab-map-only path a token absent from every branch is likewise
        // unobservable by every active terminal family represented by those maps.
        // Preserve all proved branch distinctions, but merge that common dead set.
        _ => Some(common_refine_partition_maps_impl(vocab, maps, true)),
    }
}

fn build_partition_id_map_and_terminal_dwa_impl(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    use_terminal_coloring: bool,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    always_allowed_follows: &[Vec<TerminalID>],
    disallowed_follows: &BTreeMap<u32, BitSet>,
    token_path_disallowed_follows: &Arc<BTreeMap<u32, BitSet>>,
    normalized_token_path_disallowed_follows: &Arc<[BitSet]>,
    flat_trans: &Arc<[u32]>,
    initial_state_map: Option<&ManyToOneIdMap>,
    shared_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache>,
    shared_original_vocab_analysis_dfa_cache: Option<&super::l2p::equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache>,
    shared_transition_cache: Option<&std::sync::OnceLock<super::l2p::equivalence_analysis::compat::FlatTransitionCache>>,
    shared_ti_output_cache: Option<&super::l2p::SharedTiTokenizerOutputCache>,
    shared_classify_cache: Option<&super::classify::SharedClassifyCache>,
    terminal_filter: Option<&[bool]>,
    boundary_scope: Option<&super::scope::BoundaryAnalysisScope>,
    precomputed_terminal_path_lengths: Option<&[TerminalPathLength]>,
    witness_probe_callback: Option<&dyn Fn(&BitSet)>,
    speculative_witness_mask: Option<&Mutex<Option<Vec<bool>>>>,
    allow_speculative_skip: bool,
    id_map_only: bool,
) -> (Option<PartitionTerminalDwas>, bool) {
    if vocab.is_empty() {
        return (None, false);
    }

    let total_started_at = Instant::now();
    let pre_classify_setup_started_at = Instant::now();
    let num_terminals = grammar.num_terminals;
    // Classify terminals into L1 (single-byte paths) vs L2+ by default.
    // Scoped boundary analysis needs the complete terminal-word observation:
    // after the first lexical commit it may reset into the whole current link,
    // so the ordinary L1 shortcut is not a proved replacement for L2P here.
    let force_all_l2p = boundary_scope.is_some()
        || glrmask_invariant::env::var("GLRMASK_FORCE_ALL_L2P").is_ok_and(|v| v == "1");

    let pre_classify_setup_ms =
        pre_classify_setup_started_at.elapsed().as_secs_f64() * 1000.0;

    let classify_started_at = Instant::now();
    if compile_profile_enabled() {
        eprintln!(
            "[glrmask/profile][partition_classify_start] partition={} vocab_tokens={} tokenizer_states={} terminals={} force_all_l2p={}",
            partition_label,
            vocab.len(),
            tokenizer.num_states(),
            num_terminals,
            force_all_l2p,
        );
    }
    let mut terminal_path_lengths = if force_all_l2p {
        vec![TerminalPathLength::TwoPlus; num_terminals as usize]
    } else if let Some(precomputed) = precomputed_terminal_path_lengths {
        assert_eq!(
            precomputed.len(),
            num_terminals as usize,
            "precomputed terminal path lengths must cover the terminal domain",
        );
        precomputed.to_vec()
    } else if witness_probe_callback.is_some() {
        classify_terminal_path_lengths_with_probe(
            partition_label,
            tokenizer,
            vocab,
            token_path_disallowed_follows.as_ref(),
            num_terminals,
            shared_classify_cache,
            witness_probe_callback,
        )
    } else {
        classify_terminal_path_lengths(
            partition_label,
            tokenizer,
            vocab,
            token_path_disallowed_follows.as_ref(),
            num_terminals,
            shared_classify_cache,
        )
    };
    if let Some(active) = terminal_filter {
        assert_eq!(
            active.len(),
            terminal_path_lengths.len(),
            "restricted terminal mask must cover the merged terminal domain",
        );
        for (terminal, &is_active) in active.iter().enumerate() {
            if !is_active {
                terminal_path_lengths[terminal] = TerminalPathLength::Zero;
            }
        }
    }
    let classify_ms = classify_started_at.elapsed().as_secs_f64() * 1000.0;
    if compile_profile_enabled() {
        eprintln!(
            "[glrmask/profile][partition_classify_end] partition={} classify_ms={:.3}",
            partition_label, classify_ms,
        );
    }

    let routing_started_at = Instant::now();
    let mut l1_mask = vec![false; num_terminals as usize];
    let mut l2p_mask = vec![false; num_terminals as usize];
    let mut has_l1 = false;
    let mut has_l2p = false;
    let mut num_zero = 0usize;
    let mut num_one = 0usize;
    let mut num_two_plus = 0usize;
    for (i, len) in terminal_path_lengths.iter().enumerate() {
        if terminal_filter.is_some_and(|filter| !filter.get(i).copied().unwrap_or(false)) {
            num_zero += 1;
            continue;
        }
        match len {
            TerminalPathLength::One => {
                l1_mask[i] = true;
                has_l1 = true;
                num_one += 1;
            }
            TerminalPathLength::TwoPlus => {
                l2p_mask[i] = true;
                has_l2p = true;
                num_two_plus += 1;
            }
            TerminalPathLength::Zero => {
                num_zero += 1;
            }
        }
    }

    let speculative_hit = allow_speculative_skip
        && speculative_witness_mask
            .and_then(|slot| slot.lock().ok().and_then(|guard| guard.clone()))
            .is_some_and(|witness| witness == l2p_mask);
    if compile_profile_enabled() && allow_speculative_skip {
        eprintln!(
            "[glrmask/profile][speculative_p2_mask] hit={} exact={:?} witness={:?}",
            speculative_hit,
            l2p_mask.iter().enumerate().filter_map(|(i, &v)| v.then_some(i)).collect::<Vec<_>>(),
            speculative_witness_mask
                .and_then(|slot| slot.lock().ok().and_then(|guard| guard.clone()))
                .map(|mask| mask.iter().enumerate().filter_map(|(i, &v)| v.then_some(i)).collect::<Vec<_>>()),
        );
    }

    super::definition_skeleton::report_partition(
        partition_label,
        tokenizer,
        vocab,
        initial_state_map,
        &l1_mask,
        &l2p_mask,
    );
    if glrmask_invariant::env::var_os("GLRMASK_DUMP_L2P_MASKS").is_some() {
        let ids = l2p_mask
            .iter()
            .enumerate()
            .filter_map(|(terminal, &active)| active.then_some(terminal))
            .collect::<Vec<_>>();
        eprintln!("[glrmask/dump][l2p_mask] partition={} ids={:?}", partition_label, ids);
    }

    let use_prebuilt_l1_token_trie = glrmask_invariant::env::var("GLRMASK_USE_PREBUILT_L1_TOKEN_TRIE")
        .map(|value| {
            let trimmed = value.trim();
            trimmed.is_empty() || (trimmed != "0" && !trimmed.eq_ignore_ascii_case("false"))
        })
        .unwrap_or(true);
    let shared_l1_token_trie = if use_prebuilt_l1_token_trie && (has_l1 || has_l2p) {
        super::l1::cached_l1_token_bounded_analysis_trie(vocab)
    } else {
        None
    };

    // Likewise, the split-off L2P-single shortcut is certified for ordinary
    // local masking, not for the stronger scoped crossing relation.
    let use_l2p_vocab_split = has_l2p && boundary_scope.is_none() && split_l2p_vocab_enabled();
    let l2p_vocab_split = use_l2p_vocab_split.then(|| {
        split_vocab_for_active_l2p_terminals(
            tokenizer,
            flat_trans,
            vocab,
            token_path_disallowed_follows,
            num_terminals,
            &l2p_mask,
            shared_classify_cache,
            shared_l1_token_trie.as_deref(),
        )
    });
    let has_split_l1 = l2p_vocab_split
        .as_ref()
        .is_some_and(|split| split.single_tokens != 0);
    // A p1 partition with both ordinary L1 terminals and split-off L2P-single
    // work otherwise scans essentially the same large vocab twice.  The union
    // of those single-terminal relations can be built in one projected-L1 pass:
    // any L2P-terminal single path on a boundary token is already contained in
    // the exact boundary L2P relation, so including it here does not change the
    // union.  Keep a kill switch for same-binary validation.
    // Folding the split-off L2P-single relation into the ordinary L1 pass
    // avoids a second L1 artifact, but it also adds every active L2P terminal
    // to a full-vocabulary scan.  When the split-single vocabulary is tiny,
    // that can be far more work than building the exact small relation
    // separately.  Estimate the work avoided by separation in token-terminal
    // pairs: every non-single token no longer participates in the extra L2P
    // terminal coordinates of the full L1 pass.
    //
    // Keep combining when the single side is not genuinely small, or when the
    // avoided work is modest.  In particular this protects grammars where
    // nearly the whole vocabulary is single-only: separating those would just
    // move the full scan into a nested L1 branch.
    let l2p_terminal_count = l2p_mask.iter().filter(|&&active| active).count();
    let split_single_tokens = l2p_vocab_split.as_ref().map_or(0, |split| split.single_tokens);
    let non_single_tokens = vocab.entries_map().len().saturating_sub(split_single_tokens);
    let avoided_full_vocab_pairs = non_single_tokens.saturating_mul(l2p_terminal_count);
    let combine_l1_single_default = automatic_combine_l1_single(
        vocab.entries_map().len(),
        split_single_tokens,
        l2p_terminal_count,
    );
    let auto_separate_l1_single = has_split_l1 && !combine_l1_single_default;
    let combine_l1_single = partition_label == "p1"
        && has_l1
        && has_split_l1
        && glrmask_invariant::env::var("GLRMASK_COMBINE_L1_SINGLE")
            .map(|value| {
                let trimmed = value.trim();
                trimmed.is_empty() || (trimmed != "0" && !trimmed.eq_ignore_ascii_case("false"))
            })
            .unwrap_or(combine_l1_single_default);
    if compile_profile_enabled() && partition_label == "p1" && has_l1 && has_split_l1 {
        eprintln!(
            "[glrmask/profile][combine_l1_single] combined={} auto_separate={} vocab_tokens={} single_tokens={} l2p_terminals={} avoided_pairs={}",
            combine_l1_single,
            auto_separate_l1_single,
            vocab.entries_map().len(),
            split_single_tokens,
            l2p_terminal_count,
            avoided_full_vocab_pairs,
        );
    }
    let combined_l1_mask = combine_l1_single.then(|| {
        l1_mask
            .iter()
            .zip(&l2p_mask)
            .map(|(&l1, &l2p)| l1 || l2p)
            .collect::<Vec<_>>()
    });
    let l1_build_mask = combined_l1_mask.as_deref().unwrap_or(&l1_mask);
    // Classification already initializes this shared byte-major DFA table.
    // L1 exact equivalence walks many states at a fixed token byte, for which
    // the transposed layout avoids a 256-word stride through the row-major table.
    let l1_transitions_by_byte = (has_l1 || has_split_l1).then(|| {
        shared_classify_cache
            .and_then(|cache| cache.get())
            .map(|bytesets| bytesets.transitions_by_byte())
    }).flatten();
    let routing_ms = routing_started_at.elapsed().as_secs_f64() * 1000.0;
    let derive_l1_subset_order = glrmask_invariant::env::var("GLRMASK_DERIVE_L1_SUBSET_ORDER")
        .map(|value| {
            let trimmed = value.trim();
            trimmed.is_empty() || (trimmed != "0" && !trimmed.eq_ignore_ascii_case("false"))
        })
        .unwrap_or(true);
    // The parent identity order is consumed only by the split-off L2P-single
    // branch below.  Building it for partitions with no such branch is pure
    // vocabulary work; on Llama-sized vocabs an inactive char-type partition
    // can otherwise spend many milliseconds sorting tens of thousands of
    // tokens before returning `None`.
    let shared_l1_parent_order = (derive_l1_subset_order
        && has_split_l1
        && !combine_l1_single)
        .then(|| super::l1::cached_l1_identity_vocab_order(vocab))
        .flatten();

    let effective_l2p_initial_state_map = initial_state_map;
    if boundary_scope.is_some() && glrmask_invariant::env::var_os("GLRMASK_DEBUG_SCOPED_BOUNDARY").is_some()
        && let Some(map) = initial_state_map {
            eprintln!(
                "SCOPED_PART_INPUT partition={} o2i={:?} classes={:?} reps={:?}",
                partition_label,
                map.original_to_internal,
                map.internal_to_originals,
                map.representative_original_ids,
            );
        }
    let scoped_crossing_filter = boundary_scope.and_then(|scope| {
        scope.require_crossing().then_some(super::l2p::L2pCrossingFilter {
            ownership: scope.ownership(),
            start_component: scope.start_component(),
        })
    });
    let scoped_ti_candidate_groups = boundary_scope.map(|scope| {
        super::l2p::scoped_terminal_interchangeability_candidate_groups(
            tokenizer,
            &l2p_mask,
            grammar,
            disallowed_follows,
            ignore_terminal,
            scope,
        )
    });
    let scoped_l2p_options = boundary_scope.map(|scope| super::l2p::L2pShardBuildOptions {
        shared_equivalence: None,
        // Scoped boundary TI is attempted only for the narrow pre-certified
        // families above; the ordinary exact witness oracle is still the
        // authority for every actual merge.
        skip_ti_discovery: scoped_ti_candidate_groups
            .as_ref()
            .is_none_or(|groups| groups.is_empty()),
        ti_candidate_groups: scoped_ti_candidate_groups.as_deref(),
        crossing_filter: scoped_crossing_filter,
        // The parser consumer indexes the scoped Step-1 TSID coordinate.
        skip_core_compact: true,
        follow_transparent: scope.follow_transparent(),
        initial_state_domain_is_exact: true,
    });

    // The split-off L1 branch observes only the L2P terminal set. Large lexer
    // components belonging exclusively to other terminals are exact empty
    // residuals for this branch and can be collapsed before token replay.
    let split_l1_structural_state_map = (boundary_scope.is_none()
        && has_split_l1
        && !combine_l1_single)
        .then(|| {
            super::synthetic_state_map::inactive_dispatch_component_state_map(
                tokenizer,
                &l2p_mask,
            )
        })
        .flatten()
        .filter(|map| {
            effective_l2p_initial_state_map.is_none_or(|initial| {
                map.num_internal_ids() < initial.num_internal_ids()
            })
        });
    let split_l1_initial_state_map = split_l1_structural_state_map
        .as_ref()
        .or(effective_l2p_initial_state_map);
    if compile_profile_enabled() {
        eprintln!(
            "[glrmask/profile][inactive_component_state_map] partition={} raw_states={} inherited_reps={} split_l1_reps={}",
            partition_label,
            tokenizer.num_states(),
            effective_l2p_initial_state_map
                .map_or(tokenizer.num_states(), ManyToOneIdMap::num_internal_ids),
            split_l1_initial_state_map.map_or(tokenizer.num_states(), ManyToOneIdMap::num_internal_ids),
        );
    }

    // Build L1 and L2+ terminal DWAs in parallel. L2+ terminals get an
    // additional token split: only tokens that can actually cross an active
    // L2+ terminal boundary go through the expensive L2P NWA builder; the
    // remaining active-terminal-relevant tokens are routed through the cheap
    // L1-style builder over the same L2P terminal set.
    let branch_build_started_at = Instant::now();
    let (l1_result, l2p_result) = compile_profile_join(
        "partition_l1_and_l2p_branches",
        || {
            if has_l1 {
                let started_at = Instant::now();
                let branch_label = format!("{partition_label}.l1");
                let active_terminal_count = l1_mask.iter().filter(|&&active| active).count();
                let source_states = initial_state_map
                    .map(ManyToOneIdMap::num_internal_ids)
                    .unwrap_or_else(|| tokenizer.num_states()) as usize;
                let materialization_requested = boundary_scope.is_none() && (structural_branch_tokenizer_selected(
                    &branch_label,
                    vocab.len(),
                    active_terminal_count,
                    source_states,
                ) || materialize_branch_active_tokenizer_selected(&branch_label));
                let state_map_requested = materialization_requested
                    || branch_active_state_map_selected(
                        &branch_label,
                        vocab.len(),
                        active_terminal_count,
                        source_states,
                    );
                let branch_state_map = boundary_scope.is_none().then(|| {
                    inactive_component_branch_state_map(
                        tokenizer,
                        l1_build_mask,
                        initial_state_map,
                        &branch_label,
                    )
                    .or_else(|| {
                        build_branch_active_state_map(
                            tokenizer,
                            vocab,
                            l1_build_mask,
                            initial_state_map,
                            &branch_label,
                            state_map_requested,
                        )
                    })
                }).flatten();
                let materialized = materialization_requested
                    .then(|| {
                        branch_state_map.as_ref().and_then(|(map, _)| {
                            super::synthetic_state_map::materialize_active_tokenizer(
                                tokenizer,
                                vocab,
                                l1_build_mask,
                                map.clone(),
                            )
                        })
                    })
                    .flatten();
                let mut result = if let Some(materialized) = materialized.as_ref() {
                    let branch_flat_trans: Arc<[u32]> =
                        Arc::from(super::l1::build_flat_transition_table(&materialized.tokenizer));
                    let mut result = super::l1::build_l1_id_map_and_terminal_dwa_mode(
                        partition_label,
                        &materialized.tokenizer,
                        vocab,
                        terminal_coloring,
                        use_terminal_coloring,
                        ignore_terminal,
                        grammar,
                        l1_build_mask,
                        &branch_flat_trans,
                        None,
                        None,
                        None,
                        shared_l1_token_trie.as_deref(),
                        None,
                        false,
                        id_map_only,
                    );
                    if let Some(part) = result.as_mut() {
                        part.id_map.tokenizer_states = materialized
                            .full_to_active
                            .lift_internal_tsid_map(&part.id_map.tokenizer_states)
                            .expect("verified active-tokenizer lift must cover every source state");
                        part.profile.id_map_ms += materialized.build_ms;
                    }
                    result
                } else {
                    let branch_initial_state_map = branch_state_map
                        .as_ref()
                        .map(|(map, _)| map)
                        .or(initial_state_map);
                    super::l1::build_l1_id_map_and_terminal_dwa_mode(
                        partition_label,
                        tokenizer,
                        vocab,
                        terminal_coloring,
                        use_terminal_coloring,
                        ignore_terminal,
                        grammar,
                        l1_build_mask,
                        flat_trans,
                        l1_transitions_by_byte,
                        branch_initial_state_map,
                        None,
                        shared_l1_token_trie.as_deref(),
                        None,
                        boundary_scope.is_some(),
                        id_map_only,
                    )
                };
                if let (Some(part), Some((_, map_ms))) =
                    (result.as_mut(), branch_state_map.as_ref())
                {
                    part.profile.id_map_ms += *map_ms;
                }
                if compile_profile_enabled() {
                    eprintln!(
                        "[glrmask/profile][branch_active_tokenizer] branch={}.l1 path={} selected={} source_states={} compact_states={} materialize_ms={:.3}",
                        partition_label,
                        if materialized.is_some() { "active_quotient" } else { "none" },
                        materialized.is_some(),
                        tokenizer.num_states(),
                        materialized.as_ref().map_or(tokenizer.num_states(), |value| value.tokenizer.num_states()),
                        materialized.as_ref().map_or(0.0, |value| value.build_ms),
                    );
                }
                (result, started_at.elapsed().as_secs_f64() * 1000.0)
            } else {
                (None, 0.0)
            }
        },
        || {
            if has_l2p && !speculative_hit {
                let started_at = Instant::now();
                let Some(split) = l2p_vocab_split.as_ref() else {
                    let result = super::l2p::build_l2p_id_map_and_terminal_dwa_mode(
                        partition_label,
                        tokenizer,
                        vocab,
                        terminal_coloring,
                        use_terminal_coloring,
                        ignore_terminal,
                        grammar,
                        always_allowed_follows,
                        &l2p_mask,
                        disallowed_follows,
                        Some(token_path_disallowed_follows.as_ref()),
                        Some(normalized_token_path_disallowed_follows.as_ref()),
                        shared_vocab_dfa_cache,
                        shared_original_vocab_dfa_cache,
                        shared_original_vocab_analysis_dfa_cache,
                        shared_transition_cache,
                        shared_ti_output_cache,
                        // All L2P work keeps raw lexer-state coordinates; equivalence
                        // analysis verifies flat-table compatibility before using it.
                        Some(flat_trans),
                        shared_l1_token_trie.as_deref(),
                        initial_state_map,
                        id_map_only,
                        boundary_scope.map(|scope| scope.initial_states().keep_raw()),
                        scoped_l2p_options.as_ref(),
                    );
                    let elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
                    return ((result, 0.0), (None, 0.0), elapsed_ms);
                };
                let ((boundary_result, boundary_ms), (single_result, single_ms)) = compile_profile_join(
                    "l2p_boundary_and_single_l1",
                    || {
                        if split.boundary_tokens == 0 {
                            (None, 0.0)
                        } else {
                            let started_at = Instant::now();
                            if id_map_only
                                && !vocab_partition_exact_l2p_selected(
                                    partition_label,
                                    split.boundary_tokens,
                                    vocab_partition_exact_l2p_min_tokens(),
                                )
                            {
                                let result = singleton_id_map_only_artifact_from_token_ids(
                                    tokenizer,
                                    split.boundary_token_ids(),
                                    effective_l2p_initial_state_map,
                                );
                                return (
                                    Some(result),
                                    started_at.elapsed().as_secs_f64() * 1000.0,
                                );
                            }
                            let boundary_vocab = split.boundary_vocab(vocab);
                            if glrmask_invariant::env::var_os("GLRMASK_DUMP_L2P_BOUNDARY_VOCAB").is_some()
                                && matches!(partition_label, "p7" | "p8")
                            {
                                eprintln!(
                                    "[glrmask/dump][l2p_boundary_vocab] partition={} count={}",
                                    partition_label,
                                    boundary_vocab.entries_map().len(),
                                );
                                for (&token_id, bytes) in boundary_vocab.entries_map().iter() {
                                    eprintln!(
                                        "[glrmask/dump][l2p_boundary_vocab] partition={} token_id={} bytes={:?}",
                                        partition_label,
                                        token_id,
                                        bytes,
                                    );
                                }
                            }
                            let branch_label = format!("{partition_label}.l2p");
                            let active_terminal_count =
                                l2p_mask.iter().filter(|&&active| active).count();
                            let source_states = effective_l2p_initial_state_map
                                .map(ManyToOneIdMap::num_internal_ids)
                                .unwrap_or_else(|| tokenizer.num_states()) as usize;
                            let materialization_requested = boundary_scope.is_none() && (structural_branch_tokenizer_selected(
                                &branch_label,
                                boundary_vocab.len(),
                                active_terminal_count,
                                source_states,
                            ) || materialize_branch_active_tokenizer_selected(&branch_label));
                            let state_map_requested = materialization_requested
                                || branch_active_state_map_selected(
                                    &branch_label,
                                    boundary_vocab.len(),
                                    active_terminal_count,
                                    source_states,
                                );
                            let branch_state_map = boundary_scope.is_none().then(|| {
                                inactive_component_branch_state_map(
                                        tokenizer,
                                        &l2p_mask,
                                        initial_state_map,
                                        &branch_label,
                                    )
                                    .or_else(|| {
                                        build_branch_active_state_map(
                                            tokenizer,
                                            &boundary_vocab,
                                            &l2p_mask,
                                            initial_state_map,
                                            &branch_label,
                                            state_map_requested,
                                        )
                                    })
                            }).flatten();
                            let materialized = materialization_requested
                                .then(|| {
                                    branch_state_map.as_ref().and_then(|(map, _)| {
                                        super::synthetic_state_map::materialize_active_tokenizer(
                                            tokenizer,
                                            &boundary_vocab,
                                            &l2p_mask,
                                            map.clone(),
                                        )
                                    })
                                })
                                .flatten();
                            let mut result = if let Some(materialized) = materialized.as_ref() {
                                let branch_flat_trans: Arc<[u32]> = Arc::from(
                                    super::l1::build_flat_transition_table(&materialized.tokenizer),
                                );
                                let local_vocab_dfa_cache = super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache::new();
                                let local_original_vocab_dfa_cache = super::l2p::equivalence_analysis::vocab::fast::SharedVocabDfaCache::new();
                                let local_original_vocab_analysis_dfa_cache = super::l2p::equivalence_analysis::vocab::fast::SharedVocabAnalysisDfaCache::default();
                                let local_transition_cache = std::sync::OnceLock::new();
                                let local_ti_output_cache = super::l2p::SharedTiTokenizerOutputCache::new();
                                let mut result = super::l2p::build_l2p_id_map_and_terminal_dwa_mode(
                                    partition_label,
                                    &materialized.tokenizer,
                                    &boundary_vocab,
                                    terminal_coloring,
                                    use_terminal_coloring,
                                    ignore_terminal,
                                    grammar,
                                    always_allowed_follows,
                                    &l2p_mask,
                                    disallowed_follows,
                                    Some(token_path_disallowed_follows.as_ref()),
                                    Some(normalized_token_path_disallowed_follows.as_ref()),
                                    Some(&local_vocab_dfa_cache),
                                    Some(&local_original_vocab_dfa_cache),
                                    Some(&local_original_vocab_analysis_dfa_cache),
                                    Some(&local_transition_cache),
                                    Some(&local_ti_output_cache),
                                    Some(&branch_flat_trans),
                                    shared_l1_token_trie.as_deref(),
                                    None,
                                    id_map_only,
                                    boundary_scope.map(|scope| scope.initial_states().keep_raw()),
                                    scoped_l2p_options.as_ref(),
                                );
                                if let Some(part) = result.as_mut() {
                                    part.id_map.tokenizer_states = materialized
                                        .full_to_active
                                        .lift_internal_tsid_map(&part.id_map.tokenizer_states)
                                        .expect("verified active-tokenizer lift must cover every source state");
                                    part.profile.id_map_ms += materialized.build_ms;
                                }
                                result
                            } else {
                                let branch_initial_state_map = branch_state_map
                                    .as_ref()
                                    .map(|(map, _)| map)
                                    .or(initial_state_map);
                                super::l2p::build_l2p_id_map_and_terminal_dwa_mode(
                                    partition_label,
                                    tokenizer,
                                    &boundary_vocab,
                                    terminal_coloring,
                                    use_terminal_coloring,
                                    ignore_terminal,
                                    grammar,
                                    always_allowed_follows,
                                    &l2p_mask,
                                    disallowed_follows,
                                    Some(token_path_disallowed_follows.as_ref()),
                                    Some(normalized_token_path_disallowed_follows.as_ref()),
                                    shared_vocab_dfa_cache,
                                    shared_original_vocab_dfa_cache,
                                    shared_original_vocab_analysis_dfa_cache,
                                    shared_transition_cache,
                                    shared_ti_output_cache,
                                    Some(flat_trans),
                                    shared_l1_token_trie.as_deref(),
                                    branch_initial_state_map,
                                    id_map_only,
                                    boundary_scope.map(|scope| scope.initial_states().keep_raw()),
                                    scoped_l2p_options.as_ref(),
                                )
                            };
                            if let (Some(part), Some((_, map_ms))) =
                                (result.as_mut(), branch_state_map.as_ref())
                            {
                                part.profile.id_map_ms += *map_ms;
                            }
                            if compile_profile_enabled() {
                                eprintln!(
                                    "[glrmask/profile][branch_active_tokenizer] branch={}.l2p path={} selected={} source_states={} compact_states={} materialize_ms={:.3}",
                                    partition_label,
                                    if materialized.is_some() { "active_quotient" } else { "none" },
                                    materialized.is_some(),
                                    tokenizer.num_states(),
                                    materialized.as_ref().map_or(tokenizer.num_states(), |value| value.tokenizer.num_states()),
                                    materialized.as_ref().map_or(0.0, |value| value.build_ms),
                                );
                            }
                            (result, started_at.elapsed().as_secs_f64() * 1000.0)
                        }
                    },
                    || {
                        if split.single_tokens == 0 || combine_l1_single {
                            (None, 0.0)
                        } else {
                            let started_at = Instant::now();
                            let single_vocab = split.single_vocab(vocab);
                            let result = super::l1::build_l1_id_map_and_terminal_dwa_mode(
                                partition_label,
                                tokenizer,
                                &single_vocab,
                                terminal_coloring,
                                use_terminal_coloring,
                                ignore_terminal,
                                grammar,
                                &l2p_mask,
                                flat_trans,
                                l1_transitions_by_byte,
                                split_l1_initial_state_map,
                                None,
                                shared_l1_token_trie.as_deref(),
                                shared_l1_parent_order.as_deref(),
                                boundary_scope.is_some(),
                                id_map_only,
                            );
                            (result, started_at.elapsed().as_secs_f64() * 1000.0)
                        }
                    },
                );

                if compile_profile_enabled() {
                    eprintln!(
                        "[glrmask/profile][l2p_vocab_split] partition={} total_tokens={} adjacent_tokens={} boundary_tokens={} single_tokens={} irrelevant_tokens={} boundary_ms={:.3} single_ms={:.3}",
                        partition_label,
                        vocab.entries_map().len(),
                        split.adjacent_tokens,
                        split.boundary_tokens,
                        split.single_tokens,
                        split.irrelevant_tokens,
                        boundary_ms,
                        single_ms,
                    );
                }
                (
                    (boundary_result, boundary_ms),
                    (single_result, single_ms),
                    started_at.elapsed().as_secs_f64() * 1000.0,
                )
            } else {
                ((None, 0.0), (None, 0.0), 0.0)
            }
        },
    );
    let branch_build_wall_ms = branch_build_started_at.elapsed().as_secs_f64() * 1000.0;

    let post_branch_started_at = Instant::now();
    let (l1_pair, l1_ms) = l1_result;
    let ((l2p_pair, l2p_boundary_ms), (l2p_single_l1_pair, l2p_single_ms), l2p_ms) =
        l2p_result;
    let mut dominant_branch: Option<(f64, TerminalDwaPhaseProfile)> = None;
    if let Some(l1) = l1_pair.as_ref() {
        dominant_branch = Some((l1_ms, l1.profile));
    }
    if let Some(l2p) = l2p_pair.as_ref()
        && dominant_branch.is_none_or(|(current_ms, _)| l2p_boundary_ms > current_ms) {
            dominant_branch = Some((l2p_boundary_ms, l2p.profile));
        }
    if let Some(split_l1) = l2p_single_l1_pair.as_ref()
        && dominant_branch.is_none_or(|(current_ms, _)| l2p_single_ms > current_ms) {
            dominant_branch = Some((l2p_single_ms, split_l1.profile));
        }
    let dominant_branch_profile = if let Some((_, profile)) = dominant_branch {
        profile
    } else if speculative_hit {
        TerminalDwaPhaseProfile::default()
    } else {
        return (None, false);
    };
    let post_branch_ms = post_branch_started_at.elapsed().as_secs_f64() * 1000.0;

    let profile_bookkeeping_started_at = Instant::now();
    let mut partition_profile = dominant_branch_profile;
    partition_profile.id_map_ms += classify_ms;
    let profile_bookkeeping_ms =
        profile_bookkeeping_started_at.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_started_at.elapsed().as_secs_f64() * 1000.0;
    let accounted_wall_ms = pre_classify_setup_ms
        + classify_ms
        + routing_ms
        + branch_build_wall_ms
        + post_branch_ms
        + profile_bookkeeping_ms;
    let timing_residual_ms = (total_ms - accounted_wall_ms).max(0.0);

    // Under GLRMASK_DISABLE_MACRO_PARALLELISM these sibling branches are
    // intentionally measured serially, but production can run them in
    // parallel.  Report the recursively inferred critical path so a serial
    // profiling run does not tempt callers to treat the serial sum as the
    // abundant-core latency.
    let l2p_parallel_overhead_ms =
        (l2p_ms - l2p_boundary_ms - l2p_single_ms).max(0.0);
    let l2p_parallel_critical_path_ms = l2p_parallel_overhead_ms
        + l2p_boundary_ms.max(l2p_single_ms);
    let partition_parallel_overhead_ms = (total_ms - l1_ms - l2p_ms).max(0.0);
    let parallel_critical_path_ms = partition_parallel_overhead_ms
        + l1_ms.max(l2p_parallel_critical_path_ms);
    let dominant_branch = if l1_ms >= l2p_parallel_critical_path_ms {
        "l1"
    } else if l2p_boundary_ms >= l2p_single_ms {
        "l2p_boundary"
    } else {
        "l2p_nested_l1"
    };

    if compile_profile_enabled()
        || glrmask_invariant::env::var_os("GLRMASK_PROFILE_COMPILE_TOP").is_some()
    {
        eprintln!(
            "[glrmask/profile][partition] label={} vocab_tokens={} length0={} length1={} length2plus={} dominant_branch={} parallel_critical_path_ms={:.3} l2p_parallel_critical_path_ms={:.3} pre_classify_setup_ms={:.3} classify_ms={:.3} routing_ms={:.3} branch_build_wall_ms={:.3} l1_branch_wall_ms={:.3} l2p_branch_wall_ms={:.3} l2p_boundary_wall_ms={:.3} l2p_single_l1_wall_ms={:.3} post_branch_ms={:.3} profile_bookkeeping_ms={:.3} critical_path_id_map_ms={:.3} critical_path_terminal_dwa_ms={:.3} critical_path_compact_ms={:.3} critical_path_profile_ms={:.3} accounted_wall_ms={:.3} timing_residual_ms={:.3} total_ms={:.3}",
            partition_label,
            vocab.entries_map().len(),
            num_zero,
            num_one,
            num_two_plus,
            dominant_branch,
            parallel_critical_path_ms,
            l2p_parallel_critical_path_ms,
            pre_classify_setup_ms,
            classify_ms,
            routing_ms,
            branch_build_wall_ms,
            l1_ms,
            l2p_ms,
            l2p_boundary_ms,
            l2p_single_ms,
            post_branch_ms,
            profile_bookkeeping_ms,
            partition_profile.id_map_ms,
            partition_profile.terminal_dwa_ms,
            partition_profile.compact_ms,
            partition_profile.total_ms(),
            accounted_wall_ms,
            timing_residual_ms,
            total_ms,
        );
    }

    let result = PartitionTerminalDwas {
        l1: l1_pair,
        l2p: l2p_pair,
        l2p_single_l1: l2p_single_l1_pair,
        profile: partition_profile,
    };
    if !speculative_hit {
        debug_assert!(!result.is_empty());
    }
    (Some(result), speculative_hit)
}



/// Build a conservative exact vocabulary partition for one disjoint vocabulary
/// partition without constructing any terminal automaton.
///
/// L1 and split-off single-terminal behavior use the same exact projected
/// equivalence kernel as static compilation. Tokens that can cross an L2+
/// terminal boundary are deliberately kept singleton: this can make the result
/// finer than Static's final token quotient, but can never merge observably
/// different token behavior and avoids the expensive L2P automaton proof.
pub(super) fn build_partition_vocab_equivalence(
    partition_label: &str,
    tokenizer: &Tokenizer,
    vocab: &Vocab,
    terminal_coloring: &TerminalColoring,
    ignore_terminal: Option<TerminalID>,
    grammar: &AnalyzedGrammar,
    token_path_disallowed_follows: &Arc<BTreeMap<u32, BitSet>>,
    flat_trans: &Arc<[u32]>,
    initial_state_map: Option<&ManyToOneIdMap>,
    shared_classify_cache: Option<&super::classify::SharedClassifyCache>,
) -> Option<ManyToOneIdMap> {
    if vocab.is_empty() {
        return None;
    }
    let num_terminals = grammar.num_terminals;

    let terminal_path_lengths = classify_terminal_path_lengths(
        partition_label,
        tokenizer,
        vocab,
        token_path_disallowed_follows.as_ref(),
        num_terminals,
        shared_classify_cache,
    );
    let mut l1_mask = vec![false; num_terminals as usize];
    let mut l2p_mask = vec![false; num_terminals as usize];
    let mut has_l1 = false;
    let mut has_l2p = false;
    for (terminal, length) in terminal_path_lengths.iter().enumerate() {
        match length {
            TerminalPathLength::One => {
                l1_mask[terminal] = true;
                has_l1 = true;
            }
            TerminalPathLength::TwoPlus => {
                l2p_mask[terminal] = true;
                has_l2p = true;
            }
            TerminalPathLength::Zero => {}
        }
    }

    let shared_l1_token_trie = (has_l1 || has_l2p)
        .then(|| super::l1::prepared_l1_token_bounded_analysis_trie(vocab))
        .flatten();
    let l2p_vocab_split = (has_l2p && split_l2p_vocab_enabled()).then(|| {
        split_vocab_for_active_l2p_terminals(
            tokenizer,
            flat_trans,
            vocab,
            token_path_disallowed_follows,
            num_terminals,
            &l2p_mask,
            shared_classify_cache,
            shared_l1_token_trie.as_deref(),
        )
    });
    let has_split_l1 = l2p_vocab_split
        .as_ref()
        .is_some_and(|split| split.single_tokens != 0);
    let exact_l2p_selected = l2p_vocab_split.as_ref().is_some_and(|split| {
        split.boundary_tokens != 0
            && vocab_partition_exact_l2p_selected(
                partition_label,
                split.boundary_tokens,
                1_024,
            )
    });

    let l2p_terminal_count = l2p_mask.iter().filter(|&&active| active).count();
    let split_single_tokens = l2p_vocab_split.as_ref().map_or(0, |split| split.single_tokens);
    if compile_profile_enabled() {
        eprintln!(
            "[glrmask/profile][vocab_partition_route] partition={} tokens={} l1_terminals={} l2p_terminals={} split_single={} split_boundary={} exact_l2p={}",
            partition_label,
            vocab.len(),
            l1_mask.iter().filter(|&&active| active).count(),
            l2p_terminal_count,
            split_single_tokens,
            l2p_vocab_split.as_ref().map_or(0, |split| split.boundary_tokens),
            exact_l2p_selected,
        );
    }
    let combine_l1_single = partition_label == "p1"
        && has_l1
        && has_split_l1
        // When the boundary side will receive a full exact L2P quotient below,
        // folding the L2P terminals into this full-vocabulary L1 pass repeats
        // that work. Keep the true L1 family here and analyze the split L2P
        // single side separately instead.
        && !exact_l2p_selected
        && automatic_combine_l1_single(vocab.len(), split_single_tokens, l2p_terminal_count);
    let combined_l1_mask = combine_l1_single.then(|| {
        l1_mask
            .iter()
            .zip(&l2p_mask)
            .map(|(&l1, &l2p)| l1 || l2p)
            .collect::<Vec<_>>()
    });
    let l1_build_mask = combined_l1_mask.as_deref().unwrap_or(&l1_mask);
    let l1_transitions_by_byte = (has_l1 || has_split_l1)
        .then(|| {
            shared_classify_cache
                .and_then(|cache| cache.get())
                .map(|bytesets| bytesets.transitions_by_byte())
        })
        .flatten();

    let mut maps = Vec::<ManyToOneIdMap>::new();
    if has_l1 {
        let input = super::l1::implementations::BuildInput {
            partition_label,
            tokenizer,
            vocab,
            terminal_coloring,
            use_terminal_coloring: false,
            ignore_terminal,
            grammar,
            active_terminals: l1_build_mask,
            flat_trans,
            transitions_by_byte: l1_transitions_by_byte,
            initial_state_map,
            initial_state_domain_is_exact: false,
            shared_generic_nfa_topology: None,
            shared_generic_nfa_trie: None,
            subset_parent_order: None,
            id_map_only: false,
        };
        if let Some(result) = super::l1::implementations::build_projected_vocab_equivalence(input) {
            if compile_profile_enabled() {
                eprintln!(
                    "[glrmask/profile][vocab_partition_l1] partition={} kernel={} tokens={} classes={} prep_ms={:.3} scan_ms={:.3} compact_ms={:.3} total_ms={:.3}",
                    partition_label,
                    result.kernel,
                    vocab.len(),
                    result.token_classes,
                    result.prep_ms,
                    result.scan_ms,
                    result.compact_ms,
                    result.total_wall_ms,
                );
            }
            // With no L2+ terminals this L1 relation already covers the entire
            // character sub-vocabulary. Running it through
            // `common_refine_partition_maps` would hash every token again with
            // a one-element key and reconstruct the same partition.
            if !has_l2p {
                return Some(result.vocab_map);
            }
            maps.push(result.vocab_map);
        }
    }

    if let Some(split) = l2p_vocab_split.as_ref() {
        if split.boundary_tokens != 0 {
            let boundary_vocab = split.boundary_vocab(vocab);
            if exact_l2p_selected {
                let started = Instant::now();
                let (id_map, profile) =
                    super::l2p::equivalence_analysis::combined::analyze_equivalences_with_group_filter(
                        partition_label,
                        tokenizer,
                        &boundary_vocab,
                        token_path_disallowed_follows.as_ref(),
                        ignore_terminal,
                        true,
                        None,
                        Some(&l2p_mask),
                        None,
                        None,
                        0.0,
                        Some(flat_trans),
                        None,
                        initial_state_map,
                        false,
                        None,
                        None,
                        None,
                        shared_l1_token_trie.as_deref(),
                    );
                if compile_profile_enabled() {
                    eprintln!(
                        "[glrmask/profile][vocab_partition_l2p_exact] partition={} tokens={} classes={} total_ms={:.3} vocab_equiv_ms={:.3} exact_state_ms={:.3} analysis_view_ms={:.3}",
                        partition_label,
                        boundary_vocab.len(),
                        id_map.vocab_tokens.num_internal_ids(),
                        started.elapsed().as_secs_f64() * 1000.0,
                        profile.vocab_equiv_ms,
                        profile.exact_state_equiv_ms,
                        profile.analysis_view_build_ms,
                    );
                }
                maps.push(id_map.vocab_tokens);
            } else {
                maps.push(singleton_vocab_map(&boundary_vocab));
            }
        }
        if split.single_tokens != 0 && !combine_l1_single {
            let single_vocab = split.single_vocab(vocab);
            let input = super::l1::implementations::BuildInput {
                partition_label,
                tokenizer,
                vocab: &single_vocab,
                terminal_coloring,
                use_terminal_coloring: false,
                ignore_terminal,
                grammar,
                active_terminals: &l2p_mask,
                flat_trans,
                transitions_by_byte: l1_transitions_by_byte,
                initial_state_map,
                initial_state_domain_is_exact: false,
                shared_generic_nfa_topology: None,
                shared_generic_nfa_trie: None,
                subset_parent_order: None,
                id_map_only: false,
            };
            if let Some(result) = super::l1::implementations::build_projected_vocab_equivalence(input) {
                maps.push(result.vocab_map);
            }
        }
    } else if has_l2p {
        // Diagnostic configurations can disable the boundary/single split. Keep
        // the API exact by refusing to merge any token in that partition.
        maps.push(singleton_vocab_map(vocab));
    }

    let refine_started = Instant::now();
    let result = common_refine_partition_maps(vocab, &maps);
    if compile_profile_enabled() {
        eprintln!(
            "[glrmask/profile][vocab_partition_refine] partition={} maps={} total_ms={:.3}",
            partition_label,
            maps.len(),
            refine_started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Some(result)
}

fn singleton_vocab_map(vocab: &Vocab) -> ManyToOneIdMap {
    let mut original_to_internal = vec![u32::MAX; vocab.max_token_id() as usize + 1];
    let mut next = 0u32;
    for &token_id in vocab.entries_map().keys() {
        original_to_internal[token_id as usize] = next;
        next += 1;
    }
    ManyToOneIdMap::from_original_to_internal_allowing_unmapped(original_to_internal, next)
}

fn singleton_group_vocab_map(vocab: &Vocab) -> ManyToOneIdMap {
    let internal_to_originals = vocab
        .entries_map()
        .keys()
        .map(|&token_id| vec![token_id])
        .collect::<Vec<_>>();
    let representative_original_ids = vocab.entries_map().keys().copied().collect::<Vec<_>>();
    ManyToOneIdMap {
        original_to_internal: Vec::new(),
        internal_to_originals,
        representative_original_ids,
    }
}

fn common_refine_partition_maps(vocab: &Vocab, maps: &[ManyToOneIdMap]) -> ManyToOneIdMap {
    common_refine_partition_maps_impl(vocab, maps, false)
}

fn common_refine_partition_maps_impl(
    vocab: &Vocab,
    maps: &[ManyToOneIdMap],
    merge_uncovered: bool,
) -> ManyToOneIdMap {
    use rustc_hash::FxHashMap;
    if merge_uncovered {
        // The O2 vocab-only path carries partition results as class groups and
        // intentionally omits model-vocabulary-sized dense original->class
        // vectors. Reconstruct only the sparse per-partition membership needed
        // for this local common refinement, then keep the result grouped as
        // well. Class numbering follows token-id order, matching the historical
        // generic refinement.
        let memberships = maps
            .iter()
            .map(|map| {
                let mut membership = FxHashMap::<u32, u32>::default();
                for (class, originals) in map.internal_to_originals.iter().enumerate() {
                    for &token_id in originals {
                        membership.insert(token_id, class as u32);
                    }
                }
                membership
            })
            .collect::<Vec<_>>();
        let mut classes = FxHashMap::<Vec<u32>, u32>::default();
        let mut uncovered_class = None::<u32>;
        let mut internal_to_originals = Vec::<Vec<u32>>::new();
        let mut representative_original_ids = Vec::<u32>::new();
        for &token_id in vocab.entries_map().keys() {
            let mut key = Vec::with_capacity(memberships.len());
            let mut covered = false;
            for membership in &memberships {
                let class = membership.get(&token_id).copied().unwrap_or(u32::MAX);
                covered |= class != u32::MAX;
                key.push(class);
            }
            let class = if covered {
                *classes.entry(key).or_insert_with(|| {
                    let class = internal_to_originals.len() as u32;
                    internal_to_originals.push(Vec::new());
                    representative_original_ids.push(token_id);
                    class
                })
            } else {
                *uncovered_class.get_or_insert_with(|| {
                    let class = internal_to_originals.len() as u32;
                    internal_to_originals.push(Vec::new());
                    representative_original_ids.push(token_id);
                    class
                })
            };
            internal_to_originals[class as usize].push(token_id);
        }
        return ManyToOneIdMap {
            original_to_internal: Vec::new(),
            internal_to_originals,
            representative_original_ids,
        };
    }
    let force_generic = glrmask_invariant::env::var("GLRMASK_VOCAB_PARTITION_GENERIC_REFINE")
        .ok()
        .is_some_and(|value| {
            let value = value.trim();
            value.is_empty() || (value != "0" && !value.eq_ignore_ascii_case("false"))
        });
    // The specialized two-map paths preserve the historical conservative
    // singleton treatment for uncovered tokens.
    if !force_generic && maps.len() == 2 {
        let left_singleton = maps[0].internal_to_originals.iter().all(|class| class.len() == 1);
        let right_singleton = maps[1].internal_to_originals.iter().all(|class| class.len() == 1);
        let left_full = vocab.entries_map().keys().all(|&token_id| {
            maps[0]
                .original_to_internal
                .get(token_id as usize)
                .is_some_and(|&class| class != u32::MAX)
        });
        let right_full = vocab.entries_map().keys().all(|&token_id| {
            maps[1]
                .original_to_internal
                .get(token_id as usize)
                .is_some_and(|&class| class != u32::MAX)
        });
        if left_singleton && right_full {
            return refine_full_map_with_sparse_singletons(vocab, &maps[1], &maps[0]);
        }
        if right_singleton && left_full {
            return refine_full_map_with_sparse_singletons(vocab, &maps[0], &maps[1]);
        }
        let disjoint = vocab.entries_map().keys().all(|&token_id| {
            let left = maps[0]
                .original_to_internal
                .get(token_id as usize)
                .is_some_and(|&class| class != u32::MAX);
            let right = maps[1]
                .original_to_internal
                .get(token_id as usize)
                .is_some_and(|&class| class != u32::MAX);
            !(left && right)
        });
        if disjoint {
            return concatenate_disjoint_partition_maps(vocab, maps);
        }
    }
    let mut original_to_internal = vec![u32::MAX; vocab.max_token_id() as usize + 1];
    let mut classes = FxHashMap::<Vec<u32>, u32>::default();
    let mut next = 0u32;
    for &token_id in vocab.entries_map().keys() {
        let mut key = Vec::with_capacity(maps.len());
        let mut covered = false;
        for map in maps {
            let class = map
                .original_to_internal
                .get(token_id as usize)
                .copied()
                .unwrap_or(u32::MAX);
            covered |= class != u32::MAX;
            key.push(class);
        }
        let class = if covered {
            *classes.entry(key).or_insert_with(|| {
                let class = next;
                next += 1;
                class
            })
        } else {
            // An unobserved token is conservatively singleton rather than being
            // merged merely because no branch happened to map it.
            let class = next;
            next += 1;
            class
        };
        original_to_internal[token_id as usize] = class;
    }
    ManyToOneIdMap::from_original_to_internal_allowing_unmapped(original_to_internal, next)
}

fn refine_full_map_with_sparse_singletons(
    vocab: &Vocab,
    full: &ManyToOneIdMap,
    singleton: &ManyToOneIdMap,
) -> ManyToOneIdMap {
    let mut original_to_internal = vec![u32::MAX; vocab.max_token_id() as usize + 1];
    let mut internal_to_originals = Vec::<Vec<u32>>::new();
    let mut representative_original_ids = Vec::<u32>::new();
    for class in &full.internal_to_originals {
        let mut ordinary = Vec::new();
        for &token_id in class {
            let is_singleton = singleton
                .original_to_internal
                .get(token_id as usize)
                .is_some_and(|&mapped| mapped != u32::MAX);
            if is_singleton {
                let internal = internal_to_originals.len() as u32;
                original_to_internal[token_id as usize] = internal;
                representative_original_ids.push(token_id);
                internal_to_originals.push(vec![token_id]);
            } else {
                ordinary.push(token_id);
            }
        }
        if !ordinary.is_empty() {
            let internal = internal_to_originals.len() as u32;
            for &token_id in &ordinary {
                original_to_internal[token_id as usize] = internal;
            }
            representative_original_ids.push(ordinary[0]);
            internal_to_originals.push(ordinary);
        }
    }
    ManyToOneIdMap {
        original_to_internal,
        internal_to_originals,
        representative_original_ids,
    }
}

fn concatenate_disjoint_partition_maps(
    vocab: &Vocab,
    maps: &[ManyToOneIdMap],
) -> ManyToOneIdMap {
    let mut original_to_internal = vec![u32::MAX; vocab.max_token_id() as usize + 1];
    let mut internal_to_originals = Vec::<Vec<u32>>::new();
    let mut representative_original_ids = Vec::<u32>::new();
    for map in maps {
        for class in &map.internal_to_originals {
            let internal = internal_to_originals.len() as u32;
            for &token_id in class {
                debug_assert_eq!(original_to_internal[token_id as usize], u32::MAX);
                original_to_internal[token_id as usize] = internal;
            }
            if let Some(&representative) = class.first() {
                representative_original_ids.push(representative);
                internal_to_originals.push(class.clone());
            }
        }
    }
    for &token_id in vocab.entries_map().keys() {
        if original_to_internal[token_id as usize] == u32::MAX {
            let internal = internal_to_originals.len() as u32;
            original_to_internal[token_id as usize] = internal;
            representative_original_ids.push(token_id);
            internal_to_originals.push(vec![token_id]);
        }
    }
    ManyToOneIdMap {
        original_to_internal,
        internal_to_originals,
        representative_original_ids,
    }
}

#[cfg(test)]
mod tests {
    use glrmask_vocab::__private::VocabExt as _;
    use super::{
        automatic_combine_l1_single, automatic_structural_branch_tokenizer_selected,
        common_refine_partition_maps_impl, parse_vocab_partition_exact_l2p_override,
    };
    use crate::compiler::stages::equiv_types::ManyToOneIdMap;
    use crate::Vocab;

    #[test]
    fn sole_partial_vocab_family_still_covers_its_dead_tokens() {
        let vocab = Vocab::from_entries_unchecked(vec![(0,b"a".to_vec()),(1,b"b".to_vec()),
            (2,b"x".to_vec()),(3,b"y".to_vec())]);
        let partial = ManyToOneIdMap {
            original_to_internal: vec![0,1,u32::MAX,u32::MAX],
            internal_to_originals: vec![vec![0],vec![1]],
            representative_original_ids: vec![0,1],
        };
        let result = super::complete_partition_vocab_maps(&vocab, &[partial]).unwrap();
        assert_eq!(result.internal_to_originals, [vec![0],vec![1],vec![2,3]]);
        assert_eq!(result.representative_original_ids, [0,1,2]);
        let complete = super::complete_partition_vocab_maps(&vocab, std::slice::from_ref(&result)).unwrap();
        assert_eq!(complete.internal_to_originals,result.internal_to_originals);
    }

    #[test]
    fn vocab_map_only_refinement_merges_tokens_unobserved_by_every_branch() {
        let vocab = Vocab::from_entries_unchecked(vec![
            (0, b"a".to_vec()),
            (1, b"b".to_vec()),
            (2, b"x".to_vec()),
            (3, b"y".to_vec()),
        ]);
        let left = ManyToOneIdMap {
            original_to_internal: vec![0, 0, u32::MAX, u32::MAX],
            internal_to_originals: vec![vec![0, 1]],
            representative_original_ids: vec![0],
        };
        let right = ManyToOneIdMap {
            original_to_internal: vec![0, 1, u32::MAX, u32::MAX],
            internal_to_originals: vec![vec![0], vec![1]],
            representative_original_ids: vec![0, 1],
        };

        let merged = common_refine_partition_maps_impl(&vocab, &[left, right], true);
        assert!(
            merged.original_to_internal.is_empty(),
            "vocab-map-only refinement should stay in grouped form",
        );
        let class_for = |token_id| {
            merged
                .internal_to_originals
                .iter()
                .position(|class| class.contains(&token_id))
                .expect("every vocab token must appear in one grouped class")
        };
        assert_ne!(class_for(0), class_for(1));
        assert_eq!(class_for(2), class_for(3));
        assert_eq!(merged.num_internal_ids(), 3);
    }

    #[test]
    fn exact_l2p_override_accepts_global_and_partition_selectors() {
        assert!(parse_vocab_partition_exact_l2p_override("1", "p0"));
        assert!(parse_vocab_partition_exact_l2p_override("true", "p0"));
        assert!(!parse_vocab_partition_exact_l2p_override("0", "p0"));
        assert!(!parse_vocab_partition_exact_l2p_override("off", "p0"));
        assert!(parse_vocab_partition_exact_l2p_override("p0", "p0"));
        assert!(!parse_vocab_partition_exact_l2p_override("p0", "p7"));
        assert!(parse_vocab_partition_exact_l2p_override("p0, p7", "p7"));
        assert!(!parse_vocab_partition_exact_l2p_override("p1,p8", "p0"));
    }

    #[test]
    fn combines_large_split_single_vocab_and_separates_high_avoided_work() {
        assert!(!automatic_combine_l1_single(15_224, 64, 239));
        assert!(!automatic_combine_l1_single(15_224, 64, 121));

        assert!(automatic_combine_l1_single(15_518, 15_505, 291));
        assert!(automatic_combine_l1_single(15_518, 64, 73));
    }

    #[test]
    fn wide_text_l1_materialization_is_structurally_bounded() {
        assert!(automatic_structural_branch_tokenizer_selected(
            "p4.l1", 21_308, 187, 45_202,
        ));
        assert!(automatic_structural_branch_tokenizer_selected(
            "p4.l1", 21_310, 32, 60_874,
        ));
        assert!(automatic_structural_branch_tokenizer_selected(
            "p2.l1", 82_164, 34, 60_874,
        ));
        assert!(!automatic_structural_branch_tokenizer_selected(
            "p2.l1", 82_164, 12, 60_874,
        ));
        assert!(!automatic_structural_branch_tokenizer_selected(
            "p4.l1", 21_308, 159, 45_202,
        ));
        assert!(!automatic_structural_branch_tokenizer_selected(
            "p4.l1", 21_308, 187, 70_000,
        ));
        assert!(!automatic_structural_branch_tokenizer_selected(
            "p6.l1", 630, 189, 97_046,
        ));
    }

    #[test]
    fn long_horizon_p6_defers_to_direct_exact_analysis() {
        use super::automatic_branch_active_state_map_selected;

        assert!(!automatic_branch_active_state_map_selected(
            "p6.l1", 630, 189, 97_046,
        ));
        assert!(!automatic_branch_active_state_map_selected(
            "p6.l1", 630, 168, 97_046,
        ));
        assert!(!automatic_branch_active_state_map_selected(
            "p6.l1", 630, 223, 97_046,
        ));
        assert!(!automatic_branch_active_state_map_selected(
            "p6.l1", 630, 189, 40_000,
        ));
    }
}
