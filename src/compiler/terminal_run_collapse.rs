//! Collapse long same-terminal runs only after proving parser-effect stabilization.
//!
//! The final post-TI terminal automaton can contain vocabulary-length paths such
//! as `UNARY_OPERATOR^24`. Grammar follow admissibility alone cannot erase those
//! labels: each occurrence may still change the parser stack. For each terminal
//! with a long run, this pass compiles the parser automata for `T`, `T^2`, ...
//! and finds a power `k` where `E(T^k) = E(T^(k+1))`.
//!
//! `E(w)` is the set of stacks that can read `w`. It says nothing about the
//! stack that is left afterwards. A stack reads `T w` when reading `T` leaves a
//! stack in `E(w)`, so equality carries over to more `T`s in front:
//! `E(T^k) = E(T^n)` for every `n >= k`, and `E(u T^k) = E(u T^n)` for every `u`.
//! It doesn't carry over to anything behind the run: with `nt a = ("b" a "b")*`
//! every number of `b`s can be read, but only an even number can be followed by
//! what comes after `a`. So only a run that ends its word is shortened, and a
//! run with another terminal behind it keeps its length.
//!
//! The rewritten weighted terminal NWA is then determinized and minimized
//! before parser-DWA composition.

use std::collections::{BTreeMap, VecDeque};
use rustc_hash::FxHashMap;
use glrmask_invariant::Instant;

use crate::automata::weighted::determinize::determinize;
use crate::automata::weighted::dwa::DWA;
use crate::automata::weighted::minimize::minimize;
use crate::automata::weighted::equivalence::find_difference;
use crate::automata::weighted::nwa::{NWA, NWAState};
use crate::automata::weighted::terminal_automaton::TerminalAutomaton;
use crate::compiler::glr::analysis::AnalyzedGrammar;
use crate::compiler::glr::table::GLRTable;
use crate::compiler::stages::equiv_types::{InternalIdMap, MappedArtifact};
use crate::compiler::stages::id_map_and_terminal_dwa::types::TerminalDwaFamilies;
use crate::compiler::stages::parser_dwa::build_parser_dwa_from_terminal_dwa_with_precomputed_templates;
use crate::compiler::stages::templates::Templates;
use crate::ds::weight::Weight;
use crate::grammar::flat::TerminalID;
use crate::Vocab;

const MIN_CANDIDATE_RUN: u8 = 8;
const MAX_DISCOVERED_RUN: u8 = 8;
const MAX_CERTIFIED_CAP: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RunMode {
    /// Not in a run of a capped terminal.
    None,
    /// In a run that is no longer than its cap, so nothing is decided yet.
    Capped { terminal: TerminalID, count: u8 },
    /// In a longer run with another terminal still to come. Keeps every label,
    /// and can't end here.
    Kept { terminal: TerminalID },
    /// In a longer run that ends the word. Erases every label beyond the cap.
    Erased { terminal: TerminalID },
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TerminalRunCollapseProfile {
    pub candidate_terminals: usize,
    pub certified_terminals: usize,
    pub states_before: usize,
    pub states_after: usize,
    pub transitions_before: usize,
    pub transitions_after: usize,
    pub certificate_ms: f64,
    pub rewrite_ms: f64,
}

fn dwa_to_nwa(dwa: &DWA) -> NWA {
    let states = dwa
        .states()
        .iter()
        .map(|state| NWAState {
            final_weight: state.final_weight.clone(),
            transitions: state
                .transitions
                .iter()
                .map(|(&label, (target, weight))| (label, vec![(*target, weight.clone())]))
                .collect(),
            epsilons: Vec::new(),
        })
        .collect();
    NWA::from_parts(states, vec![dwa.start_state()])
}

fn as_nwa(automaton: &TerminalAutomaton) -> NWA {
    match automaton {
        TerminalAutomaton::Dwa(dwa) => dwa_to_nwa(dwa),
        TerminalAutomaton::TokenDeterministicNwa(nwa)
        | TerminalAutomaton::EpsilonNwa(nwa) => nwa.clone(),
    }
}

fn terminal_power(terminal: TerminalID, exponent: usize) -> TerminalAutomaton {
    let mut dwa = DWA::new(1, 0);
    let mut state = dwa.start_state();
    for _ in 0..exponent {
        let next = dwa.add_state();
        dwa.add_transition(state, terminal as i32, next, Weight::all());
        state = next;
    }
    dwa.set_final_weight(state, Weight::all());
    TerminalAutomaton::Dwa(dwa)
}

/// Every state that can be reached from `starts` through live epsilons, `starts`
/// included. `seen` holds the round in which each state was last visited.
fn close_over_epsilons(nwa: &NWA, states: &mut Vec<u32>, seen: &mut [u32], round: u32) {
    let mut kept = 0;
    for index in 0..states.len() {
        let state_id = states[index];
        if seen
            .get_mut(state_id as usize)
            .is_some_and(|seen| std::mem::replace(seen, round) != round)
        {
            states[kept] = state_id;
            kept += 1;
        }
    }
    states.truncate(kept);
    let mut next = 0;
    while next < states.len() {
        for (target, weight) in &nwa.states()[states[next] as usize].epsilons {
            if !weight.is_empty()
                && seen
                    .get_mut(*target as usize)
                    .is_some_and(|seen| std::mem::replace(seen, round) != round)
            {
                states.push(*target);
            }
        }
        next += 1;
    }
}

/// The longest run of each terminal on a path from a start state, counted up to
/// `MAX_DISCOVERED_RUN`.
///
/// One terminal's runs depend only on its own transitions and the epsilons, so
/// each terminal is followed by itself, one label a round.
fn repeated_label_maxima(automaton: &TerminalAutomaton) -> BTreeMap<TerminalID, u8> {
    let nwa = as_nwa(automaton);
    let states = nwa.states();
    let mut readers = BTreeMap::<i32, Vec<u32>>::new();
    let mut reached = vec![false; states.len()];
    let mut queue = nwa.start_states().to_vec();
    while let Some(state_id) = queue.pop() {
        let Some(reached) = reached.get_mut(state_id as usize) else {
            continue;
        };
        if std::mem::replace(reached, true) {
            continue;
        }
        let state = &states[state_id as usize];
        let live = |(target, weight): &(u32, Weight)| (!weight.is_empty()).then_some(*target);
        queue.extend(state.epsilons.iter().filter_map(live));
        for (&label, targets) in state.transitions.range(0..) {
            readers.entry(label).or_default().push(state_id);
            queue.extend(targets.iter().filter_map(live));
        }
    }

    let mut seen = vec![0u32; states.len()];
    let mut round = 0u32;
    let mut after = Vec::<u32>::new();
    readers
        .into_iter()
        .map(|(label, mut readers)| {
            let mut run = 1u8;
            while run < MAX_DISCOVERED_RUN {
                after.clear();
                for &reader in &readers {
                    for (target, weight) in &states[reader as usize].transitions[&label] {
                        if !weight.is_empty() {
                            after.push(*target);
                        }
                    }
                }
                round += 1;
                close_over_epsilons(&nwa, &mut after, &mut seen, round);
                readers.clear();
                readers.extend(after.iter().copied().filter(|&state_id| {
                    states[state_id as usize].transitions.contains_key(&label)
                }));
                if readers.is_empty() {
                    break;
                }
                run += 1;
            }
            (label as TerminalID, run)
        })
        .collect()
}

fn parser_effect_for_power(
    terminal: TerminalID,
    exponent: usize,
    table: &GLRTable,
    grammar: &AnalyzedGrammar,
    templates: &Templates,
    vocab: &Vocab,
    id_map: &InternalIdMap,
) -> DWA {
    let terminal_dwa = terminal_power(terminal, exponent);
    build_parser_dwa_from_terminal_dwa_with_precomputed_templates(
        table,
        grammar,
        &terminal_dwa,
        templates,
        vocab,
        id_map,
        false,
    )
}

fn effects_equal(left: &DWA, right: &DWA, context: &str) -> bool {
    find_difference(left, right)
        .unwrap_or_else(|error| panic!("{context}: {error}"))
        .is_none()
}

fn certify_caps(
    candidates: &BTreeMap<TerminalID, u8>,
    table: &GLRTable,
    grammar: &AnalyzedGrammar,
    templates: &Templates,
    vocab: &Vocab,
    id_map: &InternalIdMap,
) -> BTreeMap<TerminalID, u8> {
    let mut caps = BTreeMap::new();
    // A compact direct-regular table has admission rows but no executable
    // actions. Its separate automaton drives commits, while this certificate
    // builder consumes table actions/templates. Empty effect results here mean
    // the proof is unavailable, not that repeated terminal effects stabilize.
    if grammar.direct_regular_automaton.is_some() && table.action.is_empty() {
        return caps;
    }
    for (&terminal, &max_run) in candidates {
        if max_run < MIN_CANDIDATE_RUN {
            continue;
        }

        // Equality of consecutive powers carries over to every larger power:
        // T^(n+1) can be read when reading one T leaves a stack that can read
        // T^n. Build one additional power as a defensive check against mistakes
        // in the effect construction or equivalence routine.
        let max_exponent = usize::from(max_run)
            .clamp(3, MAX_CERTIFIED_CAP + 2);
        let mut previous = parser_effect_for_power(
            terminal, 1, table, grammar, templates, vocab, id_map,
        );
        let verify_stabilization = cfg!(debug_assertions)
            || crate::env::var_os("GLRMASK_VERIFY_TERMINAL_RUN_CERTIFICATES").is_some();
        let mut pending_cap = None;

        for exponent in 2..=max_exponent {
            let current = parser_effect_for_power(
                terminal,
                exponent,
                table,
                grammar,
                templates,
                vocab,
                id_map,
            );
            let equal = effects_equal(
                &previous,
                &current,
                "terminal-run parser-effect certificate comparison failed",
            );

            if let Some(cap) = pending_cap.take() {
                if equal {
                    caps.insert(terminal, cap as u8);
                    break;
                }
                // Consecutive equality should be stable under composition. If
                // the defensive confirmation fails, reject that candidate and
                // continue searching rather than applying an unsound rewrite.
            } else {
                let cap = exponent - 1;
                if equal && cap <= MAX_CERTIFIED_CAP && usize::from(max_run) > cap {
                    if !verify_stabilization {
                        caps.insert(terminal, cap as u8);
                        break;
                    }
                    pending_cap = Some(cap);
                }
            }

            previous = current;
        }
    }
    caps
}

/// The states from which more of `terminal` can be followed by another label.
fn states_before_another_label(source: &NWA, terminal: TerminalID) -> Vec<bool> {
    let count = source.states().len();
    let mut result = vec![false; count];
    let mut sources = vec![Vec::<u32>::new(); count];
    let mut queue = Vec::new();
    for (state_id, state) in source.states().iter().enumerate() {
        for (target, weight) in &state.epsilons {
            if !weight.is_empty() {
                sources[*target as usize].push(state_id as u32);
            }
        }
        for (&label, targets) in &state.transitions {
            for (target, _) in targets.iter().filter(|(_, weight)| !weight.is_empty()) {
                if label == terminal as i32 {
                    sources[*target as usize].push(state_id as u32);
                } else if !result[state_id] {
                    result[state_id] = true;
                    queue.push(state_id as u32);
                }
            }
        }
    }
    while let Some(state_id) = queue.pop() {
        for &from in &sources[state_id as usize] {
            if !std::mem::replace(&mut result[from as usize], true) {
                queue.push(from);
            }
        }
    }
    result
}

/// Shorten the runs that end a word to their caps. All other words stay.
fn cap_runs(automaton: &TerminalAutomaton, caps: &BTreeMap<TerminalID, u8>) -> DWA {
    let source = as_nwa(automaton);
    let before_another_label = caps
        .keys()
        .map(|&terminal| (terminal, states_before_another_label(&source, terminal)))
        .collect::<BTreeMap<_, _>>();
    let mut result = NWA::new(0, 0);
    let mut product_ids = FxHashMap::<(u32, RunMode), u32>::default();
    let mut queue = VecDeque::<(u32, RunMode)>::new();

    let get_or_create = |source_state: u32,
                         mode: RunMode,
                         result: &mut NWA,
                         product_ids: &mut FxHashMap<(u32, RunMode), u32>,
                         queue: &mut VecDeque<(u32, RunMode)>|
     -> u32 {
        if let Some(&existing) = product_ids.get(&(source_state, mode)) {
            return existing;
        }
        let id = result.add_state();
        if !matches!(mode, RunMode::Kept { .. })
            && let Some(final_weight) = source.states()[source_state as usize].final_weight.clone()
        {
            result.set_final_weight(id, final_weight);
        }
        product_ids.insert((source_state, mode), id);
        queue.push_back((source_state, mode));
        id
    };

    let mut starts = Vec::new();
    for &source_start in source.start_states() {
        starts.push(get_or_create(
            source_start,
            RunMode::None,
            &mut result,
            &mut product_ids,
            &mut queue,
        ));
    }
    result.set_start_states(starts);

    while let Some((source_state, mode)) = queue.pop_front() {
        let from = product_ids[&(source_state, mode)];
        let state = &source.states()[source_state as usize];

        for (target, weight) in &state.epsilons {
            if weight.is_empty() {
                continue;
            }
            if let RunMode::Kept { terminal } = mode
                && !before_another_label[&terminal][*target as usize]
            {
                continue;
            }
            let to = get_or_create(
                *target,
                mode,
                &mut result,
                &mut product_ids,
                &mut queue,
            );
            result.add_epsilon(from, to, weight.clone());
        }

        for (&label, targets) in &state.transitions {
            // The modes after this label. `Erased` drops the label.
            let next_modes = match mode {
                RunMode::Capped { terminal, count } if label == terminal as i32 => {
                    if count < caps[&terminal] {
                        [Some(RunMode::Capped { terminal, count: count + 1 }), None]
                    } else {
                        [Some(RunMode::Kept { terminal }), Some(RunMode::Erased { terminal })]
                    }
                }
                RunMode::Kept { terminal } if label == terminal as i32 => [Some(mode), None],
                RunMode::Erased { terminal } if label == terminal as i32 => [Some(mode), None],
                RunMode::Erased { .. } => [None, None],
                _ => {
                    let terminal = TerminalID::try_from(label).ok();
                    let next = match terminal.filter(|terminal| caps.contains_key(terminal)) {
                        Some(terminal) => RunMode::Capped { terminal, count: 1 },
                        None => RunMode::None,
                    };
                    [Some(next), None]
                }
            };
            for next_mode in next_modes.into_iter().flatten() {
                for (target, weight) in targets {
                    if weight.is_empty() {
                        continue;
                    }
                    if let RunMode::Kept { terminal } = next_mode
                        && !before_another_label[&terminal][*target as usize]
                    {
                        continue;
                    }
                    let to = get_or_create(
                        *target,
                        next_mode,
                        &mut result,
                        &mut product_ids,
                        &mut queue,
                    );
                    if matches!(next_mode, RunMode::Erased { .. }) {
                        result.add_epsilon(from, to, weight.clone());
                    } else {
                        result.add_transition(from, label, to, weight.clone());
                    }
                }
            }
        }
    }

    let determinized = determinize(&result)
        .expect("certified terminal-run rewrite determinization failed");
    minimize(&determinized)
}

pub(crate) fn collapse_certified_terminal_runs(
    families: &mut TerminalDwaFamilies,
    table: &GLRTable,
    grammar: &AnalyzedGrammar,
    templates: &Templates,
    vocab: &Vocab,
) -> TerminalRunCollapseProfile {
    if crate::env::var_os("GLRMASK_DISABLE_CERTIFIED_TERMINAL_RUN_COLLAPSE").is_some() {
        return TerminalRunCollapseProfile::default();
    }
    let Some(l2p) = families.l2p.as_ref() else {
        return TerminalRunCollapseProfile::default();
    };
    let before = l2p.artifact().stats();
    let candidates = repeated_label_maxima(l2p.artifact())
        .into_iter()
        .filter(|(_, max_run)| *max_run >= MIN_CANDIDATE_RUN)
        .collect::<BTreeMap<_, _>>();
    if candidates.is_empty() {
        return TerminalRunCollapseProfile {
            states_before: before.states,
            states_after: before.states,
            transitions_before: before.transitions,
            transitions_after: before.transitions,
            ..TerminalRunCollapseProfile::default()
        };
    }

    let certificate_started_at = Instant::now();
    let caps = certify_caps(
        &candidates,
        table,
        grammar,
        templates,
        vocab,
        l2p.id_map(),
    );
    let certificate_ms = certificate_started_at.elapsed().as_secs_f64() * 1000.0;
    if caps.is_empty() {
        return TerminalRunCollapseProfile {
            candidate_terminals: candidates.len(),
            states_before: before.states,
            states_after: before.states,
            transitions_before: before.transitions,
            transitions_after: before.transitions,
            certificate_ms,
            ..TerminalRunCollapseProfile::default()
        };
    }

    let rewrite_started_at = Instant::now();
    let family = families.l2p.take().expect("L2P family checked above");
    let (automaton, id_map) = family.into_parts();
    let rewritten = cap_runs(&automaton, &caps);
    let after = rewritten.stats();
    let after_states = after.states;
    let after_transitions = after.transitions;
    families.l2p = Some(MappedArtifact::new(
        TerminalAutomaton::Dwa(rewritten),
        id_map,
    ));
    let rewrite_ms = rewrite_started_at.elapsed().as_secs_f64() * 1000.0;

    if crate::env::var_os("GLRMASK_PROFILE_COMPILE").is_some()
        || crate::env::var_os("GLRMASK_DEBUG_CERTIFIED_TERMINAL_RUNS").is_some()
    {
        eprintln!(
            "[glrmask/profile][certified_terminal_runs] candidates={:?} caps={:?} states={}->{} transitions={}->{} certificate_ms={:.3} rewrite_ms={:.3}",
            candidates,
            caps,
            before.states,
            after_states,
            before.transitions,
            after_transitions,
            certificate_ms,
            rewrite_ms,
        );
    }

    TerminalRunCollapseProfile {
        candidate_terminals: candidates.len(),
        certified_terminals: caps.len(),
        states_before: before.states,
        states_after: after_states,
        transitions_before: before.transitions,
        transitions_after: after_transitions,
        certificate_ms,
        rewrite_ms,
    }
}


#[cfg(test)]
mod tests {
    use glrmask_vocab::__private::VocabExt as _;
    use super::*;
    use crate::compiler::glr::analysis::AnalyzedGrammar;
    use crate::compiler::stages::equiv_types::ManyToOneIdMap;
    use crate::compiler::stages::templates::characterize::characterize_terminals_profiled;
    use crate::grammar::ast::lower;
    use crate::grammar::glrm::from_glrm;

    fn word_automaton(labels: &[i32], epsilon_after: Option<usize>) -> TerminalAutomaton {
        let mut nwa = NWA::new(0, 0);
        let start = nwa.add_state();
        nwa.set_start_states(vec![start]);
        let mut state = start;
        for (index, &label) in labels.iter().enumerate() {
            if epsilon_after == Some(index) {
                let next = nwa.add_state();
                nwa.add_epsilon(state, next, Weight::all());
                state = next;
            }
            let next = nwa.add_state();
            nwa.add_transition(state, label, next, Weight::all());
            state = next;
        }
        nwa.set_final_weight(state, Weight::all());
        TerminalAutomaton::EpsilonNwa(nwa)
    }

    /// The definition: every state with the label read last and the length of
    /// its run.
    fn repeated_label_maxima_by_product(automaton: &TerminalAutomaton) -> BTreeMap<TerminalID, u8> {
        let nwa = as_nwa(automaton);
        let mut maxima = BTreeMap::<TerminalID, u8>::new();
        let mut queue = VecDeque::<(u32, Option<TerminalID>, u8)>::new();
        let mut seen = std::collections::HashSet::<(u32, Option<TerminalID>, u8)>::new();
        for &start in nwa.start_states() {
            queue.push_back((start, None, 0));
        }

        while let Some((state_id, last, run)) = queue.pop_front() {
            if !seen.insert((state_id, last, run)) {
                continue;
            }
            let Some(state) = nwa.states().get(state_id as usize) else {
                continue;
            };
            for (target, weight) in &state.epsilons {
                if !weight.is_empty() {
                    queue.push_back((*target, last, run));
                }
            }
            for (&label, targets) in &state.transitions {
                if label < 0 {
                    continue;
                }
                let terminal = label as TerminalID;
                let next_run = if last == Some(terminal) {
                    run.saturating_add(1).min(MAX_DISCOVERED_RUN)
                } else {
                    1
                };
                maxima
                    .entry(terminal)
                    .and_modify(|existing| *existing = (*existing).max(next_run))
                    .or_insert(next_run);
                for (target, weight) in targets {
                    if !weight.is_empty() {
                        queue.push_back((*target, Some(terminal), next_run));
                    }
                }
            }
        }
        maxima
    }

    #[test]
    fn longest_runs_match_the_walk_over_states_and_runs() {
        let mut random = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |bound: u64| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random % bound
        };
        let mut lengths = std::collections::BTreeSet::new();
        for case in 0..2_000 {
            let states = 1 + below(12) as u32;
            let mut nwa = NWA::new(0, 0);
            for _ in 0..states {
                nwa.add_state();
            }
            nwa.set_start_states(vec![below(states.into()) as u32]);
            for _ in 0..below(4 * u64::from(states)) {
                let from = below(states.into()) as u32;
                // Runs of a middling length need automata without cycles.
                let to = match case % 2 {
                    0 => below(states.into()) as u32,
                    _ => from + 1 + below(2) as u32,
                };
                if to >= states {
                    continue;
                }
                let weight = if below(8) == 0 { Weight::empty() } else { Weight::all() };
                match below(6) {
                    0 => nwa.add_epsilon(from, to, weight),
                    label => nwa.add_transition(from, label as i32 / 2, to, weight),
                }
            }
            let automaton = TerminalAutomaton::EpsilonNwa(nwa);
            let maxima = repeated_label_maxima(&automaton);
            assert_eq!(maxima, repeated_label_maxima_by_product(&automaton));
            lengths.extend(maxima.into_values());
        }
        assert_eq!(lengths, (1..=MAX_DISCOVERED_RUN).collect());
    }

    fn identity_id_map() -> InternalIdMap {
        InternalIdMap {
            tokenizer_states: ManyToOneIdMap {
                original_to_internal: vec![0],
                internal_to_originals: vec![vec![0]],
                representative_original_ids: vec![0],
            },
            vocab_tokens: ManyToOneIdMap {
                original_to_internal: vec![0],
                internal_to_originals: vec![vec![0]],
                representative_original_ids: vec![0],
            },
            deferred_vocab_singleton_original_ids: None,
        }
    }

    #[test]
    fn compact_regular_admission_table_cannot_certify_parser_effects() {
        let mut source=String::from("start: r0\n");
        for i in 0..30 { source.push_str(&format!("r{i}: \"a\" r{}\n",i+1)); }
        source.push_str("r30: \"b\"\n");
        let named=crate::import::parse_lark_to_named(&source).unwrap();
        let flat=lower(&named).unwrap();
        let grammar=AnalyzedGrammar::from_grammar_def(&flat);
        assert!(grammar.direct_regular_automaton.is_some());
        let table=GLRTable::build(&grammar);
        assert!(table.action.is_empty(), "fixture must use the compact admission table");
        let vocab=Vocab::from_entries_unchecked(vec![(0,b"a".to_vec())]);
        let caps=certify_caps(&BTreeMap::from([(0,8)]), &table,&grammar,
            &Templates::default(),&vocab,&identity_id_map());
        assert!(caps.is_empty(), "missing execution effects cannot prove stabilization");
    }

    #[test]
    fn bounded_repeat_certifies_only_after_the_language_is_exhausted() {
        let named = from_glrm(
            r#"
start start;
t A = "a";
t B = "b";
nt item = A | B;
nt start = item item? item?;
"#,
        )
        .unwrap();
        let grammar_def = lower(&named).unwrap();
        let grammar = AnalyzedGrammar::from_grammar_def(&grammar_def);
        let table = GLRTable::build(&grammar);
        let (characterizations, _) = characterize_terminals_profiled(&table, &grammar);
        let templates = Templates::from_characterizations(&characterizations);
        let vocab = Vocab::from_entries_unchecked(vec![(0, b"a".to_vec())]);
        let terminal_a = (0..grammar.num_terminals)
            .find(|&terminal| grammar.terminal_display_name(terminal) == "A")
            .expect("terminal A");

        let caps = certify_caps(
            &BTreeMap::from([(terminal_a, 8)]),
            &table,
            &grammar,
            &templates,
            &vocab,
            &identity_id_map(),
        );

        assert_eq!(caps.get(&terminal_a), Some(&4));
    }

    /// The words of `alphabet` up to `depth` labels that `automaton` reads.
    fn words(automaton: &DWA, alphabet: &[i32], depth: usize) -> Vec<Vec<i32>> {
        let mut all = vec![Vec::new()];
        let mut from = 0;
        for _ in 0..depth {
            let to = all.len();
            for index in from..to {
                for &label in alphabet {
                    let mut word = all[index].clone();
                    word.push(label);
                    all.push(word);
                }
            }
            from = to;
        }
        all.retain(|word| !automaton.eval_word(word).is_empty());
        all
    }

    #[test]
    fn a_run_that_ends_the_word_is_shortened() {
        let source = word_automaton(&[8, 7, 7, 7, 7], None);
        let rewritten = cap_runs(&source, &BTreeMap::from([(7, 2)]));
        assert_eq!(words(&rewritten, &[7, 8], 6), [vec![8, 7, 7]]);
    }

    #[test]
    fn a_run_before_another_terminal_keeps_its_length() {
        let source = word_automaton(&[7, 7, 7, 7, 8, 7, 7, 7], None);
        let rewritten = cap_runs(&source, &BTreeMap::from([(7, 2)]));
        assert_eq!(words(&rewritten, &[7, 8], 9), [vec![7, 7, 7, 7, 8, 7, 7]]);
    }

    #[test]
    fn two_capped_terminals_are_counted_apart() {
        let source = word_automaton(&[7, 7, 7, 8, 8, 8], None);
        let rewritten = cap_runs(&source, &BTreeMap::from([(7, 1), (8, 1)]));
        assert_eq!(words(&rewritten, &[7, 8], 7), [vec![7, 7, 7, 8]]);
    }

    #[test]
    fn epsilon_edges_do_not_reset_a_certified_run() {
        let source = word_automaton(&[7, 7, 7], Some(1));
        let rewritten = cap_runs(&source, &BTreeMap::from([(7, 2)]));
        assert_eq!(words(&rewritten, &[7], 4), [vec![7, 7]]);
    }

    /// Every word of a branching automaton: 7^n for 1 <= n <= 6, and 7^n 8 for
    /// odd n only, so that a run shortened in the middle would show.
    #[test]
    fn short_and_long_runs_of_one_automaton() {
        let mut nwa = NWA::new(0, 0);
        let states = (0..7).map(|_| nwa.add_state()).collect::<Vec<_>>();
        let end = nwa.add_state();
        nwa.set_final_weight(end, Weight::all());
        nwa.set_start_states(vec![states[0]]);
        for n in 1..7 {
            nwa.add_transition(states[n - 1], 7, states[n], Weight::all());
            nwa.set_final_weight(states[n], Weight::all());
            if n % 2 == 1 {
                nwa.add_transition(states[n], 8, end, Weight::all());
            }
        }
        let rewritten =
            cap_runs(&TerminalAutomaton::EpsilonNwa(nwa), &BTreeMap::from([(7, 2)]));
        assert_eq!(
            words(&rewritten, &[7, 8], 7),
            [
                vec![7],
                vec![7, 7],
                vec![7, 8],
                vec![7, 7, 7, 8],
                vec![7, 7, 7, 7, 7, 8],
            ],
        );
    }
}
