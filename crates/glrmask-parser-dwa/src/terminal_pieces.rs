//! Compose the parser NWA of a deep terminal automaton in pieces, from its end.
//!
//! A token of 96 dashes is a path of up to 96 terminals. In one piece, each of
//! them gets its own copy of its template, and the pushes of a copy cancel
//! through all the copies behind it. That work grows much faster than the path.
//! The stacks that can read the rest of the token soon stop changing, though,
//! so there is little to know about them.
//!
//! The level of a terminal state is the number of terminals on its longest path
//! to an end. Every `LEVELS_IN_A_PIECE` levels make a piece. Each state where a
//! path enters a lower piece is an entry of that piece. The lowest piece is
//! solved first: the NWA from its entries on is composed, its pushes are
//! cancelled, and it is determinized and minimized. The pieces above then link
//! to the small NWA of each entry.
//!
//! The entries of a piece share most of their states, so they are solved in one
//! automaton that reads the number of an entry first, as if it were a label.
//! Each entry then gets its own part, with only the tokens that can reach it.
//! Wider weights would multiply the states of the whole parser automaton.
//!
//! The language stays the same. An NWA whose pushes are cancelled reads the same
//! stacks for the same tokens as before, whatever is composed in front of it.
//! Determinizing and minimizing treat DEFAULT as an ordinary label here, so they
//! keep every word of labels. Subtracting the final weights only takes away
//! tokens that are accepted already.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use rustc_hash::FxHashMap;

use super::{
    append_branch_fragment, append_bundle_redirecting_finals, determinize_with_supports, dwa_to_nwa,
    subtract_final_weights_from_outgoing_dwa_impl, StateSummaries,
};
use crate::automata::weighted::dwa::DWA;
use crate::automata::weighted::minimize::{minimize_owned, reverse_hashcons_owned};
use crate::automata::weighted::nwa::{NwaBody, NWA};
use crate::compiler::glr::table::{GLRTable, GlrTableConstruction};
use crate::compiler::stages::resolve_negatives::resolve_negative_codes_in_nwa;
use crate::compiler::stages::templates::Templates;
use crate::ds::weight::{ScopedWeightOpCache, Weight};

const LEVELS_IN_A_PIECE: u32 = 6;

/// Trial only: `GLRMASK_PIECE_LEVELS`.
fn levels_in_a_piece() -> u32 {
    glrmask_invariant::env::var("GLRMASK_PIECE_LEVELS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(LEVELS_IN_A_PIECE)
}

/// A terminal automaton with fewer levels stays in one piece.
const MIN_LEVELS: u32 = 2 * LEVELS_IN_A_PIECE;

/// The entries of each piece, lowest piece first, or `None` if the terminal
/// automaton stays in one piece.
pub(super) fn plan(summaries: &StateSummaries, productive: &[bool]) -> Option<Vec<Vec<u32>>> {
    let levels = levels(summaries, productive)?;
    let state_ids = (0..levels.len() as u32)
        .filter(|&state_id| productive[state_id as usize])
        .collect::<Vec<_>>();
    if state_ids.iter().map(|&state_id| levels[state_id as usize]).max()? < MIN_LEVELS {
        return None;
    }
    let size = levels_in_a_piece();
    let piece = |state_id: u32| levels[state_id as usize] / size;
    // Trial only: entries of the lowest piece from this level on are solved too.
    let lowest = glrmask_invariant::env::var("GLRMASK_PIECES_LOWEST_FROM")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(size);
    let mut entries = Vec::new();
    for state_id in state_ids {
        for (target, _) in live_targets(summaries, productive, state_id) {
            // The lowest piece is short, so it can be copied where it is used.
            if levels[target as usize] >= lowest && piece(target) < piece(state_id) {
                entries.push(target);
            }
        }
    }
    entries.sort_unstable_by_key(|&state_id| (piece(state_id), state_id));
    entries.dedup();
    let pieces = entries
        .chunk_by(|&left, &right| piece(left) == piece(right))
        .map(<[u32]>::to_vec)
        .collect::<Vec<_>>();
    (!pieces.is_empty()).then_some(pieces)
}

/// The targets of a state from which an end can be reached, each with the
/// number of terminals on the way there.
fn live_targets(
    summaries: &StateSummaries,
    productive: &[bool],
    state_id: u32,
) -> Vec<(u32, u32)> {
    let is_live = |target: u32| productive.get(target as usize).copied().unwrap_or(false);
    let state = &summaries.states[state_id as usize];
    let epsilons = state
        .epsilon_branches
        .iter()
        .filter(|(target, weight)| !weight.is_empty() && is_live(*target))
        .map(|(target, _)| (*target, 0));
    let branches = state
        .branches
        .iter()
        .filter(|branch| {
            is_live(branch.target)
                && summaries.bundle_accepts.get(branch.bundle_id).copied().unwrap_or(false)
        })
        .map(|branch| (branch.target, 1));
    epsilons.chain(branches).collect()
}

/// The level of each productive state. `None` if the automaton has a cycle.
fn levels(summaries: &StateSummaries, productive: &[bool]) -> Option<Vec<u32>> {
    struct Visit {
        state_id: u32,
        targets: Vec<(u32, u32)>,
        next: usize,
        level: u32,
    }
    const UNSEEN: u32 = u32::MAX;
    const OPEN: u32 = u32::MAX - 1;

    let visit = |state_id| Visit {
        state_id,
        targets: live_targets(summaries, productive, state_id),
        next: 0,
        level: 0,
    };
    let mut levels = vec![UNSEEN; summaries.states.len()];
    let mut open = Vec::new();
    for root in 0..summaries.states.len() as u32 {
        if !productive[root as usize] || levels[root as usize] != UNSEEN {
            continue;
        }
        levels[root as usize] = OPEN;
        open.push(visit(root));
        while let Some(current) = open.last_mut() {
            let Some(&(target, terminals)) = current.targets.get(current.next) else {
                levels[current.state_id as usize] = current.level;
                open.pop();
                continue;
            };
            match levels[target as usize] {
                // Its level is read when it is finished.
                UNSEEN => {
                    levels[target as usize] = OPEN;
                    open.push(visit(target));
                }
                OPEN => return None,
                level => {
                    current.level = current.level.max(level + terminals);
                    current.next += 1;
                }
            }
        }
    }
    Some(levels)
}

pub(super) struct PieceComposer<'a> {
    summaries: &'a StateSummaries,
    productive: &'a [bool],
    templates: &'a Templates,
    table: &'a GLRTable,
    /// The template automata of the bundles, built when they are first used.
    bundles: Vec<Option<Arc<NWA>>>,
    solved: FxHashMap<u32, NWA>,
    /// Trial only: the bundles with the weight left out, by their terminals.
    shapes: FxHashMap<Vec<u32>, Arc<NWA>>,
}

impl<'a> PieceComposer<'a> {
    pub(super) fn new(
        summaries: &'a StateSummaries,
        productive: &'a [bool],
        templates: &'a Templates,
        table: &'a GLRTable,
        bundles: Vec<Option<Arc<NWA>>>,
    ) -> Self {
        Self { summaries, productive, templates, table, bundles, solved: FxHashMap::default(), shapes: FxHashMap::default() }
    }

    /// The number of states of all solved automata together.
    pub(super) fn solved_states(&self) -> usize {
        self.solved.values().map(|solved| solved.states().len()).sum()
    }

    /// The template automata, to be freed by the caller.
    pub(super) fn into_bundles(self) -> Vec<Option<Arc<NWA>>> {
        self.bundles
    }

    /// Solve the entries of a piece. The pieces below it are already solved.
    pub(super) fn solve(&mut self, entries: &[u32]) {
        // The number of an entry has to be a label that a stack can have.
        for entries in entries.chunks(self.table.num_states.max(1) as usize) {
            self.solve_together(entries);
        }
    }

    fn solve_together(&mut self, entries: &[u32]) {
        let is_set = |name: &str| glrmask_invariant::env::var_os(name).is_some();
        let hashcons_only = !is_set("GLRMASK_PIECES_SHARED_MINIMIZE");
        let hashcons_first = is_set("GLRMASK_PIECES_HASHCONS_FIRST");
        let minimize_cut = is_set("GLRMASK_PIECES_CUT_MINIMIZE");
        let mut times = vec![Instant::now()];
        let mut nwa = self.compose(entries);
        let composed = nwa.states().len();
        times.push(Instant::now());
        resolve_negative_codes_in_nwa(
            &mut nwa,
            self.table.construction == GlrTableConstruction::ExperimentalCoreMerged,
        );
        let entry_starts = nwa.start_states().to_vec();
        assert_eq!(entry_starts.len(), entries.len(), "every entry has a start state");
        let start = nwa.add_state();
        for (number, entry_start) in entry_starts.into_iter().enumerate() {
            nwa.add_transition(start, number as i32, entry_start, Weight::all());
        }
        nwa.set_start_states(vec![start]);
        times.push(Instant::now());

        let mut shared = determinize_with_supports(&nwa, Some(self.table.num_states)).dwa;
        times.push(Instant::now());
        subtract_final_weights_from_outgoing_dwa_impl(&mut shared, false);
        times.push(Instant::now());
        let determinized = shared.states().len();
        let shared = if hashcons_only || hashcons_first { reverse_hashcons_owned(shared) } else { shared };
        let hashconsed = shared.states().len();
        let shared = if hashcons_only { shared } else { minimize_owned(shared) };
        let order = topological_order(&shared);
        times.push(Instant::now());
        let mut weight_ops = ScopedWeightOpCache::default();
        let (mut cut_ms, mut cut_minimize_ms, mut cut_states, mut kept_states) = (0.0, 0.0, 0, 0);
        let numbers = &shared.states()[shared.start_state() as usize].transitions;
        for (number, &entry) in entries.iter().enumerate() {
            let solved = match numbers.get(&(number as i32)) {
                Some((first, tokens)) => {
                    let started = Instant::now();
                    let part = cut(&shared, order.as_ref(), *first, tokens, &mut weight_ops);
                    cut_ms += started.elapsed().as_secs_f64() * 1000.0;
                    cut_states += part.states().len();
                    let started = Instant::now();
                    let part = if minimize_cut { minimize_owned(part) } else { reverse_hashcons_owned(part) };
                    cut_minimize_ms += started.elapsed().as_secs_f64() * 1000.0;
                    kept_states += part.states().len();
                    dwa_to_nwa(&part)
                }
                None => NWA::new(0, 0),
            };
            self.solved.insert(entry, solved);
        }
        times.push(Instant::now());
        if super::compile_profile_enabled() {
            let ms = times
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).as_secs_f64() * 1000.0)
                .collect::<Vec<_>>();
            eprintln!(
                "[glrmask/profile][piece] entries={} composed={composed} determinized={determinized} hashconsed={hashconsed} shared={} cut_states={cut_states} kept_states={kept_states} compose={:.1} resolve={:.1} determinize={:.1} subtract={:.1} minimize={:.1} parts={:.1} cut={cut_ms:.1} cut_minimize={cut_minimize_ms:.1}",
                entries.len(), shared.states().len(), ms[0], ms[1], ms[2], ms[3], ms[4], ms[5],
            );
        }
    }

    /// The parser NWA from `roots` on, down to the solved states.
    pub(super) fn compose(&mut self, roots: &[u32]) -> NWA {
        fn continuation(
            state_id: u32,
            arena: &mut NWA,
            continuations: &mut FxHashMap<u32, u32>,
            open: &mut Vec<u32>,
        ) -> u32 {
            *continuations.entry(state_id).or_insert_with(|| {
                open.push(state_id);
                arena.add_state()
            })
        }

        let summaries = self.summaries;
        let productive = self.productive;
        let is_live = |target: u32| productive.get(target as usize).copied().unwrap_or(false);
        let mut arena = NWA::new(0, 0);
        let mut continuations = FxHashMap::<u32, u32>::default();
        let mut open = Vec::new();
        let mut fragments = FxHashMap::<(usize, u32), NwaBody>::default();
        let share = glrmask_invariant::env::var_os("GLRMASK_SHARE_TEMPLATES").is_some();
        let mut shared_fragments = FxHashMap::<(Vec<u32>, u32), NwaBody>::default();
        let mut copies = rustc_hash::FxHashSet::<(usize, u32)>::default();
        let mut shapes = rustc_hash::FxHashSet::<(Vec<u32>, u32)>::default();
        let mut counts = [0usize; 5];
        let starts: Vec<u32> = roots
            .iter()
            .map(|&root| continuation(root, &mut arena, &mut continuations, &mut open))
            .collect();

        while let Some(state_id) = open.pop() {
            let from = continuations[&state_id];
            if let Some(solved) = self.solved.get(&state_id) {
                for start in arena.append_with_body(solved).start_states {
                    arena.add_epsilon(from, start, Weight::all());
                }
                continue;
            }

            let state = &summaries.states[state_id as usize];
            if let Some(final_weight) =
                state.final_weight.as_ref().filter(|weight| !weight.is_empty())
            {
                arena.set_final_weight(from, final_weight.clone());
            }
            for (target, weight) in &state.epsilon_branches {
                if weight.is_empty() || !is_live(*target) {
                    continue;
                }
                let to = continuation(*target, &mut arena, &mut continuations, &mut open);
                arena.add_epsilon(from, to, weight.clone());
            }
            for branch in &state.branches {
                if !is_live(branch.target)
                    || !summaries.bundle_accepts.get(branch.bundle_id).copied().unwrap_or(false)
                {
                    continue;
                }
                let bundle = &summaries.unique_bundles[branch.bundle_id];
                let mut weights = bundle.values();
                let same = weights.next().filter(|first| {
                    weights.all(|weight| weight.ptr_key() == first.ptr_key())
                });
                let shape = same.map(|_| bundle.keys().copied().collect::<Vec<_>>());
                let before = arena.states().len();
                let known_copy = !copies.insert((branch.bundle_id, branch.target));
                let known_shape = shape
                    .as_ref()
                    .is_some_and(|shape| !shapes.insert((shape.clone(), branch.target)));
                let (entry_weight, body) = match (share, same, shape) {
                    (true, Some(weight), Some(shape)) => {
                        let key = (shape, branch.target);
                        if !shared_fragments.contains_key(&key) {
                            let to = continuation(
                                branch.target, &mut arena, &mut continuations, &mut open,
                            );
                            let all = key.0.iter().map(|&t| (t, Weight::all())).collect();
                            let templates = self.templates;
                            let built = self
                                .shapes
                                .entry(key.0.clone())
                                .or_insert_with(|| Arc::new(templates.build_bundle(&all)));
                            let body = append_bundle_redirecting_finals(&mut arena, built, to);
                            shared_fragments.insert(key.clone(), body);
                        }
                        (weight.clone(), &shared_fragments[&key])
                    }
                    _ => {
                        let key = (branch.bundle_id, branch.target);
                        if !fragments.contains_key(&key) {
                            let to = continuation(
                                branch.target, &mut arena, &mut continuations, &mut open,
                            );
                            let Some(body) = append_branch_fragment(
                                &mut arena,
                                summaries,
                                self.templates,
                                &mut self.bundles,
                                branch.bundle_id,
                                to,
                                false,
                                None,
                            ) else {
                                continue;
                            };
                            fragments.insert(key, body);
                        }
                        (Weight::all(), &fragments[&key])
                    }
                };
                let added = arena.states().len() - before;
                if !known_copy {
                    counts[0] += 1;
                    counts[1] += added;
                    if same.is_some() {
                        counts[2] += 1;
                        if known_shape {
                            counts[3] += 1;
                            counts[4] += added;
                        }
                    }
                }
                for &start in &body.start_states {
                    arena.add_epsilon(from, start, entry_weight.clone());
                }
            }
        }
        if super::compile_profile_enabled() {
            eprintln!(
                "[glrmask/profile][piece_copies] share={share} copies={} copied_states={} one_weight={} known_shape={} known_shape_states={}",
                counts[0], counts[1], counts[2], counts[3], counts[4],
            );
        }
        arena.set_start_states(starts);
        arena
    }
}

/// The place of every state in an order where edges only lead forward, and the
/// states in that order.
struct Order {
    places: Vec<u32>,
    states: Vec<u32>,
}

/// `None` if the automaton has a cycle.
fn topological_order(shared: &DWA) -> Option<Order> {
    let mut incoming = vec![0u32; shared.states().len()];
    for state in shared.states() {
        for (target, _) in state.transitions.values() {
            incoming[*target as usize] += 1;
        }
    }
    let mut open = (0..incoming.len() as u32)
        .filter(|&state_id| incoming[state_id as usize] == 0)
        .collect::<VecDeque<_>>();
    let mut places = vec![0; incoming.len()];
    let mut states = Vec::with_capacity(incoming.len());
    while let Some(state_id) = open.pop_front() {
        places[state_id as usize] = states.len() as u32;
        states.push(state_id);
        for (target, _) in shared.states()[state_id as usize].transitions.values() {
            incoming[*target as usize] -= 1;
            if incoming[*target as usize] == 0 {
                open.push_back(*target);
            }
        }
    }
    (states.len() == places.len()).then_some(Order { places, states })
}

/// The part of `shared` from `first` on that `tokens` can reach.
fn cut(
    shared: &DWA,
    order: Option<&Order>,
    first: u32,
    tokens: &Weight,
    weight_ops: &mut ScopedWeightOpCache,
) -> DWA {
    let Some(order) = order else {
        // Tokens that the first state doesn't let through reach nothing.
        let mut whole = shared.clone();
        whole.set_start_state(first);
        let state = &mut whole.states_mut()[first as usize];
        state.final_weight = state.final_weight.as_ref().map(|weight| weight.intersection(tokens));
        let transitions = state
            .transitions
            .iter()
            .map(|(&label, (target, weight))| (label, (*target, weight.intersection(tokens))))
            .filter(|(_, (_, weight))| !weight.is_empty())
            .collect();
        state.transitions = transitions;
        return whole;
    };
    let mut part = DWA::new(0, 0);
    // The states that are reached and not done, by place: the number in `part`
    // and the tokens on each edge into the state.
    let mut open = BTreeMap::from([(
        order.places[first as usize],
        (part.start_state(), vec![tokens.clone()]),
    )]);
    while let Some((place, (from, arriving))) = open.pop_first() {
        let tokens = match arriving.as_slice() {
            [tokens] => tokens.clone(),
            all => weight_ops.union_all(all),
        };
        let state = &shared.states()[order.states[place as usize] as usize];
        if let Some(final_weight) = &state.final_weight {
            let final_weight = weight_ops.intersection(&tokens, final_weight);
            if !final_weight.is_empty() {
                part.set_final_weight(from, final_weight);
            }
        }
        for (&label, (target, weight)) in &state.transitions {
            let weight = weight_ops.intersection(&tokens, weight);
            if weight.is_empty() {
                continue;
            }
            let (to, arriving) = open
                .entry(order.places[*target as usize])
                .or_insert_with(|| (part.add_state(), Vec::new()));
            arriving.push(weight.clone());
            part.add_transition(from, label, *to, weight);
        }
    }
    part
}
