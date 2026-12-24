//! Transitions as runs of bytes that lead to one place.

use std::ops::Range;

use super::Tokenizer;

/// Reads the transitions of many states. States that share their classes of
/// bytes are read by class and not by byte.
pub struct TransitionRuns<'a> {
    tokenizer: &'a Tokenizer,
    /// The states that share the classes read last.
    states: Range<u32>,
    /// Their classes as runs of bytes (first, last, class), in order of the bytes.
    runs: Vec<(u8, u8, u8)>,
    /// The same runs in order of the classes, and where each class starts.
    by_class: Vec<(u8, u8, u8)>,
    starts: Vec<u32>,
    /// By class, for the state being read. `NONE` in between.
    targets: [u32; 256],
}

const NONE: u32 = u32::MAX;

/// Call `f` with these runs, neighbours that lead to one place joined.
fn join(runs: impl Iterator<Item = (u8, u8, u32)>, mut f: impl FnMut(u8, u8, u32)) {
    let mut open = None::<(u8, u8, u32)>;
    for (first, last, target) in runs {
        match &mut open {
            Some((_, end, to)) if *to == target && *end + 1 == first => *end = last,
            _ => {
                if let Some((first, last, to)) = open.replace((first, last, target)) {
                    f(first, last, to);
                }
            }
        }
    }
    if let Some((first, last, to)) = open {
        f(first, last, to);
    }
}

impl Tokenizer {
    /// A reader for the transitions of many states.
    pub fn transition_runs(&self) -> TransitionRuns<'_> {
        TransitionRuns {
            tokenizer: self,
            states: 0..0,
            runs: Vec::new(),
            by_class: Vec::new(),
            starts: Vec::new(),
            targets: [NONE; 256],
        }
    }
}

impl TransitionRuns<'_> {
    /// Call `f` with the first byte, the last byte and the target of every run of
    /// bytes that lead from `state` to one place, in order. For states of the
    /// automaton itself, not for virtual ones.
    pub fn each(&mut self, state: u32, f: impl FnMut(u8, u8, u32)) {
        let tokenizer = self.tokenizer;
        if let Some((bytes, targets)) =
            tokenizer.packed_runtime_transitions.as_ref().and_then(|packed| packed.row(state))
        {
            let target = |index| targets.get(index).expect("a row has a target for each byte");
            let row = bytes.iter().enumerate().map(|(index, &byte)| (byte, byte, target(index)));
            return join(row, f);
        }
        if tokenizer.packed_runtime_transition_segment_for_state(state).is_some() {
            let row = tokenizer.transitions_from(state).map(|(byte, target)| (byte, byte, target));
            return join(row, f);
        }
        if let Some(segment) = tokenizer.compressed_segment_for_state(state) {
            let offset = segment.state_offset;
            self.enter(offset..offset + segment.state_count, &segment.class_members);
            let local = (state - offset) as usize;
            let row = segment.row_offsets[local] as usize..segment.row_offsets[local + 1] as usize;
            let entry = |index| {
                (segment.entries.classes[index], offset + segment.entries.targets[index])
            };
            return self.by_class(row, entry, f);
        }
        if let Some(segment) = tokenizer.packed_compressed_segment_for_state(state) {
            let offset = segment.state_offset;
            self.enter(offset..offset + segment.state_count, &segment.class_members);
            let Some((start, end)) = segment.row_range(state) else { return };
            let classes = segment.classes.as_slice();
            let entry = |index| {
                let delta = segment.delta(index).expect("an entry has a target");
                (classes[index], state.wrapping_add_signed(delta))
            };
            return self.by_class(start..end, entry, f);
        }
        if let Some(state) = tokenizer.dfa.states().get(state as usize) {
            join(state.transitions.iter().map(|(byte, &target)| (byte, byte, target)), f);
        }
    }

    /// Get ready for states with these classes.
    fn enter(&mut self, states: Range<u32>, members: &[Box<[u8]>]) {
        if self.states == states {
            return;
        }
        self.states = states;
        let mut class_of = [None::<u8>; 256];
        for (members, class) in members.iter().zip(0..=u8::MAX) {
            for &byte in members {
                class_of[usize::from(byte)] = Some(class);
            }
        }
        self.runs.clear();
        for (class, byte) in class_of.into_iter().zip(0..=u8::MAX) {
            let Some(class) = class else { continue };
            match self.runs.last_mut() {
                Some((_, last, known)) if *known == class && *last + 1 == byte => *last = byte,
                _ => self.runs.push((byte, byte, class)),
            }
        }
        self.by_class.clone_from(&self.runs);
        self.by_class.sort_unstable_by_key(|&(first, _, class)| (class, first));
        self.starts.clear();
        for class in 0..=members.len() {
            let start = self.by_class.partition_point(|&(_, _, known)| usize::from(known) < class);
            self.starts.push(start as u32);
        }
    }

    fn by_class(
        &mut self, entries: Range<usize>, entry: impl Fn(usize) -> (u8, u32),
        f: impl FnMut(u8, u8, u32),
    ) {
        // Most states inside a word go on with one class.
        if entries.len() == 1 {
            let (class, target) = entry(entries.start);
            let class = usize::from(class);
            let runs = self.starts[class] as usize..self.starts[class + 1] as usize;
            return join(self.by_class[runs].iter().map(|&(first, last, _)| (first, last, target)), f);
        }
        for index in entries.clone() {
            let (class, target) = entry(index);
            self.targets[usize::from(class)] = target;
        }
        let runs = self.runs.iter().map(|&(first, last, class)| {
            (first, last, self.targets[usize::from(class)])
        });
        join(runs.filter(|&(_, _, target)| target != NONE), f);
        for index in entries {
            self.targets[usize::from(entry(index).0)] = NONE;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::{
        CompressedTransitionEntries, CompressedTransitionSegment, Tokenizer, artifact_serde,
    };
    use super::NONE;
    use crate::automata::lexer::dfa::DFA;
    use crate::ds::bitset::BitSet;

    /// State 0 is plain, 1 to 4 share four classes, 5 and 6 share one.
    fn mixed() -> Tokenizer {
        let mut dfa = DFA::new(7);
        dfa.ensure_group_capacity(1);
        for state in 0..7 {
            let mut futures = BitSet::new(1);
            futures.set(0);
            dfa.overwrite_state_metadata(state, BitSet::new(1), futures);
        }
        for byte in b'a'..=b'f' {
            dfa.add_transition(0, byte, 1);
        }
        dfa.add_transition(0, b'g', 5);
        dfa.add_transition(0, u8::MAX, 1);
        let segment = |state_offset, members: Vec<Vec<u8>>, rows: &[&[(u8, u32)]]| {
            let mut byte_to_class = vec![u8::MAX; 256];
            for (class, members) in members.iter().enumerate() {
                for &byte in members {
                    byte_to_class[usize::from(byte)] = class as u8;
                }
            }
            let mut row_offsets = vec![0];
            for row in rows {
                row_offsets.push(row_offsets.last().unwrap() + row.len() as u32);
            }
            let (classes, targets) = rows.iter().copied().flatten().copied().unzip();
            let expanded = rows.iter().copied().flatten();
            CompressedTransitionSegment {
                state_offset,
                state_count: rows.len() as u32,
                byte_to_class: Arc::from(byte_to_class),
                expanded_transition_count: expanded.map(|&(class, _)| members[usize::from(class)].len()).sum(),
                class_members: members.into_iter().map(Vec::into_boxed_slice).collect(),
                row_offsets: Arc::from(row_offsets),
                entries: CompressedTransitionEntries::from_parts(classes, targets),
            }
        };
        let words = vec![
            (b'0'..=b'9').chain(b'a'..=b'f').collect(),
            (b'g'..=b'z').collect(),
            vec![b'A', b'C', u8::MAX],
            vec![b'B', 0],
        ];
        let words = segment(1, words, &[
            &[(0, 1), (1, 1), (2, 2), (3, 2)],
            &[(2, 3)],
            &[],
            &[(0, 0), (1, 3), (3, 0)],
        ]);
        let rest = segment(5, vec![(0..=u8::MAX).collect()], &[&[(0, 1)], &[(0, 1)]]);
        Tokenizer::from_parts_with_compressed_transitions(dfa, 1, None, vec![words, rest])
    }

    #[test]
    fn runs_are_the_rows_of_every_kind_of_storage() {
        let owned = mixed();
        let packed = artifact_serde::build_huge_bytes(&owned);
        let packed = packed.map(|bytes| artifact_serde::from_fast_bytes(&bytes).unwrap());
        let segments = artifact_serde::from_fast_bytes(&artifact_serde::to_segment_bytes(&owned));
        for tokenizer in [Some(owned), packed, segments.ok()].into_iter().flatten() {
            let mut reader = tokenizer.transition_runs();
            // Back and forth between the segments as well.
            for state in (0..7).chain([1, 5, 2, 6, 0, 4]) {
                let mut row = [NONE; 256];
                let mut before = None::<(u8, u32)>;
                reader.each(state, |first, last, to| {
                    assert!(first <= last);
                    if let Some((end, target)) = before.replace((last, to)) {
                        assert!(end < first && (end + 1 < first || target != to), "runs must be joined");
                    }
                    row[usize::from(first)..=usize::from(last)].fill(to);
                });
                assert_eq!(row, *tokenizer.transition_row(state), "state {state}");
            }
        }
    }
}
