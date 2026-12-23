//! How far plain text gets in each lexer state.
//!
//! Plain text is what a JSON string holds without escapes: every printable ASCII
//! character but `"` and `\`, and every other character from U+0080 on. In many
//! states any plain text survives, but by many ways: each word of a string of at
//! most a hundred words is another state, and so is each digit of a hash that may
//! start anywhere. So there is no one way to follow. But the states that such
//! text can lead to are known when the constraint is made, and with them how many
//! bytes can be read before one could be lost.

use super::{Bytes, GROUP_BYTES, NONE, Plan, REST_BYTES, RESET, Shape, within};
use crate::runtime::compact_walk::{ASCII_GROUP, ASCII_GROUPS, lead_phase, phase_rest};

/// The groups of plain characters.
pub(in super::super) const PLAIN_GROUPS: u64 = {
    let mut groups = (1 << ASCII_GROUPS) - 1;
    let other = [0, b'\t', b'\n', b'\r', b'"', b'\\', 127];
    let mut at = 0;
    while at < other.len() {
        groups &= !(1 << ASCII_GROUP[other[at] as usize]);
        at += 1;
    }
    groups
};

/// The bytes that plain characters start with.
const PLAIN_BYTES: Bytes = {
    let mut bytes = [0; 4];
    let mut group = 0;
    while group < ASCII_GROUPS {
        if PLAIN_GROUPS >> group & 1 != 0 {
            bytes[0] |= GROUP_BYTES[group][0];
            bytes[1] |= GROUP_BYTES[group][1];
        }
        group += 1;
    }
    let mut byte = 0xC2usize;
    while byte <= 0xF4 {
        bytes[byte / 64] |= 1 << (byte % 64);
        byte += 1;
    }
    bytes
};

/// A state that no plain text is known to survive.
const LOST: u8 = 0;
/// Any plain text does.
const ANY: u8 = u8::MAX;

/// What a shape does with plain text.
enum Reads {
    /// Some of it is lost.
    No,
    /// It takes the rest of a character, in this phase if there is only one.
    Rest(Option<u8>),
    /// Between two characters: the classes that take plain bytes, and the phase
    /// after them.
    Plain(Vec<(u8, u8)>),
}

impl Reads {
    fn new(shape: &Shape, bytes: &[Bytes]) -> Self {
        let bytes = &bytes[shape.first as usize..][..shape.classes as usize];
        let live: Bytes = std::array::from_fn(|index| !bytes[0][index]);
        if let Some(phase) = (1..8).find(|&phase| REST_BYTES[phase] == live) {
            return Self::Rest((phase > 3).then_some(phase as u8));
        }
        if !within(&PLAIN_BYTES, &live) {
            return Self::No;
        }
        let mut classes = Vec::<(u8, u8)>::new();
        for byte in 0..=u8::MAX {
            if PLAIN_BYTES[usize::from(byte) / 64] >> (byte % 64) & 1 == 0 {
                continue;
            }
            let class = shape.class[usize::from(byte)];
            let phase = lead_phase(byte).unwrap_or(0);
            match classes.iter().find(|&&(known, _)| known == class) {
                Some(&(_, known)) if known != phase => return Self::No,
                Some(_) => {}
                None => classes.push((class, phase)),
            }
        }
        Self::Plain(classes)
    }
}

impl Plan {
    /// Find out how far plain text gets in every state.
    pub(super) fn follow_plain_text(&mut self) {
        let shapes = &self.shapes;
        let reads =
            shapes.shapes.iter().map(|shape| Reads::new(shape, &shapes.bytes)).collect::<Vec<_>>();
        if reads.iter().all(|reads| !matches!(reads, Reads::Plain(_))) {
            return;
        }
        for state in 0..self.states.len() {
            self.states[state].phase = self.phase(&reads, state as u32, 3).unwrap_or(0);
        }
        // Each state that plain text survives for a byte, unless it goes on to
        // one that it does not survive in at all, and where it goes.
        let mut ways = Vec::<(u32, u32)>::new();
        let mut plain = vec![LOST; self.states.len()];
        for (state, number) in self.states.iter().zip(0u32..) {
            if number == RESET {
                continue;
            }
            let start = ways.len();
            let mut go = |class: u8, phase: u8| {
                let to = self.targets[state.targets as usize + usize::from(class)];
                if to == NONE || to == RESET {
                    return false;
                }
                ways.push((to, number));
                let after = &self.states[to as usize];
                (after.phase, after.ahead, after.ignored_ahead)
                    == (phase, state.ahead, state.ignored_ahead)
            };
            let survives = match &reads[state.shape as usize] {
                Reads::No => false,
                Reads::Plain(classes) => classes.iter().all(|&(class, phase)| go(class, phase)),
                Reads::Rest(_) => {
                    let (_, _, phase) = phase_rest(state.phase);
                    let classes = shapes.shapes[state.shape as usize].classes as u8;
                    state.phase != 0 && (1..classes).all(|class| go(class, phase))
                }
            };
            if survives {
                plain[number as usize] = ANY;
            } else {
                ways.truncate(start);
            }
        }
        // Those lost at once make the states before them lost a byte later, and
        // so on, up to the length of a token.
        ways.sort_unstable();
        ways.dedup();
        let mut found = Vec::new();
        for &(to, from) in &ways {
            if plain[to as usize] == LOST && plain[from as usize] == ANY {
                plain[from as usize] = 1;
                found.push(from);
            }
        }
        let mut at = 0;
        while let Some(&to) = found.get(at) {
            at += 1;
            let more = (plain[to as usize] + 1).min(ANY - 1);
            let start = ways.partition_point(|&(known, _)| known < to);
            for &(_, from) in ways[start..].iter().take_while(|&&(known, _)| known == to) {
                if plain[from as usize] == ANY {
                    plain[from as usize] = more;
                    found.push(from);
                }
            }
        }
        for (state, plain) in self.states.iter_mut().zip(plain) {
            state.plain = plain;
        }
    }

    /// The [phase](`phase_rest`) of the character that a state is in, `None`
    /// when it may be in several.
    fn phase(&self, reads: &[Reads], state: u32, depth: usize) -> Option<u8> {
        let state = &self.states[state as usize];
        let Reads::Rest(phase) = reads[state.shape as usize] else {
            return Some(0);
        };
        if phase.is_some() {
            return phase;
        }
        let classes = self.shapes.shapes[state.shape as usize].classes as usize;
        let mut after = None;
        for &to in &self.targets[state.targets as usize + 1..][..classes - 1] {
            let phase = if depth == 0 { None } else { self.phase(reads, to, depth - 1) }?;
            if *after.get_or_insert(phase) != phase {
                return None;
            }
        }
        after.filter(|&after| after < 3).map(|after| after + 1)
    }
}
