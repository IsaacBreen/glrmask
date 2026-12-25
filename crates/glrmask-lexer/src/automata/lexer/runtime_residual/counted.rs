//! Counted strings, for walks that read a few bytes ahead.
//!
//! The strings of `prefix character{min,max} suffix` that also match a pattern
//! have an exact lexer state for every number of characters read. But while
//! both limits are further away than a walk reads, that number changes nothing.
//! Here a state can go without it, and then all those states are one.

use smallvec::SmallVec;

use super::*;

/// The number of characters of a state that goes without one.
const NO_COUNT: u16 = u16::MAX;

/// A state of a [`CountedLexer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CountedState {
    pattern: u16,
    place: Place,
    /// Characters read, kept only between the prefix and the suffix.
    count: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// So many bytes of the prefix have been read.
    Prefix(u16),
    /// In this state of a character. State 0 is between two characters.
    Character(u16),
    /// So many bytes of the suffix have been read.
    Suffix(u16),
    Done,
}

impl CountedState {
    /// Different for different states of one lexer. The top byte is zero.
    #[inline]
    pub fn key(self) -> u64 {
        let (kind, at) = match self.place {
            Place::Prefix(at) => (0, at),
            Place::Character(at) => (1, at),
            Place::Suffix(at) => (2, at),
            Place::Done => (3, 0),
        };
        kind << 48 | u64::from(at) << 32 | u64::from(self.pattern) << 16 | u64::from(self.count)
    }

    /// This state without its number of characters. It reads the same strings
    /// of up to [`CountedLexer::slack`] bytes, and at least one.
    pub fn without_count(self) -> Self {
        Self { count: NO_COUNT, ..self }
    }
}

/// The lexer of one terminal that counts its characters.
#[derive(Debug, Clone)]
pub struct CountedLexer {
    terminal: TerminalID,
    root_state: u32,
    stepper: DirectCoordinateStepper,
    /// Bytes that no state tells apart: the first of them, then all.
    classes: Box<[(u8, [u64; 4])]>,
    /// The pattern states that can still finish, by number of characters read.
    open: Arc<Vec<BitSet>>,
    /// From `min` to this number of characters `open` does not change.
    same_until: usize,
}

impl CountedLexer {
    /// `None` when the runtime is not of this kind.
    pub(in super::super) fn new(runtime: &VirtualResidualRuntime) -> Option<Self> {
        let stepper = runtime.direct_coordinate_stepper.clone()?;
        let mut store = runtime.store.lock().ok()?;
        if store.body_boundary_future_by_completed.is_none() {
            let open = store.liveness_oracle.as_ref()?.body_boundary_future_sets()?;
            store.body_boundary_future_by_completed = Some(Arc::new(open));
        }
        let open = Arc::clone(store.body_boundary_future_by_completed.as_ref()?);
        let fits = |len: usize| len < usize::from(NO_COUNT);
        if !(fits(stepper.max)
            && fits(stepper.pattern.num_states())
            && fits(stepper.body.num_states())
            && fits(stepper.prefix.len())
            && fits(stepper.suffix.len())
            && stepper.min <= stepper.max
            && open.len() == stepper.max + 1)
        {
            return None;
        }
        let mut classes = Vec::<(u8, [u64; 4])>::new();
        for byte in 0..=255u8 {
            let class = usize::from(stepper.byte_to_class[usize::from(byte)]);
            if class == classes.len() {
                classes.push((byte, [0; 4]));
            }
            classes.get_mut(class)?.1[usize::from(byte) / 64] |= 1 << (byte % 64);
        }
        let same_until = (stepper.min..=stepper.max)
            .take_while(|&count| open[count] == open[stepper.min])
            .last()?;
        Some(Self {
            terminal: runtime.terminal,
            root_state: runtime.root_state,
            stepper,
            classes: classes.into_boxed_slice(),
            open,
            same_until,
        })
    }

    pub fn terminal(&self) -> TerminalID {
        self.terminal
    }

    /// The tokenizer state that stands for the start of this lexer.
    pub fn root_state(&self) -> u32 {
        self.root_state
    }

    pub fn start(&self) -> CountedState {
        CountedState { pattern: 0, place: Place::Prefix(0), count: NO_COUNT }
    }

    /// The bytes of each class. No state tells the bytes of a class apart.
    pub fn classes(&self) -> impl ExactSizeIterator<Item = [u64; 4]> + '_ {
        self.classes.iter().map(|&(_, bytes)| bytes)
    }

    /// The state after a byte of this class.
    #[inline]
    pub fn step(&self, state: CountedState, class: usize) -> Option<CountedState> {
        let DirectCoordinateStepper { class_transitions, prefix, suffix, body, .. } = &self.stepper;
        let (byte, _) = self.classes[class];
        let pattern =
            class_transitions.pattern_step(u32::from(state.pattern), class)? as u16;
        let (place, count) = match state.place {
            Place::Prefix(at) => {
                if *prefix.get(usize::from(at))? != byte {
                    return None;
                }
                if usize::from(at) + 1 == prefix.len() {
                    (Place::Character(0), 0)
                } else {
                    (Place::Prefix(at + 1), NO_COUNT)
                }
            }
            Place::Character(0)
                if usize::from(state.count) >= self.stepper.min && suffix[0] == byte =>
            {
                (if suffix.len() == 1 { Place::Done } else { Place::Suffix(1) }, NO_COUNT)
            }
            Place::Character(at) => {
                let counts = state.count != NO_COUNT;
                if counts && usize::from(state.count) >= self.stepper.max {
                    return None;
                }
                let to = class_transitions.body_step(body, u32::from(at), byte, class)?;
                if !body.finalizers(to).is_empty() {
                    (Place::Character(0), state.count + u16::from(counts))
                } else if self.stepper.body_productive[to as usize] {
                    (Place::Character(to as u16), state.count)
                } else {
                    return None;
                }
            }
            Place::Suffix(at) => {
                if *suffix.get(usize::from(at))? != byte {
                    return None;
                }
                let done = usize::from(at) + 1 == suffix.len();
                (if done { Place::Done } else { Place::Suffix(at + 1) }, NO_COUNT)
            }
            Place::Done => return None,
        };
        Some(CountedState { pattern, place, count })
    }

    /// The state that stands for all states that differ from `state` only in their
    /// number of characters and still split the bytes alike: a class leads all of
    /// them to one place, or none. See [`Self::step_like`].
    ///
    /// If `min` is `max`, no state in a character comes here without its count:
    /// [`Self::slack`] is 0 for all of them, and only states with some slack
    /// lose their count.
    #[inline]
    pub fn model(&self, state: CountedState) -> CountedState {
        let DirectCoordinateStepper { min, max, .. } = self.stepper;
        let count = match state.place {
            Place::Character(_) if state.count != NO_COUNT && usize::from(state.count) >= max => max,
            // The string may end from `min` on, but only between two characters.
            Place::Character(0) if usize::from(state.count) >= min => min,
            Place::Character(_) => 0,
            _ => return state,
        };
        CountedState { count: count as u16, ..state }
    }

    /// Where a class leads from `state` that leads from its [model](`Self::model`)
    /// to `reached`.
    #[inline]
    pub fn step_like(&self, state: CountedState, reached: CountedState) -> CountedState {
        match (state.place, reached.place) {
            (Place::Character(_), Place::Character(_)) if state.count == NO_COUNT => {
                reached.without_count()
            }
            (Place::Character(_), Place::Character(_)) => {
                let read = reached.count - self.model(state).count;
                CountedState { count: state.count + read, ..reached }
            }
            _ => reached,
        }
    }

    /// Whether the terminal ends in `state`.
    #[inline]
    pub fn ends(&self, state: CountedState) -> bool {
        state.place == Place::Done && self.accepts(u32::from(state.pattern))
    }

    fn accepts(&self, pattern: u32) -> bool {
        !self.stepper.pattern.finalizers(pattern).is_empty()
    }

    /// Whether the terminal can end after more bytes.
    pub fn is_open(&self, state: CountedState) -> bool {
        let DirectCoordinateStepper { pattern, prefix, suffix, .. } = &self.stepper;
        let from = u32::from(state.pattern);
        match state.place {
            Place::Prefix(at) => step_fixed_bytes(pattern, from, &prefix[usize::from(at)..])
                .is_some_and(|reached| self.open[0].contains(reached as usize)),
            Place::Character(0) => self.open_at(state.count, 0).contains(from as usize),
            Place::Character(at) => {
                (state.count == NO_COUNT || usize::from(state.count) < self.stepper.max)
                    && self.finishes(from, u32::from(at), self.open_at(state.count, 1))
            }
            Place::Suffix(at) => step_fixed_bytes(pattern, from, &suffix[usize::from(at)..])
                .is_some_and(|reached| self.accepts(reached)),
            Place::Done => false,
        }
    }

    fn open_at(&self, count: u16, more: usize) -> &BitSet {
        let at = if count == NO_COUNT { self.stepper.min } else { usize::from(count) + more };
        &self.open[at]
    }

    /// Whether the character begun can end in one of the pattern states `open`.
    fn finishes(&self, pattern: u32, body: u32, open: &BitSet) -> bool {
        let DirectCoordinateStepper { class_transitions, body: characters, .. } = &self.stepper;
        let mut met = SmallVec::<[(u32, u32); 16]>::from_slice(&[(pattern, body)]);
        let mut next = 0;
        while let Some(&(pattern, body)) = met.get(next) {
            next += 1;
            for (class, &(byte, _)) in self.classes.iter().enumerate() {
                let Some(body) = class_transitions.body_step(characters, body, byte, class) else {
                    continue;
                };
                let Some(pattern) = class_transitions.pattern_step(pattern, class) else {
                    continue;
                };
                if !characters.finalizers(body).is_empty() {
                    if open.contains(pattern as usize) {
                        return true;
                    }
                } else if self.stepper.body_productive[body as usize]
                    && !met.contains(&(pattern, body))
                {
                    met.push((pattern, body));
                }
            }
        }
        false
    }

    /// How many bytes can be read from `state` before the number of characters
    /// may matter, `None` when it goes without one. A byte finishes at most one
    /// character.
    #[inline]
    pub fn slack(&self, state: CountedState) -> Option<usize> {
        let count = usize::from(state.count);
        (state.count != NO_COUNT).then(|| {
            if count < self.stepper.min { 0 } else { self.same_until.saturating_sub(count) }
        })
    }

    /// The state for what the runtime calls a coordinate.
    pub(in super::super) fn state(coordinate: VirtualResidualDirectCoordinate) -> CountedState {
        let BoundedCodeOracleCoordinate { pattern_state, envelope } = coordinate.coordinate;
        let (place, count) = match envelope {
            BoundedCodeEnvelopeState::Prefix { next } => (Place::Prefix(next as u16), NO_COUNT),
            BoundedCodeEnvelopeState::Body { completed, body_state } => {
                (Place::Character(body_state as u16), completed as u16)
            }
            BoundedCodeEnvelopeState::Suffix { next } => (Place::Suffix(next as u16), NO_COUNT),
            BoundedCodeEnvelopeState::Done => (Place::Done, NO_COUNT),
        };
        CountedState { pattern: pattern_state as u16, place, count }
    }
}
