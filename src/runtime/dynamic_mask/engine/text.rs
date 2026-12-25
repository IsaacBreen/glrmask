//! Whole tokens of plain text.
//!
//! In a string with a length limit, whether a token still fits depends on its
//! number of characters alone. Near the limit no subtree of the vocabulary has
//! one answer, since each holds short tokens and long ones. But the vocabulary
//! also comes sorted by just that number, with the tokens that hold anything but
//! [plain text](`scanner::PLAIN_GROUPS`) apart, and with the set of all plain
//! tokens up to every length ready made. So where it is known from the start how
//! many characters of plain text survive, only the other tokens are walked.

use super::*;
use crate::runtime::dynamic_mask_llg_master_safe_chars as text_chars;

#[cfg(test)]
std::thread_local! {
    /// The masks of this thread that took their plain tokens from a ready made set.
    pub(super) static USES: Cell<usize> = const { Cell::new(0) };
}

/// How many ends of terminals are followed for one lexer state. Long strings with
/// a limit are cut into pieces, and a token reaches few of them.
const MAX_ENDS: u8 = 8;

/// How many characters of plain text were read, and how many tokens have at most.
#[derive(Clone, Copy)]
struct Plain {
    read: u16,
    longest: u16,
}

/// The vocabulary with the tokens of plain text sorted by length.
#[derive(Clone, Copy)]
pub(super) struct Sorted<'a> {
    pub(super) trie: &'a DynamicMaskTrie,
    pub(super) walk: &'a CompactWalk,
    /// All plain tokens that are allowed.
    pub(super) allowed: &'a [u32],
}

impl<'a> Sorted<'a> {
    /// The vocabulary without its plain tokens of up to `chars` characters.
    fn new(vocab: &'a DynamicMaskVocab, chars: u16) -> Option<Self> {
        let trie = vocab.llg_master_trie()?.trie();
        let walk = trie.compact_walk()?;
        let allowed = vocab.llg_master_admitted_words(chars, false)?;
        #[cfg(test)]
        USES.set(USES.get() + 1);
        Some(Self { trie, walk, allowed })
    }

    /// The parts of the walk with tokens that are not plain text.
    pub(super) fn other_parts(self) -> impl Iterator<Item = &'a CompactPart> {
        self.walk.parts.iter().filter(|part| part.class.is_some_and(|class| text_chars(class) == 0))
    }
}

impl Walk<'_> {
    /// The vocabulary sorted by length, when it is known which plain tokens
    /// survive from `roots`.
    pub(super) fn sorted<'v>(
        &mut self, vocab: &'v DynamicMaskVocab, roots: &[u32],
    ) -> Option<Sorted<'v>> {
        let longest = vocab.llg_master_max_safe_chars();
        // So many characters surely survive, and no more than so many do.
        let (mut least, mut most) = (0, 0);
        for &root in roots {
            let Branch { parser, lexer, guard, .. } = self.memory.branches[root as usize];
            let (chars, exact) = self.plain_chars(parser, lexer, longest)?;
            if guard == PASSED {
                least = least.max(chars);
            }
            most = most.max(if exact { chars } else { longest });
        }
        // Without any plain text, the walk gets nowhere below such tokens anyway.
        if least == 0 || least < most { None } else { Sorted::new(vocab, least) }
    }

    /// How many characters of any plain text a branch survives, up to `longest`,
    /// and whether nothing that follows from it survives any more than that.
    /// `None` when that says nothing.
    fn plain_chars(&mut self, parser: Set, lexer: u32, longest: u16) -> Option<(u16, bool)> {
        if lexer == RESET {
            return None;
        }
        let lexer = self.scanner.settled_for_all(lexer);
        Some(self.plain_chars_on(parser, lexer, Plain { read: 0, longest }, &mut { MAX_ENDS }))
    }

    /// The same for a branch that got to `lexer`, which the parser wants to go on
    /// from. The characters read before count as well.
    fn plain_chars_on(
        &mut self, parser: Set, mut lexer: u32, plain: Plain, ends: &mut u8,
    ) -> (u16, bool) {
        let Plain { read, longest } = plain;
        if self.scanner.survives_any_text(lexer) {
            return (longest, true);
        }
        let (mut most, mut exact) = (read, true);
        for chars in read..longest {
            let Some(next) = self.scanner.next_character(lexer) else {
                return (most.max(chars), exact && self.scanner.refuses_plain_text(lexer));
            };
            if next == lexer {
                break;
            }
            lexer = next;
            let ended = self.plain_chars_after_end(parser, lexer, Plain { read: chars + 1, longest }, ends);
            most = most.max(ended.0);
            exact &= ended.1;
            if most == longest {
                break;
            }
            let state = self.scanner.state(lexer);
            if !self.wants(parser, &state) {
                return (most.max(chars), exact);
            }
        }
        (longest, true)
    }

    /// The same through the terminals that end in `lexer`.
    fn plain_chars_after_end(
        &mut self, parser: Set, lexer: u32, plain: Plain, ends: &mut u8,
    ) -> (u16, bool) {
        let state = self.scanner.state(lexer);
        if state.ends_ignored {
            return (0, false);
        }
        if !self.admits(parser, state.ended) {
            return (0, true);
        }
        let mut ended = SmallVec::<[u32; 4]>::new();
        match state.ended {
            Terminals::None => {}
            Terminals::One(terminal) => ended.push(terminal),
            Terminals::Several(words) => {
                let may = self.memory.stacks.may(self.table, parser);
                for (index, (word, may)) in words.iter().zip(may).enumerate() {
                    let mut rest = word & may;
                    while rest != 0 {
                        ended.push(index as u32 * 64 + rest.trailing_zeros());
                        rest &= rest - 1;
                    }
                }
            }
        }
        let (mut most, mut exact) = (0, true);
        for terminal in ended {
            // A terminal that can go on leaves a guard, which isn't followed.
            if terminal == self.ignored || state.ahead.contains(terminal) || *ends == 0 {
                exact = false;
                continue;
            }
            *ends -= 1;
            let after = self.memory.stacks.advance(self.table, parser, terminal);
            if after != NOTHING {
                self.memory.stacks.prepare(self.table, after);
                let next = self.plain_chars_from_start(after, plain, ends);
                most = most.max(next.0);
                exact &= next.1;
            }
        }
        (most, exact)
    }

    /// The same for a branch between two terminals.
    fn plain_chars_from_start(&mut self, parser: Set, plain: Plain, ends: &mut u8) -> (u16, bool) {
        let Plain { read, longest } = plain;
        if read == longest {
            return (longest, true);
        }
        let Some(starts) = self.plain_starts(parser) else {
            return (read, false);
        };
        let (mut most, mut exact) = (read + u16::from(!starts.is_empty()), true);
        let plain = Plain { read: read + 1, longest };
        for lexer in starts {
            let mut next = self.plain_chars_after_end(parser, lexer, plain, ends);
            let state = self.scanner.state(lexer);
            if self.wants(parser, &state) {
                let on = self.plain_chars_on(parser, lexer, plain, ends);
                next = (next.0.max(on.0), next.1 && on.1);
            }
            most = most.max(next.0);
            exact &= next.1;
        }
        (most, exact)
    }

    /// The lexer states after the first character of a terminal that have to do
    /// with what the parser takes, if they are the same for every plain character.
    fn plain_starts(&mut self, parser: Set) -> Option<SmallVec<[u32; 4]>> {
        let plan = self.scanner.plan;
        let (shape, targets) = self.scanner.row(RESET);
        let mut all: Option<SmallVec<[u32; 4]>> = None;
        for class in 0..self.scanner.shape(shape).classes as usize {
            let phases = self.scanner.plain_phases(class);
            if phases == 0 {
                continue;
            }
            let arrivals: &[scanner::Start] = match self.scanner.target(RESET, targets, class) {
                NONE => &[],
                to => {
                    let (start, end) = plan.starts[to as usize];
                    &plan.arrivals[start as usize..end as usize]
                }
            };
            for phase in (0..8u8).filter(|phase| phases >> phase & 1 != 0) {
                let mut starts = SmallVec::<[u32; 4]>::new();
                for start in arrivals {
                    if start.only != NONE && !has(self.memory.stacks.may(self.table, parser), start.only) {
                        continue;
                    }
                    if phase == 0 {
                        if self.lands(parser, start.state) {
                            starts.push(start.state);
                        }
                        continue;
                    }
                    let state = self.scanner.state(start.state);
                    if state.ends_ignored || self.admits(parser, state.ended) {
                        return None;
                    }
                    if self.wants(parser, &state) {
                        let state = self.scanner.finish_character(start.state, phase)?;
                        if self.lands(parser, state) {
                            starts.push(state);
                        }
                    }
                }
                starts.sort_unstable();
                starts.dedup();
                if *all.get_or_insert_with(|| starts.clone()) != starts {
                    return None;
                }
            }
        }
        all
    }
}
