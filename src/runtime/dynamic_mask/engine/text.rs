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
        let mut lexer = self.scanner.settled_for_all(lexer);
        if self.scanner.survives_any_text(lexer) {
            return Some((longest, true));
        }
        let mut exact = true;
        for chars in 0..longest {
            let Some(next) = self.scanner.next_character(lexer) else {
                return Some((chars, exact && self.scanner.refuses_plain_text(lexer)));
            };
            if next == lexer {
                break;
            }
            lexer = next;
            let state = self.scanner.state(lexer);
            exact &= !state.ends_ignored && !self.admits(parser, state.ended);
            if !self.wants(parser, &state) {
                return Some((chars, exact));
            }
        }
        Some((longest, true))
    }
}
