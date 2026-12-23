//! Checking a pattern without building the machine that would match it.

use regex_syntax::hir::{Class, Hir, HirKind};
use regex_syntax::utf8::Utf8Sequences;

/// The error `regex::Regex::new` gives for `pattern`, if it gives one.
///
/// Building a regex takes milliseconds when a repetition has a large bound. It
/// can only fail in two ways: the pattern doesn't parse, or its automaton is
/// over the size limit. So a pattern that parses, and whose automaton is
/// certainly small, needs no building.
pub(super) fn regex_error(pattern: &str) -> Option<regex::Error> {
    let small = regex_syntax::parse(pattern).is_ok_and(|hir| size_bound(&hir) < SIZE_LIMIT);
    if small { None } else { regex::Regex::new(pattern).err() }
}

/// What the `regex` crate allows by default.
const SIZE_LIMIT: usize = 10 << 20;

/// At least what a state takes, and what one of its transitions takes, in the
/// automaton builder of `regex-automata`.
const STATE: usize = 64;
const EDGE: usize = 16;

/// At least the bytes that the forward or the backward automaton of `hir` is
/// counted to take.
fn size_bound(hir: &Hir) -> usize {
    // The states around the whole pattern: a skipped prefix, a capture, a match.
    part(hir).saturating_add(16 * (STATE + EDGE))
}

fn part(hir: &Hir) -> usize {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => STATE,
        // Alternatives that are all literals are built as a tree with up to
        // three states for a byte.
        HirKind::Literal(literal) => {
            literal.0.len().saturating_add(1).saturating_mul(3 * (STATE + EDGE))
        }
        HirKind::Class(Class::Bytes(class)) => 2 * STATE + class.ranges().len() * EDGE,
        HirKind::Class(Class::Unicode(class)) => {
            let sequences = class
                .iter()
                .map(|range| Utf8Sequences::new(range.start(), range.end()).count())
                .sum::<usize>();
            // Up to four bytes each, and an edge that leads to them.
            4 * STATE + sequences * (4 * (STATE + EDGE) + EDGE)
        }
        HirKind::Repetition(repetition) => {
            let copies = repetition.max.unwrap_or(repetition.min.max(1)) as usize;
            part(&repetition.sub)
                .saturating_add(STATE + 2 * EDGE)
                .saturating_mul(copies)
                .saturating_add(4 * (STATE + EDGE))
        }
        HirKind::Capture(capture) => part(&capture.sub).saturating_add(2 * STATE),
        HirKind::Concat(parts) => {
            parts.iter().fold(STATE, |sum, next| sum.saturating_add(part(next)))
        }
        HirKind::Alternation(parts) => parts
            .iter()
            .fold(2 * STATE, |sum, next| sum.saturating_add(part(next)).saturating_add(EDGE)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_errors_as_building_it() {
        for pattern in [
            "", "a", "^a+$", "[", "(", "a{2,1}", r"\p{Nope}", r"(?<n>a)(?<n>b)", r"(?=a)", r"\1",
            r"^(?:\S+\s+){0,199}\S+$", r"\w{1,1000}", r"(?:\w{1,100}){1,100}", r"\p{L}{500}",
            r"[^\x00-\x7F]{0,3000}", r"(?:a|bc|d(e|f)*)+?", r"(?i)straße{3}", r"(?:a{1000}){1000}",
            r"a{0}", r"(?:){1000000}", r"\b\B^$\A\z", r"(?:abc|abd|x){2,}", r"[\s\S]{0,4000}",
        ] {
            let built = regex::Regex::new(pattern).err().map(|error| error.to_string());
            assert_eq!(regex_error(pattern).map(|error| error.to_string()), built, "{pattern}");
        }
    }

    /// The largest repetitions that are called small can all be built.
    #[test]
    fn nothing_over_the_limit_is_called_small() {
        for unit in [
            "a", r"\w", ".", r"\S", r"\p{Greek}", "(?:a|b)", "(?:ab|cd|ce)", "(a)", "a?", "a*",
            "(?i)k", r"(?-u:\b)", "(?:a*)*", "(?:a{0,3}|é)",
        ] {
            let small = |copies: u32| {
                let hir = regex_syntax::parse(&format!("(?:{unit}){{{copies}}}")).unwrap();
                size_bound(&hir) < SIZE_LIMIT
            };
            let (mut low, mut high) = (1, 1_000_000);
            assert!(small(low) && !small(high), "{unit}");
            while low + 1 < high {
                let middle = (low + high) / 2;
                if small(middle) { low = middle } else { high = middle }
            }
            let pattern = format!("(?:{unit}){{{low}}}");
            assert!(regex::Regex::new(&pattern).is_ok(), "{pattern}");
        }
    }
}
