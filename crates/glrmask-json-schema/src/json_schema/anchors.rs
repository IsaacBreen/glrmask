//! `^` and `$` inside a pattern, resolved before the pattern becomes a terminal.
//!
//! The lowering understands anchors only at the two ends of a top-level alternative. Any other anchor
//! holds or fails with what stands beside it, so a pattern that has one is split by whether text comes
//! before and after the match.

use regex_syntax::hir::{Capture, Hir, HirKind, Look, Repetition};

use super::string::{hir_can_match_empty, is_end_look, is_start_look, strip_outer_anchors};

/// Parses a preprocessed pattern, leaving anchors only at the ends of top-level alternatives.
pub(super) fn parse_pattern(pattern: &str) -> Result<Hir, Box<regex_syntax::Error>> {
    let hir = regex_syntax::Parser::new().parse(pattern).map_err(Box::new)?;
    let mut branches = Vec::new();
    top_level_branches(&hir, &mut branches);
    if !branches.iter().any(|branch| has_inner_anchor(branch)) {
        return Ok(hir);
    }
    let mut split = Vec::new();
    for branch in branches {
        if !has_inner_anchor(branch) {
            split.push(branch.clone());
            continue;
        }
        // Text that may be there can be ignored only where the anchor doesn't ask, so each case includes the next.
        let open = resolve(branch, false, false);
        let start = resolve(branch, true, false);
        let end = resolve(branch, false, true);
        let both = resolve(branch, true, true);
        if both != start && both != end {
            split.push(concat(vec![Hir::look(Look::Start), both, Hir::look(Look::End)]));
        }
        if start != open {
            split.push(concat(vec![Hir::look(Look::Start), start]));
        }
        if end != open {
            split.push(concat(vec![end, Hir::look(Look::End)]));
        }
        split.push(open);
    }
    split.retain(|branch| !matches_nothing(branch));
    if split.len() > 1 {
        // Without the groups the alternation would pull a common `^` out again.
        split = split.into_iter()
            .map(|branch| Hir::capture(Capture { index: 1, name: None, sub: Box::new(branch) }))
            .collect();
    }
    Ok(Hir::alternation(split))
}

fn top_level_branches<'a>(hir: &'a Hir, branches: &mut Vec<&'a Hir>) {
    match hir.kind() {
        HirKind::Alternation(parts) => parts.iter().for_each(|part| top_level_branches(part, branches)),
        HirKind::Capture(capture) => top_level_branches(&capture.sub, branches),
        _ => branches.push(hir),
    }
}

fn has_inner_anchor(branch: &Hir) -> bool {
    has_anchor(branch) && has_anchor(&strip_outer_anchors(branch.clone()).0)
}

fn has_anchor(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Look(look) => is_start_look(*look) || is_end_look(*look),
        HirKind::Capture(capture) => has_anchor(&capture.sub),
        HirKind::Repetition(repetition) => has_anchor(&repetition.sub),
        HirKind::Concat(parts) | HirKind::Alternation(parts) => parts.iter().any(has_anchor),
        HirKind::Empty | HirKind::Literal(_) | HirKind::Class(_) => false,
    }
}

/// The matches of `hir` without its anchors. `first` and `last` say that no text comes before or after;
/// otherwise there may be some, and the anchor on that side fails.
fn resolve(hir: &Hir, first: bool, last: bool) -> Hir {
    if !has_anchor(hir) {
        return hir.clone();
    }
    match hir.kind() {
        HirKind::Look(look) => {
            if if is_start_look(*look) { first } else { last } { Hir::empty() } else { Hir::fail() }
        }
        HirKind::Capture(capture) => resolve(&capture.sub, first, last),
        HirKind::Alternation(parts) => any_of(parts.iter().map(|part| resolve(part, first, last)).collect()),
        HirKind::Concat(parts) => resolve_parts(parts, first, last),
        HirKind::Repetition(repetition) => resolve_repetition(repetition, first, last),
        HirKind::Empty | HirKind::Literal(_) | HirKind::Class(_) => hir.clone(),
    }
}

fn resolve_parts(parts: &[Hir], first: bool, last: bool) -> Hir {
    let [part, rest @ ..] = parts else { return Hir::empty() };
    if !parts.iter().any(has_anchor) {
        return Hir::concat(parts.to_vec());
    }
    if rest.is_empty() {
        return resolve(part, first, last);
    }
    let part_before_more = resolve(part, first, false);
    let rest_after_more = resolve_parts(rest, false, last);
    let mut cases = vec![concat(vec![part_before_more.clone(), rest_after_more.clone()])];
    if first && can_be_empty(part, true, false) {
        let rest = resolve_parts(rest, true, last);
        if rest != rest_after_more { cases.push(rest); }
    }
    if last && rest.iter().all(|part| can_be_empty(part, false, true)) {
        let part = resolve(part, first, true);
        if part != part_before_more { cases.push(part); }
    }
    if parts.iter().all(|part| can_be_empty(part, first, last)) && !cases.iter().any(hir_can_match_empty) {
        cases.push(Hir::empty());
    }
    any_of(cases)
}

/// Only the first copy can touch the start and only the last one the end. A copy that can be empty
/// there stands in for every copy that is missing.
fn resolve_repetition(repetition: &Repetition, first: bool, last: bool) -> Hir {
    let sub = &repetition.sub;
    let min = if can_be_empty(sub, first, false) || can_be_empty(sub, false, last) { 0 } else { repetition.min };
    let mut cases = Vec::new();
    if min == 0 || can_be_empty(sub, first, last) {
        cases.push(Hir::empty());
    }
    if min <= 1 && repetition.max != Some(0) {
        cases.push(resolve(sub, first, last));
    }
    if repetition.max.is_none_or(|max| max >= 2) {
        cases.push(concat(vec![
            resolve(sub, first, false),
            Hir::repetition(Repetition {
                min: min.saturating_sub(2),
                max: repetition.max.map(|max| max - 2),
                greedy: repetition.greedy,
                sub: Box::new(resolve(sub, false, false)),
            }),
            resolve(sub, false, last),
        ]));
    }
    any_of(cases)
}

fn can_be_empty(hir: &Hir, first: bool, last: bool) -> bool {
    match hir.kind() {
        HirKind::Look(look) if is_start_look(*look) => first,
        HirKind::Look(look) if is_end_look(*look) => last,
        HirKind::Capture(capture) => can_be_empty(&capture.sub, first, last),
        HirKind::Repetition(repetition) => repetition.min == 0 || can_be_empty(&repetition.sub, first, last),
        HirKind::Concat(parts) => parts.iter().all(|part| can_be_empty(part, first, last)),
        HirKind::Alternation(parts) => parts.iter().any(|part| can_be_empty(part, first, last)),
        _ => hir_can_match_empty(hir),
    }
}

fn matches_nothing(hir: &Hir) -> bool {
    matches!(hir.kind(), HirKind::Class(class) if class.is_empty())
}

fn concat(parts: Vec<Hir>) -> Hir {
    if parts.iter().any(matches_nothing) { Hir::fail() } else { Hir::concat(parts) }
}

fn any_of(cases: Vec<Hir>) -> Hir {
    let mut kept: Vec<Hir> = Vec::with_capacity(cases.len());
    for case in cases {
        if !matches_nothing(&case) && !kept.contains(&case) { kept.push(case); }
    }
    Hir::alternation(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pattern of up to four pieces, against the `regex` crate on every text of up to four letters.
    #[test]
    fn split_patterns_match_the_same_texts() {
        let pieces = ["a", "b", "^", "$", "(^|a)", "(b|$)", "(^a|b)", "(a|b$)*", "(^|b){2}", "(a?$)?", "(^a|$){1,3}", "a*", "(^)*"];
        let mut texts = vec![String::new()];
        for index in 0..31 {
            texts.push(format!("{}a", texts[index]));
            texts.push(format!("{}b", texts[index]));
        }
        let mut patterns = vec![String::new()];
        let mut round = patterns.clone();
        for _ in 0..3 {
            round = round.iter().flat_map(|start| pieces.iter().map(move |piece| format!("{start}{piece}"))).collect();
            patterns.extend(round.iter().cloned());
        }
        patterns.extend(["^a|b$", "(^a|^b$)", "(^a$)|b", "(^a|b)$|^$", "^(a|b$)", "((^a|b)$|a^)b?"].map(String::from));
        let mut split = 0;
        for pattern in patterns {
            let expected = regex::Regex::new(&pattern).unwrap();
            let hir = parse_pattern(&pattern).unwrap();
            let mut branches = Vec::new();
            top_level_branches(&hir, &mut branches);
            assert!(!branches.iter().any(|branch| has_inner_anchor(branch)), "{pattern} became {hir}");
            split += usize::from(hir != regex_syntax::parse(&pattern).unwrap());
            let found = regex::Regex::new(&hir.to_string()).unwrap();
            for text in &texts {
                assert_eq!(found.is_match(text), expected.is_match(text), "{pattern} became {hir}, on {text:?}");
            }
        }
        assert!(split > 1000, "{split}");
    }
}
