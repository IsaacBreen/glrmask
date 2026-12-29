use super::*;

fn nt(id: u32) -> Symbol {
    Symbol::Nonterminal(id)
}

fn t(id: u32) -> Symbol {
    Symbol::Terminal(id)
}

fn rule(lhs: u32, rhs: Vec<Symbol>) -> Rule {
    Rule { lhs, rhs }
}

fn compare_ordered(input: &[Rule], start: u32) -> Vec<Rule> {
    let mut expected = input.to_vec();
    reference::normalize_grammar(&mut expected, start);
    let mut actual = input.to_vec();
    normalize_impl(&mut actual, start);
    assert_eq!(actual, expected);
    actual
}

/// Independent finite-word fixed point.
///
/// max_len bounds the tested word universe, not derivation depth. Unit and
/// epsilon cycles are solved to a true fixed point over that finite universe.
fn bounded_language(
    rules: &[Rule],
    start: u32,
    max_len: usize,
) -> BTreeSet<Vec<u32>> {
    let n = View::plain(rules).max_nt().max(start) as usize + 1;
    let mut languages = vec![BTreeSet::<Vec<u32>>::new(); n];

    loop {
        let mut changed = false;
        for rule in rules {
            let mut words = BTreeSet::from([Vec::<u32>::new()]);
            for symbol in &rule.rhs {
                let suffixes = match symbol {
                    Symbol::Terminal(terminal) => {
                        BTreeSet::from([vec![*terminal]])
                    }
                    Symbol::Nonterminal(nonterminal) => {
                        languages[*nonterminal as usize].clone()
                    }
                };
                let mut joined = BTreeSet::new();
                for prefix in &words {
                    for suffix in &suffixes {
                        if prefix.len() + suffix.len() <= max_len {
                            let mut word = prefix.clone();
                            word.extend_from_slice(suffix);
                            joined.insert(word);
                        }
                    }
                }
                words = joined;
            }
            let target = &mut languages[rule.lhs as usize];
            let old_len = target.len();
            target.extend(words);
            changed |= target.len() != old_len;
        }
        if !changed {
            return languages[start as usize].clone();
        }
    }
}

/// Independent Earley recognizer over literal terminal bytes/IDs.
///
/// Each chart is saturated to a fixed point. There is no derivation-depth cap;
/// the finite item universe ensures termination even with epsilon/unit cycles.
fn earley_accepts(rules: &[Rule], start: u32, word: &[u32]) -> bool {
    type Item = (usize, usize, usize); // rule, dot, origin
    let mut chart = vec![BTreeSet::<Item>::new(); word.len() + 1];

    for (index, rule) in rules.iter().enumerate() {
        if rule.lhs == start {
            chart[0].insert((index, 0, 0));
        }
    }

    for position in 0..=word.len() {
        loop {
            let old_len = chart[position].len();
            let items = chart[position].iter().copied().collect::<Vec<_>>();

            for (rule_index, dot, origin) in items {
                let current = &rules[rule_index];
                if let Some(Symbol::Nonterminal(next)) = current.rhs.get(dot) {
                    for (index, candidate) in rules.iter().enumerate() {
                        if candidate.lhs == *next {
                            chart[position].insert((index, 0, position));
                        }
                    }
                } else if dot == current.rhs.len() {
                    let parents = chart[origin].iter().copied().collect::<Vec<_>>();
                    for (parent_index, parent_dot, parent_origin) in parents {
                        if matches!(
                            rules[parent_index].rhs.get(parent_dot),
                            Some(Symbol::Nonterminal(next)) if *next == current.lhs
                        ) {
                            chart[position].insert((
                                parent_index,
                                parent_dot + 1,
                                parent_origin,
                            ));
                        }
                    }
                }
            }

            if chart[position].len() == old_len {
                break;
            }
        }

        if position < word.len() {
            let items = chart[position].iter().copied().collect::<Vec<_>>();
            for (rule_index, dot, origin) in items {
                if matches!(
                    rules[rule_index].rhs.get(dot),
                    Some(Symbol::Terminal(terminal)) if *terminal == word[position]
                ) {
                    chart[position + 1].insert((rule_index, dot + 1, origin));
                }
            }
        }
    }

    chart[word.len()].iter().any(|&(index, dot, origin)| {
        origin == 0 && rules[index].lhs == start && dot == rules[index].rhs.len()
    })
}

fn compare_language(input: &[Rule], start: u32, max_len: usize) {
    let normalized = compare_ordered(input, start);
    let mut source = bounded_language(input, start, max_len);
    // Standalone normalization removes epsilon. Source nullability is retained
    // separately by the compiler and is tested at the runtime/persistence seam.
    source.remove(&Vec::new());
    assert_eq!(
        bounded_language(&normalized, start, max_len),
        source,
    );
    for word in &source {
        assert!(earley_accepts(input, start, word));
        assert!(earley_accepts(&normalized, start, word));
    }
}

#[test]
fn reference_validation_is_forced_for_unit_tests() {
    assert!(reference_validation_enabled());
}

#[test]
fn empty_reflexive_and_pure_unit_cycles_match_reference() {
    for rules in [
        Vec::new(),
        vec![rule(0, vec![])],
        vec![rule(0, vec![nt(0)])],
        vec![rule(0, vec![nt(0)]), rule(0, vec![t(0)])],
        vec![rule(0, vec![nt(1)]), rule(1, vec![nt(0)])],
        vec![
            rule(0, vec![nt(1)]),
            rule(1, vec![nt(0)]),
            rule(1, vec![]),
            rule(1, vec![t(0)]),
        ],
    ] {
        compare_language(&rules, 0, 5);
    }
}

#[test]
fn direct_indirect_and_hidden_recursion_preserve_order_and_language() {
    let fixtures = [
        vec![
            rule(0, vec![t(0), nt(0)]),
            rule(0, vec![t(1)]),
        ],
        vec![
            rule(0, vec![t(0), nt(1)]),
            rule(1, vec![t(1), nt(0)]),
            rule(1, vec![t(2)]),
        ],
        vec![
            rule(0, vec![nt(1), t(0)]),
            rule(0, vec![t(2)]),
            rule(1, vec![nt(0), t(1)]),
            rule(1, vec![t(3)]),
        ],
        vec![
            rule(0, vec![nt(2), nt(1), t(0)]),
            rule(0, vec![t(2)]),
            rule(1, vec![nt(0), t(1)]),
            rule(1, vec![t(3)]),
            rule(2, vec![]),
            rule(2, vec![t(4)]),
        ],
        vec![
            rule(0, vec![nt(0), nt(0)]),
            rule(0, vec![t(0)]),
            rule(0, vec![]),
        ],
    ];

    for rules in fixtures {
        compare_language(&rules, 0, 5);
    }
}

#[test]
fn nullable_run_tree_and_fresh_id_resynchronization_are_preserved() {
    let rules = vec![
        rule(0, vec![nt(1), nt(2), nt(3), t(0), nt(0)]),
        rule(0, vec![t(1)]),
        rule(1, vec![]),
        rule(1, vec![t(2)]),
        rule(2, vec![]),
        rule(2, vec![t(3)]),
        rule(3, vec![]),
        rule(3, vec![t(4)]),
    ];
    compare_language(&rules, 0, 4);
}

#[test]
fn all_three_node_unit_graphs_have_exact_ordered_outputs() {
    const N: u32 = 3;
    for mask in 0usize..(1usize << (N * N)) {
        let mut rules = Vec::new();
        for lhs in 0..N {
            for target in 0..N {
                if mask & (1usize << (lhs * N + target)) != 0 {
                    rules.push(rule(lhs, vec![nt(target)]));
                }
            }
            rules.push(rule(lhs, vec![t(lhs)]));
        }
        let actual = compare_ordered(&rules, 0);
        assert_eq!(
            bounded_language(&actual, 0, 2),
            bounded_language(&rules, 0, 2),
            "unit graph {mask:#x}",
        );
    }
}

#[test]
fn right_recursion_public_adapter_preserves_fresh_id_calls_and_completion() {
    let fixtures = [
        vec![
            rule(4, vec![t(1), nt(4)]),
            rule(4, vec![t(2)]),
            rule(1, vec![t(3), nt(1)]),
            rule(1, vec![t(4)]),
        ],
        vec![
            rule(0, vec![t(0), nt(1)]),
            rule(1, vec![t(1), nt(0)]),
            rule(1, vec![t(2)]),
        ],
        vec![
            rule(0, vec![nt(1), nt(2)]),
            rule(1, vec![t(0), nt(0)]),
            rule(1, vec![t(1)]),
            rule(2, vec![]),
        ],
    ];

    for rules in fixtures {
        let mut expected = rules.clone();
        let mut expected_next = View::plain(&rules).max_nt() + 1;
        let expected_completed = reference::eliminate_right_recursion(
            &mut expected,
            &mut || {
                let next = expected_next;
                expected_next += 1;
                next
            },
        );

        let mut actual = rules;
        let mut actual_next = View::plain(&actual).max_nt() + 1;
        let actual_completed = eliminate_right_recursion(
            &mut actual,
            &mut || {
                let next = actual_next;
                actual_next += 1;
                next
            },
        );

        assert_eq!(actual, expected);
        assert_eq!(actual_next, expected_next);
        assert_eq!(actual_completed, expected_completed);
    }
}

#[test]
fn ordered_cycle_search_is_iterative_at_large_graph_depth() {
    let n = 50_000usize;
    let mut graph = BoundaryGraph {
        edges: (0..n)
            .map(|index| {
                if index + 1 < n {
                    vec![index + 1]
                } else {
                    vec![n - 2]
                }
            })
            .collect(),
        ordered: false,
    };
    assert_eq!(
        graph.first_indirect_cycle(),
        Some(vec![(n - 2) as u32, (n - 1) as u32]),
    );
}

#[test]
fn dedup_flattening_is_iterative_at_large_dependency_depth() {
    let n = 20_000u32;
    let mut rules = vec![
        rule(0, vec![nt(1)]),
        rule(0, vec![t(7)]),
    ];
    for id in 1..n {
        rules.push(rule(id, vec![nt(id + 1)]));
    }
    rules.push(rule(n, vec![t(7)]));

    // Deliberately exercise the production implementation directly: the frozen
    // reference uses recursive Rust calls and is not the deep-stack oracle.
    dedup_owned(&mut rules);

    assert_eq!(rules[0], rule(0, vec![nt(1)]));
    assert_eq!(rules.len(), n as usize + 1);
    // This fixture has only unit and single-terminal productions. An
    // independent reachability recognizer establishes its complete language
    // without the deliberately simple Earley oracle's cubic repeated scans.
    let mut by_lhs = BTreeMap::<u32, Vec<&Rule>>::new();
    for rule in &rules {
        assert_eq!(rule.rhs.len(), 1);
        by_lhs.entry(rule.lhs).or_default().push(rule);
    }
    let mut pending = vec![0u32];
    let mut visited = BTreeSet::new();
    let mut language = BTreeSet::new();
    while let Some(nonterminal) = pending.pop() {
        if !visited.insert(nonterminal) {
            continue;
        }
        if let Some(alternatives) = by_lhs.get(&nonterminal) {
            for rule in alternatives {
                match rule.rhs[0] {
                    Symbol::Nonterminal(next) => pending.push(next),
                    Symbol::Terminal(terminal) => { language.insert(terminal); }
                }
            }
        }
    }
    assert_eq!(language, BTreeSet::from([7]));
}

#[test]
fn long_valid_recursive_continuations_have_no_derivation_cap() {
    let source = vec![
        rule(0, vec![t(b'!' as u32), nt(0)]),
        rule(0, vec![t(b'x' as u32)]),
    ];
    let normalized = compare_ordered(&source, 0);

    for depth in [0usize, 1, 17, 257, 1024] {
        let mut word = vec![b'!' as u32; depth];
        word.push(b'x' as u32);
        assert!(earley_accepts(&source, 0, &word));
        assert!(earley_accepts(&normalized, 0, &word));

        word.push(b'!' as u32);
        assert!(!earley_accepts(&source, 0, &word));
        assert!(!earley_accepts(&normalized, 0, &word));
    }
}

#[test]
fn varied_acyclic_and_recursive_grammars_match_ordered_reference() {
    fn next(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed
    }

    let mut seed = 0x4e6f_726d_5f72_656d_u64;
    for case in 0..128 {
        let n = 2 + (next(&mut seed) % 4) as u32;
        let mut rules = Vec::new();
        for lhs in 0..n {
            rules.push(rule(lhs, vec![t(lhs % 3)]));
            if lhs + 1 < n {
                rules.push(rule(lhs, vec![nt(lhs + 1)]));
            }
            if next(&mut seed) & 1 != 0 {
                rules.push(rule(lhs, vec![t(3), nt(lhs)]));
            }
            if next(&mut seed).is_multiple_of(4) {
                rules.push(rule(lhs, vec![]));
            }
            if next(&mut seed).is_multiple_of(3) {
                rules.push(rule(lhs, vec![t(lhs % 3)]));
            }
        }
        let normalized = compare_ordered(&rules, 0);
        let mut expected = bounded_language(&rules, 0, 4);
        expected.remove(&Vec::new());
        assert_eq!(
            bounded_language(&normalized, 0, 4),
            expected,
            "case {case}",
        );
    }
}

#[test]
fn arena_publication_moves_unchanged_rhs_allocations() {
    let rules = vec![
        rule(0, vec![t(0), t(1), t(2)]),
        rule(1, vec![t(3)]),
    ];
    let first_pointer = rules[0].rhs.as_ptr();
    let second_pointer = rules[1].rhs.as_ptr();
    let mut edit = Edit::new(rules);
    edit.order.swap(0, 1);
    let published = edit.publish();
    assert_eq!(published[0].rhs.as_ptr(), second_pointer);
    assert_eq!(published[1].rhs.as_ptr(), first_pointer);
}

#[test]
fn indirect_cycle_with_interior_self_loop_preserves_its_language() {
    // A = A x | B x | y; B = A z. Simple head paths omit the
    // interior A -> A x loop when expanding B -> A z.
    let input = vec![
        rule(0, vec![nt(1)]),
        rule(1, vec![nt(1), t(0)]),
        rule(1, vec![nt(2), t(0)]),
        rule(1, vec![t(1)]),
        rule(2, vec![nt(1), t(2)]),
    ];
    let mut actual = input.clone();
    normalize_impl(&mut actual, 2);
    assert!(earley_accepts(&input, 2, &[1, 0, 2]));
    assert!(earley_accepts(&actual, 2, &[1, 0, 2]),
        "eliminating an indirect cycle must retain arbitrary interior self loops: {actual:?}");
    let expected = bounded_language(&input, 2, 8);
    assert_eq!(bounded_language(&actual, 2, 8), expected);
    assert!(!has_indirect_left_recursion(&actual));
}

#[test]
fn indirect_cycle_with_proper_subcycle_preserves_its_language() {
    let input = vec![
        rule(0, vec![nt(1), t(0)]),
        rule(0, vec![t(3)]),
        rule(1, vec![nt(0), t(1)]),
        rule(1, vec![nt(2), t(1)]),
        rule(2, vec![nt(1), t(2)]),
        rule(2, vec![t(4)]),
    ];
    let mut actual = input.clone();
    normalize_impl(&mut actual, 0);
    assert_eq!(bounded_language(&actual, 0, 8), bounded_language(&input, 0, 8));
    assert!(!has_indirect_left_recursion(&actual));
}


#[test]
#[ignore = "slow (~16s); run with --ignored"]
fn every_three_node_terminal_edge_graph_preserves_all_bounded_words() {
    // All 512 directed graphs, including self-loops and overlapping proper
    // subcycles. Distinguishable edge and exit terminals expose both lost
    // words and accidentally admitted words, not only successful fixtures.
    for bits in 0u32..512 {
        let mut input = (0..3).map(|i| rule(i, vec![t(i + 2)])).collect::<Vec<_>>();
        for from in 0..3 { for to in 0..3 {
            if bits & (1 << (from * 3 + to)) != 0 {
                input.push(rule(from, vec![nt(to), t((from + to) % 2)]));
            }
        }}
        for start in 0..3 {
            let normalized = compare_ordered(&input, start);
            assert_eq!(bounded_language(&normalized, start, 6), bounded_language(&input, start, 6),
                "graph={bits:09b} start={start}");
            assert!(!has_indirect_left_recursion(&normalized), "graph={bits} start={start}");
        }
    }
}

#[test]
fn interior_cycles_with_nullable_exits_and_prefixes_remain_exact() {
    for nullable in 0..8 {
        let mut input = vec![
            rule(0, vec![nt(0), t(0)]), rule(0, vec![nt(1), t(1)]),
            rule(0, vec![t(2)]), rule(1, vec![nt(0), t(0)]),
            rule(1, vec![nt(2), nt(0), t(1)]), rule(2, vec![t(3)]),
        ];
        for i in 0..3 { if nullable & (1 << i) != 0 { input.push(rule(i, vec![])); }}
        for start in 0..3 {
            let normalized = compare_ordered(&input, start);
            let mut expected = bounded_language(&input, start, 6);
            expected.remove(&Vec::new());
            assert_eq!(bounded_language(&normalized, start, 6), expected,
                "nullable={nullable} start={start}");
        }
    }
}

#[test]
fn interior_loop_closure_is_not_a_finite_unrolling() {
    let input = vec![
        rule(0, vec![nt(0), t(0)]), rule(0, vec![nt(1), t(0)]),
        rule(0, vec![t(1)]), rule(1, vec![nt(0), t(2)]),
    ];
    let normalized = compare_ordered(&input, 1);
    for repetitions in [0, 1, 2, 7, 31, 128, 513] {
        let mut word = vec![1]; word.extend(std::iter::repeat_n(0, repetitions)); word.push(2);
        assert!(earley_accepts(&input, 1, &word));
        assert!(earley_accepts(&normalized, 1, &word), "repetitions={repetitions}");
        word.push(0);
        assert!(!earley_accepts(&normalized, 1, &word), "unexpected trailing token");
    }
}

#[path = "normalization_archived_mismatches_tests.rs"]
mod archived_mismatch_tests;

#[test]
fn unit_scc_collapse_keeps_unit_exits_from_the_component() {
    // 0 <-> 1 is a unit cycle; 0 -> 2 leaves it and is 0's only way to a word.
    let rules = vec![
        rule(0, vec![nt(1)]),
        rule(1, vec![nt(0)]),
        rule(0, vec![nt(2)]),
        rule(1, vec![t(1), nt(0)]),
        rule(2, vec![t(0)]),
    ];
    let mut edit = Edit::new(rules.clone());
    assert!(expand_unit_sccs(&mut edit));
    let collapsed = edit.view().iter().cloned().collect::<Vec<_>>();
    for start in [0, 1] {
        assert_eq!(
            bounded_language(&collapsed, start, 4),
            bounded_language(&rules, start, 4),
        );
    }
}

/// The rules after normalization. Doesn't compare with the reference, which
/// has no answer where only `eliminate_right_recursion_in_order` ends.
fn normalized(input: &[Rule], start: u32) -> Vec<Rule> {
    let mut rules = input.to_vec();
    normalize_impl(&mut rules, start);
    let nullable = Nullable::compute(View::plain(&rules));
    assert!(nullable.is_empty());
    assert!(!BoundaryGraph::build(View::plain(&rules), &nullable, Boundary::Right).has_indirect_cycle());
    rules
}

#[test]
fn right_recursion_cycle_through_a_right_recursive_nonterminal_stays_small() {
    // Prefix operators and casts, as in C.
    // 0: "x" | "&" 1
    // 1: 0 | "(" "i" ")" 1
    let casts = vec![
        rule(0, vec![t(0)]),
        rule(0, vec![t(1), nt(1)]),
        rule(1, vec![nt(0)]),
        rule(1, vec![t(2), t(3), t(4), nt(1)]),
    ];
    let rules = normalized(&casts, 0);
    assert_eq!(bounded_language(&rules, 0, 9), bounded_language(&casts, 0, 9));
    assert!(rules.len() <= 16, "{} rules", rules.len());
}

/// Small rule sets with many right ends, unit rules and rules like `x: x a x`.
fn random_rules(seed: u64) -> Vec<Rule> {
    let mut random = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut below = |n: u32| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        ((random >> 20) % u64::from(n)) as u32
    };
    let (nts, terminals) = (2 + below(4), 1 + below(3));
    let ends = 2 + below(7); // of 10, the right ends that are nonterminals
    let mut rules = Vec::new();
    for lhs in 0..nts {
        rules.push(rule(lhs, vec![t(below(terminals))]));
        for _ in 0..1 + below(4) {
            let length = [1, 2, 2, 3, 3, 4][below(6) as usize];
            let mut rhs: Vec<Symbol> = (0..length)
                .map(|_| if below(3) == 0 { nt(below(nts)) } else { t(below(terminals)) })
                .collect();
            if below(10) < ends {
                rhs[length - 1] = nt(below(nts));
            }
            if length > 1 && below(8) == 0 {
                (rhs[0], rhs[length - 1]) = (nt(lhs), nt(lhs));
            }
            rules.push(rule(lhs, rhs));
        }
        if below(8) == 0 {
            rules.push(rule(lhs, vec![]));
        }
    }
    rules
}

/// Some of these grew beyond a gigabyte, in the left recursion that the new
/// order brings. Now they stay right recursive, for the table build to refuse.
#[test]
fn random_right_recursion_ends_and_keeps_the_language() {
    let mut refused = 0;
    for seed in 0..600 {
        let input = random_rules(seed);
        let mut rules = input.clone();
        normalize_impl(&mut rules, 0);
        assert!(rules.len() < 20_000, "{seed}: {} rules", rules.len());
        let nullable = Nullable::compute(View::plain(&rules));
        refused += usize::from(BoundaryGraph::build(View::plain(&rules), &nullable, Boundary::Right).has_indirect_cycle());
        if rules.len() < 1_000 {
            let mut words = bounded_language(&input, 0, 5);
            words.remove(&Vec::new());
            assert_eq!(bounded_language(&rules, 0, 5), words, "{seed}");
        }
    }
    assert!(refused < 10, "{refused} of 600 refused");
}

/// The first order of substitution takes gigabytes here, the second stays small.
#[test]
fn left_recursion_leaves_an_order_that_grows_without_end() {
    let input = random_rules(3275);
    let mut rules = input.clone();
    normalize_impl(&mut rules, 0);
    assert!(!has_indirect_left_recursion(&rules));
    assert!(rules.len() < 1_000, "{} rules", rules.len());
    let mut words = bounded_language(&input, 0, 5);
    words.remove(&Vec::new());
    assert_eq!(bounded_language(&rules, 0, 5), words);
}

/// Without the new order the recursion stays, as before, for the table build to report.
#[test]
fn the_new_order_can_be_left_out() {
    let run = |allowed| {
        let mut rules = vec![
            rule(0, vec![t(0)]),
            rule(0, vec![t(0), t(0), nt(1)]),
            rule(1, vec![t(0)]),
            rule(1, vec![t(0), nt(1)]),
            rule(1, vec![nt(0)]),
            rule(1, vec![nt(1), nt(0), t(0), nt(1)]),
        ];
        let used = with_right_recursion_in_order(allowed, || normalize_impl(&mut rules, 0));
        (used.used, has_indirect_recursion(&rules))
    };
    assert_eq!(run(true), (true, false));
    assert_eq!(run(false), (false, true));
    assert_eq!(run(true), (true, false));
}

/// `r0: "a" r1 | "b"`, `r1: "a" r2 | "b"` and so on, back to `r0`. The new order
/// writes about `RING * RING` symbols here, more than its room. Substitution
/// alone needs more than one pass of 200 rounds, but it ends.
#[test]
fn a_long_cycle_is_left_to_substitution() {
    const RING: u32 = 1_100;
    let ring = (0..RING)
        .flat_map(|i| [rule(i, vec![t(0), nt((i + 1) % RING)]), rule(i, vec![t(1)])])
        .collect::<Vec<_>>();

    let mut rules = ring.clone();
    let first = with_right_recursion_in_order(true, || normalize_impl(&mut rules, 0));
    assert!(first.gave_up && has_indirect_recursion(&rules), "the ring is too short for this test");

    let mut rules = ring.clone();
    normalize_in_order_or_not(&mut rules, 0);
    assert!(!has_indirect_recursion(&rules));
    let words = (1..=5).map(|n| [vec![0; n - 1], vec![1]].concat()).collect::<BTreeSet<_>>();
    assert_eq!(bounded_language(&rules, 0, 5), words);
}

/// `r0: "x" | "-" r0 | "!" r0 | "&" r1` and so on, back to `r0`. About 15,000
/// nonterminals leave the cycle before the limit. Going through all rules of the
/// cycle for each of them would be 1,250 million rules.
#[test]
fn a_cycle_of_many_nonterminals_soon_reaches_the_limit() {
    const RING: u32 = 20_000;
    let mut rules = (0..RING)
        .flat_map(|i| {
            [
                rule(i, vec![t(0)]),
                rule(i, vec![t(1), nt(i)]),
                rule(i, vec![t(2), nt(i)]),
                rule(i, vec![t(3), nt((i + 1) % RING)]),
            ]
        })
        .collect::<Vec<_>>();
    let started = Instant::now();
    let run = with_right_recursion_in_order(true, || normalize_impl(&mut rules, 0));
    assert!(run.gave_up && has_indirect_recursion(&rules));
    let seconds = started.elapsed().as_secs();
    assert!(seconds < 60, "{seconds} s");
}

fn settled(rules: Vec<Rule>, start: u32) -> Vec<Rule> {
    let mut settled = rules;
    crate::glr::operators::settle_operators(&mut settled, start);
    settled
}

#[test]
fn operators_group_to_the_left_and_prefixes_bind_tightest() {
    // s = s + s | - s | s ! | s s | a
    let rules = vec![
        rule(0, vec![nt(0), t(1), nt(0)]),
        rule(0, vec![t(2), nt(0)]),
        rule(0, vec![nt(0), t(3)]),
        rule(0, vec![nt(0), nt(0)]),
        rule(0, vec![t(0)]),
    ];
    let expected = vec![
        rule(0, vec![nt(1)]),
        rule(0, vec![nt(0), t(1), nt(1)]),
        rule(0, vec![nt(0), t(3)]),
        rule(0, vec![nt(0), nt(1)]),
        rule(1, vec![t(2), nt(1)]),
        rule(1, vec![t(0)]),
    ];
    assert_eq!(settled(rules, 0), expected);
}

#[test]
fn operators_with_symbols_of_their_own_are_settled() {
    // s = ops | atom; ops = sum | product; sum = s + s; product = s * s
    let rules = vec![
        rule(0, vec![nt(1)]),
        rule(0, vec![nt(4)]),
        rule(1, vec![nt(2)]),
        rule(1, vec![nt(3)]),
        rule(2, vec![nt(0), t(1), nt(0)]),
        rule(3, vec![nt(0), t(2), nt(0)]),
        rule(4, vec![t(0)]),
        rule(4, vec![t(3), nt(0), t(4)]),
    ];
    let actual = settled(rules.clone(), 0);
    let expected = vec![
        rule(0, vec![nt(5)]),
        rule(0, vec![nt(0), t(1), nt(5)]),
        rule(0, vec![nt(0), t(2), nt(5)]),
        rule(5, vec![nt(4)]),
        rule(4, vec![t(0)]),
        rule(4, vec![t(3), nt(0), t(4)]),
    ];
    assert_eq!(actual, expected);
    assert_eq!(bounded_language(&actual, 0, 7), bounded_language(&rules, 0, 7));
}

#[test]
fn operator_symbols_with_other_uses_are_not_copied() {
    // s = sum | a | [ sum ]; sum = s + s
    let rules = vec![
        rule(0, vec![nt(1)]),
        rule(0, vec![t(0)]),
        rule(0, vec![t(2), nt(1), t(3)]),
        rule(1, vec![nt(0), t(1), nt(0)]),
    ];
    assert_eq!(settled(rules.clone(), 0), rules);
}

#[test]
fn operators_that_other_symbols_lead_back_to_are_left_alone() {
    // m = b s, and either s = s s | a m | a or s = s s | m c | a.
    let rules = |last: Rule| vec![rule(0, vec![nt(0), nt(0)]), rule(0, vec![t(0)]), last, rule(1, vec![t(1), nt(0)])];
    let open = rules(rule(0, vec![t(0), nt(1)]));
    assert_eq!(settled(open.clone(), 0), open);
    let closed = rules(rule(0, vec![nt(1), t(2)]));
    assert_ne!(settled(closed.clone(), 0), closed);

    // The same at the front, and with an empty symbol n behind it: m = s b, n = c | nothing.
    let rules = |last: Vec<Symbol>| {
        vec![
            rule(0, vec![nt(0), nt(0)]),
            rule(0, vec![t(0)]),
            rule(0, last),
            rule(1, vec![nt(0), t(1)]),
            rule(2, vec![t(2)]),
            rule(2, vec![]),
        ]
    };
    for last in [vec![nt(1), t(0)], vec![nt(2), nt(1), t(0)], vec![t(1), nt(0), nt(2)]] {
        let open = rules(last);
        assert_eq!(settled(open.clone(), 0), open);
    }
}

#[test]
fn unambiguous_operators_are_left_alone() {
    // Levels of operators, a list, and a prefix without anything behind it.
    let rules = vec![
        rule(0, vec![nt(0), t(1), nt(1)]),
        rule(0, vec![nt(1)]),
        rule(1, vec![nt(1), t(2), nt(2)]),
        rule(1, vec![nt(2)]),
        rule(2, vec![t(3), nt(2)]),
        rule(2, vec![t(4), nt(0), t(5)]),
        rule(2, vec![t(0)]),
        rule(2, vec![nt(2)]),
    ];
    assert_eq!(settled(rules.clone(), 0), rules);
}

#[test]
fn settling_operators_keeps_every_bounded_text() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) % below
    };
    let mut changed = 0;
    for _ in 0..10_000 {
        let rules: Vec<Rule> = (0..3 + next(5))
            .map(|_| {
                let lhs = next(3) as u32;
                let rhs = (0..next(4)).map(|_| match next(5) {
                    symbol @ 0..3 => nt(symbol as u32),
                    terminal => t(terminal as u32 - 3),
                });
                rule(lhs, rhs.collect())
            })
            .collect();
        let actual = settled(rules.clone(), 0);
        if actual == rules {
            continue;
        }
        changed += 1;
        assert!(actual.len() <= rules.len() + 3);
        // A symbol whose rules were taken in, or which never was there, has no text.
        let kept = |symbol: u32| {
            symbol == 0
                || rules.iter().any(|rule| rule.lhs == symbol)
                    && actual.iter().any(|rule| rule.lhs == symbol)
        };
        for symbol in (0..3).filter(|&symbol| kept(symbol)) {
            let (new, old) = (bounded_language(&actual, symbol, 4), bounded_language(&rules, symbol, 4));
            assert_eq!(new, old, "symbol {symbol} of {rules:?} became {actual:?}");
        }
    }
    assert!(changed > 200, "only {changed} grammars had operators");
}

/// Every symbol used to take a look at all rules, so this took minutes.
#[test]
fn thousands_of_symbols_with_operators_are_settled_quickly() {
    // x = x + x | a | ( y ), y = y + y | a | ( z ), and so on
    const SYMBOLS: u32 = 20_000;
    let rules = (0..SYMBOLS).flat_map(|symbol| {
        let next = (symbol + 1) % SYMBOLS;
        [vec![nt(symbol), t(1), nt(symbol)], vec![t(0)], vec![t(2), nt(next), t(3)]].map(|rhs| rule(symbol, rhs))
    });
    let started = std::time::Instant::now();
    let settled = settled(rules.collect(), 0);
    assert_eq!(settled.len(), 4 * SYMBOLS as usize);
    assert_eq!(settled[..2], [rule(0, vec![nt(SYMBOLS)]), rule(0, vec![nt(0), t(1), nt(SYMBOLS)])]);
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
}

#[test]
fn same_rules_as_before() {
    let mut seed = 0x1234_5678_9abc_def1_u64;
    let mut next = |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) % below
    };
    let mut changed = 0;
    for at in 0..400_000u64 {
        let symbols = 2 + at % 6;
        let mut rules: Vec<Rule> = (0..3 + next(4 + symbols * 2)).map(|_| {
            let lhs = next(symbols) as u32;
            let mut rhs: Vec<Symbol> = (0..next(4)).map(|_| if next(5) < 2 { nt(next(symbols) as u32) } else { t(next(3) as u32) }).collect();
            if next(3) == 0 { rhs.insert(0, nt(lhs)); }
            if next(3) == 0 { rhs.push(nt(lhs)); }
            rule(lhs, rhs)
        }).collect();
        let before = rules.clone();
        let mut old = rules.clone();
        crate::glr::operators_old::settle_operators(&mut old, 0);
        crate::glr::operators::settle_operators(&mut rules, 0);
        assert_eq!(rules, old, "{before:?}");
        changed += (rules != before) as u32;
    }
    println!("changed {changed}");
    assert!(changed > 20_000, "{changed}");
}
