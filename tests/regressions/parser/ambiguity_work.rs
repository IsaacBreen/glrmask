//! Seven ambiguous grammars, each on a text with exponentially many parses.
//! The parts of stack graphs that commits and masks visit are counted, so a
//! busy machine changes nothing. Twice the text may cost eight times the work.
use std::time::{Duration, Instant};

use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Vocab};
use glrmask_glr::__private::ds::leveled_gss::{take_given_up, take_work};

const GRAMMARS: [(&str, &str, &str); 7] = [
    ("sss", "s s | s s s | 'a'", "a"),
    ("dangling", "'i' s | 'i' s 'e' s | 'x'", "i"),
    ("s_s", "s s | 'a'", "a"),
    ("sum", "s '+' s | 'a'", "a+"),
    ("sum_product", "s '+' s | s '*' s | '(' s ')' | 'a'", "a+a*"),
    ("s_s_s", "s s s | 'a'", "a"),
    ("s_s_b", "s s 'b'? | 'a'", "a"),
];

fn compile(rule: &str, strategy: MaskStrategy) -> Constraint {
    compile_glrm(&format!("start s\nnt s = {rule}"), strategy)
}

fn compile_glrm(grammar: &str, strategy: MaskStrategy) -> Constraint {
    let vocab = Vocab::new((0..128u32).map(|byte| (byte, vec![byte as u8]))).unwrap();
    let grammar = Grammar::from_glrm(grammar).unwrap();
    grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap()
}

/// The work of each step, a commit and its mask.
fn work(constraint: &Constraint, text: impl Iterator<Item = u8>) -> Vec<u64> {
    let mut state = constraint.start();
    state.mask();
    take_work();
    text.map(|byte| {
        assert!(state.commit_token(u32::from(byte)));
        state.mask();
        take_work()
    })
    .collect()
}

#[test]
fn work_grows_slowly_on_ambiguous_texts() {
    let mut counted = 0;
    for (name, rule, text) in GRAMMARS {
        let constraint = compile(rule, MaskStrategy::FAST_MASKS);
        let steps = work(&constraint, text.bytes().cycle().take(64));
        let most = |length: usize| steps[..length].iter().copied().max().unwrap();
        counted += most(64);
        assert!(most(64) <= 8 * most(32).max(MANY), "{name}: {} at 32, {} at 64", most(32), most(64));
        assert!(most(32) <= 8 * most(16).max(MANY), "{name}: {} at 16, {} at 32", most(16), most(32));
    }
    assert!(counted > 0, "nothing was counted");
}

/// Operators that leave the grouping open are settled when the grammar is
/// compiled. There is only one stack then, and nothing to join.
#[test]
fn settled_operators_take_no_more_work_in_a_long_text() {
    for (name, rule, text) in GRAMMARS.into_iter().filter(|(name, ..)| ["s_s", "sum", "sum_product"].contains(name)) {
        for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
            let steps = work(&compile(rule, strategy.clone()), text.bytes().cycle().take(400));
            assert_eq!(steps.iter().max(), steps[..20].iter().max(), "{name} {strategy:?}");
        }
    }
}

const TAGS: &str = "i*\nnt i = 'a' | 'a' s 'A' | 'b' | 'b' s 'B' | 'c' | 'c' s 'C' | '.'";

/// A tag may stay open, so after n tags the stacks are all that leave some of
/// them out: 2^n. A step used to take longer with every tag.
#[test]
fn tags_that_may_stay_open_take_as_long_in_a_long_text() {
    take_as_long_in_a_long_text(TAGS, &["a", "abc", "abaAacaA", "ab.B"]);
}

/// A commit in dynamic makes sets of all the stacks where joining takes too
/// long. That gets slow in a long text, so with tags it should hardly happen.
#[test]
fn commits_in_dynamic_stay_on_the_graph_with_tags() {
    let constraint = compile(TAGS, MaskStrategy::FAST_COMPILE);
    for text in ["a", "abc", "abaAacaA", "ab.B"] {
        let mut state = constraint.start();
        take_given_up();
        for byte in text.bytes().cycle().take(900) {
            assert!(state.commit_token(u32::from(byte)));
        }
        let given_up = take_given_up();
        assert!(given_up <= 9, "{text}: {given_up}");
    }
}

/// The set of stacks holds the one before, all the way down, and beside it a few
/// short stacks. Parts that remembered only those took longer with every letter.
#[test]
fn other_growing_sets_of_stacks_take_as_long_in_a_long_text() {
    for rule in ["s s s | s s | 'a'", "s s s | 'a' s | 'a'", "'a' s s | 'a'", "'a' s | 'a' s 'b' s | 'c'"] {
        take_as_long_in_a_long_text(rule, &["a"]);
    }
}

/// Random grammars on which joining children of a value early doesn't pay. Every step
/// brought new parts, until each join was a very long one: 3,400,000 parts for a letter.
/// How many it takes depends on the order of hash tables, so the limits leave room.
#[test]
fn early_joins_stay_few_where_they_do_not_pay() {
    let grammars = [
        (
            "nt n0 = n1 n0 | 'b' n0 n1 | 'b' n1 'a' n1 | n0 | 'a'\n\
             nt n1 = n0 'a' n0 n1 | 'c' 'a' | n1 | 'b' 'c' 'b' | 'b'",
            "bbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbbbbabbbb",
            40 * MANY,
        ),
        (
            "nt n0 = n0 n2 | 'a'\n\
             nt n1 = 'b' n0 'c' n0 | n2 n2 n0 'b' | n2 n1 n0 n1 | 'a'\n\
             nt n2 = n0 | 'b' n0 'a' n2 | 'b' n1 | n0 n0 n2 'a' | 'b'",
            "abaaaabbbbacabbbbbbbbbbbbbbbbbbbbbbacaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbabbbbbbbbbbbb",
            300 * MANY,
        ),
        (
            "nt n0 = 'c' n1 | n0 | n0 n1 'c' 'c' | 'c' | 'b'\n\
             nt n1 = n1 'a' 'a' | n2 n1 | n2 n0 n2 | 'a'\n\
             nt n2 = 'c' n1 'b' | 'a' | 'b' 'c' | 'c' | 'b'",
            "bacbabacaacaababababcababababbaaabcaabbbbbbbbbbbbbbbbbbbbacbbbbbbb",
            40 * MANY,
        ),
        (
            "nt n0 = 'a' | n1 n2 'b'\n\
             nt n1 = 'b' | n2 n2 n1 'b'\n\
             nt n2 = 'a' | n1 | 'a' n0",
            "abaaabaababaaaaaababbbaabaaababaabaaaaabbaaabaabbaaaaabaabb",
            40 * MANY,
        ),
    ];
    for (rules, text, most) in grammars {
        let grammar = format!("start n0\n{rules}");
        let (one, two) = (compile_glrm(&grammar, MaskStrategy::FAST_MASKS), compile_glrm(&grammar, MaskStrategy::FAST_COMPILE));
        let (mut one, mut two) = (one.start(), two.start());
        let started = Instant::now();
        take_work();
        for (step, byte) in text.bytes().enumerate() {
            let [first, second] = [&mut one, &mut two].map(|state| {
                assert!(state.commit_token(u32::from(byte)));
                let mask = state.mask();
                let work = take_work();
                assert!(work <= most, "{grammar}\n{step}: {work}");
                assert!(started.elapsed() < Duration::from_secs(60), "{grammar}\n{step}: {:?}", started.elapsed());
                mask
            });
            assert_eq!(first, second, "{grammar}\n{step}");
        }
    }
}

fn take_as_long_in_a_long_text(rule: &str, texts: &[&str]) {
    let (one, two) = (compile(rule, MaskStrategy::FAST_MASKS), compile(rule, MaskStrategy::FAST_COMPILE));
    for text in texts {
        let most = work(&one, text.bytes().cycle().take(2000)).into_iter().max().unwrap();
        assert!(most <= 2 * MANY, "{rule}, {text}: {most}");
        let (mut one, mut two) = (one.start(), two.start());
        for (step, byte) in text.bytes().cycle().take(40).enumerate() {
            assert!(one.commit_token(u32::from(byte)) && two.commit_token(u32::from(byte)), "{rule}, {text} {step}");
            assert_eq!(one.mask(), two.mask(), "{rule}, {text} {step}");
        }
    }
}

/// A mask in static takes the stack graph apart, one state after the other. On
/// this grammar each part of the graph has a child at nearly each depth, and
/// joining those anew at every state took 148,426 at 64 letters.
#[test]
fn taking_a_wide_graph_apart_rebuilds_it_once() {
    let constraint = compile("s s 'b'? | 'a'", MaskStrategy::FAST_MASKS);
    let most = work(&constraint, std::iter::repeat_n(b'a', 64)).into_iter().max().unwrap();
    assert!(most < 40_000, "{most}");
}

/// Here a value has a child at each second depth. Asking all pairs of them for
/// known results makes the work grow with the cube of the length.
#[test]
fn many_children_of_a_value_ask_only_their_neighbors() {
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let constraint = compile("'a' s 'a' | 'a'", strategy);
        let most = work(&constraint, std::iter::repeat_n(b'a', 320)).into_iter().max().unwrap();
        assert!(most < 400_000, "{most}");
    }
}

/// In dynamic it used to join as much as the commit and the mask together.
#[test]
fn asking_whether_a_text_is_complete_joins_nothing() {
    for (name, rule, text) in GRAMMARS {
        for (mode, strategy) in [("static", MaskStrategy::FAST_MASKS), ("dynamic", MaskStrategy::FAST_COMPILE)] {
            let constraint = compile(rule, strategy);
            let mut state = constraint.start();
            for (step, byte) in text.bytes().cycle().take(40).enumerate() {
                assert!(state.commit_token(u32::from(byte)));
                take_work();
                state.is_accepting();
                assert_eq!(take_work(), 0, "{name} {mode} {step}");
            }
        }
    }
}

/// Joins open a deep stack only where two differ. They used to copy all of it
/// once for each value: 1,000 brackets took a gigabyte.
#[test]
fn work_does_not_grow_with_the_depth() {
    let vocab = Vocab::new((0..128u32).map(|byte| (byte, vec![byte as u8]))).unwrap();
    for (name, strategy) in [("static", MaskStrategy::FAST_MASKS), ("dynamic", MaskStrategy::FAST_COMPILE)] {
        let grammar = Grammar::from_glrm("start s\nnt s = '(' s ')' | e\nnt e = e e | 'a'").unwrap();
        let constraint = grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap();
        let most = |depth: usize| {
            let text = std::iter::repeat_n(b'(', depth).chain([b'a'; 24]);
            work(&constraint, text).into_iter().skip(depth).max().unwrap()
        };
        let (shallow, deep) = (most(100), most(1000));
        assert!(deep <= 2 * shallow.max(MANY), "{name}: {shallow} at 100, {deep} at 1,000");
    }
}

/// Short texts may pay for starting to remember.
const MANY: u64 = 1_000;

#[test]
fn ambiguous_masks_agree_with_the_dynamic_runtime() {
    for (name, rule, text) in GRAMMARS {
        let (one, two) = (compile(rule, MaskStrategy::FAST_MASKS), compile(rule, MaskStrategy::FAST_COMPILE));
        let (mut one, mut two) = (one.start(), two.start());
        for (step, byte) in text.bytes().cycle().take(40).enumerate() {
            assert_eq!(one.commit_token(u32::from(byte)), two.commit_token(u32::from(byte)), "{name} {step}");
            assert_eq!(one.mask(), two.mask(), "{name} {step}");
            assert_eq!(one.is_accepting(), two.is_accepting(), "{name} {step}");
        }
    }
}

/// Any character can be skipped here, so every bracket and letter has several readings and the stacks share most of
/// their parts. Asking each path what it forbids took 8 seconds in static and 50 in dynamic for one byte.
#[test]
fn stacks_with_many_paths_are_walked_once() {
    let source = r#"start s
ignore ANY
t ANY = /[\x00-~]/
nt s = item* "{" "}"
nt item = WORD | CALL (item | block)* ")" | "(" item* ")"
nt block = "{" s* "}"
t CALL = /[a-z]+\(/
t WORD = /[a-z]+/
"#;
    let vocab = Vocab::new((0..128u32).map(|byte| (byte, vec![byte as u8]))).unwrap();
    let grammar = Grammar::from_glrm(source).unwrap();
    let [one, two] = [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE]
        .map(|strategy| grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap());
    let (mut one, mut two) = (one.start(), two.start());
    let text = "]l(url)l(ll(urrl(({l(url(|l.l(:rl(({l(url(a)u]l(url)l(ll(urrl(({l(url(|l.l(:rl(({";
    for (step, byte) in text.bytes().enumerate() {
        assert!(one.commit_token(u32::from(byte)) && two.commit_token(u32::from(byte)), "{step}");
        assert_eq!(one.mask(), two.mask(), "{step}");
    }
}
