//! Seven ambiguous grammars, each on a text with exponentially many parses.
//! The parts of stack graphs that commits and masks visit are counted, so a
//! busy machine changes nothing. Twice the text may cost eight times the work.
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
    let vocab = Vocab::new((0..128u32).map(|byte| (byte, vec![byte as u8]))).unwrap();
    let grammar = Grammar::from_glrm(&format!("start s\nnt s = {rule}")).unwrap();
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
