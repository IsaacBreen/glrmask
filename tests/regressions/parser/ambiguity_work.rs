//! Seven ambiguous grammars, each on a text with exponentially many parses.
//! The parts of stack graphs that commits and masks visit are counted, so a
//! busy machine changes nothing. Twice the text may cost eight times the work.
use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Vocab};
use glrmask_glr::__private::ds::leveled_gss::take_work;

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
    for (name, rule, text) in GRAMMARS {
        let constraint = compile(rule, MaskStrategy::FAST_MASKS);
        let steps = work(&constraint, text.bytes().cycle().take(64));
        let most = |length: usize| steps[..length].iter().copied().max().unwrap();
        assert!(most(64) > 0, "{name}: nothing was counted");
        assert!(most(64) <= 8 * most(32).max(MANY), "{name}: {} at 32, {} at 64", most(32), most(64));
        assert!(most(32) <= 8 * most(16).max(MANY), "{name}: {} at 16, {} at 32", most(16), most(32));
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
