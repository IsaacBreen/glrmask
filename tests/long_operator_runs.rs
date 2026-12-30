//! Tokens that are long runs of operators, such as a comment line of dashes.
//!
//! Static masks read such a token as a path of many terminals. The parser
//! automaton for it is solved in pieces from its end, and has to allow the same
//! tokens as dynamic masks, which read the bytes one by one.

use glrmask::{CompileOptions, Constraint, ConstraintState, Grammar, MaskStrategy, Vocab};

fn vocab() -> Vocab {
    let mut tokens = vec![
        b"-".to_vec(),
        b"+".to_vec(),
        b"=".to_vec(),
        b"(".to_vec(),
        b")".to_vec(),
        b"x".to_vec(),
        b" ".to_vec(),
        b"--".to_vec(),
        b"-x".to_vec(),
        b"x-".to_vec(),
    ];
    for length in [3, 5, 8, 11, 12, 13, 16, 17, 24, 40] {
        tokens.push(vec![b'-'; length]);
        tokens.push([vec![b'-'; length], b"x".to_vec()].concat());
        tokens.push([b"x".to_vec(), vec![b'-'; length]].concat());
        tokens.push([b"(".to_vec(), vec![b'-'; length], b" ".to_vec()].concat());
    }
    for length in [6, 13, 20] {
        tokens.push(b"=-".repeat(length));
        tokens.push([b"=-".repeat(length), b"=".to_vec()].concat());
        tokens.push(b"-+".repeat(length));
        tokens.push(b"(-".repeat(length));
        tokens.push([vec![b'('; length], b"x".to_vec()].concat());
        tokens.push([b"x".to_vec(), vec![b')'; length]].concat());
    }
    Vocab::new((0u32..).zip(tokens)).unwrap()
}

fn compile(grammar: &Grammar, vocab: &Vocab, strategy: MaskStrategy) -> Constraint {
    grammar.compile_with(vocab, CompileOptions::default().mask_strategy(strategy)).unwrap()
}

/// Compare the masks after every path of at most `depth` allowed tokens.
fn compare(
    statically: &ConstraintState,
    dynamically: &ConstraintState,
    depth: usize,
    path: &mut Vec<u32>,
    name: &str,
) {
    let mask = statically.mask();
    assert_eq!(mask, dynamically.mask(), "{name}: mask after {path:?}");
    if depth == 0 {
        return;
    }
    for (word_index, &word) in mask.iter().enumerate() {
        for bit in (0..32).filter(|bit| word & (1 << bit) != 0) {
            let token = word_index as u32 * 32 + bit;
            let (mut left, mut right) = (statically.clone(), dynamically.clone());
            assert_eq!(left.commit_token(token), right.commit_token(token), "{name}: {token}");
            path.push(token);
            compare(&left, &right, depth - 1, path, name);
            path.pop();
        }
    }
}

fn check(name: &str, lark: &str) {
    let vocab = vocab();
    let grammar = Grammar::from_lark(lark).unwrap();
    let statically = compile(&grammar, &vocab, MaskStrategy::FAST_MASKS);
    let dynamically = compile(&grammar, &vocab, MaskStrategy::FAST_COMPILE);
    compare(&statically.start(), &dynamically.start(), 2, &mut Vec::new(), name);
}

#[test]
fn a_run_splits_into_two_operators_in_any_mixture() {
    check(
        "ambiguous",
        r#"
start: e
e: "x" | "(" e ")" | "-" e | "--" e | e "--" | e "-" e
"#,
    );
}

/// Without an ignored blank: two runs with a blank between them take dynamic
/// masks a very long time.
#[test]
fn operators_with_precedence_as_in_java() {
    check(
        "java",
        r#"
start: sum
sum: unary | sum "+" unary | sum "-" unary
unary: "-" unary | "+" unary | "--" unary | "++" unary | postfix
postfix: atom | postfix "--" | postfix "++"
atom: "x" | "(" sum ")"
"#,
    );
}

/// The two operators mean different things, so a run has to be counted.
#[test]
fn a_run_of_even_length() {
    check(
        "even",
        r#"
start: "x" pairs "x"
pairs: "-" "-" | "-" pairs "-"
"#,
    );
}

/// A bounded count: longer runs must stay forbidden.
#[test]
fn a_run_of_bounded_length() {
    check(
        "bounded",
        r#"
start: "x" "-"~3..17 "x"
"#,
    );
}

#[test]
fn a_row_of_two_operators_in_turn() {
    check(
        "row",
        r#"
start: e
e: "x" | "=" e | "-" e | "--" e | "=-" e | e "=" e | "(" e ")"
"#,
    );
}

/// Every stack of brackets is different, so nothing becomes equal early.
#[test]
fn deep_brackets() {
    check(
        "brackets",
        r#"
start: e
e: "x" | "(" e ")" | "(" "-" e ")" | e "-" e
"#,
    );
}
