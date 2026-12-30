//! A grammar that is LR(1) and not LALR(1): merging its states gives a reduce/reduce conflict.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};

#[test]
fn merged_lookaheads_allow_no_extra_token() {
    let source = "start s\nnt s = \"a\" e \"a\" | \"b\" e \"b\" | \"a\" f \"b\" | \"b\" f \"c\"\nnt e = \"x\" | \"(\" e \")\"\nnt f = \"x\" | \"(\" f \")\"\n";
    // Every word of one to three letters.
    let letters = ["a", "b", "c", "x", "(", ")"];
    let mut words = letters.map(String::from).to_vec();
    for from in [0, letters.len()] {
        let longer: Vec<String> = words[from..].iter().flat_map(|word| letters.map(|letter| format!("{word}{letter}"))).collect();
        words.extend(longer);
    }
    let vocab = Vocab::new(words.iter().enumerate().map(|(id, word)| (id as u32, word.clone().into_bytes()))).unwrap();
    // The language itself: the brackets are balanced, and the first letter decides which last letters can follow.
    let ends = |first: char| if first == 'a' { ["a", "b"] } else { ["b", "c"] };
    let mut language = Vec::new();
    for first in ['a', 'b'] {
        for depth in 0..=5 {
            language.extend(ends(first).map(|last| format!("{first}{}x{}{last}", "(".repeat(depth), ")".repeat(depth))));
        }
    }
    for (name, strategy) in [("static", MaskStrategy::FAST_MASKS), ("dynamic", MaskStrategy::FAST_COMPILE)] {
        let constraint = Grammar::from_glrm(source).unwrap().compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap();
        for text in ["", "a", "b", "ax", "bx", "a(", "b(x", "a(x)", "b(x)", "a((x", "b((x)", "a((x))", "axa", "bxc"] {
            let mut state = constraint.start();
            for letter in text.chars() {
                let id = letters.iter().position(|l| l.starts_with(letter)).unwrap();
                assert!(state.commit_token(id as u32), "{name}: {text}");
            }
            let mask = state.mask();
            for (id, word) in words.iter().enumerate() {
                let longer = format!("{text}{word}");
                let expected = language.iter().any(|sentence| sentence.starts_with(&longer));
                assert_eq!(mask[id / 32] >> (id % 32) & 1 == 1, expected, "{name}: {word} after {text:?}");
            }
        }
    }
}
