//! A small ambiguous grammar. Some states of its masks differ in a single exception, so they are easy to join by mistake.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};

#[test]
fn states_that_differ_in_one_exception_stay_apart() {
    let source = "start n0\nnt n0 = \"a\" | n2 n1 n3 | n2 n0 \"a\"\nnt n1 = \"c\" | \"b\" | \"a\" \"c\" \"a\"\nnt n2 = \"a\" | \"a\" \"b\" n2\nnt n3 = \"b\" | \"b\"\n";
    // Every word of one to three letters.
    let letters = ["a", "b", "c"];
    let mut words = letters.map(String::from).to_vec();
    for from in [0, 3] {
        let longer: Vec<String> = words[from..].iter().flat_map(|word| letters.map(|letter| format!("{word}{letter}"))).collect();
        words.extend(longer);
    }
    let vocab = Vocab::new(words.iter().enumerate().map(|(id, word)| (id as u32, word.clone().into_bytes()))).unwrap();
    // Worked out from the grammar by a program that doesn't use this library.
    let expected = "a b c aa ab ac ba bb cb aaa aab aac aba abb aca acb baa bab bac bba cba";
    for (name, strategy) in [("static", MaskStrategy::FAST_MASKS), ("dynamic", MaskStrategy::FAST_COMPILE)] {
        let constraint = Grammar::from_glrm(source).unwrap().compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap();
        for text in ["aaba", "aaaba", "abaaba"] {
            let mut state = constraint.start();
            for letter in text.bytes() {
                assert!(state.commit_token(u32::from(letter - b'a')));
            }
            let mask = state.mask();
            let allowed: Vec<&str> = (0..words.len()).filter(|id| mask[id / 32] >> (id % 32) & 1 == 1).map(|id| words[id].as_str()).collect();
            assert_eq!(allowed.join(" "), expected, "{name} after {text}");
        }
    }
}
