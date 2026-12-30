//! One text of a random grammar by itself: every commit and mask with its time.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use std::time::Instant;

fn main() {
    let file = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let (source, path) = file.split_once("---\n").unwrap();
    let path: Vec<u32> = path.trim().trim_matches(['[', ']']).split(", ").map(|t| t.parse().unwrap()).collect();
    let letters = b"abc ";
    let mut words: Vec<Vec<u8>> = letters.iter().map(|&x| vec![x]).collect();
    let mut last = words.clone();
    for _ in 0..2 {
        last = last.iter().flat_map(|w| letters.iter().map(move |&x| [&w[..], &[x]].concat())).collect();
        words.extend(last.clone());
    }
    words.extend([b"aaaaaaaa".to_vec(), b"abababab".to_vec(), b"aaaabbbbcccc".to_vec(), vec![b'b'; 20]]);
    let vocab = Vocab::new((0u32..).zip(words.clone()).collect::<Vec<_>>()).unwrap();
    let constraint = Grammar::from_glrm(source)
        .unwrap()
        .compile_with(&vocab, CompileOptions::default().mask_strategy(if std::env::args().nth(2).as_deref() == Some("dynamic") { MaskStrategy::FAST_COMPILE } else { MaskStrategy::FAST_MASKS }))
        .unwrap();
    let mut state = constraint.start();
    for (at, &token) in path.iter().enumerate() {
        let start = Instant::now();
        assert!(state.commit_token(token));
        let commit = start.elapsed();
        let start = Instant::now();
        let mask: Vec<u32> = state.mask().to_vec();
        let sum = mask.iter().fold(0u32, |sum, &word| sum.rotate_left(5).wrapping_mul(0x9e37_79b9) ^ word);
        println!("{at:2} {:?}: commit {:.1} ms, mask {:.1} ms, {sum:08x}", String::from_utf8_lossy(&words[token as usize]), commit.as_secs_f64() * 1e3, start.elapsed().as_secs_f64() * 1e3);
    }
}
