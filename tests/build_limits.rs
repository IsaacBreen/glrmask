//! Builds that would take minutes and gigabytes end soon after they reach their limit.
use std::time::{Duration, Instant};

use glrmask::{CompileOptions, ErrorKind, Grammar, MaskStrategy, Vocab};

/// Each word may follow each other word, so the tables grow with the square of their number.
fn repeated_words(count: usize) -> String {
    let words = (0..count).map(|index| format!("\"w{}x\"", index * 7919)).collect::<Vec<_>>();
    format!("start: ({})+\n", words.join(" | "))
}

/// Each terminal is twice the next one, so the first is 2^levels letters long.
fn doubled(levels: usize) -> String {
    let rules = (0..levels).map(|level| format!("T{level}: T{0} T{0}\n", level + 1)).collect::<String>();
    format!("start: T0\n{rules}T{levels}: \"a\" | \"b\"\n")
}

#[test]
fn builds_end_soon_after_a_limit() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    let time = |options: CompileOptions| options.time_limit(Duration::from_millis(300));
    let memory = |options: CompileOptions| options.memory_limit(64 << 20);
    for (name, grammar) in [("words", repeated_words(5000)), ("doubled", doubled(24))] {
        let grammar = Grammar::from_lark(&grammar).unwrap();
        for strategy in [MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
            let options = CompileOptions::default().mask_strategy(strategy.clone());
            for (limit, options) in [("time", time(options.clone())), ("memory", memory(options))] {
                let started = Instant::now();
                let error = grammar.compile_with(&vocab, options).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::ResourceLimit, "{name} {strategy:?} {limit}: {error}");
                assert!(error.to_string().contains(&format!("{limit}_limit")), "{name} {strategy:?} {limit}: {error}");
                assert!(started.elapsed() < Duration::from_secs(20), "{name} {strategy:?} {limit}: {:?}", started.elapsed());
            }
        }
    }
}
