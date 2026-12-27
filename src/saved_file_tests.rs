//! One grammar and vocabulary give one saved file, with any number of threads.
//!
//! In unit tests every build with an l2p family orders its ids, and with one thread the parser DWA waits
//! for the common id map. Other builds do that only when it pays.

use std::collections::BTreeSet;

use crate::{CompileOptions, Grammar, MaskStrategy, Vocab};

const SCHEMA: &str = r#"{"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 12},
    "size": {"type": "integer"},
    "kind": {"enum": ["small", "smaller", "large", "larger"]},
    "tags": {"type": "array", "items": {"type": "string", "pattern": "^[a-z]{2,6}(-[0-9]+)?$"}},
    "place": {"type": "object", "properties": {
        "street": {"type": "string", "maxLength": 9},
        "number": {"type": "number"},
        "open": {"type": "boolean"}
    }, "required": ["street"], "additionalProperties": false}
}, "required": ["name", "kind"], "additionalProperties": false}"#;

const TEXT: &str = r#"{"name": "Ada", "size": -120, "kind": "smaller", "tags": ["ab", "large-07", "cd-1"],
"place": {"street": "Long St", "number": 3.5e2, "open": true}} {"name":"","kind":"larger","tags":[]}"#;

/// All single bytes and all short pieces of the text.
fn vocab() -> Vocab {
    let mut words = (0..=255u8).map(|byte| vec![byte]).collect::<BTreeSet<_>>();
    words.extend((2..=7).flat_map(|length| TEXT.as_bytes().windows(length).map(<[u8]>::to_vec)));
    Vocab::new((0..).zip(words)).unwrap()
}

#[test]
fn threads_dont_change_the_saved_file() {
    // Other tests change settings that count here.
    let _lock = crate::TEST_ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let vocab = vocab();
    let grammar = Grammar::from_json_schema(SCHEMA).unwrap();
    let save = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(crate::compiler::pipeline::COMPILE_WORKER_STACK_SIZE)
            .build()
            .unwrap();
        let options = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
        pool.install(|| grammar.compile_with(&vocab, options).unwrap().save())
    };
    let first = save(1);
    let same = [1, 2, 2, 8, 8].map(|threads| (threads, save(threads) == first));
    assert!(same.iter().all(|(_, same)| *same), "threads and whether the file is the same: {same:?}");
}

pub(crate) static PIECES: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<std::thread::ThreadId, Vec<Vec<(&'static str, Vec<u8>)>>>>> =
    std::sync::LazyLock::new(Default::default);

#[test]
fn which_piece_differs() {
    let vocab = vocab();
    let grammar = Grammar::from_json_schema(SCHEMA).unwrap();
    let count = std::env::var("COUNT").ok().and_then(|n| n.parse().ok()).unwrap_or(300);
    let mut first: Option<Vec<(&'static str, Vec<u8>)>> = None;
    let mut variants = std::collections::BTreeMap::<String, usize>::new();
    for threads in [2, 3, 4] {
        for _ in 0..count {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
                .stack_size(crate::compiler::pipeline::COMPILE_WORKER_STACK_SIZE).build().unwrap();
            let options = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
            let (a, b) = pool.install(|| {
                let constraint = grammar.compile_with(&vocab, options).unwrap();
                PIECES.lock().unwrap().clear();
                let a = constraint.save();
                (a, constraint.save())
            });
            drop(pool);
            let mut taken = PIECES.lock().unwrap().drain().flat_map(|(_, pieces)| pieces).collect::<Vec<_>>();
            let pieces = taken.pop().unwrap();
            let first = first.get_or_insert_with(|| pieces.clone());
            let mut key = format!("threads {threads} second save same {}", a == b);
            for ((name, x), (_, y)) in first.iter().zip(&pieces) {
                if x != y {
                    let at = x.iter().zip(y).position(|(x, y)| x != y);
                    let n = x.iter().zip(y).filter(|(x, y)| x != y).count();
                    key += &format!(" | {name} {} {} first at {at:?} count {n} {}", x.len(), y.len(), &blake3::hash(y).to_hex()[..6]);
                }
            }
            *variants.entry(key).or_default() += 1;
        }
    }
    for (variant, count) in variants { println!("VARIANT {count} times: {variant}"); }
}
