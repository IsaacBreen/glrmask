//! One grammar and vocabulary give one saved file, however the build's threads
//! run.
//!
//! Two equal token sets were once two objects, and the order of their addresses
//! decided which of them the automata kept. The masks were the same, the files
//! weren't.

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hasher};
use std::process::Command;

use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};

const CHILD: &str = "GLRMASK_TEST_SAME_SAVED_BYTES_BUILDS";
const LINE: &str = "saved bytes: ";
const SCHEMA: &str = r#"{"type": "object", "properties": {
    "afgeitdqy": {"type": "string", "maxLength": 25},
    "dkcc": {"type": "integer"},
    "fouwevmf": {"type": "object", "properties": {
        "bne": {"type": "string", "maxLength": 25},
        "ycck": {"type": "integer"},
        "mazzvnm": {"enum": ["xmrzoc", "bbokaybq", "scf", "rrikpwh"]},
        "lmr": {"enum": ["tmirs", "uovmnosk", "vlnanlllz", "oyalgzjpu"]},
        "llqttqjg": {"type": "integer"},
        "wng": {"type": "integer"}
    }, "required": ["bne", "ycck", "mazzvnm"], "additionalProperties": false},
    "gllgpgqac": {"enum": ["xwqotkemc", "nanbr", "uttvvd", "qiqu"]},
    "tkllygeb": {"type": "object", "properties": {
        "serage": {"type": "integer"},
        "bbxpv": {"type": "integer"},
        "fsym": {"type": "integer"},
        "cuy": {"type": "integer"},
        "cqn": {"type": "integer"},
        "adxb": {"type": "string", "maxLength": 14}
    }, "required": ["serage", "bbxpv", "fsym"], "additionalProperties": false},
    "ffcsmw": {"type": "array", "items": {"type": "object", "properties": {
        "lss": {"type": "integer"},
        "yebpxiv": {"type": "integer"},
        "yfdrhc": {"type": "integer"},
        "qupgbucv": {"enum": ["qfogltb", "jcyc", "bmc", "eiibaa"]},
        "erfzbij": {"type": "string", "maxLength": 9},
        "pywyzov": {"type": "integer"}
    }, "required": ["lss", "yebpxiv", "yfdrhc"], "additionalProperties": false}}
}, "required": ["afgeitdqy", "dkcc", "fouwevmf"], "additionalProperties": false}"#;

/// All single bytes, some pieces of JSON, and 6,000 words in all.
fn vocab() -> Vocab {
    let pieces = [
        "\":", "\", ", "{\"", "\"}", "\": \"", "\":\"", "\",\"", "], \"", "\": [", "\": {\"",
        "\"}, \"", " \"", ", ",
    ];
    let mut words = (0..=255u8).map(|byte| vec![byte]).collect::<BTreeSet<_>>();
    words.extend(pieces.map(|piece| piece.as_bytes().to_vec()));
    let mut seed = 1u64;
    let mut below = |limit: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % limit
    };
    while words.len() < 6_000 {
        let mut word = ["", " ", "\"", "_"][below(4)].as_bytes().to_vec();
        for _ in 0..=below(6) {
            word.push(b'a' + below(26) as u8);
        }
        word.extend(["", "", "\"", "\":", "\","][below(5)].as_bytes());
        words.insert(word);
    }
    Vocab::new((0..).zip(words)).unwrap()
}

/// Builds the schema as often as asked, and prints the length and a hash of the
/// bytes of each build.
fn build(times: usize) {
    let vocab = vocab();
    let grammar = Grammar::from_json_schema(SCHEMA).unwrap();
    for _ in 0..times {
        let options = CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS);
        let saved = grammar.compile_with(&vocab, options).unwrap().save();
        let mut hasher = DefaultHasher::new();
        hasher.write(&saved);
        println!("{LINE}{} {:016x}", saved.len(), hasher.finish());
    }
}

#[test]
fn one_grammar_gives_one_saved_file() {
    if let Ok(times) = std::env::var(CHILD) {
        return build(times.parse().unwrap());
    }
    // The settings are read once per process, so each gets its own.
    let settings: [(&str, &[(&str, &str)], usize); 3] = [
        ("one thread", &[("GLRMASK_COMPILE_THREADS", "1")], 1),
        (
            "one step after the other",
            &[("GLRMASK_UNSTABLE_ENV", "1"), ("GLRMASK_DISABLE_MACRO_PARALLELISM", "1")],
            1,
        ),
        ("four threads", &[("GLRMASK_COMPILE_THREADS", "4")], 8),
    ];
    let mut found = Vec::new();
    for (name, variables, times) in settings {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "one_grammar_gives_one_saved_file", "--nocapture", "--test-threads=1"])
            .env(CHILD, times.to_string())
            .envs(variables.iter().copied())
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{text}\n{}", String::from_utf8_lossy(&output.stderr));
        let lines = text.lines().filter_map(|line| Some(line.split_once(LINE)?.1.to_owned()));
        let before = found.len();
        found.extend(lines.map(|bytes| (bytes, name)));
        assert_eq!(found.len() - before, times, "{text}");
    }
    assert!(found.iter().all(|(bytes, _)| *bytes == found[0].0), "{found:#?}");
}
