//! deep table            every grammar and mode: commit and mask at the first and the last tenth of 500 levels
//! deep loop NAME MODE   the step `1` on level 480, over and over, for a profile
use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Vocab};
use std::{hash::{DefaultHasher, Hash, Hasher}, time::Instant};

const LEVELS: usize = 500;
const HEAD: &str = r#"start node
t I = /-?(0|[1-9][0-9]*)/
t F = /-?(0|[1-9][0-9]*)(\.[0-9]+)?/
"#;

fn schema(kinds: &[&str]) -> Grammar {
    let object = |kind: &&str| format!(r##"{{"type":"object","properties":{{"k":{{"type":"{kind}"}},"next":{{"$ref":"#/$defs/node"}}}},"required":["k","next"],"additionalProperties":false}}"##);
    let parts: Vec<String> = kinds.iter().map(object).collect();
    let text = format!(r##"{{"$defs":{{"node":{{"anyOf":[{},{{"type":"null"}}]}}}},"$ref":"#/$defs/node"}}"##, parts.join(","));
    Grammar::from_json_schema(&text).map_err(|e| e.to_string()).unwrap()
}
fn hand(rules: &str) -> Grammar { Grammar::from_glrm(&format!("{HEAD}{rules}\n")).map_err(|e| e.to_string()).unwrap() }
fn grammar(name: &str) -> Grammar {
    match name {
        "schema integer|number" => schema(&["integer", "number"]),
        "schema integer|boolean" => schema(&["integer", "boolean"]),
        "inline I | F" => hand(r#"nt node = "{\"k\": " (I | F) ", \"next\": " node "}" | "null""#),
        "automaton" => hand(r#"nt node = "{" body "}" | "null"
nt body = fa {
  start 4
  accept 0
  edge 1 -> 0: node
  edge 2 -> 1: ", \"next\": "
  edge 3 -> 2: I
  edge 3 -> 2: F
  edge 4 -> 3: "\"k\": "
}"#),
        "two rules" => hand(r#"nt node = a | b | "null"
nt a = "{\"k\": " I ", \"next\": " node "}"
nt b = "{\"k\": " F ", \"next\": " node "}""#),
        _ => panic!("{name}"),
    }
}
const NAMES: [&str; 5] = ["schema integer|number", "schema integer|boolean", "inline I | F", "automaton", "two rules"];
const MODES: [&str; 2] = ["static", "dynamic"];

fn build(name: &str, mode: &str) -> Constraint {
    let mut tokens: Vec<(u32, Vec<u8>)> = (0..256u32).map(|b| (b, vec![b as u8])).collect();
    for (id, text) in [(300, r#"{"k": "#), (301, r#", "next": "#), (302, "null")] { tokens.push((id, text.into())); }
    let vocab = Vocab::new(tokens).map_err(|e| e.to_string()).unwrap();
    let mode = if mode == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    grammar(name).compile_with(&vocab, CompileOptions::default().mask_strategy(mode)).map_err(|e| e.to_string()).unwrap()
}

fn table() {
    let text: Vec<u32> = std::iter::repeat_n([300u32, 49, 301], LEVELS).flatten().chain([302]).chain(std::iter::repeat_n(125, LEVELS)).collect();
    for name in NAMES {
        for mode in MODES {
            let constraint = build(name, mode);
            let mut mask = vec![0u32; 10];
            let mut best = vec![[f64::MAX; 2]; text.len()];
            let mut hash = DefaultHasher::new();
            for pass in 0..5 {
                let mut state = constraint.start();
                state.fill_mask(&mut mask);
                for (i, &token) in text.iter().enumerate() {
                    let clock = Instant::now();
                    assert!(state.commit_token(token), "{name} {i}");
                    let commit = clock.elapsed().as_nanos() as f64 / 1000.0;
                    let clock = Instant::now();
                    state.fill_mask(&mut mask);
                    let fill = clock.elapsed().as_nanos() as f64 / 1000.0;
                    best[i] = [best[i][0].min(commit), best[i][1].min(fill)];
                    if pass == 0 { mask.hash(&mut hash); }
                }
                assert!(state.is_accepting());
            }
            let worst = (0..text.len()).max_by(|&a, &b| (best[a][0] + best[a][1]).total_cmp(&(best[b][0] + best[b][1]))).unwrap();
            print!("{name:23} {mode:8} max {:7.1} at {worst:4} |", best[worst][0] + best[worst][1]);
            let mean = |steps: &mut dyn Iterator<Item = usize>, part: usize| { let all: Vec<f64> = steps.map(|i| best[i][part]).collect(); all.iter().sum::<f64>() / all.len() as f64 };
            for (kind, what) in ["{", "1", ","].iter().enumerate() {
                let tenth = LEVELS / 10;
                for (part, what2) in ["commit", "mask"].iter().enumerate() {
                    let first = mean(&mut (0..tenth).map(|level| 3 * level + kind), part);
                    let last = mean(&mut (LEVELS - tenth..LEVELS).map(|level| 3 * level + kind), part);
                    print!(" '{what}' {what2} {first:.1} -> {last:.1}");
                }
            }
            let closing = mean(&mut (3 * LEVELS + 1..text.len()), 0) + mean(&mut (3 * LEVELS + 1..text.len()), 1);
            println!(" | '}}' {closing:.1} | masks {:016x}", hash.finish());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args[0] == "table" { return table(); }
    let constraint = build(&args[1], &args[2]);
    let mut mask = vec![0u32; 10];
    let mut deep = constraint.start();
    for _ in 0..480 { for token in [300, 49, 301] { assert!(deep.commit_token(token)); deep.fill_mask(&mut mask); } }
    assert!(deep.commit_token(300));
    let clock = Instant::now();
    let mut rounds = 0u64;
    while clock.elapsed().as_secs_f64() < 8.0 {
        for _ in 0..50 {
            let mut state = deep.clone();
            for token in [49, 301] { assert!(state.commit_token(token)); state.fill_mask(&mut mask); }
        }
        rounds += 50;
    }
    println!("{} {}: {:.1} us for `1` and `,` with their masks", args[1], args[2], clock.elapsed().as_secs_f64() * 1e6 / rounds as f64);
}
