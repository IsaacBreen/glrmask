//! `first-mask static|dynamic VOCAB SCHEMAS`: one line for each schema, its name and the
//! milliseconds from its text to its first mask, or `-` if GLRMask refuses it.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Result, Vocab};
use serde_json::Value;
use std::{fs, hint::black_box, time::Instant};

fn first_mask(schema: &str, vocab: &Vocab, strategy: &MaskStrategy) -> Result<f64> {
    let start = Instant::now();
    let grammar = Grammar::from_json_schema(schema)?;
    let constraint = grammar.compile_with(vocab, CompileOptions::default().mask_strategy(strategy.clone()))?;
    black_box(constraint.start().mask());
    Ok(start.elapsed().as_secs_f64() * 1e3)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let strategy = match args[1].as_str() {
        "static" => MaskStrategy::FAST_MASKS,
        "dynamic" => MaskStrategy::FAST_COMPILE,
        other => panic!("static or dynamic, not {other}"),
    };
    let tokens: Value = serde_json::from_slice(&fs::read(&args[2]).unwrap()).unwrap();
    let tokens = tokens.as_array().unwrap().iter().map(|token| {
        let bytes = token[1].as_array().unwrap().iter().map(|byte| byte.as_u64().unwrap() as u8);
        (token[0].as_u64().unwrap() as u32, bytes.collect())
    });
    let vocab = Vocab::new(tokens.collect::<Vec<(u32, Vec<u8>)>>()).unwrap();
    for _ in 0..3 {
        first_mask(r#"{"type": "object", "properties": {"a": {"type": "string"}}}"#, &vocab, &strategy).unwrap();
    }
    for line in fs::read_to_string(&args[3]).unwrap().lines() {
        let job: Value = serde_json::from_str(line).unwrap();
        match first_mask(&job["schema"].to_string(), &vocab, &strategy) {
            Ok(ms) => println!("{}\t{ms}", job["name"].as_str().unwrap()),
            Err(_) => println!("{}\t-", job["name"].as_str().unwrap()),
        }
    }
}
