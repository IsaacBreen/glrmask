// compare static|dynamic VOCAB JOBS OUT [MASKS]: one line of JSON for each job. With MASKS, all masks go there as raw words.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use serde_json::{Value, json};
use std::{fs, io::Write, time::Instant};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let strategy = if args[1] == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    let raw = fs::read(&args[2]).unwrap();
    let (mut at, mut id, mut tokens) = (0, 0u32, Vec::new());
    while at < raw.len() {
        let len = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        if len > 0 { tokens.push((id, raw[at..at + len].to_vec())); }
        at += len;
        id += 1;
    }
    let vocab = Vocab::new(tokens).unwrap();
    let mut out = fs::OpenOptions::new().create(true).append(true).open(&args[4]).unwrap();
    let mut masks = args.get(5).map(|p| std::io::BufWriter::new(fs::File::create(p).unwrap()));
    for line in fs::read_to_string(&args[3]).unwrap().lines() {
        let job: Value = serde_json::from_str(line).unwrap();
        let source = job["source"].as_str().unwrap();
        let start = Instant::now();
        let built = if job["kind"] == "json" { Grammar::from_json_schema(source) } else { Grammar::from_glrm(source) }
            .and_then(|g| g.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy.clone())));
        let compile_ms = start.elapsed().as_secs_f64() * 1e3;
        let c = match built {
            Ok(c) => c,
            Err(e) => { writeln!(out, "{}", json!({"name": job["name"], "error": e.to_string().chars().take(300).collect::<String>(), "compile_ms": compile_ms})).unwrap(); continue; }
        };
        let mut tests = Vec::new();
        for test in job["tests"].as_array().unwrap() {
            let mut state = c.start();
            let clock = Instant::now();
            let mut mask = state.mask();
            let (mut ns, mut sums, mut taken) = (vec![clock.elapsed().as_nanos() as u64], vec![], 0);
            for token in test["tokens"].as_array().unwrap() {
                keep(&mask, &mut sums, &mut masks);
                let token = token.as_u64().unwrap() as u32;
                let clock = Instant::now();
                if !state.commit_token(token) { break; }
                mask = state.mask();
                ns.push(clock.elapsed().as_nanos() as u64);
                taken += 1;
            }
            if taken == test["tokens"].as_array().unwrap().len() { keep(&mask, &mut sums, &mut masks); }
            tests.push(json!({"taken": taken, "end": state.is_accepting(), "ns": ns, "sums": sums}));
        }
        writeln!(out, "{}", json!({"name": job["name"], "compile_ms": compile_ms, "tests": tests})).unwrap();
    }
}

fn keep(mask: &[u32], sums: &mut Vec<String>, file: &mut Option<impl Write>) {
    let mut h = 0xcbf29ce484222325u64;
    for w in mask { h = (h ^ *w as u64).wrapping_mul(0x100000001b3); h ^= h >> 29; }
    sums.push(format!("{h:016x}"));
    if let Some(f) = file {
        f.write_all(&(mask.len() as u32).to_le_bytes()).unwrap();
        for w in mask { f.write_all(&w.to_le_bytes()).unwrap(); }
    }
}
