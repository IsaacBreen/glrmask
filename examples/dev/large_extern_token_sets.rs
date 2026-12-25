use glrmask::{CompileOptions, Grammar, MaskStrategy, Module, TokenSet, Vocab};
use std::time::Instant;

const SIZE: u32 = 150_000;

fn percentile(sorted: &[u128], p: usize) -> f64 {
    let index = ((sorted.len() - 1) * p).div_ceil(100);
    sorted[index] as f64 / 1000.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let size: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(SIZE);
    let repeats: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(3);
    let select = args.get(3).map(String::as_str).unwrap_or("all");
    let selected_cap = args.get(4).map(|s| s.parse::<u32>().unwrap());
    let selected_set = args.get(5).map(|s| s.parse::<u32>().unwrap());
    assert!((256..=SIZE).contains(&size));
    let sparse = std::env::var_os("SPARSE_VOCAB").is_some();
    let think_start = size;
    let think_end = size + 1;
    let end_turn = size + 2;
    let present = |id: u32| !sparse || id < 256 || !id.is_multiple_of(4096);
    for cap in [0, 16, 256] {
        if selected_cap.is_some_and(|n| n != cap) { continue; }
        for set_size in [16, size] {
            if selected_set.is_some_and(|n| n != set_size) { continue; }
            for (name, strategy) in [("FAST_COMPILE", MaskStrategy::FAST_COMPILE), ("FAST_MASKS", MaskStrategy::FAST_MASKS), ("AUTO", MaskStrategy::AUTO)] {
                if select != "all" && select != name { continue; }
                for run in 0..repeats {
                    // Fresh vocabulary cache for each compile; include the full 150k byte-token vocabulary even for the small set.
                    let vocab = Vocab::new((0..size).filter(|&id| present(id)).map(|id| {
                        let bytes = if id < 256 { vec![id as u8] } else {
                            let x = id - 256;
                            vec![b'a' + (x % 26) as u8, b'a' + ((x / 26) % 26) as u8, b'a' + ((x / 676) % 26) as u8, b'a' + ((x / 17576) % 26) as u8]
                        };
                        (id, bytes)
                    })).unwrap();
                    let source = format!(r#"extern token THINK_START
extern token ANY
extern token THINK_END
extern grammar ANSWER
extern token END_TURN
start reply
nt reply = THINK_START "\n" ANY{{0,{cap}}} THINK_END "\n\n" ANSWER END_TURN"#);
                    let mut module = Module::new(&Grammar::from_glrm(&source).unwrap());
                    module = module.bind("THINK_START", TokenSet::new([think_start])).unwrap();
                    module = module.bind("ANY", TokenSet::new((0..set_size).filter(|&id| present(id)))).unwrap();
                    module = module.bind("THINK_END", TokenSet::new([think_end])).unwrap();
                    module = module.bind("ANSWER", Grammar::from_json_schema(r#"{"type":"object","properties":{"city":{"enum":["Perth","Sydney","Melbourne"]},"unit":{"enum":["celsius","fahrenheit"]}},"required":["city","unit"],"additionalProperties":false}"#).unwrap()).unwrap();
                    module = module.bind("END_TURN", TokenSet::new([end_turn])).unwrap();
                    let started = Instant::now();
                    let c = module.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy.clone())).unwrap();
                    let compile_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let started = Instant::now();
                    let mut s = c.start();
                    let start_us = started.elapsed().as_secs_f64() * 1e6;
                    let mut ns = Vec::new();
                    let mut think_ns = Vec::new();
                    let mut seq = vec![think_start, u32::from(b'\n')];
                    seq.extend(std::iter::repeat_n(0, cap as usize));
                    seq.push(think_end);
                    seq.extend(b"\n\n{\"city\": \"Perth\", \"unit\": \"celsius\"}".iter().map(|&b| u32::from(b)));
                    seq.push(end_turn);
                    for (i, token) in seq.into_iter().enumerate() {
                        let t = Instant::now();
                        let mask = s.mask();
                        let elapsed = t.elapsed().as_nanos();
                        ns.push(elapsed);
                        if (2..2+cap as usize).contains(&i) {
                            think_ns.push(elapsed);
                            let mut expected = vec![0u32; mask.len()];
                            for id in (0..set_size).filter(|&id| present(id)).chain([think_end]) {
                                expected[id as usize / 32] |= 1 << (id % 32);
                            }
                            assert_eq!(mask, expected, "thinking mask differs, step={i}");
                        }
                        assert_ne!(mask[token as usize / 32] & (1 << (token % 32)), 0, "cap={cap},set={set_size},strategy={name},step={i},token={token}");
                        assert!(s.commit_token(token).unwrap());
                    }
                    assert!(s.is_accepting());
                    let first_us = ns[0] as f64 / 1000.0;
                    ns.sort_unstable();
                    think_ns.sort_unstable();
                    let thinking = if think_ns.is_empty() { 0.0 } else { percentile(&think_ns,50) };
                    // Median rather than max: shared CI cannot enforce a wall-clock
                    // worst case in the presence of operating-system preemption.
                    if std::env::var_os("GLRMASK_PERF_ASSERT").is_some() && cap == 256 && set_size == size {
                        assert!(thinking < 4_000.0, "large extern-token thinking median {thinking:.1} us");
                    }
                    println!("sparse={sparse},{name},cap={cap},set={set_size},run={run},compile_ms={compile_ms:.3},max_us={:.3},p99_us={:.3},p50_us={:.3},first_us={first_us:.3},start_us={start_us:.3},thinking_p50_us={thinking:.3}", percentile(&ns,100),percentile(&ns,99),percentile(&ns,50));
                }
            }
        }
    }
}
