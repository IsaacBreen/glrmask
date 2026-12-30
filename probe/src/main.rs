// langs static|dynamic GRAMMAR VOCAB|bytes: builds one grammar and prints time, error and peak memory.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let strategy = if args[1] == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    let vocab = if args[3] == "bytes" { Vocab::new((0..=255u8).map(|b| (u32::from(b), vec![b]))).unwrap() } else {
        let raw = std::fs::read(&args[3]).unwrap();
        let (mut at, mut id, mut tokens) = (0, 0u32, Vec::new());
        while at < raw.len() {
            let len = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
            at += 4;
            if len > 0 { tokens.push((id, raw[at..at + len].to_vec())); }
            at += len;
            id += 1;
        }
        Vocab::new(tokens).unwrap()
    };
    let clock = Instant::now();
    let built = Grammar::from_glrm(&std::fs::read_to_string(&args[2]).unwrap()).and_then(|g| g.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)));
    let time = clock.elapsed().as_secs_f64();
    let peak = std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|l| l.starts_with("VmHWM")).unwrap().to_owned();
    println!("RESULT {} {} {time:.2} s, {}: {}", args[1], args[2], peak.split_whitespace().skip(1).collect::<Vec<_>>().join(" "), match built { Ok(_) => "builds".into(), Err(e) => format!("{:?} {}", e.kind(), e.to_string().chars().take(300).collect::<String>()) });
}
