//! One grammar and its texts in one build. The same source for the rewrite, classic and rc.3.
//!     grow JOB MODE PASSES
//! JOB, one thing per line:  `vocab PATH` (tokens in hex, the line number is the ID), `grammar PATH` (GLRM) or `schema PATH` (JSON Schema), `text ID ID ..`
//! MODE: FAST_MASKS or FAST_COMPILE (the rewrite ignores it).
//! Prints lines: `build NS PEAK_KB`, then for each text `first NS NS ..` (commit and mask of each step in turn, in the first pass) and
//! `best ..` (for each number the smallest of all passes), then `hash H` of all masks. `error ..` in place of the rest.
//! Every pass is a new state of the same constraint. rc.3 dynamic and classic dynamic keep finished masks from pass to pass, so only `first` counts there.
//! With `--cfg counted` the build has counters (patch.py) and prints `counts` for each text: 8 numbers for each step. Never time such a build.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use std::{env, fs, hint::black_box, time::Instant};

#[cfg(counted)]
extern "C" { static GROW_COUNTS: [std::sync::atomic::AtomicU64; 8]; }
#[cfg(counted)]
fn take() -> [u64; 8] { std::array::from_fn(|i| unsafe { GROW_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) }) }

fn peak() -> u64 {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find_map(|l| l.strip_prefix("VmHWM:")?.trim().trim_end_matches(" kB").trim().parse().ok()).unwrap_or(0)
}
fn unhex(line: &str) -> Vec<u8> { (0..line.len() / 2).map(|i| u8::from_str_radix(&line[2 * i..2 * i + 2], 16).unwrap()).collect() }
fn show(name: &str, numbers: &[u64]) { println!("{name}{}", numbers.iter().map(|n| format!(" {n}")).collect::<String>()); }

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = if args[1] == "FAST_MASKS" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    let passes: usize = args[2].parse().unwrap();
    let (mut tokens, mut source, mut texts): (Vec<Vec<u8>>, String, Vec<Vec<u32>>) = Default::default();
    let mut schema = false;
    for line in fs::read_to_string(&args[0]).unwrap().lines() {
        let (what, rest) = line.split_once(' ').unwrap_or((line, ""));
        match what {
            "vocab" => tokens = fs::read_to_string(rest).unwrap().lines().map(unhex).collect(),
            "grammar" => source = fs::read_to_string(rest).unwrap(),
            "schema" => { source = fs::read_to_string(rest).unwrap(); schema = true; }
            "text" => texts.push(rest.split_whitespace().map(|n| n.parse().unwrap()).collect()),
            _ => panic!("{line}"),
        }
    }
    let read = if schema { Grammar::from_json_schema } else { Grammar::from_glrm };
    let words = tokens.len().div_ceil(32);
    let vocab = Vocab::new(tokens.into_iter().enumerate().map(|(i, t)| (i as u32, t))).map_err(|e| e.to_string()).unwrap();
    // The first compile of a process prepares things. It isn't part of the measurement.
    drop(Grammar::from_glrm("start s\nnt s = 'a'").map_err(|e| e.to_string()).unwrap().compile(&vocab).map_err(|e| e.to_string()).unwrap());
    let _ = fs::write("/proc/self/clear_refs", "5");
    let clock = Instant::now();
    let compiled = read(&source).and_then(|g| g.compile_with(&vocab, CompileOptions::default().mask_strategy(mode)));
    let build = clock.elapsed().as_nanos() as u64;
    let constraint = match compiled {
        Ok(c) => c,
        Err(e) => return println!("error {build} {} {}", peak(), e.to_string().replace('\n', " ")),
    };
    show("build", &[build, peak()]);
    // With SAVE set only the saved file counts: its length and a hash.
    if env::var_os("SAVE").is_some() {
        let (bytes, mut hash) = (constraint.save(), std::hash::DefaultHasher::new());
        std::hash::Hasher::write(&mut hash, &bytes);
        return println!("file {} {:016x}", bytes.len(), std::hash::Hasher::finish(&hash));
    }
    let mut mask = vec![u32::MAX; words];
    let mut hash = 0u64;
    for text in &texts {
        let whole = Instant::now();
        let (mut first, mut best, mut counts) = (Vec::new(), Vec::new(), Vec::new());
        'all: for pass in 0..passes {
            let mut state = constraint.start();
            state.fill_mask(&mut mask);
            #[cfg(counted)]
            take();
            for (i, &token) in text.iter().enumerate() {
                let t = Instant::now();
                let ok = state.commit_token(token);
                let u = Instant::now();
                state.fill_mask(&mut mask);
                let v = Instant::now();
                black_box(&mask);
                if !ok { println!("refused {i}"); break; }
                let step = [(u - t).as_nanos() as u64, (v - u).as_nanos() as u64];
                if pass == 0 {
                    #[cfg(counted)]
                    counts.extend(take());
                    for w in &mask { hash = (hash.rotate_left(5) ^ u64::from(*w)).wrapping_mul(0x517cc1b727220a95); }
                    first.extend(step);
                    best.extend(step);
                } else {
                    for k in 0..2 { best[2 * i + k] = best[2 * i + k].min(step[k]); }
                }
                // Something that explodes stops here, with what it has.
                if whole.elapsed().as_secs() >= 6 { println!("stopped {pass} {i}"); break 'all; }
            }
        }
        show("first", &first);
        show("best", &best);
        if cfg!(counted) { show("counts", &counts); }
        counts.clear();
    }
    show("hash", &[hash]);
}
