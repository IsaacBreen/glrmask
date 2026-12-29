//! limits case NAME static|dynamic MIB MS       one build; MIB or MS 0 = no limit
//! limits crowd static|dynamic MIB MS           ten nasty builds at once, a normal one beside them
//! limits threads static|dynamic N              N normal builds at once: most threads seen
//! limits suite static|dynamic VOCAB SCHEMAS MIB  every schema: ms, peak heap, hash of its masks
//! limits steps static|dynamic VOCAB TEXTS PASSES  ns of each commit and mask on given texts, least of the passes
//! limits same NAME static|dynamic RUNS BYTES   the same build again and again with a limit in bytes
use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Vocab};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering::Relaxed};
use std::time::Instant;

struct Heap;
static NOW: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
fn grow(by: isize) {
    let now = NOW.fetch_add(by, Relaxed) + by;
    if by > 0 && now > PEAK.load(Relaxed) { PEAK.fetch_max(now, Relaxed); }
}
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { grow(l.size() as isize); unsafe { System.alloc(l) } }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 { grow(l.size() as isize); unsafe { System.alloc_zeroed(l) } }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { grow(-(l.size() as isize)); unsafe { System.dealloc(p, l) } }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 { grow(n as isize - l.size() as isize); unsafe { System.realloc(p, l, n) } }
}
#[global_allocator]
static HEAP: Heap = Heap;

fn keys(n: usize) -> String {
    let all: Vec<String> = (0..n).map(|i| format!(r#""key_{i}":{{"type":"integer"}}"#)).collect();
    format!(r#"{{"type":"object","properties":{{{}}},"additionalProperties":false}}"#, all.join(","))
}
fn grammar(name: &str) -> Result<Grammar, String> {
    let (kind, n) = name.split_once(':').unwrap_or((name, "0"));
    let n: usize = n.parse().unwrap();
    let schema = |text: &str| Grammar::from_json_schema(text);
    let regex = |text: &str| Grammar::from_lark(&format!("start: R\nR: /{text}/\n"));
    let result = match kind {
        "ab" => regex(&format!("(a|b)*a(a|b){{{n}}}")),
        "letters" => regex(&format!("[a-z]{{1,{n}}}")),
        "nested" => regex(&format!("(([a-z]{{1,{n}}}[0-9]){{1,{n}}}x){{1,{n}}}")),
        "words" => regex(&format!("(.*[ab]x.{{{n}}}|.*[bc]y.{{{n}}}|.*[cd]z.{{{n}}})")),
        "keys" => schema(&keys(n)),
        "values" => schema(&format!(r#"{{"enum":[{}]}}"#, (0..n).map(|i| format!("\"value {}\"", i * 7919)).collect::<Vec<_>>().join(","))),
        "maxlength" => schema(&format!(r#"{{"type":"string","maxLength":{n}}}"#)),
        "pattern" => schema(&format!(r#"{{"type":"object","properties":{{"a":{{"type":"string","pattern":"^(a|b)*a(a|b){{{n}}}$"}}}},"required":["a"]}}"#)),
        "refs" => schema(&chain(n, |next| format!(r#"{{"type":"object","properties":{{"x":{next}}}}}"#))),
        "refitems" => schema(&chain(n, |next| format!(r#"{{"type":"array","items":{next}}}"#))),
        "refany" => schema(&chain(n, |next| format!(r#"{{"anyOf":[{next},{{"type":"null"}}]}}"#))),
        "refall" => schema(&chain(n, |next| format!(r#"{{"allOf":[{next},{{"type":"object"}}]}}"#))),
        "refall2" => schema(&chain(n, |next| format!(r#"{{"allOf":[{next},{next}]}}"#))),
        "refany2" => schema(&chain(n, |next| format!(r#"{{"anyOf":[{next},{next}]}}"#))),
        // Definitions that unfold without end, with other last ones.
        "any-obj" => schema(&chain_to(r#"{"type":"object"}"#, n, |next| format!(r#"{{"anyOf":[{next},{next}]}}"#))),
        "any-str" => schema(&chain_to(r#"{"type":"string"}"#, n, |next| format!(r#"{{"anyOf":[{next},{next}]}}"#))),
        "any-keys" => schema(&chain_to(r#"{"properties":{"a":{"type":"string"}}}"#, n, |next| format!(r#"{{"anyOf":[{next},{next}]}}"#))),
        "any-list" => schema(&chain_to(r#"{"properties":{"a":{"type":"string"}}}"#, n, |next| format!(r#"{{"anyOf":[{next},{{"type":"array","items":{next}}}]}}"#))),
        "any-list-str" => schema(&chain_to(r#"{"type":"string"}"#, n, |next| format!(r#"{{"anyOf":[{next},{{"type":"array","items":{next}}}]}}"#))),
        "any-prop" => schema(&chain_to(r#"{"type":"string"}"#, n, |next| format!(r#"{{"anyOf":[{next},{{"type":"object","properties":{{"x":{next}}}}}]}}"#))),
        "two-props" => schema(&chain_to(r#"{"type":"string"}"#, n, |next| format!(r#"{{"type":"object","properties":{{"x":{next},"y":{next}}}}}"#))),
        "one-props" => schema(&chain_to(r#"{"type":"string"}"#, n, |next| format!(r#"{{"oneOf":[{{"type":"array","items":{next}}},{{"type":"object","properties":{{"x":{next}}}}}]}}"#))),
        "all-obj" => schema(&chain_to(r#"{"type":"object"}"#, n, |next| format!(r#"{{"allOf":[{next},{next}]}}"#))),
        "all-one" => schema(&chain_to(r#"{"type":"object"}"#, n, |next| format!(r#"{{"allOf":[{next},{{"type":"object"}}]}}"#))),
        "row75" => Grammar::from_glrm("start r_s;\nnt r_s = r_s r_t r_t | eps | r_s \"b\" \"a\";\nnt r_t = \"a\" | \"aa\" r_s | r_s r_s;\nnt r_u = \"a\" r_u r_t | r_t;\n"),
        "row75b" => Grammar::from_glrm("start r_s;\nnt r_s = eps | r_t r_u | r_u;\nnt r_t = r_s | r_t r_s;\nnt r_u = r_t \"(\" r_u | \"a\" | r_t \"(\" \"a\";\n"),
        // Large enough that its definitions and alternatives are read on several threads.
        "defs" => schema(&format!(r##"{{"$defs":{{{}}},"anyOf":[{}]}}"##,
            (0..n).map(|i| format!(r#""d{i}":{}"#, keys(3 + i % 5))).collect::<Vec<_>>().join(","),
            (0..n).map(|i| format!(r##"{{"$ref":"#/$defs/d{i}"}}"##)).collect::<Vec<_>>().join(","))),
        "sums" => Grammar::from_lark(&format!("start: e0\n{}e{n}: \"x\" | \"(\" e0 \")\"\n", (0..n).map(|i| format!("e{i}: e{i} \"o{i}\" e{} | e{} | \"p{i}\" e{i}\n", i + 1, i + 1)).collect::<String>())),
        "repeat" => Grammar::from_lark(&format!("start: ({})+\n", (0..n).map(|i| format!("\"w{}x\"", i * 7919)).collect::<Vec<_>>().join(" | "))),
        "double" => Grammar::from_lark(&format!("start: T0\n{}T{n}: \"a\" | \"b\"\n", (0..n).map(|i| format!("T{i}: T{} T{}\n", i + 1, i + 1)).collect::<String>())),
        "optional" => regex(&format!("(ab?c?){{0,{n}}}")),
        "spaced" => regex(&format!("(\\w{{1,{n}}} ){{1,{n}}}")),
        "normal" => schema(r#"{"type":"object","properties":{"name":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}},"n":{"type":"integer"}},"required":["name"]}"#),
        _ => panic!("{name}"),
    };
    result.map_err(|e| e.to_string())
}
/// n definitions, each made from a reference to the next one.
fn chain(n: usize, link: impl Fn(&str) -> String) -> String {
    chain_to(r#"{"type":"object","properties":{"a":{"type":"string"}}}"#, n, link)
}
fn chain_to(end: &str, n: usize, link: impl Fn(&str) -> String) -> String {
    let mut all = (0..n).map(|i| format!(r#""d{i}":{}"#, link(&format!(r##"{{"$ref":"#/$defs/d{}"}}"##, i + 1)))).collect::<Vec<_>>();
    all.push(format!(r#""d{n}":{end}"#));
    format!(r##"{{"$defs":{{{}}},"$ref":"#/$defs/d0"}}"##, all.join(","))
}
/// Only reads the grammar, on a thread with the stack that Rust gives by default.
fn import(args: &[String]) {
    PEAK.store(NOW.load(Relaxed), Relaxed);
    let (name, before, clock) = (args[0].clone(), NOW.load(Relaxed), Instant::now());
    let result = std::thread::spawn(move || grammar(&name).map(drop)).join().unwrap();
    eprintln!("IMPORT {} {:.0} ms peak {:.0} MiB {result:?}", args[0], clock.elapsed().as_secs_f64() * 1e3, mib(PEAK.load(Relaxed) - before));
}
fn options(mode: &str, mib: u64, ms: u64) -> CompileOptions {
    let options = CompileOptions::default().mask_strategy(match mode {
        "static" => MaskStrategy::FAST_MASKS,
        "dynamic" => MaskStrategy::FAST_COMPILE,
        "auto" => MaskStrategy::AUTO,
        _ => panic!("{mode}"),
    });
    #[cfg(feature = "limits")]
    let options = {
        let options = if mib > 0 { options.memory_limit(mib << 20) } else { options };
        if ms > 0 { options.time_limit(std::time::Duration::from_millis(ms)) } else { options }
    };
    #[cfg(not(feature = "limits"))]
    assert!(mib == 0 && ms == 0);
    options
}
fn bytes_vocab() -> Vocab {
    let mut tokens: Vec<(u32, Vec<u8>)> = (0..256u32).map(|b| (b, vec![b as u8])).collect();
    for text in ["aa", "ab", "ba", "bb", "abab", "the", "\": ", "\", \"", "key_", "true", "null", "10", "123"] { tokens.push((tokens.len() as u32, text.into())); }
    Vocab::new(tokens).map_err(|e| e.to_string()).unwrap()
}
fn file_vocab(path: &str) -> Vocab {
    let tokens: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let tokens = tokens.as_array().unwrap().iter().map(|token| {
        let bytes = token[1].as_array().unwrap().iter().map(|byte| byte.as_u64().unwrap() as u8);
        (token[0].as_u64().unwrap() as u32, bytes.collect())
    });
    Vocab::new(tokens.collect::<Vec<(u32, Vec<u8>)>>()).map_err(|e| e.to_string()).unwrap()
}
/// All texts of one to three of the letters a and b, as in the report of row 75.
fn two_letters() -> Vocab {
    let texts = (1..=3u32).flat_map(|length| (0..1u32 << length).map(move |bits| (0..length).map(|i| b"ab"[(bits >> i & 1) as usize]).collect::<Vec<u8>>()));
    Vocab::new(texts.enumerate().map(|(id, text)| (id as u32, text)).collect::<Vec<_>>()).map_err(|e| e.to_string()).unwrap()
}
fn vocab() -> Vocab { std::env::var("VOCAB").map_or_else(|_| bytes_vocab(), |path| file_vocab(&path)) }

/// A walk of 40 tokens that the masks choose themselves. Same constraint, same hash.
fn masks(constraint: &Constraint) -> u64 {
    let mut state = constraint.start();
    let mut mask = vec![0u32; constraint.mask_bit_len().div_ceil(32)];
    let mut hash = DefaultHasher::new();
    let mut pick = 0usize;
    for _ in 0..40 {
        mask.fill(0);
        state.fill_mask(&mut mask);
        mask.hash(&mut hash);
        let allowed: usize = mask.iter().map(|word| word.count_ones() as usize).sum();
        if allowed == 0 { break; }
        pick = (pick * 31 + 17) % allowed;
        let mut left = pick;
        let mut token = 0u32;
        for (index, &word) in mask.iter().enumerate() {
            let here = word.count_ones() as usize;
            if left < here {
                let mut word = word;
                for _ in 0..left { word &= word - 1; }
                token = index as u32 * 32 + word.trailing_zeros();
                break;
            }
            left -= here;
        }
        if !state.commit_token(token) { break; }
    }
    hash.finish()
}
fn mib(bytes: isize) -> f64 { bytes as f64 / (1 << 20) as f64 }

fn case(args: &[String]) {
    let (name, mode) = (&args[0], &args[1]);
    let (limit, ms) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let vocab = if name.starts_with("row75") || name.contains('-') { two_letters() } else { vocab() };
    let clock = Instant::now();
    let grammar = match grammar(name) { Ok(grammar) => grammar, Err(error) => return eprintln!("CASE {name} {mode} import {:.0} ms refused: {error}", clock.elapsed().as_secs_f64() * 1e3) };
    let import = clock.elapsed();
    PEAK.store(NOW.load(Relaxed), Relaxed);
    let before = NOW.load(Relaxed);
    let clock = Instant::now();
    let result = grammar.compile_with(&vocab, options(mode, limit, ms));
    let took = clock.elapsed();
    let peak = PEAK.load(Relaxed) - before;
    let (kind, text) = match &result { Ok(_) => ("built".to_owned(), String::new()), Err(error) => (format!("{:?}", error.kind()), error.to_string()) };
    let left = { drop(result); drop(grammar); NOW.load(Relaxed) - before };
    // The next build on the same threads must be right, and as quick as ever.
    let clock = Instant::now();
    let after = self::grammar("normal").unwrap().compile_with(&vocab, options(mode, limit, ms));
    let next = clock.elapsed();
    let same = after.map(|next| masks(&next) == masks(&self::grammar("normal").unwrap().compile_with(&vocab, options(mode, 0, 0)).unwrap()));
    eprintln!("CASE {name} {mode} import {:.0} ms build {:.0} ms peak {:.0} MiB left {:.1} MiB next {:.1} ms {} {kind} {text}",
        import.as_secs_f64() * 1e3, took.as_secs_f64() * 1e3, mib(peak), mib(left), next.as_secs_f64() * 1e3, if same.unwrap_or(false) { "right" } else { "WRONG" });
}

const NASTY: [&str; 10] = ["ab:18", "ab:24", "keys:2000", "row75", "ab:22", "words:12", "pattern:20", "ab:20", "nested:60", "ab:19"];

/// beside LONG MODE MS NAME...: how long small builds take alone, and next to a long one.
fn beside(args: &[String]) {
    let (long, ms) = (args[0].clone(), args[2].parse::<u64>().unwrap());
    let vocab = vocab();
    let small = |name: &str, mode: &str| {
        let grammar = grammar(name).unwrap();
        let clock = Instant::now();
        let result = grammar.compile_with(&vocab, options(mode, 0, ms));
        (clock.elapsed().as_secs_f64() * 1e3, result.err().map(|error| error.to_string()))
    };
    let jobs: Vec<(&str, &str)> = args[3..].iter().flat_map(|name| [(name.as_str(), "static"), (name.as_str(), "dynamic")]).collect();
    for (name, mode) in &jobs { small(name, mode); }
    let alone: Vec<_> = jobs.iter().map(|(name, mode)| small(name, mode)).collect();
    std::thread::scope(|scope| {
        let (vocab, long, mode, small) = (&vocab, &long, &args[1], &small);
        let running = scope.spawn(move || { let grammar = grammar(long).unwrap(); let clock = Instant::now(); let ok = grammar.compile_with(vocab, options(mode, 0, 0)).is_ok(); (clock.elapsed(), ok) });
        std::thread::sleep(std::time::Duration::from_millis(500));
        let together: Vec<_> = jobs.iter().map(|&(name, mode)| scope.spawn(move || small(name, mode))).collect();
        let together: Vec<_> = together.into_iter().map(|job| job.join().unwrap()).collect();
        let after: Vec<_> = jobs.iter().map(|(name, mode)| small(name, mode)).collect();
        eprintln!("  the long build still runs: {}", !running.is_finished());
        for (((name, mode), alone), (together, after)) in jobs.iter().zip(&alone).zip(together.iter().zip(&after)) {
            eprintln!("BESIDE {name} {mode} alone {:.1} ms, six at once next to {long} {:.1} ms, one by one next to it {:.1} ms {:?}", alone.0, together.0, after.0, together.1);
        }
        eprintln!("  {long}: {:?}", running.join().unwrap());
    });
    // Two equal static builds at once.
    let (alone, both) = (small(&args[3], "static").0, { let clock = Instant::now(); std::thread::scope(|scope| { for _ in 0..2 { scope.spawn(|| small(&args[3], "static")); } }); clock.elapsed().as_secs_f64() * 1e3 });
    eprintln!("BESIDE two of {} static: {both:.1} ms, one {alone:.1} ms", args[3]);
}

fn crowd(args: &[String]) {
    let mode = args[0].clone();
    let (limit, ms): (u64, u64) = (args[1].parse().unwrap(), args[2].parse().unwrap());
    let vocab = vocab();
    let expected = masks(&grammar("normal").unwrap().compile_with(&vocab, options(&mode, 0, 0)).unwrap());
    let before = NOW.load(Relaxed);
    PEAK.store(before, Relaxed);
    let clock = Instant::now();
    std::thread::scope(|scope| {
        for name in NASTY {
            let (vocab, mode) = (&vocab, &mode);
            scope.spawn(move || {
                let grammar = grammar(name);
                let started = Instant::now();
                let result = grammar.map(|grammar| grammar.compile_with(vocab, options(mode, limit, ms)).map(|_| ()).map_err(|error| format!("{:?} {error}", error.kind())));
                eprintln!("CROWD {mode} {name} {:.0} ms {result:?}", started.elapsed().as_secs_f64() * 1e3);
            });
        }
        let (vocab, mode) = (&vocab, &mode);
        scope.spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let started = Instant::now();
            let built = grammar("normal").unwrap().compile_with(vocab, options(mode, 0, 0)).unwrap();
            let took = started.elapsed();
            eprintln!("CROWD {mode} normal {:.0} ms {}", took.as_secs_f64() * 1e3, if masks(&built) == expected { "right" } else { "WRONG" });
        });
    });
    eprintln!("CROWD {mode} all {:.0} ms peak {:.0} MiB left {:.1} MiB", clock.elapsed().as_secs_f64() * 1e3, mib(PEAK.load(Relaxed) - before), mib(NOW.load(Relaxed) - before));
}

/// Threads of this process by name.
fn names() -> BTreeMap<String, usize> {
    let mut names = BTreeMap::new();
    for task in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
        if let Ok(name) = std::fs::read_to_string(task.path().join("comm")) {
            *names.entry(name.trim().trim_end_matches(|c: char| c.is_ascii_digit()).to_owned()).or_default() += 1;
        }
    }
    names
}
fn threads(args: &[String]) {
    let (mode, builds): (String, usize) = (args[0].clone(), args[1].parse().unwrap());
    let vocab = bytes_vocab();
    let done = AtomicBool::new(false);
    let most = std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            let mut most: BTreeMap<String, usize> = BTreeMap::new();
            while !done.load(Relaxed) {
                for (name, count) in names() { let most = most.entry(name).or_default(); *most = (*most).max(count); }
                std::thread::sleep(std::time::Duration::from_micros(300));
            }
            most
        });
        let jobs: Vec<_> = (0..builds).map(|i| { let (vocab, mode) = (&vocab, &mode); scope.spawn(move || {
            let clock = Instant::now();
            for _ in 0..3 {
                grammar(&format!("keys:{}", 120 + i)).unwrap().compile_with(vocab, options(mode, 0, 0)).unwrap();
                grammar(&format!("defs:{}", 40 + i)).unwrap().compile_with(vocab, options(mode, 0, 0)).unwrap();
            }
            clock.elapsed().as_secs_f64() * 1e3
        }) }).collect();
        let mut times: Vec<f64> = jobs.into_iter().map(|job| job.join().unwrap()).collect();
        times.sort_by(f64::total_cmp);
        eprintln!("THREADS {mode} {builds} builds, three times each: slowest {:.0} ms, median {:.0} ms", times[times.len() - 1], times[times.len() / 2]);
        done.store(true, Relaxed);
        watcher.join().unwrap()
    });
    eprintln!("THREADS {mode} {builds} builds: most threads by name {most:?}, at the end {:?}", names());
}

#[cfg(feature = "limits")]
fn same(args: &[String]) {
    let (name, mode) = (&args[0], &args[1]);
    let (runs, bytes): (usize, u64) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let vocab = vocab();
    let grammar = grammar(name).unwrap();
    for _ in 0..runs {
        let result = grammar.compile_with(&vocab, options(mode, 0, 0).memory_limit(bytes));
        eprintln!("SAME {}", result.map_or_else(|error| error.to_string(), |_| "built".to_owned()));
    }
}

fn suite(args: &[String]) {
    let mode = &args[0];
    let vocab = file_vocab(&args[1]);
    let limit = args.get(3).map_or(0, |n| n.parse().unwrap());
    grammar("normal").unwrap().compile_with(&vocab, options(mode, 0, 0)).unwrap();
    for line in std::fs::read_to_string(&args[2]).unwrap().lines() {
        let job: Value = serde_json::from_str(line).unwrap();
        let name = job["name"].as_str().unwrap();
        let text = job["schema"].to_string();
        let clock = Instant::now();
        let Ok(grammar) = Grammar::from_json_schema(&text) else { eprintln!("SUITE\t{name}\trefused"); continue };
        let import = clock.elapsed().as_secs_f64() * 1e3;
        let before = NOW.load(Relaxed);
        PEAK.store(before, Relaxed);
        let clock = Instant::now();
        let result = grammar.compile_with(&vocab, options(mode, limit, 0));
        let took = clock.elapsed().as_secs_f64() * 1e3;
        let peak = PEAK.load(Relaxed) - before;
        match result {
            Ok(built) => {
                let kept = NOW.load(Relaxed) - before;
                let mut mask = vec![0u32; built.mask_bit_len().div_ceil(32)];
                let clock = Instant::now();
                built.start().fill_mask(&mut mask);
                let first = clock.elapsed().as_secs_f64() * 1e3;
                eprintln!("SUITE\t{name}\t{import:.3}\t{took:.3}\t{first:.3}\t{peak}\t{kept}\t{:016x}", masks(&built))
            }
            Err(error) => eprintln!("SUITE\t{name}\terror\t{peak}\t{error}"),
        }
    }
}

/// Always the longest token that fits. A real tokenizer splits a bit differently.
fn split(text: &[u8], tokens: &std::collections::HashMap<Vec<u8>, u32>, longest: usize) -> Vec<u32> {
    let (mut at, mut ids) = (0, Vec::new());
    while at < text.len() {
        let most = longest.min(text.len() - at);
        let Some((length, id)) = (1..=most).rev().find_map(|n| tokens.get(&text[at..at + n]).map(|&id| (n, id))) else { return Vec::new() };
        ids.push(id);
        at += length;
    }
    ids
}
fn steps(args: &[String]) {
    let (mode, passes): (_, usize) = (&args[0], args[3].parse().unwrap());
    let vocab = file_vocab(&args[1]);
    let all: Value = serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
    let tokens: std::collections::HashMap<Vec<u8>, u32> = all.as_array().unwrap().iter()
        .map(|token| (token[1].as_array().unwrap().iter().map(|byte| byte.as_u64().unwrap() as u8).collect(), token[0].as_u64().unwrap() as u32)).collect();
    let longest = tokens.keys().map(Vec::len).max().unwrap();
    for line in std::fs::read_to_string(&args[2]).unwrap().lines() {
        let job: Value = serde_json::from_str(line).unwrap();
        let name = job["name"].as_str().unwrap();
        let Ok(built) = Grammar::from_json_schema(&job["schema"].to_string()).and_then(|grammar| grammar.compile_with(&vocab, options(mode, 0, 0))) else { continue };
        let mut mask = vec![0u32; built.mask_bit_len().div_ceil(32)];
        for (index, text) in job["texts"].as_array().unwrap().iter().enumerate() {
            let ids = split(text.as_str().unwrap().as_bytes(), &tokens, longest);
            let mut least = vec![u64::MAX; ids.len() + 1];
            let mut taken = ids.len();
            let mut hash = DefaultHasher::new();
            for pass in 0..passes {
                let clock = Instant::now();
                let mut state = built.start();
                state.fill_mask(&mut mask);
                least[0] = least[0].min(clock.elapsed().as_nanos() as u64);
                if pass == 0 { mask.hash(&mut hash); }
                for (step, &id) in ids.iter().enumerate() {
                    mask.fill(0);
                    let clock = Instant::now();
                    let accepted = state.commit_token(id);
                    state.fill_mask(&mut mask);
                    let took = clock.elapsed().as_nanos() as u64;
                    if !accepted { taken = step; break; }
                    least[step + 1] = least[step + 1].min(took);
                    if pass == 0 { mask.hash(&mut hash); }
                }
                mask.fill(0);
            }
            let least: Vec<String> = least[..=taken].iter().map(u64::to_string).collect();
            eprintln!("STEPS\t{name}#{index}\t{taken}/{}\t{:016x}\t{}", ids.len(), hash.finish(), least.join(" "));
        }
    }
}

/// What each field of a constraint gives back when it is dropped.
#[cfg(feature = "parts")]
fn parts(args: &[String]) {
    let mode = &args[0];
    let vocab = file_vocab(&args[1]);
    drop(grammar("normal").unwrap().compile_with(&vocab, options(mode, 0, 0)).unwrap());
    let mut all: BTreeMap<String, isize> = BTreeMap::new();
    let mut jobs: Vec<(String, Result<Grammar, String>)> = ["ab:12", "ab:16", "letters:5000", "keys:500", "values:20000", "maxlength:100000", "words:12", "pattern:14", "sums:40", "refs:300"]
        .iter().map(|name| (name.to_string(), grammar(name))).collect();
    for line in std::fs::read_to_string(&args[2]).unwrap().lines() {
        let job: Value = serde_json::from_str(line).unwrap();
        jobs.push((job["name"].as_str().unwrap().to_owned(), Grammar::from_json_schema(&job["schema"].to_string()).map_err(|e| e.to_string())));
    }
    for (index, (name, grammar)) in jobs.into_iter().enumerate() {
        let Ok(grammar) = grammar else { continue };
        let before = NOW.load(Relaxed);
        let Ok(built) = grammar.compile_with(&vocab, options(mode, 0, 0)) else { continue };
        let kept = NOW.load(Relaxed) - before;
        drop(grammar);
        let mut out = Vec::with_capacity(1000);
        let live = NOW.load(Relaxed);
        built.__parts(&|| NOW.load(Relaxed), &mut out);
        let names: isize = out.iter().map(|(name, _)| name.capacity() as isize).sum();
        let total = live - NOW.load(Relaxed) + names;
        if index >= 10 {
            for (part, bytes) in &out { *all.entry(part.clone()).or_default() += bytes; }
            *all.entry("TOTAL".into()).or_default() += total;
        }
        out.sort_by_key(|(_, bytes)| -bytes);
        let big: Vec<String> = out.iter().take(if index < 10 { 14 } else { 5 }).filter(|(_, bytes)| *bytes * 100 > total)
            .map(|(part, bytes)| format!("{part} {}%", bytes * 100 / total.max(1))).collect();
        eprintln!("PARTS {mode} {name}: kept {} KiB, dropping gave {} KiB: {}", kept / 1024, total / 1024, big.join(", "));
    }
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_by_key(|(_, bytes)| -bytes);
    for (part, bytes) in all.iter().filter(|(_, bytes)| *bytes > 0).take(60) { eprintln!("ALL {mode} {part} {} KiB", bytes / 1024); }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args[0].as_str() {
        "case" => case(&args[1..]),
        "import" => import(&args[1..]),
        "crowd" => crowd(&args[1..]),
        "beside" => beside(&args[1..]),
        "threads" => threads(&args[1..]),
        "suite" => suite(&args[1..]),
        "steps" => steps(&args[1..]),
        #[cfg(feature = "limits")]
        "same" => same(&args[1..]),
        #[cfg(feature = "parts")]
        "parts" => parts(&args[1..]),
        other => panic!("{other}"),
    }
}
