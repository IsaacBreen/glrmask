// attack fuzz MODE FROM TO OUT | attack long MODE | attack many MODE
use glrmask::{CompileOptions, Constraint, ConstraintState, Grammar, MaskStrategy, Vocab};
use glrmask_glr::__private::ds::leveled_gss::take_work;
use serde_json::json;
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { LIVE.fetch_add(l.size() as isize, Relaxed); unsafe { System.alloc(l) } }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { LIVE.fetch_sub(l.size() as isize, Relaxed); unsafe { System.dealloc(p, l) } }
}
#[global_allocator]
static ALLOC: Counting = Counting;

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// Kinds: 0 plain, 1 operators (some with symbols of their own), 2 empty and passing rules, 3 longer terminals and ignored spaces.
fn grammar(seed: u64) -> String {
    if seed == 1000000 { return "start n0\nnt n0 = 'a' | n1 n2 'b'\nnt n1 = 'b' | n2 n2 n1 'b'\nnt n2 = 'a' | n1 | 'a' n0".into(); }
    let mut r = Random(seed.wrapping_mul(0x9e3779b97f4a7c15) ^ 77);
    for _ in 0..5 { r.below(2); }
    let kind = seed % 4;
    let count = 2 + r.below(3);
    let mut out = String::from("start n0\n");
    if kind == 3 { out += "ignore W\nt W = / /\nt T = /a+/\nt U = /[ab]b?/\n"; }
    for n in 0..count {
        let mut alts = Vec::new();
        for _ in 0..1 + r.below(4) {
            let len = match kind { 2 => r.below(4), _ => 1 + r.below(4) };
            let mut rhs: Vec<String> = (0..len).map(|_| if r.below(100) < 55 { format!("n{}", r.below(count)) } else if kind == 3 { ["T", "U", "'c'", "'ab'"][r.below(4)].into() } else { ["'a'", "'b'", "'c'"][r.below(3)].into() }).collect();
            if kind == 1 && r.below(3) > 0 {
                let own = format!("n{}", if r.below(3) == 0 { 0 } else { n });
                match r.below(3) { 0 => { rhs.insert(0, own.clone()); rhs.push(own); } 1 => rhs.insert(0, own), _ => rhs.push(own) }
            }
            if rhs.is_empty() { rhs.push("\"\"".into()); }
            alts.push(rhs.join(" "));
        }
        alts.push(if kind == 3 { ["T", "U"][r.below(2)].into() } else { ["'a'", "'b'"][r.below(2)].to_string() });
        out += &format!("nt n{n} = {}\n", alts.join(" | "));
    }
    out
}

fn words() -> Vec<Vec<u8>> {
    let letters = b"abc ";
    let mut all: Vec<Vec<u8>> = letters.iter().map(|&l| vec![l]).collect();
    let mut last = all.clone();
    for _ in 0..2 {
        last = last.iter().flat_map(|w| letters.iter().map(move |&l| [&w[..], &[l]].concat())).collect();
        all.extend(last.clone());
    }
    all.extend([b"aaaaaaaa".to_vec(), b"abababab".to_vec(), b"aaaabbbbcccc".to_vec(), b"bbbbbbbbbbbbbbbbbbbb".to_vec()]);
    all
}

fn hash(mask: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in mask { h = (h ^ *w as u64).wrapping_mul(0x100000001b3); h ^= h >> 29; }
    h
}

fn allowed(mask: &[u32]) -> Vec<u32> { (0..mask.len() as u32 * 32).filter(|i| mask[*i as usize / 32] >> (i % 32) & 1 == 1).collect() }

fn build(source: &str, mode: &str, vocab: &Vocab) -> Result<Constraint, String> {
    let strategy = if mode == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    Grammar::from_glrm(source).and_then(|g| g.compile_with(vocab, CompileOptions::default().mask_strategy(strategy))).map_err(|e| e.to_string().chars().take(160).collect())
}

fn fuzz(mode: &str, from: u64, to: u64, out: &str) {
    let words = words();
    let vocab = Vocab::new(words.iter().cloned().enumerate().map(|(i, w)| (i as u32, w))).unwrap();
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
    for seed in from..to {
        let source = grammar(seed);
        let clock = Instant::now();
        let c = match build(&source, mode, &vocab) { Ok(c) => c, Err(e) => { writeln!(out, "{}", json!({"seed": seed, "error": e})).unwrap(); continue; } };
        let build_ms = clock.elapsed().as_secs_f64() * 1e3;
        let mut r = Random(seed ^ 0xabcdef);
        let mut pool: Vec<(ConstraintState, Vec<u32>, Vec<u32>)> = vec![(c.start(), vec![], vec![])];
        pool[0].1 = pool[0].0.mask().to_vec();
        let (mut sums, mut ns, mut bad) = (vec![hash(&pool[0].1)], Vec::new(), Vec::new());
        let whole = Instant::now();
        for step in 0..90 {
            if whole.elapsed().as_secs() >= 3 { break; }
            let at = if r.below(3) > 0 { pool.len() - 1 } else { r.below(pool.len()) };
            let (state, mask, path) = &pool[at];
            let can = allowed(mask);
            if step % 9 == 8 && !can.is_empty() {
                // The same state on four threads, each with a way of its own.
                let first = r.below(1 << 20);
                let ends: Vec<(u64, Vec<u32>)> = std::thread::scope(|scope| {
                    let ways: Vec<_> = (0..4).map(|w| { let (mut own, can) = (state.clone(), can.clone()); scope.spawn(move || {
                        let (mut r, mut can, mut way, mut h) = (Random((first * 4 + w) as u64), can, vec![], 0);
                        for _ in 0..4 { if can.is_empty() { break; } let t = can[r.below(can.len())]; own.commit_token(t); way.push(t); let m = own.mask().to_vec(); h = hash(&m) ^ own.is_accepting() as u64; can = allowed(&m); }
                        (h, way) }) }).collect();
                    ways.into_iter().map(|w| w.join().unwrap()).collect()
                });
                for (h, way) in ends {
                    let mut again = c.start();
                    for &t in path.iter().chain(&way) { again.commit_token(t); }
                    if hash(&again.mask()) ^ again.is_accepting() as u64 != h { bad.push(json!({"threads": step, "path": path, "way": way})); }
                    sums.push(h);
                }
                continue;
            }
            let (mut own, mut path) = (state.clone(), path.clone());
            let wrong = r.below(12) == 0 || can.is_empty();
            let token = if wrong { r.below(words.len()) as u32 } else { can[r.below(can.len())] };
            let expected = can.contains(&token);
            let clock = Instant::now();
            let took = own.commit_token(token);
            let mask = own.mask().to_vec();
            ns.push(clock.elapsed().as_nanos() as u64);
            if took != expected { bad.push(json!({"commit": took, "mask": expected, "token": token, "path": path})); }
            sums.push(hash(&mask) ^ own.is_accepting() as u64 ^ (took as u64) << 1);
            if !took { continue; }
            path.push(token);
            if pool.len() < 6 { pool.push((own, mask, path)); } else { let last = pool.len() - 1; let to = if r.below(2) == 0 { last } else { r.below(6) }; pool[to] = (own, mask, path); pool.swap(to, last); }
        }
        for (state, mask, path) in &pool {
            let mut again = c.start();
            if whole.elapsed().as_secs() >= 6 { break; }
            for &t in path { again.commit_token(t); }
            if again.mask().to_vec() != *mask || state.mask().to_vec() != *mask || again.is_accepting() != state.is_accepting() { bad.push(json!({"replay": path})); }
        }
        writeln!(out, "{}", json!({"seed": seed, "build_ms": build_ms, "sums": sums, "ns": ns, "bad": bad})).unwrap();
    }
}

/// One seed: the timed steps with commit and mask apart, then the slowest step's text again from the start.
fn trace(mode: &str, seed: u64) {
    let words = words();
    let vocab = Vocab::new(words.iter().cloned().enumerate().map(|(i, w)| (i as u32, w))).unwrap();
    let c = match build(&grammar(seed), mode, &vocab) { Ok(c) => c, Err(e) => { println!("{seed} {mode} refused {e}"); return; } };
    let mut r = Random(seed ^ 0xabcdef);
    let mut first = c.start();
    let mask = first.mask().to_vec();
    let mut pool: Vec<(ConstraintState, Vec<u32>, Vec<u32>)> = vec![(first, mask, vec![])];
    let (mut worst, mut all, whole) = ((0f64, 0f64, 0usize, Vec::new()), Vec::new(), Instant::now());
    for step in 0..90 {
        if whole.elapsed().as_secs() >= 20 { break; }
        let at = if r.below(3) > 0 { pool.len() - 1 } else { r.below(pool.len()) };
        let (state, mask, path) = &pool[at];
        let can = allowed(mask);
        if step % 9 == 8 && !can.is_empty() { r.below(1 << 20); continue; }
        let (mut own, mut path) = (state.clone(), path.clone());
        let wrong = r.below(12) == 0 || can.is_empty();
        let token = if wrong { r.below(words.len()) as u32 } else { can[r.below(can.len())] };
        let clock = Instant::now();
        let took = own.commit_token(token);
        let commit = clock.elapsed().as_secs_f64() * 1e3;
        let clock = Instant::now();
        let mask = own.mask().to_vec();
        let masked = clock.elapsed().as_secs_f64() * 1e3;
        path.push(token);
        all.push(commit + masked);
        if commit + masked > worst.0 + worst.1 { worst = (commit, masked, step, path.clone()); }
        if !took { continue; }
        if pool.len() < 6 { pool.push((own, mask, path)); } else { let last = pool.len() - 1; let to = if r.below(2) == 0 { last } else { r.below(6) }; pool[to] = (own, mask, path); pool.swap(to, last); }
    }
    let text: Vec<String> = worst.3.iter().map(|&t| String::from_utf8_lossy(&words[t as usize]).into_owned()).collect();
    println!("{seed} {mode} steps {} total {:.1} ms; slowest at {}: commit {:.2} mask {:.2}; text {:?}", all.len(), all.iter().sum::<f64>(), worst.2, worst.0, worst.1, text.join("|"));
    let mut state = c.start();
    let mut line = String::new();
    for &t in &worst.3 {
        let clock = Instant::now();
        state.commit_token(t);
        let commit = clock.elapsed().as_secs_f64() * 1e3;
        let clock = Instant::now();
        std::hint::black_box(state.mask());
        line += &format!(" {:.2}+{:.2}", commit, clock.elapsed().as_secs_f64() * 1e3);
    }
    println!("    again, commit+mask ms:{line}");
}

const TAGS: &str = "start s\nnt s = i*\nnt i = 'a' | 'a' s 'A' | 'b' | 'b' s 'B' | 'c' | 'c' s 'C' | '.'";

#[unsafe(no_mangle)] #[inline(never)]
extern "C" fn commit_profiled(state: &mut ConstraintState, token: u32) -> bool { std::hint::black_box(state.commit_token(token)) }
#[unsafe(no_mangle)] #[inline(never)]
extern "C" fn mask_profiled(state: &mut ConstraintState) { std::hint::black_box(state.mask()); }

/// The tokens, plain, then the last one through the two functions above.
fn last(c: &Constraint, tokens: &[u32]) {
    let mut state = c.start();
    let (last, before) = tokens.split_last().unwrap();
    for &t in before { assert!(state.commit_token(t)); std::hint::black_box(state.mask()); }
    let clock = Instant::now();
    assert!(commit_profiled(&mut state, *last));
    let commit = clock.elapsed();
    let clock = Instant::now();
    mask_profiled(&mut state);
    println!("PROF {} tokens, last commit {:?} mask {:?}", tokens.len(), commit, clock.elapsed());
}

fn prof(what: &str, n: usize) {
    if what == "asa" {
        let vocab = Vocab::new((0..128u32).map(|b| (b, vec![b as u8]))).unwrap();
        let c = build("start s\nnt s = 'a' s 'a' | 'a'", "static", &vocab).unwrap();
        return last(&c, &vec![b'a' as u32; n]);
    }
    let words = words();
    let vocab = Vocab::new(words.iter().cloned().enumerate().map(|(i, w)| (i as u32, w))).unwrap();
    let source = grammar(what.parse().unwrap());
    println!("PROF {source}");
    let c = build(&source, "static", &vocab).unwrap();
    let text = std::fs::read_to_string(format!("attack/path-{what}.txt")).unwrap();
    let tokens: Vec<u32> = text.trim().split('|').take(n).map(|w| words.iter().position(|x| x == w.as_bytes()).unwrap() as u32).collect();
    let mut state = c.start();
    let mut line = String::new();
    for &t in &tokens {
        let clock = Instant::now(); assert!(state.commit_token(t)); let commit = clock.elapsed().as_secs_f64() * 1e3;
        let clock = Instant::now(); std::hint::black_box(state.mask());
        line += &format!(" {commit:.2}+{:.2}", clock.elapsed().as_secs_f64() * 1e3);
    }
    println!("PROF steps ms:{line}");
    last(&c, &tokens);
}

fn long(mode: &str) {
    let vocab = Vocab::new((0..128u32).map(|b| (b, vec![b as u8]))).unwrap();
    let cases: Vec<(&str, String, &str, usize)> = vec![
        ("s s | a", "start s\nnt s = s s | 'a'".into(), "a", 40000),
        ("s s s | s s | a", "start s\nnt s = s s s | s s | 'a'".into(), "a", 40000),
        ("s s | a m, m = b s", "start s\nnt s = s s | 'a' m | 'a'\nnt m = 'b' s".into(), "ab", 40000),
        ("a s a | a", "start s\nnt s = 'a' s 'a' | 'a'".into(), "a", 1000),
        ("tags closed", TAGS.into(), "a.A", 40000),
        ("tags open", TAGS.into(), "abc", 10000),
        ("tags open, one closed", TAGS.into(), "aabB", 10000),
        ("list of two kinds", "start s\nnt s = x*\nnt x = y | z\nnt y = 'a' 'b'\nnt z = 'a' 'b' | 'a' 'b' z".into(), "ab", 40000),
        ("s s b?", "start s\nnt s = s s 'b'? | 'a'".into(), "a", 4000),
        ("dangling", "start s\nnt s = 'i' s | 'i' s 'e' s | 'x'".into(), "i", 4000),
        ("json nested", "start v\nnt v = '[' l ']' | '1'\nnt l = v | l ',' v".into(), "[1,", 10000),
    ];
    let secs: u64 = std::env::var("LONGSECS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let only = std::env::var("ONLY").unwrap_or_default();
    for (name, source, text, length) in cases {
        if !name.contains(&only) { continue; }
        let c = match build(&source, mode, &vocab) { Ok(c) => c, Err(e) => { println!("long {mode} {name}: refused {e}"); continue; } };
        let before = LIVE.load(Relaxed);
        let mut state = c.start();
        let (mut ns, mut marks, whole) = (Vec::new(), Vec::new(), Instant::now());
        for (i, b) in text.bytes().cycle().take(length).enumerate() {
            let clock = Instant::now();
            assert!(state.commit_token(b as u32), "{name} {i}");
            std::hint::black_box(state.mask());
            ns.push(clock.elapsed().as_nanos() as u64);
            if [500, 1000, 4000, 10000, 40000].contains(&(i + 1)) { marks.push(format!("{}:{:.1}KB", i + 1, (LIVE.load(Relaxed) - before) as f64 / 1024.0)); }
            if whole.elapsed().as_secs() >= secs { marks.push(format!("stopped at {}", i + 1)); break; }
        }
        let last = &ns[ns.len() * 9 / 10..];
        let (mut late, mut all) = (last.to_vec(), ns.clone());
        late.sort(); all.sort();
        let clock = Instant::now();
        drop(state);
        println!("long {mode} {name}: max {:.1} us at {}, p99 {:.1}, p50 {:.1}, last tenth p50 {:.1} | live {} | drop {:.0} us, left {}", *all.last().unwrap() as f64 / 1e3, ns.iter().enumerate().max_by_key(|x| x.1).unwrap().0, all[all.len() * 99 / 100] as f64 / 1e3, all[all.len() / 2] as f64 / 1e3, late[late.len() / 2] as f64 / 1e3, marks.join(" "), clock.elapsed().as_nanos() as f64 / 1e3, LIVE.load(Relaxed) - before);
    }
}

fn many(mode: &str) {
    let vocab = Vocab::new((0..128u32).map(|b| (b, vec![b as u8]))).unwrap();
    for shape in ["settled", "left alone", "plain"] {
        for n in [100, 400, 1600, 4000] {
            let mut g = String::from("start s\nnt s = ");
            g += &(0..n).map(|i| format!("'{i};' x{i}")).collect::<Vec<_>>().join(" | ");
            for i in 0..n {
                g += &match shape {
                    "settled" => format!("\nnt x{i} = x{i} '+' x{i} | 'a' | '(' x{} ')'", (i + 1) % n),
                    "left alone" => format!("\nnt x{i} = x{i} '+' x{i} | 'a' | 'b' y{i}\nnt y{i} = 'c' x{i} | x{}", (i + 1) % n),
                    _ => format!("\nnt x{i} = x{i} '+' y{i} | y{i}\nnt y{i} = 'a' | '(' x{} ')'", (i + 1) % n),
                };
            }
            let clock = Instant::now();
            let built = build(&g, mode, &vocab);
            let ms = clock.elapsed().as_secs_f64() * 1e3;
            println!("many {mode} {shape} {n}: {ms:.0} ms {}", built.err().unwrap_or_default());
            if ms > 30000.0 { break; }
        }
    }
}

/// The slowest step of random texts, one token = one byte. The same choice of tokens as in the test.
fn wild(mode: &str, grammar_seed: u64, length: usize) {
    let vocab = Vocab::new((0..128u32).map(|b| (b, vec![b as u8]))).unwrap();
    let c = build(&grammar(grammar_seed), mode, &vocab).unwrap();
    for seed in 0..12u64 {
        let (mut state, mut random, mut text) = (c.start(), seed, String::new());
        let (mut worst, mut all, mut at) = (0f64, 0f64, 0);
        for step in 0..length {
            let can = allowed(&state.mask());
            if can.is_empty() || all > 8000.0 { break; }
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let token = can[(random >> 33) as usize % can.len()];
            text.push(token as u8 as char);
            let clock = Instant::now();
            state.commit_token(token);
            std::hint::black_box(state.mask());
            let ms = clock.elapsed().as_secs_f64() * 1e3;
            all += ms;
            if ms > worst { (worst, at) = (ms, step); }
        }
        println!("WILD {grammar_seed} {mode} seed {seed}: max {worst:.2} ms at {at}, all {all:.1} ms, {} tokens, {text}", text.len());
    }
}

/// One text, byte by byte: the slowest steps, and the most work of one, as the tests count it.
fn bytes(mode: &str, grammar_seed: u64, text: &str) {
    let vocab = Vocab::new((0..128u32).map(|b| (b, vec![b as u8]))).unwrap();
    let c = build(&grammar(grammar_seed), mode, &vocab).unwrap();
    let mut state = c.start();
    state.mask();
    take_work();
    let (mut worst, mut most, mut sum, mut steps) = ((0f64, 0usize), (0u64, 0usize), 0f64, String::new());
    let text = text.replace('|', "");
    for (at, b) in text.bytes().enumerate() {
        let clock = Instant::now();
        if !state.commit_token(b as u32) { println!("BYTES {grammar_seed} {mode} REFUSED at {at}"); break; }
        std::hint::black_box(state.mask());
        let ms = clock.elapsed().as_secs_f64() * 1e3;
        let work = take_work();
        sum += ms;
        if ms > worst.0 { worst = (ms, at); }
        if work > most.0 { most = (work, at); }
        steps += &format!(" {at}:{ms:.1}/{work}");
        if sum > 20000.0 { println!("BYTES {grammar_seed} {mode} STOPPED at {at}"); break; }
    }
    println!("BYTES {grammar_seed} {mode}: max {:.2} ms at {}, all {sum:.1} ms, most work {} at {}, {} bytes {}", worst.0, worst.1, most.0, most.1, text.len(), &text[..text.len().min(90)]);
    println!("  steps (ms/work){steps}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "trace" => for s in &args[3..] { trace(&args[2], s.parse().unwrap()) },
        "fuzz" => fuzz(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap(), &args[5]),
        "long" => long(&args[2]),
        "prof" => prof(&args[2], args[3].parse().unwrap()),
        "wild" => wild(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap()),
        "bytes" => for text in &args[4..] { bytes(&args[2], args[3].parse().unwrap(), text) },
        "many" => many(&args[2]),
        "show" => print!("{}", grammar(args[2].parse().unwrap())),
        _ => panic!("what?"),
    }
}
