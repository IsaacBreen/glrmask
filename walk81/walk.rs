//! walk MODE SEED: a random grammar and a random walk of 90 steps. One line per step: commit and mask in µs, and a sum of all masks so far.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use std::io::Write as _;
use std::time::Instant;

struct R(u64);
impl R {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

fn grammar(seed: u64) -> String {
    let mut r = R(seed.wrapping_mul(0x9e3779b97f4a7c15) ^ 77);
    for _ in 0..5 {
        r.below(2);
    }
    let (kind, count) = (seed % 4, 2 + r.below(3));
    let mut out = String::from("start n0\n");
    if kind == 3 {
        out += "ignore W\nt W = / /\nt T = /a+/\nt U = /[ab]b?/\n";
    }
    for n in 0..count {
        let mut alts = Vec::new();
        for _ in 0..1 + r.below(4) {
            let len = if kind == 2 { r.below(4) } else { 1 + r.below(4) };
            let mut rhs = Vec::new();
            for _ in 0..len {
                rhs.push(if r.below(100) < 55 {
                    format!("n{}", r.below(count))
                } else if kind == 3 {
                    ["T", "U", "'c'", "'ab'"][r.below(4) as usize].to_string()
                } else {
                    ["'a'", "'b'", "'c'"][r.below(3) as usize].to_string()
                });
            }
            if kind == 1 && r.below(3) > 0 {
                let own = format!("n{}", if r.below(3) == 0 { 0 } else { n });
                let which = r.below(3);
                if which < 2 {
                    rhs.insert(0, own.clone());
                }
                if which != 1 {
                    rhs.push(own);
                }
            }
            alts.push(if rhs.is_empty() { "\"\"".to_string() } else { rhs.join(" ") });
        }
        alts.push((if kind == 3 { ["T", "U"] } else { ["'a'", "'b'"] })[r.below(2) as usize].to_string());
        out += &format!("nt n{n} = {}\n", alts.join(" | "));
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: u64 = args[2].parse().unwrap();
    let letters = b"abc ";
    let mut words: Vec<Vec<u8>> = letters.iter().map(|&x| vec![x]).collect();
    let mut last = words.clone();
    for _ in 0..2 {
        last = last.iter().flat_map(|w| letters.iter().map(move |&x| [&w[..], &[x]].concat())).collect();
        words.extend(last.clone());
    }
    words.extend([b"aaaaaaaa".to_vec(), b"abababab".to_vec(), b"aaaabbbbcccc".to_vec(), vec![b'b'; 20]]);
    let vocab = Vocab::new((0u32..).zip(words.clone()).collect::<Vec<_>>()).unwrap();
    let strategy = if args[1] == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    let source = grammar(seed);
    let mut out = std::io::stdout();
    let build = Instant::now();
    let constraint = match Grammar::from_glrm(&source).and_then(|g| g.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy))) {
        Ok(constraint) => constraint,
        Err(error) => return println!("refused {}", error.to_string().replace('\n', " ")),
    };
    println!("build {}", build.elapsed().as_micros());
    let mut r = R(seed ^ 0xabcdef);
    let start = constraint.start();
    let first: Vec<u32> = start.mask().to_vec();
    let mut pool = vec![(start, first)];
    let (mut total, mut sum) = (0u128, 0u64);
    for step in 0..90 {
        if total > 20_000_000 {
            break;
        }
        let at = if r.below(3) > 0 { pool.len() - 1 } else { r.below(pool.len() as u64) as usize };
        let can: Vec<u32> = (0..words.len() as u32).filter(|&i| pool[at].1.get(i as usize / 32).is_some_and(|w| w >> (i % 32) & 1 == 1)).collect();
        if step % 9 == 8 && !can.is_empty() {
            r.below(1 << 20);
            continue;
        }
        let mut own = pool[at].0.clone();
        let wrong = r.below(12) == 0 || can.is_empty();
        let token = if wrong { r.below(words.len() as u64) as u32 } else { can[r.below(can.len() as u64) as usize] };
        let time = Instant::now();
        let took = own.commit_token(token);
        let commit = time.elapsed().as_micros();
        let mask: Vec<u32> = own.mask().to_vec();
        let both = time.elapsed().as_micros();
        total += both;
        for &word in mask.iter().chain([&(took as u32)]) {
            sum = (sum.rotate_left(5) ^ u64::from(word)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        println!("{step} {commit} {} {sum:016x}", both - commit);
        out.flush().unwrap();
        if !took {
            continue;
        }
        if pool.len() < 6 {
            pool.push((own, mask));
        } else {
            let l = pool.len() - 1;
            let to = if r.below(2) == 0 { l } else { r.below(6) as usize };
            pool[to] = (own, mask);
            pool.swap(to, l);
        }
    }
    println!("end");
}
