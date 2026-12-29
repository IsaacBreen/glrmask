// count static|dynamic BUILDS VOCAB KIND FILE: starts BUILDS builds together and looks at all threads of the process.
use glrmask::{CompileOptions, Grammar, MaskStrategy, Vocab};
use std::{collections::{BTreeMap, BTreeSet}, fs, sync::Barrier, sync::atomic::{AtomicBool, Ordering::SeqCst}, time::{Duration, Instant}};

/// Thread -> (name, whether it runs, CPU ticks).
fn threads() -> BTreeMap<u32, (String, bool, u64)> {
    let mut all = BTreeMap::new();
    for task in fs::read_dir("/proc/self/task").unwrap().flatten() {
        let Ok(stat) = fs::read_to_string(task.path().join("stat")) else { continue };
        let (open, close) = (stat.find('(').unwrap(), stat.rfind(')').unwrap());
        let rest: Vec<&str> = stat[close + 2..].split(' ').collect();
        all.insert(stat[..open].trim().parse().unwrap(), (stat[open + 1..close].into(), rest[0] == "R", rest[11].parse::<u64>().unwrap() + rest[12].parse::<u64>().unwrap()));
    }
    all
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let strategy = if args[1] == "static" { MaskStrategy::FAST_MASKS } else { MaskStrategy::FAST_COMPILE };
    let builds: usize = args[2].parse().unwrap();
    let raw = fs::read(&args[3]).unwrap();
    let (mut at, mut id, mut tokens) = (0, 0u32, Vec::new());
    while at < raw.len() {
        let len = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        if len > 0 { tokens.push((id, raw[at..at + len].to_vec())); }
        at += len;
        id += 1;
    }
    let vocab = Vocab::new(tokens).unwrap();
    let source = fs::read_to_string(&args[5]).unwrap();
    let before: BTreeSet<u32> = threads().into_keys().collect();
    let (gate, done) = (Barrier::new(builds + 1), AtomicBool::new(false));
    let ((most, most_running, mean, ticks), times) = std::thread::scope(|scope| {
        let callers: Vec<_> = (0..builds).map(|i| { let (gate, vocab, source, strategy, json) = (&gate, &vocab, &source, strategy.clone(), args[4] == "json");
            std::thread::Builder::new().name(format!("caller{i}")).spawn_scoped(scope, move || {
                gate.wait();
                let clock = Instant::now();
                let g = if json { Grammar::from_json_schema(source) } else { Grammar::from_glrm(source) }.unwrap();
                std::hint::black_box(g.compile_with(vocab, CompileOptions::default().mask_strategy(strategy)).unwrap());
                clock.elapsed().as_secs_f64() * 1e3
            }).unwrap() }).collect();
        let watcher = std::thread::Builder::new().name("watcher".into()).spawn_scoped(scope, || {
            let (mut most, mut most_running, mut sum, mut n, mut ticks) = (0, 0, 0, 0, BTreeMap::<u32, (String, u64)>::new());
            while !done.load(SeqCst) {
                let own: Vec<_> = threads().into_iter().filter(|(id, (name, ..))| !before.contains(id) && name != "watcher").collect();
                most = most.max(own.iter().filter(|(_, (name, ..))| !name.starts_with("caller")).count());
                let running = own.iter().filter(|(_, (_, runs, _))| *runs).count();
                most_running = most_running.max(running); sum += running; n += 1;
                for (id, (name, _, t)) in own { ticks.insert(id, (name, t)); }
                std::thread::sleep(Duration::from_micros(300));
            }
            (most, most_running, sum as f64 / n.max(1) as f64, ticks)
        }).unwrap();
        gate.wait();
        let times: Vec<f64> = callers.into_iter().map(|c| c.join().unwrap()).collect();
        done.store(true, SeqCst);
        (watcher.join().unwrap(), times)
    });
    let busy = |caller: bool| ticks.values().filter(|(name, t)| name.starts_with("caller") == caller && *t > 0).count();
    println!("{:8} {} build(s): threads made by GLRMask {most}, of them with CPU time {}, callers with CPU time {}, running at once: most {most_running}, mean {mean:.1} | ms {:?}", args[1], builds, busy(false), busy(true), times.iter().map(|t| t.round()).collect::<Vec<_>>());
}
