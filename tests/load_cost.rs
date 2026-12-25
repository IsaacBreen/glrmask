//! Loading a saved constraint must not rebuild the vocabulary's tables.
//!
//! They belong to the `Vocab`: the first load may build them, and every later one shares them.
//! 1.0.0-rc.2 rebuilt them on every load, which made loads about 50 times slower. This counts
//! heap blocks rather than time, so it gives the same answer on any machine. It is one test in
//! its own binary, so nothing else allocates while it counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use glrmask::{CompileOptions, Constraint, Expr, Grammar, MaskStrategy, Module, TokenSet, Vocab};

struct Counting;

static BLOCKS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BLOCKS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        BLOCKS.fetch_add(1, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BLOCKS.fetch_add(1, Relaxed);
        unsafe { System.realloc(block, layout, size) }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        unsafe { System.dealloc(block, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Runs `work` and checks that it built no table with a block per token.
fn cheap<T>(case: &str, what: &str, work: impl FnOnce() -> T) -> T {
    let before = BLOCKS.load(Relaxed);
    let result = work();
    let blocks = BLOCKS.load(Relaxed) - before;
    println!("{case}: {what} allocated {blocks} blocks");
    assert!(blocks < TOKENS as usize / 2, "{case}: {what} allocated {blocks} blocks");
    result
}

const TOKENS: u32 = 40_000;

/// Every byte, then four-letter words; the last token has no bytes.
fn vocab() -> Vocab {
    let word = |id: u32| (0..4).map(|place| b'a' + (id / 26u32.pow(place) % 26) as u8).collect();
    Vocab::new((0..TOKENS).map(|id| match id {
        0..256 => (id, vec![id as u8]),
        id if id == TOKENS - 1 => (id, Vec::new()),
        id => (id, word(id)),
    }))
    .unwrap()
}

fn schema() -> Grammar {
    Grammar::from_json_schema(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"]}"#,
    )
    .unwrap()
}

fn module(parts: impl IntoIterator<Item = Expr>) -> Module {
    let host = Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap();
    let mut host = Module::new(&host);
    host = host.bind("E", Expr::sequence(parts)).unwrap();
    host
}

#[test]
fn loads_share_the_vocabulary_tables() {
    let shared = vocab();
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = || CompileOptions::default().mask_strategy(strategy.clone());
        let mut part = Module::new(&schema());
        part = part.precompile_with(&shared, options()).unwrap();
        let grammars = [
            ("schema", module([schema().into()])),
            ("end token", module([schema().into(), TokenSet::new([TOKENS - 1]).into()])),
            ("token set", module([TokenSet::new(300..9_000).into(), schema().into()])),
            ("precompiled part", module([Expr::literal("x"), part.into(), Expr::literal("y")])),
        ];
        for (name, module) in grammars {
            let case = format!("{name}, {strategy:?}");
            let compiled = module.compile_with(&shared, options()).unwrap();
            let saved = compiled.save();
            // One vocabulary compiled it. The other has only ever loaded.
            for vocab in [shared.clone(), vocab()] {
                Constraint::load(&saved, &vocab).unwrap();
                let loaded = cheap(&case, "a load", || Constraint::load(&saved, &vocab).unwrap());
                let state = cheap(&case, "start", || loaded.start());
                let mut mask = vec![0; loaded.mask_bit_len().div_ceil(32)];
                cheap(&case, "the first mask", || state.fill_mask(&mut mask));
                assert_eq!(mask, compiled.start().mask(), "{case}");
            }
        }
    }
}
