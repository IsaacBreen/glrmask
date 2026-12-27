//! A thread that takes turns between many constraints must not rebuild its work buffers.
//!
//! 1.0.0-rc.5 kept them for 8 constraints per thread. With a ninth, every commit built and
//! freed hundreds of blocks and took about 25 times as long. This counts heap blocks and
//! bytes rather than time, so it gives the same answer on any machine. It is one test in its
//! own binary, so nothing else allocates while it counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use glrmask::{CompileOptions, Constraint, Expr, Grammar, MaskStrategy, Module, Vocab};

struct Counting;

static BLOCKS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BLOCKS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        BYTES.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(block, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const TEXT: &[u8] = br#"{"name": "abcdefgh", "size": 1234567, "tags": ["a", "bc", "def"]}"#;

fn schema(number: usize) -> Grammar {
    Grammar::from_json_schema(&format!(
        r#"{{"type":"object","properties":{{"name":{{"type":"string"}},"size":{{"type":"integer"}},
        "tags":{{"type":"array","items":{{"type":"string"}}}},"optional_{number}":{{"type":"string"}}}},
        "required":["name","size","tags"],"additionalProperties":false}}"#
    ))
    .unwrap()
}

/// The schema as a compiled part of a larger grammar.
fn linked(number: usize, vocab: &Vocab, options: &CompileOptions) -> Constraint {
    let mut part = Module::new(&schema(number));
    part.precompile_with(vocab, options.clone()).unwrap();
    let host = Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap();
    let mut host = Module::new(&host);
    host.bind("E", Expr::sequence([part.into(), Expr::literal("!")])).unwrap();
    host.compile_with(vocab, options.clone()).unwrap()
}

/// Commits the text to all constraints in turn. Each set of buffers gets about 1,200 steps
/// before the last round, because its first spare parser stacks last for a few hundred.
/// Returns the blocks per step of the last round, the bytes that the thread frees when it
/// ends, and the masks of the last constraint.
fn take_turns(constraints: &[Constraint]) -> (f64, usize, Vec<Vec<u32>>) {
    let mut masks: Vec<Vec<u32>> = TEXT.iter().map(|_| vec![0; constraints[0].mask_bit_len().div_ceil(32)]).collect();
    let (mut blocks, mut kept) = (0, 0);
    std::thread::scope(|scope| {
        let thread = scope.spawn(|| {
            for _ in 0..(1200 * constraints.len().min(8)).div_ceil(constraints.len() * TEXT.len()) + 1 {
                // Every count has to compute its masks, whatever ran before it.
                glrmask::__private::clear_mask_memos();
                let mut states: Vec<_> = constraints.iter().map(Constraint::start).collect();
                let before = BLOCKS.load(Relaxed);
                for (byte, mask) in TEXT.iter().zip(&mut masks) {
                    for state in &mut states {
                        assert!(state.commit_token(u32::from(*byte)));
                        state.fill_mask(mask);
                    }
                }
                blocks = BLOCKS.load(Relaxed) - before;
            }
            kept = BYTES.load(Relaxed);
        });
        // `join` also waits until the thread has freed its buffers; the end of the scope doesn't.
        thread.join().unwrap();
    });
    kept -= BYTES.load(Relaxed);
    (blocks as f64 / (TEXT.len() * constraints.len()) as f64, kept, masks)
}

#[test]
fn many_constraints_share_the_work_buffers_of_a_thread() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    let mut wrong = Vec::new();
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = CompileOptions::default().mask_strategy(strategy.clone());
        let plain: Vec<_> = (0..1000).map(|number| schema(number).compile_with(&vocab, options.clone()).unwrap()).collect();
        let nested: Vec<_> = (0..64).map(|number| linked(number, &vocab, &options)).collect();
        for (kind, constraints) in [("plain", plain), ("linked", nested)] {
            // What the constraints themselves make on first use doesn't count.
            take_turns(&constraints);
            // A linked constraint also needs buffers for its part.
            let (few_blocks, few_kept, _) = take_turns(&constraints[..4]);
            for count in [1, 4, 5, 8, 9, 64, 100, 500, 1000] {
                if count > constraints.len() { continue; }
                let (blocks, kept, masks) = take_turns(&constraints[..count]);
                let case = format!("{strategy:?}, {kind}, {count} constraints");
                println!("{case}: {blocks:.2} blocks per step, {kept} bytes kept");
                let (_, _, alone) = take_turns(&constraints[count - 1..count]);
                assert_eq!(masks, alone, "{case}");
                if blocks > few_blocks + 2.0 || kept > 3 * few_kept {
                    wrong.push(format!("{case}: {blocks:.2} blocks per step, {kept} bytes kept; with 4: {few_blocks:.2}, {few_kept}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
