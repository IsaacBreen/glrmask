use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use glrmask::{Grammar, Vocab};
struct Counting;
static BYTES: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 { BYTES.fetch_add(layout.size(), Relaxed); unsafe { System.alloc(layout) } }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) { BYTES.fetch_sub(layout.size(), Relaxed); unsafe { System.dealloc(block, layout) } }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;
#[test]
fn growth() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    for (name, source, unit) in [
        ("sums", "start e; nt e = e '+' e | e e | 'x' | '(' e ')';", "x+(xx+x)"),
        ("palindrome", "start s; nt s = 'a' s 'a' | 'b' s 'b' | 'a' | 'b';", "abba"),
        ("words", "start s; t A = \"a\"+; t B = \"a\" \"b\"?; t C = \"b\"+; nt i = A | B | C; nt s = i | s i;", "aabab"),
    ] {
        let constraint = Grammar::from_glrm(source).unwrap().compile(&vocab).unwrap();
        for length in [200, 1000, 3000, 5000, 10000] {
            for whole in [true, false] {
                std::thread::scope(|scope| {
                    let thread = scope.spawn(|| {
                        let before = BYTES.load(Relaxed);
                        let text: Vec<u8> = unit.bytes().cycle().take(length).collect();
                        let start = std::time::Instant::now();
                        let mut state = constraint.start();
                        if whole { assert!(state.commit_bytes(&text)); } else { for byte in &text { assert!(state.commit_token(u32::from(*byte))); state.mask(); } }
                        drop(state); drop(text);
                        println!("{name}, {length} bytes, whole {whole}: {} bytes kept, {:?}", BYTES.load(Relaxed).saturating_sub(before), start.elapsed());
                    });
                    let _ = thread.join();
                });
            }
        }
    }
}
