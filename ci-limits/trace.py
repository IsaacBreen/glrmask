"""trace.py: temporary, for the check branch: which line counts how many bytes in each build."""
import re
p = "crates/glrmask-invariant/src/build_limits.rs"
s = open(p, encoding="utf-8").read()
s = s.replace("#[inline]\npub fn count_build_bytes(", "#[inline]\n#[track_caller]\npub fn count_build_bytes(", 1)
s = s.replace("    if is_counting() {\n        count(stage, bytes as u64);", """    if is_counting() {
        let at = std::panic::Location::caller();
        let mut all = TRACE.lock().unwrap();
        let one = all.entry((at.file(), at.line())).or_default();
        one.0 += 1; one.1 += bytes as u64;
        drop(all);
        count(stage, bytes as u64);""", 1)
s = s.replace("thread_local! {\n    static COUNTING", """static TRACE: std::sync::Mutex<std::collections::BTreeMap<(&'static str, u32), (u64, u64)>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
pub fn print_trace() {
    for ((file, line), (calls, bytes)) in std::mem::take(&mut *TRACE.lock().unwrap()) {
        eprintln!("TRACE {file}:{line} calls {calls} bytes {bytes}");
    }
    eprintln!("TRACE END");
}

thread_local! {
    static COUNTING""", 1)
assert "print_trace" in s and "track_caller" in s and "TRACE.lock().unwrap();\n        let one" in s
open(p, "w", encoding="utf-8").write(s)
p = "src/compiler/build_threads.rs"
s = open(p, encoding="utf-8").read()
s2 = s.replace("    limits.look_at_the_end();\n", "    limits.look_at_the_end();\n    glrmask_invariant::build_limits::print_trace();\n", 1)
assert s2 != s
open(p, "w", encoding="utf-8").write(s2)
