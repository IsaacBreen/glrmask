import sys
def sub(p, *pairs):
    s = open(p, encoding="utf8", newline="").read().replace("\r\n", "\n")
    for a, b in pairs:
        assert s.count(a) == 1, (p, s.count(a), a); s = s.replace(a, b)
    open(p, "w", encoding="utf8", newline="").write(s)
sub("src/runtime/commit/mod.rs", ('''        self.retired_gss.clear();
        if self.gss_pool.len() < preallocated_gss / 2 {
''', '''        {
            thread_local! { static SEEN: std::cell::Cell<[usize; 6]> = const { std::cell::Cell::new([0; 6]) }; }
            let full = self.gss_pool.iter().filter(|gss| gss.can_replace_single_path_state_in_place(&[0; crate::runtime::state::LINEAR_STACK_RESERVE])).count();
            let refill = self.gss_pool.len() < preallocated_gss / 2;
            let mut seen = SEEN.get();
            for (at, more) in [1, self.gss_pool.len(), full, self.retired_gss.len(), usize::from(refill), if refill { preallocated_gss - self.gss_pool.len() } else { 0 }].into_iter().enumerate() { seen[at] += more; }
            if seen[0] == 500 {
                eprintln!("500 handovers: {:.1} spares, {:.1} with full room, {:.1} retired, {} refills with {} new", seen[1] as f64 / 500.0, seen[2] as f64 / 500.0, seen[3] as f64 / 500.0, seen[4], seen[5]);
                seen = [0; 6];
            }
            SEEN.set(seen);
        }
        self.retired_gss.clear();
        if self.gss_pool.len() < preallocated_gss / 2 {
'''))
if sys.argv[1] == "none":
    sub("src/runtime/state.rs", ("            frontier.take_over(Self::preallocated_gss(constraint));", "            let spare = Self::preallocated_gss(constraint);\n            frontier.take_over(if spare == 32 { 0 } else { spare });"))
sub("tests/many_constraints.rs", ("for count in [1, 4, 5, 8, 9, 64, 100, 500, 1000]", "for count in [1, 8, 9, 10, 12, 16, 24, 64, 1000]"), ("[MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE]", "[MaskStrategy::FAST_COMPILE]"), ("let case = format!(\"{strategy:?}", "eprintln!(\"above: {count}\"); let case = format!(\"{strategy:?}"))
