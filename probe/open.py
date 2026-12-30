"""Trial build: prints the joined transitions and takes the limit for the small table from W3_LIMIT."""
import sys
def edit(path, pairs):
    p = sys.argv[1] + path; t = open(p, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
    for a, b in pairs: assert t.count(a) == 1, (p, a); t = t.replace(a, b)
    open(p, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
edit("/crates/glrmask-parser-dwa/src/parser_dwa.rs", [("""        if counted {
""", """        if counted {
            static ALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = joined.num_transitions();
            let before = ALL.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            if (before + n) / 500_000 > before / 500_000 {
                eprintln!("[w3] joined={} units={}", before + n, glrmask_invariant::__private::template_build_budget_units());
            }
""")])
edit("/crates/glrmask-glr/src/glr/table/build.rs", [("leave_template_build_budget(WORK_WITH_SMALL_TABLE);", """let work = std::env::var("W3_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(WORK_WITH_SMALL_TABLE);
        eprintln!("[w3] small table, units={} rules={} limit={work}", glrmask_invariant::__private::template_build_budget_units(), grammar.rules.len());
        leave_template_build_budget(work);""")])
