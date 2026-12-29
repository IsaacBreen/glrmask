"""code.py DATA NAME=PROGRAM...: hot functions of the first two programs, then the steps of all on one machine."""
import json, os, pathlib, re, subprocess, sys
data = os.path.abspath(sys.argv[1]); programs = dict(a.split("=", 1) for a in sys.argv[2:]); programs = {n: os.path.abspath(p) for n, p in programs.items()}
HOT = ["token_set_for_tsid", "pooled_take_var_u32", "pooled_take_var_u64", "or_internal_bits_to_buf_grouped", "andnot_internal_bits_from_buf_grouped", "or_internal_dense_to_buf_impl", "internal_dense_buf_replay_cost", "ReadyFinalMasks>::add", "fill_internal_dense_complement_to_buf", "for_each_range", "for_each_word"]
def functions(program):
    out = subprocess.run(["objdump", "-d", "-C", "--no-show-raw-insn", program], stdout=subprocess.PIPE, text=True, errors="replace").stdout
    found = {}
    for block in out.split("\n\n"):
        m = re.match(r"\s*([0-9a-f]+) <(.*)>:\n", block)
        if not m or not any(h in m[2] for h in HOT): continue
        body = [re.sub(r"#.*|<.*>", "", l.split("\t", 1)[1]).strip() for l in block.splitlines()[1:] if "\t" in l]
        body = [re.sub(r"\b[0-9a-f]{5,}\b|0x[0-9a-f]{4,}\(%rip\)", "ADDR", b) for b in body]
        found.setdefault(re.sub(r"::h[0-9a-f]{16}$", "", m[2]), []).append((int(m[1], 16), body))
    return found
names = list(programs); a, b = functions(programs[names[0]]), functions(programs[names[1]])
for fn in sorted({*a, *b}):
    x, y = a.get(fn, []), b.get(fn, [])
    same = sorted(v[1] for v in x) == sorted(v[1] for v in y)
    if len(x) + len(y): print(f"CODE {'same' if same else 'OTHER'} {[(hex(v[0]), v[0] % 64, len(v[1])) for v in x]} {[(hex(v[0]), v[0] % 64, len(v[1])) for v in y]} {fn[:150]}")
name = "Snowplow---sp_333_Normalized"
lines = open(f"{data}/texts.jsonl", encoding="utf-8").read().splitlines()
open("alone.jsonl", "w", encoding="utf-8").write("\n".join(l for l in lines if json.loads(l)["name"] == name) + "\n")
def at(v, share): return v[round(share * (len(v) - 1))]
for file, rounds in (("alone.jsonl", 7), (f"{data}/texts.jsonl", 5)):
    least = {r: {} for r in programs}
    for i in range(rounds):
        for r in names[i % len(names):] + names[:i % len(names)]:
            run = subprocess.run([programs[r], "steps", "static", f"{data}/vocab.json", file, "5"], stderr=subprocess.PIPE, text=True, errors="replace")
            if run.returncode: print("EXIT", run.returncode, run.stderr[-400:])
            for l in run.stderr.splitlines():
                p = l.split("\t")
                if p[0] != "STEPS": continue
                now = [int(x) for x in p[4].split()]
                least[r][p[1]] = [min(a, b) for a, b in zip(least[r].get(p[1], now), now)]
    base = least[names[0]]; keys = [(n, i) for n in sorted(base) for i in range(1, len(base[n]))]
    for r, found in least.items():
        v = sorted(found[n][i] / 1e3 for n, i in keys); more = [(found[n][i] - base[n][i]) / 1e3 for n, i in keys]
        print(f"COPY {pathlib.Path(file).stem} {r}: max {v[-1]:.2f}, p99.99 {at(v, .9999):.2f}, p99.9 {at(v, .999):.2f}, p99 {at(v, .99):.2f}, p50 {at(v, .5):.2f} us, sum {sum(v) / 1e3:.2f} ms; against {names[0]}: {sum(d > 1.5 for d in more)} steps over +1.5 us, {sum(d < -1.5 for d in more)} under -1.5 us; +0.5: {sum(d > .5 for d in more)}, -0.5: {sum(d < -.5 for d in more)} of {len(more)}", flush=True)
