"""run.py ROUNDS: both programs on every file of jobs, their order turning; differing jobs once more with all masks. Writes result/."""
import json, os, pathlib, struct, subprocess, sys
rounds = int(sys.argv[1]); CPU = '2'; res = pathlib.Path("result"); res.mkdir(exist_ok=True)
sides = ["main", "new"]; env = dict(os.environ, RAYON_NUM_THREADS=os.environ.get("THREADS", "1"))
def go(side, mode, job, out, *more):
    try: r = subprocess.run(["taskset", "-c", CPU, f"./{side}/compare", mode, "vocab.bin", str(job), str(out), *map(str, more)], env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired: print("TIMEOUT", side, mode, job.name, flush=True); return
    if r.returncode: print("STOPPED", side, mode, job.name, r.returncode, r.stderr[-600:], flush=True)
jobs = sorted(pathlib.Path("jobs").glob("*.jsonl"))
for mode in ["static", "dynamic"]:
    for k in range(rounds):
        for i, job in enumerate(jobs):
            for side in sides[:: 1 if (i + k) % 2 else -1]: go(side, mode, job, res / f"{mode}-{side}-{k}.jsonl")
        print(mode, "round", k, "done", flush=True)
    read = lambda side: {j["name"]: j for j in map(json.loads, open(res / f"{mode}-{side}-0.jsonl"))}
    a, b = read("main"), read("new"); every = {j["name"]: j for p in jobs for j in map(json.loads, open(p))}
    print(mode, "jobs", len(a), len(b), "missing", sorted(set(every) - set(a)), sorted(set(every) - set(b)))
    plain = lambda j: j.get("error") or [(t["taken"], t["end"], t["sums"]) for t in j["tests"]]
    differ = [n for n in a if n in b and plain(a[n]) != plain(b[n])]; print(mode, "masks", sum(len(t["sums"]) for j in a.values() for t in j.get("tests", [])), "jobs that differ", len(differ), "| built main", sum("tests" in j for j in a.values()), "new", sum("tests" in j for j in b.values()), "| same error", sum("error" in a[n] and a[n].get("error") == b[n].get("error") for n in a if n in b), "| tests", sum(len(j.get("tests", [])) for j in a.values()), flush=True)
    words = []; raw = open("vocab.bin", "rb").read(); at = 0
    while at < len(raw): n = struct.unpack_from("<I", raw, at)[0]; words.append(raw[at+4:at+4+n]); at += 4 + n
    for n in differ[:60]:
        x, y = a[n], b[n]
        if "error" in x or "error" in y: print("  ", n, "main:", x.get("error", "builds"), "| new:", y.get("error", "builds")); continue
        for q, (s, t) in enumerate(zip(x["tests"], y["tests"])):
            if (s["taken"], s["end"]) != (t["taken"], t["end"]): print("  ", n, "test", q, "valid", every[n]["tests"][q]["valid"], "of", len(every[n]["tests"][q]["tokens"]), "main", s["taken"], s["end"], "new", t["taken"], t["end"], b"".join(words[i] for i in every[n]["tests"][q]["tokens"][:min(s["taken"], t["taken"]) + 1])[-90:])
        pathlib.Path("one.jsonl").write_text(json.dumps(every[n]) + "\n"); found = []
        for side in sides: go(side, mode, pathlib.Path("one.jsonl"), "one.out", f"{side}.masks")
        fa, fb = open("main.masks", "rb"), open("new.masks", "rb"); sums = [(len(s["sums"]), len(t["sums"])) for s, t in zip(x["tests"], y["tests"])]
        only = {"main": {}, "new": {}}
        for la, lb in sums:
            ma = [fa.read(4 * struct.unpack("<I", fa.read(4))[0]) for _ in range(la)]; mb = [fb.read(4 * struct.unpack("<I", fb.read(4))[0]) for _ in range(lb)]
            for p, q in zip(ma, mb):
                if p == q: continue
                p, q = int.from_bytes(p, "little"), int.from_bytes(q, "little")
                for side, d in (("main", p & ~q), ("new", q & ~p)):
                    while d: low = d & -d; i = low.bit_length() - 1; only[side][i] = only[side].get(i, 0) + 1; d ^= low
        plainly = {s: {i: c for i, c in only[s].items() if b"\\" not in words[i]} for s in only}
        print("  ", n, "steps", sum(la for la, _ in sums), *(f"only {s}: {len(only[s])} tokens, {len(plainly[s])} without a backslash {[words[i] for i in list(plainly[s])[:8]]}" for s in only), flush=True)
def line(mode, what, pick):
    for side in sides:
        v = sorted((x for k in range(rounds) for x in pick([json.loads(l) for l in open(res / f"{mode}-{side}-{k}.jsonl")], k)), reverse=True)
        if v: print(f"{mode:8} {what:22} {side:5} max {v[0][0]:10.2f} ({v[0][1]})", *(f"p{p} {v[int(len(v) * (100 - p) / 100)][0]:9.2f}" for p in (99.99, 99.9, 99, 50)), "n", len(v))
print()
for mode in ["static", "dynamic"]:
    for js in (False, True):
        s = "JavaScript" if js else "JSON"
        line(mode, s + " step, us", lambda rows, k: [(ns / 1e3, f"{j['name']} test {q} step {i} round {k}") for j in rows if (j["name"] == "javascript") == js for q, t in enumerate(j.get("tests", [])) for i, ns in enumerate(t["ns"]) if i])
        line(mode, s + " first mask, us", lambda rows, k: [(t["ns"][0] / 1e3, f"{j['name']} test {q} round {k}") for j in rows if (j["name"] == "javascript") == js for q, t in enumerate(j.get("tests", []))])
        line(mode, s + " build, ms", lambda rows, k: [(j["compile_ms"], f"{j['name']} round {k}") for j in rows if (j["name"] == "javascript") == js])
    a, b = ({}, {})
    for side, d in (("main", a), ("new", b)):
        for k in range(rounds):
            for j in map(json.loads, open(res / f"{mode}-{side}-{k}.jsonl")): d[j["name"]] = min(d.get(j["name"], 9e9), j["compile_ms"])
    r = sorted(((b[n] / a[n], n, a[n], b[n]) for n in a if n in b and a[n] > 20), reverse=True)
    print(mode, "builds over 20 ms, slowest ratios:", [(f"{x[0]:.2f}", x[1], f"{x[2]:.0f} to {x[3]:.0f} ms") for x in r[:5]], "sum", f"{sum(b[n] for n in b if n in a) / max(1e-9, sum(a[n] for n in a if n in b)):.3f}")
