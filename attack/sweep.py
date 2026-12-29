"""sweep.py: every setting on every hard grammar, four at a time. Slowest step (commit+mask) and the sum of all, in ms."""
import os, re, resource, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SETS = [s.split(":", 1) for s in open(sys.argv[1]).read().split() if ":" in s]
JOBS = [l.split() for l in open(sys.argv[2]) if l.strip()]
LIMIT = int(os.environ.get("LIMIT", 45))
def run(job):
    (name, knobs), (kind, mode, what, *more) = job
    binary = "main/attack" if name.startswith("main") else "new/attack"
    env = dict(os.environ, RAYON_NUM_THREADS="1", KNOBS=knobs, LONGSECS="8", ONLY=" ".join([what, *more]).replace("_", " "))
    args = [binary, "trace", mode, what] if kind == "trace" else [binary, "long", mode]
    try:
        p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=LIMIT, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30)))
        out = p.stdout
    except subprocess.TimeoutExpired:
        return job, None, f"over {LIMIT} s"
    if kind == "trace":
        m = re.search(r"steps (\d+) total ([\d.]+) ms; slowest at (\d+): commit ([\d.]+) mask ([\d.]+)", out)
        if not m: return job, None, (out + p.stderr)[-100:].replace("\n", " ")
        n, total, at, c, k = m.groups()
        return job, float(c) + float(k), f"{float(c)+float(k):.1f} ({float(total):.0f}{'' if int(n) >= 70 else ', ' + n + ' steps'})"
    m = re.search(r"max ([\d.]+) us at (\d+), p99 ([\d.]+), p50 [\d.]+, last tenth p50 ([\d.]+) \| live(.*?)\|", out)
    if not m: return job, None, (out + p.stderr)[-100:].replace("\n", " ")
    top, at, p99, late, live = m.groups()
    stop = re.search(r"stopped at (\d+)", live)
    return job, float(top) / 1e3, f"{float(top)/1e3:.2f} (late {float(late)/1e3:.3f}{', stop ' + stop[1] if stop else ''})"
jobs = [(s, j) for j in JOBS for s in SETS]
def noted(job):
    result = run(job)
    print("ONE", *result[0][1], result[0][0][0], result[2], flush=True)
    return result
with ThreadPoolExecutor(4) as pool: results = list(pool.map(noted, jobs))
print("SWEEP | grammar | " + " | ".join(s[0] for s in SETS))
for j in JOBS:
    print("SWEEP | " + " ".join(j) + " | " + " | ".join(text for (s, k), _, text in results if k is j))
