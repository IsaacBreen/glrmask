"""drive.py SIDE MODE FROM TO OUT: runs the seeds with 5 GB and 60 s per seed at most, and goes on after one that dies."""
import json, os, resource, subprocess, sys, time
side, mode, at, to, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
os.environ["RAYON_NUM_THREADS"] = "1"
def lines(): return open(out).read().splitlines() if os.path.exists(out) else []
while at < to:
    before = len(lines())
    p = subprocess.Popen([f"./{side}/attack", "fuzz", mode, str(at), str(to), out], stderr=subprocess.PIPE, text=True, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (5 << 30, 5 << 30)))
    n, last, why = before, time.time(), None
    while p.poll() is None:
        time.sleep(0.1); m = len(lines())
        if m != n: n, last = m, time.time()
        elif time.time() - last > 60: why = "60 s"; p.kill(); p.wait()
    at += len(lines()) - before
    if p.returncode == 0 and why is None: break
    if at < to:
        note = why or ("memory" if "alloc" in (err := p.stderr.read()) else f"exit {p.returncode}: {err[-200:]}")
        with open(out, "a") as f: f.write(json.dumps({"seed": at, "died": note}) + "\n")
        print(side, at, note, flush=True); at += 1
