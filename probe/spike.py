"""ninth.py: one thread takes turns between N different grammars. Needs only glrmask and numpy."""
import gc, json, os, resource, sys, time
import glrmask, numpy as np
now, TEXT = time.perf_counter, b'{"name": "abcdefgh", "size": 1234567, "tags": ["a", "bc", "def"]}'
vocab = glrmask.Vocab({i: bytes([i]) for i in range(256)})
def schema(i): return json.dumps({"type": "object", "properties": {"name": {"type": "string"}, "size": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}, f"optional_{i}": {"type": "string"}}, "required": ["name", "size", "tags"], "additionalProperties": False})
print("glrmask", glrmask.__version__)
gc.disable()
begin = now()
def use():
    r = resource.getrusage(resource.RUSAGE_THREAD); p = resource.getrusage(resource.RUSAGE_SELF)
    return (r.ru_utime * 1e3, r.ru_stime * 1e3, r.ru_minflt, r.ru_nvcsw, r.ru_nivcsw, (p.ru_utime + p.ru_stime) * 1e3)
def threads(): return len(os.listdir("/proc/self/task"))
for mode in sys.argv[2].split(","):
    every = [glrmask.Grammar.from_json_schema(schema(i)).compile(vocab, mask_strategy=getattr(glrmask.MaskStrategy, mode)) for i in range(1000)]
    print(f"{mode}: compiled at {now() - begin:.2f} s, {threads()} threads")
    time.sleep(float(sys.argv[1]))
    for n in (1, 8, 9, 64, 128, 500, 1000):
        row, step = np.zeros(8, dtype=np.uint32), 0
        for _ in range(max(2, 512 // n)):
            states = [c.start() for c in every[:n]]
            for token in TEXT:
                for i, s in enumerate(states):
                    before = use(); a = now(); ok = s.commit_token(token); b = now(); s.fill_mask(row[:(s.mask_bit_len + 31) // 32]); c = now(); assert ok
                    if c - a > 400e-6:
                        u = [y - x for x, y in zip(before, use())]
                        print(f"{mode} {n:4} grammars, step {step}, grammar {i}, at {a - begin:.3f} s: commit {(b - a) * 1e6:.0f} us, fill {(c - b) * 1e6:.0f} us; this thread {u[0]:.2f} ms user, {u[1]:.2f} ms system, {u[2]} page faults, {u[3]} waits, {u[4]} times put aside; whole process {u[5]:.2f} ms; {threads()} threads")
                    step += 1
