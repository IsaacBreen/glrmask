"""ninth.py: one thread takes turns between N different grammars. Needs only glrmask and numpy."""
import gc, json, sys, time
import glrmask, numpy as np
now, TEXT = time.perf_counter, b'{"name": "abcdefgh", "size": 1234567, "tags": ["a", "bc", "def"]}'
vocab = glrmask.Vocab({i: bytes([i]) for i in range(256)})
def schema(i): return json.dumps({"type": "object", "properties": {"name": {"type": "string"}, "size": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}, f"optional_{i}": {"type": "string"}}, "required": ["name", "size", "tags"], "additionalProperties": False})
print("glrmask", glrmask.__version__)
if sys.argv[1] == "nogc": gc.disable()
pauses, began = [], 0
def watch(phase, info):
    global began
    if phase == "start": began = now()
    else: pauses.append(now() - began)
gc.callbacks.append(watch)
def build(mode): return [glrmask.Grammar.from_json_schema(schema(i)).compile(vocab, mask_strategy=getattr(glrmask.MaskStrategy, mode)) for i in range(1000)]
static, dynamic = build("FAST_MASKS"), build("FAST_COMPILE")
mixed = [c for pair in zip(static, dynamic) for c in pair]
q = lambda x: "max {:7.1f} at {:6}  p99.9 {:6.1f}  p99 {:5.1f}  p50 {:4.1f}".format(max(x) * 1e6, x.index(max(x)), *(np.percentile(x, p) * 1e6 for p in (99.9, 99, 50)))
for name, every in (("static", static), ("dynamic", dynamic), ("mixed", mixed)):
    for n in (1, 8, 10, 64, 1000):
        if name == "mixed" and n == 1: continue
        commit, row = ([], []), np.zeros(8, dtype=np.uint32)
        pauses.clear()
        for _ in range(max(2, 512 // n)):
            states = [c.start() for c in every[:n]]
            for token in TEXT:
                for i, s in enumerate(states):
                    a = now(); ok = s.commit_token(token); b = now(); s.fill_mask(row[:(s.mask_bit_len + 31) // 32]); assert ok; commit[i % 2 if name == "mixed" else 0].append(b - a)
        longest = max(pauses, default=0) * 1e6
        for part, x in zip(("static in mix", "dynamic in mix") if name == "mixed" else (name,), commit):
            print(f"{part:15}{n:5} grammars  commit {q(x)} us;  longest Python GC {longest:.1f}")
