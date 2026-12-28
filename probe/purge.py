"""purge.py VARIANT MODE SCENE: builds and steps (commit + mask) of one process. VARIANT: as_is, give_back (after each build), never (set outside)."""
import gc, json, os, pathlib, random, sys, time
import glrmask as g, numpy as np
from tokenizers import Tokenizer
variant, mode, scene = sys.argv[1:4]; now = time.perf_counter
t = json.loads(pathlib.Path("tokenizer.json").read_text(encoding="utf-8")); plain = [*range(33, 127), *range(161, 173), *range(174, 256)]; rest = [b for b in range(256) if b not in plain]
back = {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(rest)}; special = {a["id"] for a in t["added_tokens"]}
llama = {i: bytes(back[c] for c in s) for s, i in t["model"]["vocab"].items() if i not in special}
tok = Tokenizer.from_file("tokenizer.json"); how = getattr(g.MaskStrategy, "FAST_MASKS" if mode == "static" else "FAST_COMPILE")
collect = g._internal.collect_allocator
def mem():
    f = dict(l.split(":") for l in open("/proc/self/smaps_rollup").read().splitlines()[1:]); return [int(f[k].split()[0]) // 1024 for k in ("Rss", "LazyFree")]
builds, steps, gives, memory = [], [], [], {}
def build(schema, vocab, name):
    a = now(); c = g.Grammar.from_json_schema(schema).compile(vocab, mask_strategy=how); b = now()
    if variant == "give_back": collect(True); gives.append(now() - b)
    builds.append((now() - a, name)); return c
def step(s, token, row, where):
    a = now(); ok = s.commit_token(token)
    if ok: s.fill_mask(row)
    steps.append((now() - a, where, a - begin)); return ok
def walk(c, tests, name):
    row = np.zeros((c.mask_bit_len + 31) // 32 if hasattr(c, "mask_bit_len") else (c.start().mask_bit_len + 31) // 32, dtype=np.uint32)
    for q, ids in enumerate(tests):
        s = c.start(); s.fill_mask(row)
        for i, x in enumerate(ids):
            if not step(s, x, row, f"{name} test {q} step {i}"): break
gc.disable(); begin = now()
if scene == "small":  # 1,000 small grammars, then a thread that takes turns between them
    TEXT = b'{"name": "abcdefgh", "size": 1234567, "tags": ["a", "bc", "def"]}'; vocab = g.Vocab({i: bytes([i]) for i in range(256)})
    def schema(i): return json.dumps({"type": "object", "properties": {"name": {"type": "string"}, "size": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}, f"optional_{i}": {"type": "string"}}, "required": ["name", "size", "tags"], "additionalProperties": False})
    build(schema(-1), vocab, "warm"); builds.clear(); gives.clear()
    every = [build(schema(i), vocab, i) for i in range(1000)]; memory["after builds"] = mem(); row = np.zeros(8, dtype=np.uint32)
    for n in (1, 9, 100, 1000):
        for r in range(max(3, 900 // n)):
            states = [c.start() for c in every[:n]]
            for k, x in enumerate(TEXT):
                for i, s in enumerate(states): step(s, x, row, f"{n} grammars, round {r}, grammar {i}, step {k}")
    memory["after steps"] = mem()
else:
    vocab = g.Vocab(llama); build({"type": "object", "properties": {"a": {"type": "string"}}}, vocab, "warm"); builds.clear(); gives.clear()
    files = random.Random(5).sample(sorted(pathlib.Path("bench/maskbench/data").glob("*.json")), 100); jobs = []
    for p in sorted(files):
        d = json.loads(p.read_text(encoding="utf-8")); jobs.append((p.stem, d["schema"], [tok.encode(json.dumps(x["data"], ensure_ascii=False), add_special_tokens=False).ids[:400] for x in d["tests"] if x["valid"]][:4]))
    made = []
    for name, schema, tests in jobs:
        try: c = build(schema, vocab, name)
        except Exception: continue
        if scene == "keep": made.append((c, tests, name))
        else: walk(c, tests, name); memory["highest"] = max(memory.get("highest", [0, 0]), mem())
    if scene == "keep":
        memory["after builds"] = mem()
        for r in range(3):
            for c, tests, name in made: walk(c, tests, f"round {r} {name}")
    memory["after steps"] = mem()
T = sorted(steps, reverse=True); B = sorted(builds, reverse=True); us = lambda q: round(T[int(q * len(T))][0] * 1e6, 1)
print(json.dumps({"variant": variant, "mode": mode, "scene": scene, "steps": len(T), "over300": sum(x[0] > 3e-4 for x in T), "top": [[round(x[0] * 1e6, 1), x[1], round(x[2], 2)] for x in T[:4]], "p99.99": us(1e-4), "p99.9": us(1e-3), "p99": us(.01), "p50": us(.5),
  "builds": len(B), "build_sum_ms": round(sum(x[0] for x in B) * 1e3, 1), "build_p50_ms": round(B[len(B) // 2][0] * 1e3, 3), "build_max_ms": round(B[0][0] * 1e3, 1), "give_sum_ms": round(sum(gives) * 1e3, 1), "give_max_ms": round(max(gives, default=0) * 1e3, 2), "memory": memory, "threads": os.environ.get("RAYON_NUM_THREADS", "default")}))
