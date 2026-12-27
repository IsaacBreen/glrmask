import json, sys, time, statistics
import glrmask as g
from tokenizers import Tokenizer
t = Tokenizer.from_file("tokenizer.json"); names = t.get_vocab()
b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b[:]; n = 0
for x in range(256):
    if x not in b: b.append(x); c.append(256 + n); n += 1
back = {chr(y): x for x, y in zip(b, c)}; special = set(t.get_added_tokens_decoder())
vocab = g.Vocab({i: bytes(back[ch] for ch in s) for s, i in names.items() if i not in special})
d = json.load(open("bench/maskbench/data/JsonSchemaStore---database.beef.json"))
for schema in (d["schema"],):
    k = g.Grammar.from_json_schema(schema).compile(vocab, mask_strategy=g.MaskStrategy.FAST_MASKS)
    for ei, e in enumerate(d["tests"]):
        ids = t.encode(json.dumps(e["data"], ensure_ascii=False), add_special_tokens=False).ids
        for p in range(2):
            s = k.start(); s.mask(); T = []
            for i in ids:
                a = time.perf_counter_ns(); s.commit_token(i); m = time.perf_counter_ns(); s.mask(); z = time.perf_counter_ns(); T.append((z - a, m - a, z - m))
            top = sorted(range(len(T)), key=lambda j: -T[j][0])[:3]
            print(f"run {sys.argv[1]} example {ei} pass {p + 1} steps {len(T)} median {statistics.median(x[0] for x in T)/1e3:.1f} us; largest (step, total, commit, mask):", [(j, *(round(v / 1e3, 1) for v in T[j])) for j in top], "step 78-80", [round(x[0] / 1e3, 1) for x in T[78:81]])
