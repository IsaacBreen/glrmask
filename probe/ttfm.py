"""ttfm.py OUT: time from schema to first mask, static and dynamic, in one process for one installed version."""
import json, pathlib, random, sys, time, importlib.metadata as md
import numpy as np, glrmask as g
from tokenizers import Tokenizer
v = md.version("glrmask"); t = Tokenizer.from_file("tokenizer.json"); names = t.get_vocab()
b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b[:]; n = 0
for x in range(256):
    if x not in b: b.append(x); c.append(256 + n); n += 1
back = {chr(y): x for x, y in zip(b, c)}; special = set(t.get_added_tokens_decoder())
tokens = {i: bytes(back[ch] for ch in s) for s, i in names.items() if i not in special}
files = sorted(pathlib.Path("bench/maskbench/data").glob("*.json")); random.Random(5).shuffle(files); files = sorted(files[:100])
files += [pathlib.Path(f"bench/maskbench/data/{x}.json") for x in ("Github_hard---o60038", "Github_hard---o90957")]
old = v.startswith("0.3"); S = g.Optimization if old else g.MaskStrategy
modes = {"static": S.FAST_RUNTIME if old else S.FAST_MASKS, "dynamic": S.FAST_BUILD if old else S.FAST_COMPILE}
key = "optimization" if old else "mask_strategy"
make = getattr(g.Vocab, "from_token_bytes", None) or getattr(g.Vocab, "from_bytes", None) or getattr(g.Vocab, "from_id_to_bytes", None) or g.Vocab
vocab = make(tokens); out = {}
def one(schema, m):
    a = time.perf_counter(); gr = g.Grammar.from_json_schema(schema); p = time.perf_counter()
    k = gr.compile(vocab, **{key: modes[m]}); q = time.perf_counter(); s = k.start(); s.mask(); r = time.perf_counter()
    return [1e3 * (p - a), 1e3 * (q - p), 1e3 * (r - q)]
for m in modes:
    for _ in range(3): one({"type": "object", "properties": {"warm": {"type": "string"}}}, m)
    for f in files:
        s = json.loads(f.read_text(encoding="utf-8"))["schema"]
        try: out[f"{m} {f.stem}"] = one(s, m)
        except Exception as e: out[f"{m} {f.stem}"] = None
json.dump({"version": sys.argv[2], "times": out}, open(sys.argv[1], "w"))
