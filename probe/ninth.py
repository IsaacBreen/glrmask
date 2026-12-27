"""ninth.py: one thread takes turns between N different grammars. Needs only glrmask and numpy."""
import json, time
import glrmask, numpy as np
now, TEXT = time.perf_counter, b'{"name": "abcdefgh", "size": 1234567, "tags": ["a", "bc", "def"]}'
vocab = glrmask.Vocab({i: bytes([i]) for i in range(256)})
def schema(i): return json.dumps({"type": "object", "properties": {"name": {"type": "string"}, "size": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}, f"optional_{i}": {"type": "string"}}, "required": ["name", "size", "tags"], "additionalProperties": False})
print("glrmask", glrmask.__version__)
for mode in ("FAST_MASKS", "FAST_COMPILE"):
    every = [glrmask.Grammar.from_json_schema(schema(i)).compile(vocab, mask_strategy=getattr(glrmask.MaskStrategy, mode)) for i in range(1000)]
    for n in (1, 8, 9, 64, 128, 500, 1000):
        commit, fill, row = [], [], np.zeros(8, dtype=np.uint32)
        for _ in range(max(2, 512 // n)):
            states = [c.start() for c in every[:n]]
            for token in TEXT:
                for s in states:
                    a = now(); ok = s.commit_token(token); b = now(); s.fill_mask(row[:(s.mask_bit_len + 31) // 32]); c = now(); assert ok; commit.append(b - a); fill.append(c - b)
        q = lambda x: "max {:7.1f}  p99 {:6.1f}  p50 {:5.1f}".format(*(np.percentile(x, p) * 1e6 for p in (100, 99, 50)))
        print(f"{mode:13}{n:4} grammars   commit {q(commit)}   fill {q(fill)} us")
