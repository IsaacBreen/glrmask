"""left.py VERSION REPS: least and median time to first mask of the schemas in probe/left.txt, and the size of the saved constraint."""
import json, os, pathlib, statistics, sys, time
import numpy as np, glrmask as g
t = json.loads(pathlib.Path("tokenizer.json").read_text(encoding="utf-8")); plain = [*range(33, 127), *range(161, 173), *range(174, 256)]; rest = [b for b in range(256) if b not in plain]
back = {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(rest)}; special = {a["id"] for a in t["added_tokens"]}
tokens = {i: bytes(back[c] for c in s) for s, i in t["model"]["vocab"].items() if i not in special}
S = getattr(g, "MaskStrategy", None) or g.Optimization; key = "mask_strategy" if hasattr(g, "MaskStrategy") else "optimization"
modes = {"static": getattr(S, "FAST_MASKS", None) or S.FAST_RUNTIME, "dynamic": getattr(S, "FAST_COMPILE", None) or getattr(S, "FAST_BUILD", None)}
make = getattr(g.Vocab, "from_token_bytes", None) or getattr(g.Vocab, "from_bytes", None) or getattr(g.Vocab, "from_id_to_bytes", None) or g.Vocab
vocab = make(tokens); out = {}
for mode, how in modes.items():
    if how is None: continue
    for name in ["warm", *open("probe/left.txt").read().split()]:
        schema = {"type": "object", "properties": {"a": {"type": "string"}}} if name == "warm" else json.loads(pathlib.Path(f"bench/maskbench/data/{name}.json").read_text(encoding="utf-8"))["schema"]
        T, P = [], []
        try:
            for _ in range(int(sys.argv[2])):
                a = time.perf_counter(); gr = g.Grammar.from_json_schema(schema); p = time.perf_counter(); c = gr.compile(vocab, **{key: how}); s = c.start(); s.mask(); T.append(1e3 * (time.perf_counter() - a)); P.append(1e3 * (p - a))
            try: size = len(c.save())
            except Exception: size = None
            out[f"{mode} {name}"] = [min(T), statistics.median(T), min(P), size]
        except Exception as e: out[f"{mode} {name}"] = str(e)[:150]
json.dump({"version": sys.argv[1], "threads": os.environ.get("RAYON_NUM_THREADS"), "out": out}, sys.stdout); print()
