import json, pathlib, sys, time, statistics, os
import glrmask as g
exec(open("probe/ttfm.py").read().split('"""', 2)[2].split("files = sorted")[0].replace("import numpy as np, glrmask as g", ""))
make = getattr(g.Vocab, "from_id_to_bytes", None) or g.Vocab
vocab = make(tokens); S0 = getattr(g, "MaskStrategy", None) or g.Optimization; key = "mask_strategy" if hasattr(g, "MaskStrategy") else "optimization"; mode = getattr(S0, "FAST_MASKS", None) or S0.FAST_RUNTIME; names = sys.argv[2].split(","); reps = int(sys.argv[3])
S = [json.loads(pathlib.Path(f"bench/maskbench/data/{x}.json").read_text(encoding="utf-8"))["schema"] for x in names]
T = [[] for _ in S]
for r in range(reps + 1):
    for i, s in enumerate(S):
        a = time.perf_counter(); g.Grammar.from_json_schema(s).compile(vocab, **{key: mode}); 
        if r >= 1: T[i].append(1e3 * (time.perf_counter() - a))
print(sys.argv[1], "threads", os.environ.get("RAYON_NUM_THREADS"), " ".join(f"{n.split('---')[-1]} min {min(t):.2f} median {statistics.median(t):.2f}" for n, t in zip(names, T)))
