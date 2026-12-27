"""groups.py OUT SHARD SHARDS COUNT: static builds with and without token groups, alternating, least of 3."""
import json, os, pathlib, random, re, sys, time
import glrmask as g
from tokenizers import Tokenizer
out, shard, shards, count = sys.argv[1], *map(int, sys.argv[2:])
t = Tokenizer.from_file("tokenizer.json"); names = t.get_vocab()
b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b[:]; n = 0
for x in range(256):
    if x not in b: b.append(x); c.append(256 + n); n += 1
back = {chr(y): x for x, y in zip(b, c)}; special = set(t.get_added_tokens_decoder())
vocab = g.Vocab({i: bytes(back[ch] for ch in s) for s, i in names.items() if i not in special})
files = [pathlib.Path(f"bench/maskbench/data/{x}.json") for x in open("probe/names.txt").read().split()]; random.Random(7).shuffle(files)
jobs = [(f.stem, lambda f=f: g.Grammar.from_json_schema(json.loads(f.read_text(encoding="utf-8"))["schema"])) for f in files][shard::shards]
if shard == 0: jobs.insert(0, ("javascript", lambda: g.Grammar.from_glrm(pathlib.Path("tree/src/programmatic_js/javascript.glrm").read_text(encoding="utf-8"))))
log = os.open("tg.log", os.O_RDWR | os.O_CREAT | os.O_TRUNC); os.dup2(log, 2); at = 0
def build(make, way):
    global at
    for w in ("TG_OFF", "TG_OLD"): os.environ.pop(w, None)
    if way != "new": os.environ["TG_" + way.upper()] = "1"
    a = time.perf_counter(); make().compile(vocab, mask_strategy=g.MaskStrategy.FAST_MASKS).start().mask(); ms = 1e3 * (time.perf_counter() - a)
    new = open("tg.log", encoding="utf-8").read()[at:]; at += len(new)
    return ms, [l for l in new.splitlines() if l.startswith("TG ")]
R = []; T0 = time.time()
for name, make in jobs:
    if time.time() - T0 > 1500: print("stopped before", name); break
    times = dict(new=[], old=[], off=[]); lines = {}
    try: build(make, "new")
    except Exception as e: print(name, "fails"); continue
    for k in range(5):
        ways = ["new", "old", "off"]; ways = ways[k % 3:] + ways[:k % 3]
        for w in ways[::-1] if k % 2 else ways:
            ms, l = build(make, w); times[w].append(ms); lines[w] = l[-1] if l else ""
    m = {w: min(x) for w, x in times.items()}
    R.append(dict(name=name, **m, line=lines["new"], old_line=lines["old"])); print(f"{name:42} new {m['new']:8.1f} old {m['old']:8.1f} off {m['off']:8.1f} {lines['new'][:60]}", flush=True)
json.dump(R, open(out, "w")); print("done", len(R), "of", len(jobs), f"{time.time()-T0:.0f} s")
