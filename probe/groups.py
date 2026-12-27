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
files = sorted(pathlib.Path("bench/maskbench/data").glob("*.json")); random.Random(7).shuffle(files); files = files[700:700 + count]
files += [pathlib.Path(f"bench/maskbench/data/{x}.json") for x in ("Github_hard---o83026", "Github_hard---o82811", "Github_ultra---o21304", "Github_ultra---o21328", "Github_medium---o21142", "Github_ultra---o21135")]
jobs = [(f.stem, lambda f=f: g.Grammar.from_json_schema(json.loads(f.read_text(encoding="utf-8"))["schema"])) for f in files][shard::shards]
if shard == 0: jobs.insert(0, ("javascript", lambda: g.Grammar.from_glrm(pathlib.Path("tree/src/programmatic_js/javascript.glrm").read_text(encoding="utf-8"))))
log = os.open("tg.log", os.O_RDWR | os.O_CREAT | os.O_TRUNC); os.dup2(log, 2); at = 0
def build(make, off):
    global at
    os.environ.pop("TG_OFF", None)
    if off: os.environ["TG_OFF"] = "1"
    a = time.perf_counter(); make().compile(vocab, mask_strategy=g.MaskStrategy.FAST_MASKS).start().mask(); ms = 1e3 * (time.perf_counter() - a)
    new = open("tg.log", encoding="utf-8").read()[at:]; at += len(new)
    return ms, [l for l in new.splitlines() if l.startswith("TG ")]
R = []; T0 = time.time()
for name, make in jobs:
    if time.time() - T0 > 1500: print("stopped before", name); break
    try: _, lines = build(make, False)
    except Exception as e: print(name, "fails"); continue
    if not lines: continue
    on, off = [], []
    for k in range(3):
        for w in ((0, 1) if k % 2 else (1, 0)): (off if w else on).append(build(make, w)[0])
    R.append(dict(name=name, on=min(on), off=min(off), line=lines[-1])); print(f"{name:42} with {min(on):8.1f} without {min(off):8.1f} {lines[-1]}", flush=True)
json.dump(R, open(out, "w")); print("done", len(R), "of", len(jobs), f"{time.time()-T0:.0f} s")
