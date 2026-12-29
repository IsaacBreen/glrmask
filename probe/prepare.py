"""prepare.py DATA TOKENIZER JS_GRAMMAR JS_DIR SHARD SHARDS COUNT: vocab.bin and jobs/NNN.jsonl (25 schemas each); JavaScript in shard 0."""
import json, pathlib, random, struct, sys
from tokenizers import Tokenizer
data, tok, grammar, js, shard, shards, count = sys.argv[1:]; shard, shards, count = int(shard), int(shards), int(count)
t = Tokenizer.from_file(tok); names = t.get_vocab(); by = {i: s for s, i in names.items()}
b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b[:]; n = 0
for x in range(256):
    if x not in b: b.append(x); c.append(256 + n); n += 1
back = {chr(y): x for x, y in zip(b, c)}; special = {i for i, a in t.get_added_tokens_decoder().items()}
with open("vocab.bin", "wb") as f:
    for i in range(max(by) + 1):
        raw = b"" if i in special or i not in by else bytes(back[ch] for ch in by[i])
        f.write(struct.pack("<I", len(raw)) + raw)
ids = lambda text: t.encode(text, add_special_tokens=False).ids
files = [p for p in sorted(pathlib.Path(data).glob("*.json")) if '"$ref"' in json.dumps(json.loads(p.read_text(encoding="utf-8"))["schema"])]
print(len(files), "schemas use $ref"); mine = files[shard::shards]; out = []
for p in mine:
    d = json.loads(p.read_text(encoding="utf-8"))
    out.append({"name": p.stem, "kind": "json", "source": json.dumps(d["schema"], ensure_ascii=False), "tests": [{"valid": x["valid"], "tokens": ids(json.dumps(x["data"], ensure_ascii=False))} for x in d["tests"]][:12]})
pathlib.Path("jobs").mkdir(exist_ok=True)
for k in range(0, len(out), 25): pathlib.Path(f"jobs/{k//25:03}.jsonl").write_text("\n".join(map(json.dumps, out[k:k+25])) + "\n", encoding="utf-8")
print(len(out), "schemas,", sum(len(o["tests"]) for o in out), "tests")
