"""random_schemas.py SEED COUNT: small schemas whose definitions extend each other, main against new, and new against jsonschema."""
import json, pathlib, random, struct, subprocess, sys
from collections import Counter
import jsonschema
seed, count = map(int, sys.argv[1:]); rnd = random.Random(seed)
open("vocab.bin", "wb").write(b"".join(struct.pack("<I", 1) + bytes([b]) for b in range(256)))
def leaf(kind):
    if kind == "object":
        names = rnd.sample("abc", rnd.randint(1, 2)); s = {"type": "object", "properties": {n: rnd.choice([{"type": "null"}, {"type": "integer"}, {"type": ["integer", "null"]}, {"type": "string", "maxLength": 1}, {}]) for n in sorted(names)}}
        if rnd.random() < .3: s["required"] = names[:1]
        if rnd.random() < .15: s["additionalProperties"] = rnd.choice([False, {"type": "integer"}])
        if rnd.random() < .1: s["patternProperties"] = {"^z": {"type": "null"}}
        if rnd.random() < .1: del s["type"]
        return s
    if kind == "string": return rnd.choice([{"type": "string"}, {"type": "string", "maxLength": rnd.randint(0, 3)}, {"minLength": rnd.randint(0, 2)}, {"type": "string", "pattern": rnd.choice(["^a", "b$", "^[ab]*$"])}, {"enum": ["a", "ab", None]}, {"type": ["string", "null"]}])
    if kind == "number": return rnd.choice([{"type": "integer"}, {"type": "number"}, {"type": "integer", "minimum": rnd.randint(0, 5)}, {"maximum": rnd.randint(3, 20)}, {"type": ["integer", "null"]}, {"const": 4}])
    return rnd.choice([{"type": "array"}, {"type": "array", "items": {"type": "integer"}}, {"type": "array", "minItems": 1}, {"type": "array", "maxItems": 2}, {"items": {"type": ["integer", "null"]}}, {"type": ["array", "null"]}])
def schema():
    kind = rnd.choice(["object", "object", "string", "number", "array"]); n = rnd.randint(2, 5); defs = {}
    for i in range(n + 1):
        ref = lambda: {"$ref": f"#/$defs/d{rnd.randint(i + 1, n)}"}
        part = lambda: ref() if rnd.random() < .7 else rnd.choice([leaf(kind), {"allOf": [ref(), rnd.choice([ref(), leaf(kind)])]}, {"anyOf": [ref(), leaf(kind)]}])
        if i == n: defs[f"d{i}"] = leaf(kind); continue
        s = {"allOf": [part() for _ in range(rnd.randint(1, 3))]}
        if rnd.random() < .4: s["allOf"].append(json.loads(json.dumps(rnd.choice(s["allOf"]))))
        if rnd.random() < .2: s = {**leaf(kind), **s}
        if rnd.random() < .15: s = {**leaf(kind), **ref()}
        if kind == "object" and rnd.random() < .15: s = {"allOf": [s, {"type": "object", "properties": {"d": ref()}}]}
        defs[f"d{i}"] = s
    return kind, {"$defs": defs, "$ref": "#/$defs/d0"}
def value(kind):
    if rnd.random() < .08: kind = rnd.choice(["object", "string", "number", "array"])
    if rnd.random() < .06: return None
    if kind == "object": return {k: rnd.choice([None, 1, 2, "a", "ab"]) if k != "d" else value("object") for k in sorted(rnd.sample(["a", "b", "c", "d", "y", "z"], rnd.choice([0, 1, 1, 2, 2, 3])))}
    if kind == "string": return "".join(rnd.choice("abc") for _ in range(rnd.randint(0, 4)))
    if kind == "number": return rnd.choice([0, 1, 3, 4, 5, 6, 12, 21, -1, 1.5])
    return [rnd.choice([None, 1, 2, "a"]) for _ in range(rnd.randint(0, 3))]
jobs = []
for i in range(count):
    kind, s = schema(); check = jsonschema.Draft202012Validator(s); values = [value(kind) for _ in range(24)]
    jobs.append({"name": str(i), "kind": "json", "source": json.dumps(s), "tests": [{"valid": check.is_valid(v), "tokens": list(json.dumps(v).encode())} for v in values]})
pathlib.Path("random.jsonl").write_text("\n".join(map(json.dumps, jobs)) + "\n")
for mode in ("dynamic", "static"):
    got = {}
    for side in ("main", "new"):
        subprocess.run([f"./{side}/compare", mode, "vocab.bin", "random.jsonl", f"{mode}-{side}.out"], check=True, timeout=2400)
        got[side] = [json.loads(l) for l in open(f"{mode}-{side}.out")]
    tally = Counter(); shown = Counter()
    for j, a, b in zip(jobs, got["main"], got["new"]):
        what = ("builds" if "tests" in a else "error") + " to " + ("builds" if "tests" in b else "error"); tally[what] += 1
        def show(why, *more):
            tally[why] += 1; shown[why] += 1
            if shown[why] <= 6: print(mode, why, j["source"], *more)
        if "tests" in a and "tests" not in b: show("NO LONGER BUILDS", b["error"])
        if "error" in a and "error" in b and a["error"] != b["error"]: tally["another error text"] += 1
        if "tests" not in b: continue
        plain = lambda t: (t["taken"], t["end"], t["sums"])
        if "tests" in a:
            tally["masks"] += sum(len(t["sums"]) for t in a["tests"])
            if list(map(plain, a["tests"])) != list(map(plain, b["tests"])): show("MASKS DIFFER", next(bytes(t["tokens"]).decode() for t, x, y in zip(j["tests"], a["tests"], b["tests"]) if plain(x) != plain(y)))
        for side, r in (("main", a), ("new", b)):
            for t, x in zip(j["tests"], r.get("tests", [])):
                took = x["end"] and x["taken"] == len(t["tokens"]); where = f"{side}, {'only new builds' if 'error' in a else 'both build'}"
                tally[f"values {where}"] += 1
                if took != t["valid"]: show(f"{'accepts invalid' if took else 'refuses valid'} ({where})", bytes(t["tokens"]).decode())
    print(mode, json.dumps(tally, indent=1))
