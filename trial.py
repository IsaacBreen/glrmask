"""The real program, but one side gets schemas that GLRMask refuses, or panics."""
import os, pathlib, subprocess, sys
real = os.path.abspath("first-mask-after/first-mask"); os.chmod(real, 0o755)
def program(name, body):
    pathlib.Path(name).write_text(f"#!/usr/bin/env python3\nimport json, subprocess, sys\nmode, vocab, schemas = sys.argv[1:]\n{body}\nsys.exit(subprocess.run([{real!r}, mode, vocab, schemas]).returncode)\n"); os.chmod(name, 0o755); return "./" + name
def refusing(name, count, modes):
    return program(name, f"""if mode in {modes!r}:
    jobs = [json.loads(l) for l in open(schemas)]
    for job in [j for j in jobs if j["name"].startswith("Github")][:{count}]: job["schema"] = {{"$ref": "#/missing"}}
    schemas = {name + '.jsonl'!r}
    open(schemas, "w").write("".join(json.dumps(j) + "\\n" for j in jobs))""")
plain = program("plain", ""); one = refusing("one", 1, ["dynamic"]); many = refusing("many", 60, ["static", "dynamic"]); panics = program("panics", "vocab = 'missing.json'")
bad = 0
for what, a, b, want in (("same", plain, plain, 0), ("after refuses one, dynamic only", plain, one, 1), ("before refuses one", one, plain, 0), ("after refuses many", plain, many, 1), ("after panics", plain, panics, 1)):
    r = subprocess.run([sys.executable, "scripts/first-mask/first_mask.py", "compare", a, b, "data", "3"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok = r.returncode == want; bad += not ok
    print(f"##### {what}: exit {r.returncode}, wanted {want}: {'OK' if ok else 'WRONG'}"); print(r.stdout[-1500:])
sys.exit(bad)
