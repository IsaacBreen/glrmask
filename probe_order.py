"""Github_trivial---o44119 alone, twice, and after each other schema: when does it take 60 ms?"""
import json, subprocess
J = {json.loads(l)["name"]: l for l in open("left.jsonl")}
t = next(n for n in J if n.endswith("o44119"))
for c in ("a00", "m0"):
    for what, names in [("alone", [t]), ("twice", [t, t])] + [("after " + n.split("---")[1], [n, t]) for n in J if n != t]:
        open("order.jsonl", "w").write("".join(J[n] for n in names))
        runs = []
        for _ in range(3):
            out = subprocess.run([f"builds/{c}/first-mask", "static", "data/vocab.json", "order.jsonl"], stdout=subprocess.PIPE, text=True, check=True).stdout
            runs.append(float(out.splitlines()[-1].split("\t")[1]))
        print("order", c, what, *(f"{x:.1f}" for x in runs))
