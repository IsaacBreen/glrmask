import json, collections
R = collections.defaultdict(list)
for l in open("purge.jsonl"): j = json.loads(l); R[j["scene"], j["mode"], j["variant"]].append(j)
for k in sorted(R):
    v = R[k]; w = max(v, key=lambda j: j["top"][0][0])
    print(*k, "| step us max", w["top"][0], "| each run's max", [j["top"][0][0] for j in v], "over 300:", [j["over300"] for j in v], "| p99.99", [j["p99.99"] for j in v], "p99.9", [j["p99.9"] for j in v], "p99", [j["p99"] for j in v], "p50", [j["p50"] for j in v], "| build sum ms", [j["build_sum_ms"] for j in v], "p50", [j["build_p50_ms"] for j in v], "max", [j["build_max_ms"] for j in v], "| giving back: sum", [j["give_sum_ms"] for j in v], "max", [j["give_max_ms"] for j in v], "| MB [in use + lazily free, lazily free]", {m: [j["memory"][m] for j in v] for m in v[0]["memory"]})
