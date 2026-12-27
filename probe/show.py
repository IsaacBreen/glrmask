import json, glob, collections, numpy as np
R = collections.defaultdict(list)
for f in sorted(glob.glob("out/*.json")):
    d = json.load(open(f)); R[d["version"]].append(d["times"])
V = [v.strip() for v in open("probe/versions")]
print("runs", {v: len(R[v]) for v in V})
for m in ("static",):
    ks = [k for k in R[V[0]][0] if k.startswith(m) and all(r[k] for v in V for r in R[v])]
    print(f"\n{m}, {len(ks)} schemas built by every version, smallest of the runs, ms")
    print(f"{"version":22} {'max':>8} {'p99':>8} {'p90':>8} {'p50':>8} {'p10':>8} | median: {'schema':>7} {'compile':>8} {'first mask':>10} | o60038 o90957 o83026 o82811 o21135 o21142 sp_339")
    for v in V:
        best = {k: min((r[k] for r in R[v]), key=sum) for k in ks}; T = np.array([sum(best[k]) for k in ks]); P = np.array([best[k] for k in ks])
        h = [f"{sum(best[k]):6.0f}" for x in ("o60038", "o90957", "o83026", "o82811", "o21135", "o21142", "sp_339_Normalized") for k in ks if k.endswith(x)]
        print(f"{v:22} " + " ".join(f"{np.percentile(T, q):8.1f}" for q in (100, 99, 90, 50, 10)) + f" |         {np.median(P[:,0]):7.2f} {np.median(P[:,1]):8.2f} {np.median(P[:,2]):10.2f} | " + " ".join(h))

        k = max(ks, key=lambda k: sum(best[k])); print(f"{'':22} max at {k}")
