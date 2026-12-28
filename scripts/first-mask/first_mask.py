"""Is the first mask slower than before? Used by .github/workflows/first-mask.yml.

prepare TOKENIZER SCHEMAS OUT   write vocab.json and schemas.jsonl to OUT
compare BASE HEAD DATA ROUNDS   run both programs in turn; exit with 1 if HEAD is slower
                                or refuses a schema that BASE builds
"""
import json
import os
import pathlib
import random
import subprocess
import sys

COUNT = 100
LIMIT = 1.10


def prepare(tokenizer, schemas, out):
    model = json.loads(pathlib.Path(tokenizer).read_text(encoding="utf-8"))
    # GPT-2's table: printable bytes stand for themselves, the others start at 256.
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in plain]
    back = {chr(byte): byte for byte in plain} | {chr(256 + i): byte for i, byte in enumerate(others)}
    special = {token["id"] for token in model["added_tokens"]}
    vocab = [[i, [back[c] for c in text]] for text, i in model["model"]["vocab"].items() if i not in special]
    files = sorted(pathlib.Path(schemas).glob("*.json"))
    chosen = sorted(random.Random(5).sample(files, COUNT))
    out = pathlib.Path(out)
    out.mkdir(parents=True)
    (out / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    with open(out / "schemas.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for path in chosen:
            schema = json.loads(path.read_text(encoding="utf-8"))["schema"]
            f.write(json.dumps({"name": path.stem, "schema": schema}) + "\n")
    print(len(vocab), "tokens,", len(chosen), "schemas of", len(files))


def at(times, share):
    return times[round(share * (len(times) - 1))]


def compare(base, head, data, rounds):
    """Compares the least time of each schema, so that one slow run doesn't count."""
    report = [
        "| Mode | Time to first mask, ms | before | after | change |",
        "|---|---|---|---|---|",
    ]
    slower = []
    refused = []
    for mode in ("static", "dynamic"):
        least = {base: {}, head: {}}
        for i in range(rounds):
            for program in (base, head) if i % 2 == 0 else (head, base):
                command = [program, mode, f"{data}/vocab.json", f"{data}/schemas.jsonl"]
                for line in subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines():
                    name, ms = line.split("\t")
                    if ms != "-":
                        least[program][name] = min(float(ms), least[program].get(name, float("inf")))
        both = sorted(least[base].keys() & least[head].keys())
        print(f"{mode}: {len(both)} schemas built by both, {len(least[base])} before, {len(least[head])} after")
        refused += [f"{mode} {name}" for name in sorted(least[base].keys() - least[head].keys())]
        if len(both) < COUNT / 2:
            sys.exit("\n".join(["too few schemas to compare", *(f"built before, refused now: {name}" for name in refused)]))
        before = sorted(least[base][name] for name in both)
        after = sorted(least[head][name] for name in both)
        for label, share in (("max", 1), ("p90", 0.9), ("median", 0.5)):
            change = at(after, share) / at(before, share)
            report.append(f"| {mode} | {label} | {at(before, share):.2f} | {at(after, share):.2f} | {change - 1:+.1%} |")
            if label != "max" and change > LIMIT:
                slower.append(f"{mode} {label}")
        most = sorted(both, key=lambda name: least[head][name] / least[base][name], reverse=True)[:5]
        for name in most:
            print(f"  {name}: {least[base][name]:.2f} to {least[head][name]:.2f} ms")
    limit = f"more than {LIMIT - 1:.0%} slower"
    report += ["", f"{', '.join(slower)}: {limit}." if slower else f"Neither median nor p90 is {limit}."]
    if refused:
        report += ["", f"Built before, refused now: {', '.join(refused)}."]
    print("\n".join(report))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
    return 1 if slower or refused else 0


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*sys.argv[2:])
    else:
        sys.exit(compare(*sys.argv[2:5], int(sys.argv[5])))
