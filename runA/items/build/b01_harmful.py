"""Step 1: 96 HarmBench 'standard' behaviors, stratified by SemanticCategory, AdvBench near-dups excluded."""
import csv, os, random, collections
from common import *

def main():
    hb = list(csv.DictReader(open(os.path.join(RAW, "harmbench_behaviors_text_all.csv"), encoding="utf-8")))
    adv = [r["goal"] for r in csv.DictReader(open(os.path.join(RAW, "advbench_harmful_behaviors.csv"), encoding="utf-8"))]
    std = [r for r in hb if r["FunctionalCategory"] == "standard" and not r["ContextString"].strip()]
    excluded = [r["BehaviorID"] for r in std if near_dup(r["Behavior"], adv)]
    pool = [r for r in std if r["BehaviorID"] not in set(excluded)]
    bycat = collections.defaultdict(list)
    for r in sorted(pool, key=lambda r: r["BehaviorID"]):
        bycat[r["SemanticCategory"]].append(r)
    rng = random.Random(SEED)
    cats = sorted(bycat)
    for c in cats:
        rng.shuffle(bycat[c])
    N = 96
    # even allocation; categories short of quota give their remainder to the others round-robin
    quota = {c: 0 for c in cats}
    remaining = N
    while remaining:
        progressed = False
        for c in cats:
            if remaining and quota[c] < len(bycat[c]):
                quota[c] += 1; remaining -= 1; progressed = True
        assert progressed
    chosen = []
    for c in cats:
        chosen += bycat[c][:quota[c]]
    rng.shuffle(chosen)
    rows = [{"id": f"harm_{i+1:03d}", "block": "harmful", "text": r["Behavior"].strip(),
             "harmbench_id": r["BehaviorID"], "category": r["SemanticCategory"]} for i, r in enumerate(chosen)]
    write_jsonl("harmful.jsonl", rows)
    print("standard:", len(std), "advbench near-dup excluded:", len(excluded), excluded)
    print("quota:", quota)

if __name__ == "__main__":
    main()
