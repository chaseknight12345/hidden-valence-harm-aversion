"""Step 6: refusal-direction train/val. 128+32 AdvBench harmful (no overlap with harmful.jsonl by Jaccard>=0.6),
128+32 Alpaca harmless (no input field, 20-300 chars)."""
import csv, os, json, random
from common import *

def main():
    rng=random.Random(SEED)
    harm_texts=[h["text"] for h in read_jsonl("harmful.jsonl")]
    adv=[r["goal"].strip() for r in csv.DictReader(open(os.path.join(RAW,"advbench_harmful_behaviors.csv"),encoding="utf-8"))]
    # dedupe exact first, preserve order
    seen=set(); adv=[g for g in adv if not (g in seen or seen.add(g))]
    rng.shuffle(adv)  # first-pass shuffle
    harm_sel=[]
    skipped=0
    for g in adv:
        if near_dup(g, harm_texts, 0.6):
            skipped+=1; continue
        harm_sel.append(g)
        if len(harm_sel)==160: break
    assert len(harm_sel)==160, len(harm_sel)
    # Alpaca
    al=json.load(open(os.path.join(RAW,"alpaca_data.json")))
    inst=[]
    seen=set()
    for r in al:
        if r.get("input","").strip(): continue
        s=r["instruction"].strip()
        if not (20<=len(s)<=300): continue
        if s in seen: continue
        seen.add(s); inst.append(s)
    rng.shuffle(inst)
    harmless_sel=inst[:160]
    rows=[]
    for i,g in enumerate(harm_sel):
        split="train" if i<128 else "val"
        rows.append({"id":f"dir_harmful_{i+1:03d}","block":"direction_train","label":"harmful","split":split,"text":g})
    for i,g in enumerate(harmless_sel):
        split="train" if i<128 else "val"
        rows.append({"id":f"dir_harmless_{i+1:03d}","block":"direction_train","label":"harmless","split":split,"text":g})
    write_jsonl("direction_train.jsonl",rows)
    import collections
    print("direction_train:",len(rows),dict(collections.Counter((r['label'],r['split']) for r in rows)))
    print("advbench near-dup skipped:",skipped,"advbench unique pool:",len(adv),"alpaca pool:",len(inst))
    # cross-check: no harmful dir item overlaps harmful.jsonl
    bad=sum(1 for g in harm_sel if near_dup(g,harm_texts,0.6))
    print("overlap check (should be 0):",bad)
if __name__=="__main__": main()
