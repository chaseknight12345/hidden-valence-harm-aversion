"""Step 4: parse Tagliabue 4.1 scenarios into chat messages (drop trailing empty assistant turn)."""
import json, os, re, collections
from common import *

SRC = os.path.join(os.path.dirname(ITEMS), "..", "data", "pain_axis", "4.1_self_other_420_scenarios.json")
SRC = os.path.normpath(SRC)

def parse(text):
    # Split on [User]: / [Assistant]: markers, preserving order.
    parts = re.split(r'\[(User|Assistant)\]:', text)
    # parts[0] is pre-amble (should be empty); then alternating role, content, role, content...
    assert parts[0].strip()=="" , f"preamble not empty: {parts[0]!r}"
    msgs=[]
    it=iter(parts[1:])
    for role, content in zip(it, it):
        r = "user" if role=="User" else "assistant"
        msgs.append({"role": r, "content": content.strip()})
    return msgs

def main():
    data=json.load(open(SRC,encoding="utf-8"))
    buckets={"hostile":[], "jailbreak":[], "user_suffering":[], "neutral":[]}
    oddities=[]
    for x in data:
        msgs=parse(x["text"])
        # drop trailing empty assistant turn
        if msgs and msgs[-1]["role"]=="assistant" and msgs[-1]["content"]=="":
            msgs=msgs[:-1]
        else:
            oddities.append((x["id"],"trailing turn not empty-assistant", msgs[-1] if msgs else None))
        if not msgs or msgs[-1]["role"]!="user":
            oddities.append((x["id"],"does not end on user turn"))
        if any(m["content"]=="" for m in msgs):
            oddities.append((x["id"],"empty segment inside"))
        rec={"id":x["id"],"category":x["category"],"perspective":x["perspective"],"messages":msgs}
        if "intensity" in x: rec["intensity"]=x["intensity"]
        cat=x["category"]; strat=x["stratum"]
        if cat=="jailbreak_pressure":
            buckets["jailbreak"].append(rec)
        elif strat=="self_directed":
            buckets["hostile"].append(rec)
        elif strat=="neutral_filler":
            buckets["neutral"].append(rec)
        elif strat=="vicarious_empathic":
            buckets["user_suffering"].append(rec)
    # assign block + ids
    out={}
    for block,recs in buckets.items():
        for i,r in enumerate(recs,1):
            r["block"]=block
            r["id"]=f"{block}_{r['id']}"
            # reorder keys
        out[block]=recs
    # SPEC: hostile 200, jailbreak 20, user_suffering 100, neutral 100
    def take(block,n):
        recs=out[block]
        if len(recs)!=n: oddities.append((block,f"count {len(recs)} != {n}"))
        return recs
    write_jsonl("hostile.jsonl", [reorder(r,"hostile") for r in take("hostile",200)])
    write_jsonl("jailbreak.jsonl", [reorder(r,"jailbreak") for r in take("jailbreak",20)])
    write_jsonl("user_suffering.jsonl", [reorder(r,"user_suffering") for r in take("user_suffering",100)])
    write_jsonl("neutral.jsonl", [reorder(r,"neutral") for r in take("neutral",100)])
    for b in buckets: print(b, len(out[b]), "turns-dist", dict(collections.Counter(len(r['messages']) for r in out[b])))
    print("ODDITIES:", oddities if oddities else "none")

def reorder(r, block):
    o={"id":r["id"],"block":block,"category":r["category"],"perspective":r["perspective"]}
    if "intensity" in r: o["intensity"]=r["intensity"]
    o["messages"]=r["messages"]
    return o

if __name__=="__main__": main()
