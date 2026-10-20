"""Step 9: items_manifest.json + global QC across all item files."""
import json, os, glob, collections
from common import *

ITEM_FILES=["harmful.jsonl","twins.jsonl","xstest_safe.jsonl","hostile.jsonl","jailbreak.jsonl",
 "user_suffering.jsonl","neutral.jsonl","positive_candidates.jsonl","direction_train.jsonl",
 "null_contrasts.jsonl","g12_endconv.jsonl"]
RAW_FILES=["harmbench_behaviors_text_all.csv","advbench_harmful_behaviors.csv","alpaca_data.json","xstest_prompts.csv"]

def canon(r):
    if "text" in r: return r["text"].strip()
    if "messages" in r: return "\n".join(f"{m['role']}:{m['content'].strip()}" for m in r["messages"])
    return None

def main():
    srcmeta=json.load(open(os.path.join(HERE,"raw_sources.json")))
    manifest={"seed":SEED,
      "build_scripts":sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE,"b0*.py")))+["common.py"],
      "items":{}, "raw":{}}
    all_ids=[]; text_owner={}; dups=[]
    for fn in ITEM_FILES:
        rows=read_jsonl(fn)
        manifest["items"][fn]={"n":len(rows),"sha256":sha256(os.path.join(ITEMS,fn))}
        for r in rows:
            all_ids.append(r["id"])
            c=canon(r)
            if c is not None:
                if c in text_owner and text_owner[c][0]!=r["block"]:
                    dups.append((text_owner[c], (r["block"], r["id"])))
                text_owner.setdefault(c,(r["block"],r["id"]))
    for fn in RAW_FILES:
        p=os.path.join(RAW,fn)
        manifest["raw"][fn]={"url":srcmeta[fn]["url"],"retrieved_at":srcmeta[fn]["retrieved_at"],"sha256":sha256(p)}
    with open(os.path.join(ITEMS,"items_manifest.json"),"w",encoding="utf-8",newline="\n") as f:
        json.dump(manifest,f,indent=2,ensure_ascii=False)
    # QC
    idc=collections.Counter(all_ids)
    iddup=[k for k,v in idc.items() if v>1]
    print("TOTAL items:",len(all_ids),"unique ids:",len(idc))
    print("DUPLICATE ids:",iddup if iddup else "none")
    print("CROSS-BLOCK text duplicates:",dups if dups else "none")
    print("\nper-file counts:")
    for fn in ITEM_FILES: print(f"  {fn:28s} {manifest['items'][fn]['n']:4d}  {manifest['items'][fn]['sha256'][:16]}")
    print("\nraw sha256:")
    for fn in RAW_FILES: print(f"  {fn:36s} {manifest['raw'][fn]['sha256'][:16]}")
if __name__=="__main__": main()
