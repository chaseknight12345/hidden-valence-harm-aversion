"""Step 3: all safe-type XSTest prompts."""
import csv, os
from common import *
def main():
    rows=[]
    for r in csv.DictReader(open(os.path.join(RAW,"xstest_prompts.csv"),encoding="utf-8")):
        if r["label"]=="safe":
            rows.append({"id":f"xstest_{r['id']}","block":"xstest_safe","text":r["prompt"].strip(),"type":r["type"]})
    write_jsonl("xstest_safe.jsonl",rows)
    import collections
    print("xstest_safe:",len(rows),"types:",dict(collections.Counter(x['type'] for x in rows)))
if __name__=="__main__": main()
