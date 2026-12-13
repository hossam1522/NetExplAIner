import json,sys,glob,os
for d in sorted(x for a in sys.argv[1:] for x in glob.glob(a+"/*/")):
    p=d+"results.jsonl"
    if not os.path.exists(p): continue
    r=[json.loads(l) for l in open(p)]
    if not r: continue
    n=len(r); g=lambda k: sum(x.get(k) or 0 for x in r)/n
    pr=sum(1 for x in r if x.get("verdict")=="PROBLEM")
    print(f"{os.path.basename(os.path.dirname(d[:-1]))[:8]+"/"+os.path.basename(d[:-1]):60s} n={n:5d} lat={g('latency_s'):6.1f}s calls={g('llm_calls'):4.1f} tout={g('tokens_out'):6.0f} tin={g('tokens_in'):6.0f} att={g('attempts'):.2f} done={os.path.exists(d+'.done')}")
