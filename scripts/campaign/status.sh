#!/usr/bin/env bash
# one-shot status of the NetExplAIner campaign
NXP=$HOME/NetExplAIner_exp
echo "== $(date '+%F %H:%M') | disk free $(df -h ~ | awk 'NR==2{print $4}')"
echo "sched: $(pgrep -u $USER -fa 'python sched.py' | awk '{print $1":"$4"/"$5}' | tr '\n' ' ')| cells running: $(pgrep -u $USER -f 'python -m netexplainer' | wc -l)"
echo "ollama own: $(pgrep -u $USER -fa 'ollama serve' | wc -l) serve; ports: $(ss -ltn | grep -oE '127.0.0.1:215[0-9]{2}' | cut -d: -f2 | sort | tr '\n' ' ')"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{printf "GPU%s %.0f/%.0fGB %s%%  ",$1,$2/1024,$3/1024,$4} END{print ""}'
for f in $NXP/logs/sched_*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'START|END' $f | tail -1 | cut -c1-140)"; done
python3 - <<'P'
import glob,os,time
now=time.time(); rows=[]; ndone=0
for d in sorted(glob.glob(os.path.expanduser("~/NetExplAIner_exp/results/campaign/*/*/"))):
    p=d+"results.jsonl"
    if os.path.exists(d+".done"): ndone+=1; continue
    if not os.path.exists(p): rows.append((d,0,None)); continue
    n=sum(1 for _ in open(p)); age=(now-os.path.getmtime(p))/60
    rows.append((d,n,age))
print(f"cells done: {ndone}; not done: {len(rows)}")
for d,n,age in rows:
    name="/".join(d.rstrip("/").split("/")[-2:])
    st="no-file" if age is None else ("STALLED %.0fmin"%age if age>20 else "%.0fmin ago"%age)
    print(f"  {name:62s} {n:5d} {st}")
P
