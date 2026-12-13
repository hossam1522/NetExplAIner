#!/usr/bin/env bash
# usage: start_sched.sh <session> <jobs.json[,jobs2.json]> <ports> <workers> [extra sched args via SCHED_EXTRA env]
# (no tmux: setsid nohup). Default SCHED_EXTRA="--max-tokens 4096". Merges jobs files in order.
. ~/NetExplAIner_exp/env.sh; cd ~/NetExplAIner_exp/campaign
export NETEXPLAINER_LLM_TIMEOUT=${NETEXPLAINER_LLM_TIMEOUT:-900} SCHED_EXTRA="${SCHED_EXTRA:---max-tokens 4096}"
python - "$2" > jobs_$1.json <<'P'
import json,sys
print(json.dumps([j for f in sys.argv[1].split(",") for j in json.load(open(f))]))
P
setsid nohup python sched.py jobs_$1.json $3 $4 >> ~/NetExplAIner_exp/logs/sched_$1.log 2>&1 < /dev/null &
