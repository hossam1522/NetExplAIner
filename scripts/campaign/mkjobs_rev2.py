#!/usr/bin/env python3
"""Revision-round-2 jobs -> jobs_rev2_{qwen,small,reason}.json  (format of sched.py; "prio"/"gate" are rev2 extras).
react/reasoning cells run on two halves of s160 (subsets/s160a, s160b; out react_s160a/b ...) = 2 concurrent streams per instance;
concatenate the two results.jsonl per cell for analysis."""
import json, os
H = os.path.expanduser("~/NetExplAIner_exp"); R = H + "/results/campaign/"
LIB = H + "/ollama_models/manifests/registry.ollama.ai/library/"
GATE = {"phi4-q4": LIB + "phi4/14b", "cogito-8b": LIB + "cogito/8b",
        "deepseek-r1-14b": LIB + "deepseek-r1/14b", "deepseek-r1-32b": LIB + "deepseek-r1/32b"}
def job(model, strat, tools, qset, group, sub=None, extra="", prio=False):
    mt = 12000 if model.startswith("deepseek-r1") else 4096
    e = f"--max-tokens {mt} " + (f"--data-dir {H}/subsets/{sub} " if sub else "") + extra
    j = {"model": model, "strategy": strat, "tools": tools, "qset": qset, "out": R + group, "extra": e.strip()}
    if model in GATE: j["gate"] = GATE[model]
    if prio: j["prio"] = True
    return j
def halves(model, strat, tools, qset, group, prio=True, **kw):
    return [job(model, strat, tools, qset, group + h, "s160" + h, prio=prio, **kw) for h in "ab"]
T0 = "--temperature 0 --seed 42"
qwen = (halves("qwen2.5-32b", "react", "callable", "core", "react_s160") +
        [job("qwen2.5-32b", "decomp", "declared", "core", "main_s160", "s160")] +
        [job("qwen2.5-32b", s, "none", "core", "temp0_s160", "s160", T0) for s in ("direct", "decomp")])
reason = (halves("deepseek-r1-14b", "direct", "none", "core", "reason_s160") +
          halves("deepseek-r1-32b", "direct", "none", "core", "reason_s160") +
          halves("deepseek-r1-32b", "decomp", "none", "core", "reason_s160", prio=False) +
          halves("deepseek-r1-14b", "decomp", "none", "core", "reason_s160", prio=False))
small = []
for m in ("mistral-7b", "phi4-q4", "cogito-8b", "llama2-7b"):
    small += halves(m, "react", "callable", "core", "react_s160")
small += [job("phi4-q4", "decomp", t, "core", "main") for t in ("declared", "callable")]
small += [job("mistral-7b", "decomp", "declared", "core", "main")]
for m in ("cogito-8b", "mistral-7b"):
    small += [job(m, s, "none", "extended", "ext_s160", "s160") for s in ("direct", "cot", "decomp")]
small += [job("llama2-7b", "cot", "none", "core", "main"), job("llama2-7b", "decomp", "callable", "core", "main")]
for m in ("mistral-7b", "llama2-7b"):
    small += [job(m, s, "none", "core", "temp0_s160", "s160", T0) for s in ("direct", "decomp")]
for n, js in (("qwen", qwen), ("small", small), ("reason", reason)):
    json.dump(js, open(f"jobs_rev2_{n}.json", "w"), indent=1)
    print(n, len(js))
