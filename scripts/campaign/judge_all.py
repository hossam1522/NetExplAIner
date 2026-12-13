#!/usr/bin/env python3
"""Judge every finished cell (.done) not yet judged. usage: judge_all.py port workers [only_substring ...]
Reads  ~/NetExplAIner_exp/results/campaign/<group>/<cell>/results.jsonl
Writes ~/NetExplAIner_exp/results/judged/<group>/<cell>/results.jsonl (+ .done); resumable."""
import glob, os, subprocess, sys, threading, time, datetime
port, W = sys.argv[1], int(sys.argv[2]); only = sys.argv[3:]
home = os.path.expanduser("~/NetExplAIner_exp")
src = home + "/results/campaign"; dst = home + "/results/judged"
lock = threading.Lock(); claimed = set()
def log(*a): print(datetime.datetime.now().isoformat(timespec="seconds"), *a, flush=True)
def todo():
    out = []
    for d in sorted(glob.glob(src + "/*/*/.done")):
        cell = os.path.dirname(d); rel = os.path.relpath(cell, src)
        if only and not any(o in rel for o in only): continue
        if os.path.exists(f"{dst}/{rel}/.done") or rel in claimed: continue
        out.append(rel)
    return out
def worker():
    while True:
        with lock:
            t = todo()
            if not t: return
            rel = t[0]; claimed.add(rel)
        o = f"{dst}/{rel}"; os.makedirs(o, exist_ok=True)
        log("JUDGE", rel)
        for attempt in range(5):
            r = subprocess.run(["python", "-m", "netexplainer", "--log-file", f"{o}/rejudge.log", "rejudge", f"{src}/{rel}/results.jsonl",
                                "-o", f"{o}/results.jsonl", "--judge-backend", "ollama", "--judge-model", "gemma3:27b",
                                "--judge-base-url", f"http://127.0.0.1:{port}", "--judge-num-ctx", "8192"],
                               cwd=home + "/NetExplAIner", stdout=open(o + "/rejudge.out", "a"), stderr=subprocess.STDOUT)
            if r.returncode == 0: open(o + "/.done", "w").close(); break
            time.sleep(30)
        log("END", rel, "ok" if os.path.exists(o + "/.done") else "FAILED")
ts = [threading.Thread(target=worker) for _ in range(W)]
for t in ts: t.start(); time.sleep(30)
for t in ts: t.join()
log("ALL JUDGED")
