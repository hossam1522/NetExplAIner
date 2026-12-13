#!/usr/bin/env python3
"""Job scheduler over own ollama instances (resumable: a cell is done when OUT/<cell>/.done exists).

usage: sched.py jobs.json port[,port...] workers_per_instance
Each instance serves ONE model at a time (OLLAMA_MAX_LOADED_MODELS=1); up to `workers`
cells of that model run concurrently on it. When no pending cell of the model is left the
instance moves to the model of the first pending job (priority = order in jobs.json).
jobs.json: [{"model":..,"strategy":..,"tools":..,"qset":..,"out":..,"extra":..}, ...]
"""
import json, os, subprocess, sys, threading, time, datetime

jobs = json.load(open(sys.argv[1]))
ports = sys.argv[2].split(",")
W = int(sys.argv[3])
ROOT = os.path.expanduser("~/NetExplAIner_exp/NetExplAIner")
lock = threading.Lock()
claimed, failed = set(), set()

def cell(j):
    return f"{j['model'].replace(':','-').replace('/','-')}__{j['strategy']}__{j['tools']}__{j['qset']}"
def jid(j): return j["out"] + "/" + cell(j)
def done(j): return os.path.exists(jid(j) + "/.done")
def log(*a):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *a, flush=True)

def ready(j):
    g = j.get("gate")  # optional: path that must exist (model manifest) before the job can start
    return not g or os.path.exists(os.path.expanduser(g))

def pending(model=None):
    return [j for j in jobs if not done(j) and jid(j) not in claimed and jid(j) not in failed and ready(j)
            and (model is None or j["model"] == model)]

def run(j, port):
    env = dict(os.environ, MODELS=j["model"], STRATEGIES=j["strategy"], TOOLS=j["tools"], QSETS=j["qset"],
               OUT=j["out"], EXTRA=(j.get("extra", "") + " " + os.environ.get("SCHED_EXTRA", "")).strip(), GEN_URL=f"http://127.0.0.1:{port}", JUDGE_URL="",
               RUN="python -m netexplainer", RETRIES="5")
    log("START", jid(j), "port", port)
    r = subprocess.run(["bash", "scripts/run_campaign.sh"], cwd=ROOT, env=env,
                       stdout=open(j["out"] + "/sched_cells.log", "a"), stderr=subprocess.STDOUT)
    ok = done(j)
    log("END", jid(j), "ok" if ok else "FAILED")
    if not ok:
        with lock: failed.add(jid(j))

def worker(model, port):
    while True:
        with lock:
            p = pending(model)
            if not p: return
            j = p[0]
            allp = pending()
            if allp and allp[0]["model"] != model and allp[0].get("prio"):
                return  # a higher-priority job of another model is ready: let the instance switch
            claimed.add(jid(j))
        os.makedirs(j["out"], exist_ok=True)
        run(j, port)

def instance(port):
    while True:
        with lock:
            p = pending()
            if not p:
                if any(not done(j) and jid(j) not in claimed and jid(j) not in failed for j in jobs):
                    lock.release(); time.sleep(60); lock.acquire(); continue  # gated jobs not ready yet
                return
            model = p[0]["model"]
        log("instance", port, "serves", model)
        ts = [threading.Thread(target=worker, args=(model, port)) for _ in range(W)]
        for t in ts: t.start(); time.sleep(20)
        for t in ts: t.join()

ts = [threading.Thread(target=instance, args=(p,)) for p in ports]
for t in ts: t.start(); time.sleep(5)
for t in ts: t.join()
log("ALL DONE; failed:", sorted(failed))
