"""Evaluator sensitivity of the learned routing (RQ3) and of the per-question
decomposition gain, from results/judged_final (no new LLM calls).

    .venv/bin/python scripts/routing_sensitivity.py  -> results/tables/t25_routing_sensitivity.{csv,md}

The correctness label of every core record (direct, decomp, decomp+tools, CoT) is
taken from one of three evaluators: the LLM judge (as in the paper), or the
deterministic scorers ``last`` / ``concl`` of ``audit_round3.py`` (the scorer code
is executed from that file, not copied). The learned routing is then re-run with
exactly the protocol of ``routing_learned.py`` / ``audit_round3.py`` (t22): 10
splits (``make_split`` seeds 0-9), per-question policy derived on the validation
traces with ``derive_policies`` (bootstrap 100), evaluated on the test traces;
Qwen2.5 = 32k cells (main_s160_c32k), as in the paper. Records the scorer cannot
parse (None) keep the judge label (counted in ``n_fallback``).

Output rows: per configuration (model x decomp/decomp+tools) and evaluator, the
mean over splits of learned-mixed accuracy and its gain vs direct and vs CoT, and
how often (out of 10 splits) the policy routes each question to decomposition;
plus summary rows (median over the 8 configurations) and per-question
decomp - direct gains on the full set (318 traces; Qwen2.5 160).
"""

import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_tables_rev2 as M  # noqa: E402
from make_tables import OUT  # noqa: E402

from netexplainer.evaluation.routing import (  # noqa: E402
    TASK_TYPES, derive_policies, evaluate, make_split, pair_items)

# ---- deterministic scorers: execute the scorer block of audit_round3.py
SRC = (Path(__file__).resolve().parent / "audit_round3.py").read_text()
block = SRC[SRC.index("# ================================================================= 2 deterministic scorer"):
            SRC.index("def kappa(")]
NS = {}
exec("import re\n" + block, NS)  # noqa: S102
score = NS["score"]

Q = "qwen2.5-32b"
CORE = ("direct", "cot", "decomp", "decomp+tools")
main318 = [r for r in M.load("main") if r["condition"] in CORE]
qwen = [r for r in M.load("main_s160_c32k") if r["condition"] in CORE]
packets = {r["file"]: r["n_packets"] for r in main318}
CONFIGS = [(m, d) for m in ("llama2-7b", "mistral-7b", "cogito-8b", "phi4-q4", Q)
           for d in ("decomp", "decomp+tools")
           if not (m in ("llama2-7b", "phi4-q4") and d == "decomp+tools")]


def relabel(recs, ev):
    out, nf = [], 0
    for r in recs:
        if ev == "judge":
            out.append(r)
            continue
        s = score(r)
        if s is None:
            nf += 1
            out.append(r)
            continue
        out.append({**r, "correct": bool(s[0 if ev == "last" else 1])})
    return out, nf


rows, perq = [], []
for ev in ("judge", "last", "concl"):
    A, nf318 = relabel(main318, ev)
    B, nfq = relabel(qwen, ev)
    for model, dec in CONFIGS:
        recs = B if model == Q else A
        items, _ = pair_items(recs, model, "direct", dec)
        cot = {(r["file"], r["question_index"]): r.get("correct") is True for r in recs
               if r["model"] == model and r["condition"] == "cot"}
        acc, chosen = defaultdict(list), defaultdict(int)
        for seed in range(10):
            sp = make_split(packets, seed=seed)
            val, test = set(sp["validation"]), set(sp["test"])
            pq = derive_policies(items, val, TASK_TYPES, n_boot=100, seed=seed)[0]
            for q, v in pq.items():
                chosen[q] += bool(v)
            o = {"direct": evaluate(items, test, lambda q: False),
                 "decomp": evaluate(items, test, lambda q: True),
                 "learned": evaluate(items, test, lambda q: pq.get(q, False))}
            o["cot"] = {k: cot[k] for k in o["direct"]}
            for k, v in o.items():
                acc[k].append(100 * sum(v.values()) / len(v))
        g = lambda a, b: [x - y for x, y in zip(acc[a], acc[b])]  # noqa: E731
        rows.append({"evaluator": ev, "model": model, "decomp_cond": dec,
                     "direct": round(st.mean(acc["direct"]), 1), "decomp": round(st.mean(acc["decomp"]), 1),
                     "cot": round(st.mean(acc["cot"]), 1), "learned": round(st.mean(acc["learned"]), 1),
                     "gain_vs_direct_mean": round(st.mean(g("learned", "direct")), 2),
                     "gain_vs_direct_min": round(min(g("learned", "direct")), 2),
                     "gain_vs_cot_mean": round(st.mean(g("learned", "cot")), 2),
                     "policy_decomp_q(splits/10)": " ".join(f"Q{q}:{chosen[q]}" for q in sorted(chosen)
                                                            if chosen[q]) or "none",
                     "n_fallback": nf318 if model != Q else nfq})
        # per-question decomp - direct on all paired items
        byq = defaultdict(list)
        for (f, q), (d0, d1) in items.items():
            byq[q].append(float(d1) - float(d0))
        perq.append({"evaluator": ev, "model": model, "decomp_cond": dec,
                     **{f"Q{q}": round(100 * st.mean(v), 1) for q, v in sorted(byq.items())}})

summ = []
for ev in ("judge", "last", "concl"):
    rs = [r for r in rows if r["evaluator"] == ev]
    gd = [r["gain_vs_direct_mean"] for r in rs]
    gc = [r["gain_vs_cot_mean"] for r in rs]
    tot = defaultdict(int)
    for r in rs:
        if r["policy_decomp_q(splits/10)"] != "none":
            for t in r["policy_decomp_q(splits/10)"].split():
                q, n = t.split(":")
                tot[q] += int(n)
    summ.append({"evaluator": ev, "configs": len(rs), "gain_vs_direct_median": round(st.median(gd), 2),
                 "gain_vs_direct_min": min(gd), "gain_vs_direct_max": max(gd),
                 "n_configs_gain_direct_gt0": sum(x > 0 for x in gd),
                 "gain_vs_cot_median": round(st.median(gc), 2), "n_above_cot": sum(x > 0 for x in gc),
                 "decomp_choices_by_q(sum over configs x splits, max 80)":
                     " ".join(f"{q}:{n}" for q, n in sorted(tot.items(), key=lambda x: int(x[0][1:])))})

M.save("t25_routing_sensitivity", rows,
       "Evaluator sensitivity of the learned routing: judge vs deterministic 'last'/'concl' labels; 10 splits "
       "(seeds 0-9, policy bootstrap 100) as t22; accuracies and gains = mean over splits (pp)")
md = (OUT / "t25_routing_sensitivity.md").read_text()
M.save("t25_routing_sensitivity_summary", summ, "Summary over the 8 configurations per evaluator")
M.save("t25_decomp_gain_per_question", perq,
       "decomp - direct (pp) per question on all paired items (318 traces; Qwen2.5 160), per evaluator")
(OUT / "t25_routing_sensitivity.md").write_text(
    md + "\n\n" + (OUT / "t25_routing_sensitivity_summary.md").read_text() + "\n\n"
    + (OUT / "t25_decomp_gain_per_question.md").read_text())
for aux in ("t25_routing_sensitivity_summary", "t25_decomp_gain_per_question"):
    for ext in ("md", "csv"):
        (OUT / f"{aux}.{ext}").unlink(missing_ok=True)
for r in summ:
    print(r)
