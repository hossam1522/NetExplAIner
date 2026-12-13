"""Learned mixed strategy (per-question policy) on held-out test traces, compared
on the SAME test items with direct, decomposition, CoT and the original rule.

    .venv/bin/python scripts/routing_learned.py  -> results/tables/t4_routing_learned.{md,csv}

Same protocol and splits as the routing block of ``make_tables.py``: 10 splits
(``make_split`` seeds 0-9, policy bootstrap 100) for mean±sd, and the saved
split (seed 0, policy bootstrap 1000, as in ``t4_routing_test``) for the exact
McNemar p-values (unadjusted). CoT is restricted to the test items of each split.
"""

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from netexplainer.evaluation.analysis import markdown_table  # noqa: E402
from netexplainer.evaluation.metrics import mcnemar_exact  # noqa: E402
from netexplainer.evaluation.records import read_jsonl  # noqa: E402
from netexplainer.evaluation.routing import (  # noqa: E402
    TASK_TYPES, derive_policies, evaluate, load_split, make_split, pair_items)

R = Path("/home/hossam/Projects/NetExplAIner/results")
OUT = R / "tables"
S160 = set((R / "campaign/subsets/s160_names.txt").read_text().split())


def load(group):
    return [r for p in sorted((R / "judged_final" / group).glob("*/results.jsonl"))
            for r in read_jsonl(p)]


def cond(recs, model, c, field="correct"):
    return {(r["file"], r["question_index"]): (r.get("correct") is True if field == "correct"
                                               else r.get(field) or 0)
            for r in recs if r["model"] == model and r["condition"] == c}


def mcnemar(a, b):
    return mcnemar_exact(sum(1 for i in a if a[i] and not b[i]),
                         sum(1 for i in a if b[i] and not a[i]))


def main():
    main318, qwen = load("main"), load("main_s160")
    s160 = [r for r in main318 if r["file"] in S160] + qwen
    packets = {r["file"]: r["n_packets"] for r in main318}
    split0 = load_split(OUT / "split_30_70.json", packets)
    fmt = lambda v: f"{st.mean(v):.1f}±{st.pstdev(v):.1f}"  # noqa: E731
    rows = []
    for model in ("cogito-8b", "mistral-7b", "phi4-q4", "llama2-7b", "qwen2.5-32b"):
        for dec in ("decomp", "decomp+tools"):
            recs = s160 if model == "qwen2.5-32b" else main318
            items, _ = pair_items(recs, model, "direct", dec)
            if not items:
                continue
            cot = cond(recs, model, "cot")
            calls = {c: cond(recs, model, c, "llm_calls") for c in ("direct", dec)}
            acc, ncalls = {}, []
            for seed in range(10):
                test = set(make_split(packets, seed=seed)["test"])
                val = set(make_split(packets, seed=seed)["validation"])
                pq = derive_policies(items, val, TASK_TYPES, n_boot=100, seed=seed)[0]
                loqo = {q: derive_policies(items, val, TASK_TYPES, exclude=q, n_boot=100,
                                           seed=seed)[1].get(TASK_TYPES[q])
                        for q in {q for _, q in items}}
                o = {"direct": evaluate(items, test, lambda q: False),
                     "decomp": evaluate(items, test, lambda q: True),
                     "mixed_paper": evaluate(items, test, lambda q: q not in (1, 2, 4)),
                     "mixed_learned": evaluate(items, test, lambda q: pq.get(q, False)),
                     "mixed_loqo": evaluate(items, test, lambda q: bool(loqo.get(q)))}
                if cot:
                    o["cot"] = {k: cot[k] for k in o["direct"]}
                for k, v in o.items():
                    acc.setdefault(k, []).append(100 * sum(v.values()) / len(v))
                routed = [calls[dec if pq.get(q, False) else "direct"][(t, q)]
                          for (t, q) in o["direct"]]
                ncalls.append(sum(routed) / len(routed))
            # seed 0 with the policy of t4_routing_test (bootstrap 1000)
            val0, test0 = set(split0["validation"]), set(split0["test"])
            pq0 = derive_policies(items, val0, TASK_TYPES, n_boot=1000, seed=0)[0]
            m0 = evaluate(items, test0, lambda q: pq0.get(q, False))
            ref0 = {"direct": evaluate(items, test0, lambda q: False),
                    "decomp": evaluate(items, test0, lambda q: True)}
            if cot:
                ref0["cot"] = {k: cot[k] for k in m0}
            row = {"model": model, "decomp_cond": dec, "n_test_items_seed0": len(m0),
                   **{k: fmt(v) for k, v in acc.items()}}
            for ref in ("direct", "decomp", "cot", "mixed_paper"):
                if ref in acc:
                    row[f"learned_minus_{ref}"] = fmt([a - b for a, b in
                                                       zip(acc["mixed_learned"], acc[ref])])
            row["calls_per_item_learned"] = f"{st.mean(ncalls):.2f}"
            row["seed0_learned_acc"] = round(100 * sum(m0.values()) / len(m0), 2)
            for ref, o in ref0.items():
                row[f"seed0_p_vs_{ref}"] = round(mcnemar(m0, o), 4)
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k, "---") for k in keys} for r in rows]
    import csv
    with open(OUT / "t4_routing_learned.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUT / "t4_routing_learned.md").write_text(
        "## Learned mixed (per-question policy) vs direct/decomp/CoT/original rule on the "
        "same test items: mean±sd over 10 splits; seed-0 exact McNemar (unadjusted)\n\n"
        + markdown_table(rows))


main()
