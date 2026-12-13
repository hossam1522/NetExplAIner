"""Second-round tables (ReAct, reasoning models, declared tool, temperature 0 and
updated Tables 6/7/10-13) from results/judged_final.

    .venv/bin/python scripts/make_tables_rev2.py  -> results/tables/t1[1-8]_*.{md,csv}

Same statistics as make_tables.py: Wilson + trace-bootstrap CIs (2000), exact
McNemar paired on (trace, question), Holm within each table, diff in pp with a
trace-bootstrap CI. Only cells with a ``.done`` marker and the expected number
of items are used; the a|b halves of react_s160 / reason_s160 are concatenated.
Cells still running (PENDING) are reported as missing, so the script can simply
be re-run when they arrive.

Qwen2.5-32B: the main cells are the 32k re-runs (main_s160_c32k: direct, CoT,
decomp, decomp+tools) plus decomp+declared (main_s160, already 32k), as in the
paper; the first 8k cells (main_s160) are kept only as labelled sensitivity rows
(``qwen_ctx`` = "8k").
"""

import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from make_tables import BOOT, OUT, S160, R, derive_mixed, pct  # noqa: E402
from make_tables import save as _save  # noqa: E402

from netexplainer.evaluation.metrics import mcnemar_exact  # noqa: E402
from netexplainer.evaluation.records import read_jsonl  # noqa: E402
from netexplainer.evaluation.routing import (  # noqa: E402
    TASK_TYPES,
    derive_policies,
    evaluate,
    load_split,
    make_split,
    pair_items,
)
from netexplainer.evaluation.stats import (  # noqa: E402
    accuracy_clustered,
    efficiency_table,
    holm_adjust,
    ratio_bootstrap_ci,
    trace_clusters,
)

JF = R / "judged_final"
PENDING = []  # cells still running: (group, model, condition); all arrived
EXPECTED = {"main": 2862, "temp0": 2862, "main_s160": 1440, "temp0_s160": 1440,
            "react_s160": 1440, "reason_s160": 1440,
            "main_s160_c32k": 1440, "ext_s80": 238, "ext_s80_c32k": 238}
REACT_MAX_CALLS = 9  # react_max_steps (8) + 1 forced final call
R1_MAX_TOKENS = 12000
MODELS = ("llama2-7b", "mistral-7b", "cogito-8b", "phi4-q4", "qwen2.5-32b")
LOG = []


def save(name, rows, title):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    _save(name, [{k: r.get(k) for k in keys} for r in rows], title)


def load(*groups, tag=None):
    """Complete cells of ``groups`` (concatenated, de-duplicated)."""
    tag = tag or groups[0]
    recs, seen = defaultdict(list), set()
    for g in groups:
        for d in sorted((JF / g).glob("*/")):
            if not (d / ".done").exists() or not (d / "results.jsonl").exists():
                LOG.append(f"skip {g}/{d.name}: no .done/results")
                continue
            for r in read_jsonl(d / "results.jsonl"):
                k = (r["model"], r["condition"], r["file"], r["question_index"])
                if k in seen:
                    LOG.append(f"duplicate item {k} in {g}")
                    continue
                seen.add(k)
                recs[(r["model"], r["condition"])].append(r)
    out = []
    for (m, c), rs in sorted(recs.items()):
        if all(r.get("correct") is None for r in rs):
            LOG.append(f"UNJUDGED {tag} {m} {c}: {len(rs)} items, correct=None everywhere -> ignored")
            continue
        exp = EXPECTED.get(tag)
        if exp and len(rs) != exp:
            LOG.append(f"INCOMPLETE {tag} {m} {c}: {len(rs)} items (expected {exp}) -> ignored")
            continue
        out += rs
    return out


def outcomes(recs, model, cond, traces=None):
    return {(r["file"], r["question_index"]): r.get("correct") is True for r in recs
            if r["model"] == model and r["condition"] == cond
            and (traces is None or r["file"] in traces)}


def pair_row(label, a, b, **extra):
    """Condition a vs baseline b (dicts item -> bool), paired on common items."""
    common = sorted(a.keys() & b.keys())
    if not common:
        return None
    better = sum(1 for i in common if a[i] and not b[i])
    worse = sum(1 for i in common if b[i] and not a[i])
    lo, hi = ratio_bootstrap_ci(trace_clusters(
        (f, float(a[(f, q)]) - float(b[(f, q)])) for f, q in common), BOOT)
    acc_a = sum(a[i] for i in common) / len(common)
    acc_b = sum(b[i] for i in common) / len(common)
    return {**label, **extra, "pairs": len(common), "acc_baseline": acc_b,
            "acc_condition": acc_a, "better": better, "worse": worse,
            "p_value": mcnemar_exact(better, worse), "diff_pp": acc_a - acc_b,
            "diff_low": lo, "diff_high": hi}


def holm(rows, key="p_holm"):
    rows = [r for r in rows if r]
    for r, p in zip(rows, holm_adjust([r["p_value"] for r in rows])):
        r[key] = p
    return pct(rows)


def acc_rows(recs, keep=None):
    rows = accuracy_clustered([r for r in recs if keep is None or keep(r)], BOOT)
    nt = defaultdict(set)
    for r in recs:
        nt[(r["model"], r["condition"])].add(r["file"])
    for r in rows:
        r["n_traces"] = len(nt[(r["model"], r["condition"])])
    return pct(rows)


def cost_rows(recs, extra=None):
    rows = efficiency_table(recs)
    by = defaultdict(list)
    for r in recs:
        by[(r["model"], r["condition"])].append(r)
    for row in rows:
        rs = by[(row["model"], row["condition"])]
        row["empty_answers"] = sum(1 for r in rs if not (r.get("final_answer") or "").strip())
        row["empty_pct"] = round(100 * row["empty_answers"] / len(rs), 2)
        row["first_date"] = min(str(r.get("timestamp"))[:10] for r in rs)
        if extra:
            row.update(extra(rs))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    main318 = load("main")
    qwen = load("main_s160")
    react = load("react_s160a", "react_s160b", tag="react_s160")
    reason = load("reason_s160a", "reason_s160b", tag="reason_s160")
    ext160, ext80 = load("ext_s160"), load("ext_s80")
    qwen32, ext80_32 = load("main_s160_c32k"), load("ext_s80_c32k")
    t0, t0s = load("temp0"), load("temp0_s160")
    # Qwen main = 32k cells (+ declared, run at 32k); qwen (main_s160) = 8k sensitivity
    qwenM = qwen32 + [r for r in qwen if r["condition"] == "decomp+declared"]
    s160 = [r for r in main318 if r["file"] in S160] + qwenM
    s160 += derive_mixed(s160)
    s160_8 = [r for r in main318 if r["file"] in S160] + qwen
    s160_8 += derive_mixed(s160_8)
    all318 = main318 + derive_mixed(main318)
    have = {(r["model"], r["condition"]) for r in main318 + qwen}

    # Qwen context: direct/CoT/decomp/decomp+tools ran with an effective 8192-token
    # window; declared/ReAct/T0 with 32768. FIT = traces whose prompt fits in 8k for
    # every question (measured on the 32k temperature-0 direct cell).
    big = {r["file"] for r in t0s if r["model"] == "qwen2.5-32b"
           and r["condition"] == "direct" and (r.get("tokens_in") or 0) > 7800}
    FIT = S160 - big
    LOG.append(f"Qwen ctx: {len(big)} of 160 traces exceed ~7.8k prompt tokens; FIT = {len(FIT)} traces")

    # ---------------- 0 inventory of the revision cells
    inv = []
    for tag, recs in (("main", main318), ("main_s160", qwen), ("react_s160(a+b)", react),
                      ("reason_s160(a+b)", reason), ("ext_s160", ext160), ("ext_s80", ext80),
                      ("temp0", t0), ("temp0_s160", t0s), ("main_s160_c32k", qwen32),
                      ("ext_s80_c32k", ext80_32)):
        g = defaultdict(list)
        for r in recs:
            g[(r["model"], r["condition"])].append(r)
        for (m, c), rs in sorted(g.items()):
            gp = rs[0].get("generation_params") or {}
            inv.append({"group": tag, "model": m, "condition": c, "n_items": len(rs),
                        "n_traces": len({r["file"] for r in rs}),
                        "num_ctx": gp.get("num_ctx"), "max_tokens": gp.get("max_tokens"),
                        "first_date": min(str(r.get("timestamp"))[:10] for r in rs)})
    for g, m, c in PENDING:
        if (m, c) not in have:
            inv.append({"group": g, "model": m, "condition": c, "n_items": "PENDING",
                        "n_traces": "PENDING", "num_ctx": None, "max_tokens": None,
                        "first_date": None})
    save("t11_inventory_rev2", inv, "Cells used by make_tables_rev2.py (PENDING = still running)")

    # ---------------- 11 ReAct (s160)
    base = s160 + react
    conds = ("direct", "cot", "decomp", "decomp+tools", "react+tools")
    save("t11_react_accuracy", acc_rows(base, lambda r: r["condition"] in conds
                                        and r["model"] in MODELS),
         "ReAct (calculator) vs direct/CoT/decomp on the 160-trace subset: accuracy (%), Wilson and trace-bootstrap CI")
    rows = []
    for m in MODELS:
        ra = outcomes(react, m, "react+tools")
        for b in ("direct", "cot", "decomp", "decomp+tools"):
            rows.append(pair_row({"model": m, "condition": "react+tools", "baseline": b},
                                 ra, outcomes(base, m, b)))
    save("t11_react_mcnemar", holm(rows),
         "ReAct vs each strategy (s160): exact McNemar paired, Holm over the table; diff pp with trace-bootstrap CI")
    rows = []
    for ctxl, bb in (("32k", base), ("8k", s160_8)):
        for b in ("direct", "cot", "decomp", "decomp+tools"):
            for tr, lab in ((S160, "all160"), (FIT, f"fit8k({len(FIT)})"), (big, f"big({len(big)})")):
                rows.append(pair_row({"model": "qwen2.5-32b", "condition": "react+tools",
                                      "baseline": f"{b}@{ctxl}", "traces": lab},
                                     outcomes(react, "qwen2.5-32b", "react+tools", tr),
                                     outcomes(bb, "qwen2.5-32b", b, tr)))
    save("t11_react_qwen_ctx_sensitivity", holm(rows),
         "Qwen2.5 ReAct (32k ctx) vs the 32k cells (main) and the first 8k cells (sensitivity): all traces / "
         "traces that fit in 8k / the rest (Holm over the table)")

    def react_extra(rs):
        n = len(rs)
        return {"pct_items_tool_call": round(100 * sum(1 for r in rs if (r.get("tool_calls") or 0) > 0) / n, 2),
                "tool_calls_total": sum(r.get("tool_calls") or 0 for r in rs),
                "tool_calls_blocked": sum(r.get("tool_calls_blocked") or 0 for r in rs),
                "pct_hit_step_limit": round(100 * sum(1 for r in rs if r["llm_calls"] >= REACT_MAX_CALLS) / n, 2),
                "pct_single_call": round(100 * sum(1 for r in rs if r["llm_calls"] == 1) / n, 2),
                # reply with neither Action nor Final Answer, taken as the answer
                "pct_answer_is_thought": round(100 * sum(1 for r in rs if "Thought:" in
                                                         (r.get("final_answer") or "")) / n, 2)}
    eff = cost_rows([r for r in base if r["condition"] in conds and r["model"] in MODELS], react_extra)
    d = {r["model"]: r for r in eff if r["condition"] == "direct"}
    for r in eff:
        b = d.get(r["model"])
        r["calls_x_direct"] = r["mean_llm_calls"] / b["mean_llm_calls"]
        r["tokens_in_x_direct"] = r["mean_tokens_in"] / b["mean_tokens_in"]
        r["tokens_out_x_direct"] = r["mean_tokens_out"] / b["mean_tokens_out"]
        r["latency_x_direct"] = r["mean_latency_s"] / b["mean_latency_s"]
        r["same_campaign_as_direct"] = r["first_date"][:7] == b["first_date"][:7]
    save("t11_react_cost", eff,
         "Cost and tool use per item (s160). Latency ratios across campaigns (dates differ) are not comparable")
    byq = defaultdict(dict)
    for r in accuracy_clustered([{**r, "condition": f"{r['condition']}|Q{r['question_index']}"}
                                 for r in react + [x for x in s160 if x["model"] == "llama2-7b"
                                                   and x["condition"] == "cot"]], 0):
        c, q = r["condition"].split("|")
        byq[(r["model"], c)][q] = round(100 * r["accuracy"], 1)
    save("t11_react_per_question",
         [{"model": m, "condition": c, **dict(sorted(v.items(), key=lambda x: int(x[0][1:])))}
          for (m, c), v in sorted(byq.items())],
         "Accuracy (%) per question: ReAct (s160) and Llama2 CoT (s160)")

    # ---------------- 12 reasoning models (DeepSeek-R1 distills, s160)
    rmix = derive_mixed(reason)
    rbase = reason + rmix + [r for r in s160 if r["model"] == "qwen2.5-32b"
                             and r["condition"] in ("direct", "cot", "decomp")]
    save("t12_reasoning_accuracy", acc_rows(rbase),
         "DeepSeek-R1 distills (s160): accuracy (%); mixed = original rule (in-sample); Qwen2.5-32B for reference")
    rows = []
    for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
        for c in ("decomp", "mixed"):
            rows.append(pair_row({"model": m, "condition": c, "baseline": f"{m}:direct"},
                                 outcomes(rbase, m, c), outcomes(rbase, m, "direct")))
    q = "qwen2.5-32b"
    for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
        for b in ("direct", "cot"):
            rows.append(pair_row({"model": m, "condition": "direct", "baseline": f"{q}:{b}"},
                                 outcomes(rbase, m, "direct"), outcomes(rbase, q, b)))
    rows.append(pair_row({"model": "deepseek-r1-32b", "condition": "direct",
                          "baseline": "deepseek-r1-14b:direct"},
                         outcomes(rbase, "deepseek-r1-32b", "direct"),
                         outcomes(rbase, "deepseek-r1-14b", "direct")))
    rows.append(pair_row({"model": "deepseek-r1-32b", "condition": "direct",
                          "baseline": "qwen2.5-32b:react+tools"},
                         outcomes(rbase, "deepseek-r1-32b", "direct"),
                         outcomes(react, q, "react+tools")))
    q8 = [r for r in s160_8 if r["model"] == q and r["condition"] in ("direct", "cot")]
    sens = [pair_row({"model": m, "condition": "direct", "baseline": f"{q}:{b}@8k",
                      "traces": f"fit8k({len(FIT)})"},
                     outcomes(rbase, m, "direct", FIT), outcomes(q8 + react, q, b, FIT))
            for m in ("deepseek-r1-14b", "deepseek-r1-32b") for b in ("direct", "cot", "react+tools")]
    save("t12_reasoning_vs_qwen_fit8k", holm(sens),
         "Sensitivity: R1 direct vs the first Qwen2.5-32B 8k cells on the 145 traces that fit in 8k "
         "(Holm over the table; the main R1 table uses Qwen at 32k)")
    save("t12_reasoning_mcnemar", holm(rows),
         "R1 comparisons (s160): exact McNemar paired, Holm over the table (cross-model rows paired on the same items)")

    def r1_extra(rs):
        single = [r for r in rs if r["llm_calls"] == 1]
        return {"hit_max_tokens_single_call": sum(1 for r in single
                                                  if (r.get("tokens_out") or 0) >= R1_MAX_TOKENS),
                "max_llm_calls": max(r["llm_calls"] for r in rs),
                "items_gt3_subquestions": sum(1 for r in rs if len(r.get("subquestions") or []) > 3),
                "median_tokens_out": st.median(r.get("tokens_out") or 0 for r in rs)}
    eff = cost_rows([r for r in reason], r1_extra)
    d = {r["model"]: r for r in eff if r["condition"] == "direct"}
    for r in eff:
        b = d[r["model"]]
        r["tokens_out_x_direct"] = r["mean_tokens_out"] / b["mean_tokens_out"]
        r["latency_x_direct"] = r["mean_latency_s"] / b["mean_latency_s"]
    qd = [x for x in cost_rows([r for r in s160 + react if r["model"] == q and r["condition"]
                                in ("direct", "cot", "react+tools")])]
    save("t12_reasoning_cost", eff + qd,
         "R1 cost per item (s160) and empty final answers; Qwen2.5-32B rows for reference (other campaign)")
    byq = defaultdict(dict)
    for r in accuracy_clustered([{**r, "condition": f"{r['condition']}|Q{r['question_index']}"}
                                 for r in reason], 0):
        c, qq = r["condition"].split("|")
        byq[(r["model"], c)][qq] = round(100 * r["accuracy"], 1)
    save("t12_reasoning_per_question",
         [{"model": m, "condition": c, **dict(sorted(v.items(), key=lambda x: int(x[0][1:])))}
          for (m, c), v in sorted(byq.items())], "R1 accuracy (%) per question (s160)")

    # ---------------- 13 tool ablation (updated Table 10)
    tool_sets = [("cogito-8b", main318, ("decomp+declared", "decomp+tools")),
                 ("mistral-7b", main318, ("decomp+declared", "decomp+tools")),
                 ("phi4-q4", main318, ("decomp+declared", "decomp+tools")),
                 ("llama2-7b", main318, ("decomp+tools",)),
                 ("qwen2.5-32b", s160, ("decomp+declared", "decomp+tools"))]
    rows, use = [], []
    for m, recs, cs in tool_sets:
        none = outcomes(recs, m, "decomp")
        for c in ("decomp",) + cs:
            rs = [r for r in recs if r["model"] == m and r["condition"] == c]
            if not rs:
                use.append({"model": m, "condition": c, "n": "PENDING" if (m, c) in
                            {(x[1], x[2]) for x in PENDING} else "not run"})
                continue
            use.append({"model": m, "condition": c, "n": len(rs),
                        "accuracy": round(100 * sum(r["correct"] is True for r in rs) / len(rs), 2),
                        "tool_calls_total": sum(r.get("tool_calls") or 0 for r in rs),
                        "items_with_call": sum(1 for r in rs if (r.get("tool_calls") or 0) > 0),
                        "blocked_total": sum(r.get("tool_calls_blocked") or 0 for r in rs),
                        "num_ctx": (rs[0].get("generation_params") or {}).get("num_ctx")})
            if c != "decomp":
                rows.append(pair_row({"model": m, "condition": c, "baseline": "decomp"},
                                     outcomes(recs, m, c), none))
    for c in ("decomp", "decomp+tools"):  # Qwen 8k cells: sensitivity only
        rs = [r for r in s160_8 if r["model"] == q and r["condition"] == c]
        use.append({"model": q, "condition": f"{c} (8k, sensitivity)", "n": len(rs),
                    "accuracy": round(100 * sum(r["correct"] is True for r in rs) / len(rs), 2),
                    "tool_calls_total": sum(r.get("tool_calls") or 0 for r in rs),
                    "items_with_call": sum(1 for r in rs if (r.get("tool_calls") or 0) > 0),
                    "blocked_total": sum(r.get("tool_calls_blocked") or 0 for r in rs),
                    "num_ctx": (rs[0].get("generation_params") or {}).get("num_ctx")})
    save("t13_tools_usage", use, "Tool ablation cells (updated Table 10): accuracy and tool invocations "
         "(Qwen2.5 main rows = 32k; 8k rows = sensitivity)")
    save("t13_tools_vs_decomp", holm(rows),
         "Tool ablation: McNemar vs decomposition without tools (Holm over the table; Qwen2.5 at 32k)")
    rows = []
    for ctxl, data, trs in (("32k", s160, ((S160, "all160"),)),
                            ("8k", s160_8, ((S160, "all160"), (FIT, f"fit8k({len(FIT)})")))):
        for tr, lab in trs:
            lab = f"{lab}|none,tools@{ctxl}"
            for c in ("decomp+declared", "decomp+tools"):
                rows.append(pair_row({"model": q, "condition": c, "baseline": "decomp", "traces": lab},
                                     outcomes(data, q, c, tr), outcomes(data, q, "decomp", tr)))
            rows.append(pair_row({"model": q, "condition": "decomp+declared", "baseline": "decomp+tools",
                                  "traces": lab}, outcomes(data, q, "decomp+declared", tr),
                                 outcomes(data, q, "decomp+tools", tr)))
            for c in ("decomp+declared", "mixed+declared"):
                rows.append(pair_row({"model": q, "condition": c, "baseline": "direct", "traces": lab},
                                     outcomes(data, q, c, tr), outcomes(data, q, "direct", tr)))
    save("t13_tools_qwen_declared", holm(rows),
         "Qwen2.5 declared (32k) vs none/tools at 32k (main) and at 8k (sensitivity; all traces and traces "
         "that fit in 8k). Holm over the table")

    # ---------------- 14 temperature (updated Table 11)
    def tag(recs, t):
        return [{**r, "condition": f"{r['condition']}@T{t}"} for r in recs]
    s_main = [r for r in main318 if r["file"] in S160] + qwenM
    rows = []
    for m, c, hot, cold, label in (("cogito-8b", "decomp", main318, t0, "318"),
                                   ("phi4-q4", "direct", s_main, t0s, "160"),
                                   ("phi4-q4", "decomp", s_main, t0s, "160"),
                                   ("mistral-7b", "direct", s_main, t0s, "160"),
                                   ("mistral-7b", "decomp", s_main, t0s, "160"),
                                   ("llama2-7b", "direct", s_main, t0s, "160"),
                                   ("llama2-7b", "decomp", s_main, t0s, "160"),
                                   ("qwen2.5-32b", "direct", s_main, t0s, "160"),
                                   ("qwen2.5-32b", "decomp", s_main, t0s, "160")):
        rows.append(pair_row({"traces": label, "model": m, "condition": f"{c}@T0",
                              "baseline": f"{c}@T0.8"},
                             outcomes(cold, m, c), outcomes(hot, m, c)))
    rows = holm(rows)
    sens = [pair_row({"traces": lab, "model": q, "condition": f"{c}@T0",
                      "baseline": f"{c}@T0.8(8k)"}, outcomes(t0s, q, c, tr), outcomes(qwen, q, c, tr))
            for tr, lab in ((S160, "160"), (FIT, f"fit8k({len(FIT)})")) for c in ("direct", "decomp")]
    sens += [pair_row({"traces": "160", "model": q, "condition": "decomp@T0",
                       "baseline": "direct@T0"}, outcomes(t0s, q, "decomp"), outcomes(t0s, q, "direct"))]
    sens += [pair_row({"traces": "160", "model": "llama2-7b", "condition": "decomp@T0",
                       "baseline": "direct@T0"}, outcomes(t0s, "llama2-7b", "decomp"),
                      outcomes(t0s, "llama2-7b", "direct"))]
    save("t14_temperature", rows + [{**r, "p_holm": None} for r in pct([x for x in sens if x])],
         "Temperature 0 vs 0.8 on the same items (updated Table 11; Qwen2.5 at 32k for both temperatures): "
         "exact McNemar, p_holm over the first 9 rows; last rows (unadjusted): Qwen T0 (32k) vs the first T0.8 "
         "cells at 8k (sensitivity) and decomp vs direct at T0")

    # ---------------- 15 Tables 6/7 updated (existing cells only)
    t6c = ("direct", "cot", "decomp", "decomp+tools", "decomp+declared", "mixed", "mixed+tools",
           "mixed+declared")
    t6 = []
    for setname, recs, models in (("318", all318, MODELS[:4]), ("s160", s160, MODELS)):
        acc = {(r["model"], r["condition"]): r for r in acc_rows(recs)}
        for m in models:
            for c in t6c:
                r = acc.get((m, c))
                status = "ok" if r else ("PENDING" if (m, c.replace("mixed", "decomp")) in
                                         {(x[1], x[2]) for x in PENDING} else "not run")
                t6.append({"set": setname, "model": m, "condition": c, "status": status,
                           **({k: r[k] for k in ("n", "accuracy", "boot_low", "boot_high",
                                                 "wilson_low", "wilson_high")} if r else {})})
    keys = list(dict.fromkeys(k for r in t6 for k in r))
    save("t15_table6_rev2", [{k: r.get(k) for k in keys} for r in t6],
         "Table 6 (updated, existing cells only): accuracy (%) with trace-bootstrap CI; PENDING = running")
    t7 = []
    old = {}
    T7FAM = ("cot", "decomp", "decomp+declared", "decomp+tools", "mixed", "mixed+declared",
             "mixed+tools")  # same family as t2_mcnemar_vs_direct_* (all conditions present)
    for setname, recs, models, fam in (
            ("318", all318, MODELS[:4], T7FAM), ("s160", s160, MODELS, T7FAM)):
        rows = [pair_row({"set": setname, "model": m, "condition": c, "baseline": "direct"},
                         outcomes(recs, m, c), outcomes(recs, m, "direct"))
                for m in models for c in fam]
        t7 += holm(rows)
        p = OUT / f"t2_mcnemar_vs_direct_{setname}.csv"
        if p.exists():
            for r in csv.DictReader(open(p)):
                old[(setname, r["model"], r["condition"])] = float(r["p_holm"])
    for r in t7:
        o = old.get((r["set"], r["model"], r["condition"]))
        r["p_holm_previous"] = o
        r["crosses_0.05"] = o is not None and (o < 0.05) != (r["p_holm"] < 0.05)
    save("t15_table7_rev2", t7,
         "Table 7 (updated): diff vs direct (pp, trace-bootstrap CI), exact McNemar with Holm per set "
         "(same family as t2_mcnemar_vs_direct_*, plus the new cells) and the previous p_holm")

    # Table 9b: Llama2 learned mixed vs CoT on the same test items (as routing_learned.py)
    packets = {r["file"]: r["n_packets"] for r in main318}
    items, _ = pair_items(main318, "llama2-7b", "direct", "decomp")
    cot = {(r["file"], r["question_index"]): r.get("correct") is True for r in main318
           if r["model"] == "llama2-7b" and r["condition"] == "cot"}
    t9 = []
    if cot and items:
        acc_l, acc_c = [], []
        for seed in range(10):
            sp = make_split(packets, seed=seed)
            pq = derive_policies(items, set(sp["validation"]), TASK_TYPES, n_boot=100, seed=seed)[0]
            m0 = evaluate(items, set(sp["test"]), lambda qq: pq.get(qq, False))
            acc_l.append(100 * sum(m0.values()) / len(m0))
            acc_c.append(100 * sum(cot[k] for k in m0) / len(m0))
        split0 = load_split(OUT / "split_30_70.json", packets)
        pq0 = derive_policies(items, set(split0["validation"]), TASK_TYPES, n_boot=1000, seed=0)[0]
        m0 = evaluate(items, set(split0["test"]), lambda qq: pq0.get(qq, False))
        c0 = {k: cot[k] for k in m0}
        t9.append({"model": "llama2-7b", "decomp_cond": "decomp",
                   "learned_mixed": f"{st.mean(acc_l):.1f}±{st.pstdev(acc_l):.1f}",
                   "cot_same_items": f"{st.mean(acc_c):.1f}±{st.pstdev(acc_c):.1f}",
                   "learned_minus_cot": f"{st.mean([a - b for a, b in zip(acc_l, acc_c)]):.1f}"
                                        f"±{st.pstdev([a - b for a, b in zip(acc_l, acc_c)]):.1f}",
                   "seed0_p_vs_cot": round(mcnemar_exact(
                       sum(1 for k in m0 if m0[k] and not c0[k]),
                       sum(1 for k in m0 if c0[k] and not m0[k])), 4)})
    save("t15_table9b_llama2_cot", t9, "Table 9b: Llama2 learned mixed vs CoT on the same test items")

    # ---------------- 16 extended Q10-Q15 (updated Table 13; Holm per model as before)
    rows_a, rows_m = [], []
    for name, recs in (("phi4_s160", [r for r in ext160 if r["model"] == "phi4-q4"]),
                       ("cogito_s160", [r for r in ext160 if r["model"] == "cogito-8b"]),
                       ("mistral_s160", [r for r in ext160 if r["model"] == "mistral-7b"]),
                       ("qwen_s80", ext80)):
        if not recs:
            continue
        rows_a += [{"set": name, **r} for r in acc_rows(recs)]
        m = recs[0]["model"]
        rows_m += [{"set": name, **r} for r in holm(
            [pair_row({"model": m, "condition": c, "baseline": "direct"},
                      outcomes(recs, m, c), outcomes(recs, m, "direct"))
             for c in sorted({r["condition"] for r in recs}) if c != "direct"])]
    save("t16_extended_accuracy", rows_a, "Extended Q10-Q15 (updated Table 13): accuracy (%)")
    save("t16_extended_mcnemar", rows_m, "Extended Q10-Q15: McNemar vs direct, Holm within each model")
    byq = defaultdict(dict)
    for r in accuracy_clustered([{**r, "condition": f"{r['condition']}|Q{r['question_index']}"}
                                 for r in ext160 if r["model"] == "cogito-8b"], 0):
        c, qq = r["condition"].split("|")
        byq[c][qq] = f"{100 * r['accuracy']:.1f} (n={r['n']})"
    save("t16_extended_per_question_cogito",
         [{"model": "cogito-8b", "condition": c, **dict(sorted(v.items(), key=lambda x: int(x[0][1:])))}
          for c, v in byq.items()], "Cogito Q10-Q15 per question (s160)")

    # ---------------- 17 efficiency (updated Table 12: new rows)
    new = [r for r in main318 if r["model"] == "llama2-7b" and r["condition"] in ("direct", "cot")]
    new += [r for r in qwenM if r["condition"] in ("direct", "decomp", "decomp+declared")]
    d318 = {r["model"]: r for r in cost_rows([r for r in main318 + qwenM + reason
                                              if r["condition"] == "direct"])}
    d160 = {r["model"]: r for r in cost_rows([r for r in s160 + reason
                                              if r["condition"] == "direct"])}
    eff = ([{"set": "318/qwen160", **r} for r in cost_rows(new)]
           + [{"set": "s160", **r} for r in cost_rows(react) + cost_rows(reason)])
    for r in eff:
        b = (d318 if r["set"] != "s160" else d160)[r["model"]]
        r["calls_x_direct"] = r["mean_llm_calls"] / b["mean_llm_calls"]
        r["tokens_out_x_direct"] = r["mean_tokens_out"] / b["mean_tokens_out"]
        r["latency_x_direct"] = r["mean_latency_s"] / b["mean_latency_s"]
        r["direct_date"] = b["first_date"]
    save("t17_efficiency_rev2", eff,
         "New rows for Table 12 (llama2 318; qwen/react/R1 s160 except Llama2 CoT = 318). "
         "latency_x_direct only meaningful when first_date and direct_date are from the same campaign")

    # ---------------- 18 Qwen2.5-32B: num_ctx 8192 (main_s160, ext_s80) vs 32768 (*_c32k, max_tokens 4096)
    def qwen_ctx(r8, r32, setname, conds):
        rows, accs = [], []
        for c in conds:
            for ctx, rs in (("8k", r8), ("32k", r32)):
                a = [x for x in acc_rows([x for x in rs if x["condition"] == c])]
                accs += [{"set": setname, "ctx": ctx, **x} for x in a]
            rows.append(pair_row({"set": setname, "model": q, "condition": c,
                                  "baseline": f"{c}@8k (condition=32k)"},
                                 outcomes(r32, q, c), outcomes(r8, q, c)))
        return accs, rows
    qa, qd = [], []
    for setname, r8, r32, conds in (
            ("main_s160", qwen, qwen32, ("direct", "cot", "decomp", "decomp+tools")),
            ("ext_s80", [r for r in ext80 if r["model"] == q], ext80_32,
             ("direct", "cot", "decomp", "decomp+tools"))):
        if r8 and r32:
            a, d = qwen_ctx(r8, r32, setname, conds)
            qa += a
            qd += d
    # learned mixed (as Table 9b): per-task-type policy direct|decomp from a 30/70 validation/test
    # split of the 160 traces, 10 seeds; same method for 8k and 32k cells.
    mx = []
    for ctx, rs in (("8k", qwen), ("32k", qwen32)):
        if not rs:
            continue
        items, _ = pair_items(rs, q, "direct", "decomp")
        pk = {r["file"]: r["n_packets"] for r in rs}
        oc = {c: outcomes(rs, q, c) for c in ("direct", "cot", "decomp")}
        accs = defaultdict(list)
        for seed in range(10):
            sp = make_split(pk, seed=seed)
            pq = derive_policies(items, set(sp["validation"]), TASK_TYPES, n_boot=100, seed=seed)[0]
            m0 = evaluate(items, set(sp["test"]), lambda qq: pq.get(qq, False))
            accs["learned"].append(100 * sum(m0.values()) / len(m0))
            for c in oc:
                accs[c].append(100 * sum(oc[c][k] for k in m0) / len(m0))
        row = {"ctx": ctx, "model": q, "n_seeds": 10}
        for k, v in accs.items():
            row[f"{k}_test_acc"] = f"{st.mean(v):.1f}+-{st.pstdev(v):.1f}"
        for c in oc:
            d = [a - b for a, b in zip(accs["learned"], accs[c])]
            row[f"learned_minus_{c}"] = f"{st.mean(d):.1f}+-{st.pstdev(d):.1f}"
        sp0 = load_split(OUT / "split_30_70.json", pk)
        pq0 = derive_policies(items, set(sp0["validation"]), TASK_TYPES, n_boot=1000, seed=0)[0]
        m0 = evaluate(items, set(sp0["test"]), lambda qq: pq0.get(qq, False))
        for c in ("direct", "cot"):
            row[f"seed0_p_vs_{c}"] = round(mcnemar_exact(
                sum(1 for k in m0 if m0[k] and not oc[c][k]),
                sum(1 for k in m0 if oc[c][k] and not m0[k])), 4)
        row["seed0_n_test"] = len(m0)
        mx.append(row)
    qd = holm(qd)
    save("t18_qwen_ctx_accuracy", qa,
         "Qwen2.5-32B accuracy (%) with 8k vs 32k context (Wilson + trace-bootstrap CI)")
    save("t18_qwen_ctx_paired", qd,
         "Qwen2.5-32B 32k minus 8k, paired on items: diff (pp), exact McNemar, Holm over the table")
    save("t18_qwen_ctx_mixed", mx, "Qwen2.5-32B learned mixed (10 splits) with 8k vs 32k cells")

    (OUT / "rev2_log.txt").write_text("\n".join(LOG) + "\n")
    (OUT / "TABLES_REV2.md").write_text(
        "# Revision-2 tables (generated by repo/scripts/make_tables_rev2.py)\n\n"
        "Log:\n\n" + "".join(f"- {x}\n" for x in LOG) + "\n"
        + "\n\n".join(p.read_text() for p in sorted(OUT.glob("t1[1-8]_*.md"))))
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
