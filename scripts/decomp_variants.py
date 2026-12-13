"""Decomposition variants of Qwen2.5-32B on the 160-trace subset (no new LLM calls).

    .venv/bin/python scripts/decomp_variants.py
        -> results/tables/t24_decomp_variants*.{csv,md}, DECOMP_VARIANTS.md,
           TABLES_REV2.md (t11-t18 of make_tables_rev2.py + t19-t24)

Run after make_tables_rev2.py and audit_round3.py (it re-assembles TABLES_REV2.md
from their outputs). Cells (all 32k context, max_tokens 4096, no tools, judge
gemma3:27b):

* direct / cot / decomp: results/judged_final/main_s160_c32k (paper Table 5);
* decomp_trace: self-generated sub-questions, the aggregator g also sees the
  trace (prompt AGGREGATION_TRACE);
* decomp_oracle: expert reference sub-questions (questions.yaml), answered over
  the trace and aggregated by the original trace-blind g.
  (both in results/judged_final/dec_s160_c32k, commit ad8873d).

Statistics as in make_tables_rev2.py / audit_round3.py: Wilson + trace-bootstrap
CIs (2000), exact McNemar paired on (trace, question), trace-level sign-flip
permutation (20000, seed 20261213), Holm within the family of the seven paired
comparisons of this table (separately for the McNemar and the permutation p).
"""

import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_tables_rev2 as M  # noqa: E402
from make_tables import OUT, S160  # noqa: E402

from netexplainer.evaluation.stats import holm_adjust  # noqa: E402

B_PERM, SEED = 20000, 20261213
Q = "qwen2.5-32b"
CONDS = ("direct", "cot", "decomp", "decomp_trace", "decomp_oracle")
PAIRS = (("decomp_trace", "direct"), ("decomp_trace", "cot"), ("decomp_trace", "decomp"),
         ("decomp_oracle", "direct"), ("decomp_oracle", "cot"), ("decomp_oracle", "decomp"),
         ("decomp_trace", "decomp_oracle"))
MD, LOG = [], []


def save(name, rows, title):
    M.save(name, rows, title)
    MD.append((OUT / f"{name}.md").read_text())


def cluster_perm(a, b, rng_seed=SEED, B=B_PERM):
    """Sign-flip permutation p on whole-trace differences (as audit_round3.py)."""
    common = sorted(a.keys() & b.keys())
    d = defaultdict(float)
    for f, q in common:
        d[f] += float(a[(f, q)]) - float(b[(f, q)])
    v = np.array([d[f] for f in sorted(d)])
    T = v.sum()
    if not v.any():
        return 1.0
    rng = np.random.default_rng(rng_seed)
    s = rng.integers(0, 2, size=(B, len(v)), dtype=np.int8) * 2 - 1
    return float((1 + np.sum(np.abs(s @ v) >= abs(T) - 1e-9)) / (B + 1))


def main():
    M.EXPECTED["dec_s160_c32k"] = 1440
    recs = [r for r in M.load("main_s160_c32k") + M.load("dec_s160_c32k")
            if r["model"] == Q and r["condition"] in CONDS]
    by = defaultdict(list)
    for r in recs:
        by[r["condition"]].append(r)
    missing = [c for c in CONDS if c not in by]
    if missing:
        raise SystemExit(f"missing cells: {missing}\n" + "\n".join(M.LOG))

    # ---------------- integrity checks
    ids = {c: {(r["file"], r["question_index"]) for r in rs} for c, rs in by.items()}
    chk = []
    for c, rs in by.items():
        gp = rs[0].get("generation_params") or {}
        chk.append({
            "condition": c, "n_items": len(rs), "n_unique_ids": len(ids[c]),
            "n_traces": len({r["file"] for r in rs}),
            "traces_in_s160": all(r["file"] in S160 for r in rs),
            "same_ids_as_direct": ids[c] == ids["direct"],
            "num_ctx": gp.get("num_ctx"), "max_tokens": gp.get("max_tokens"),
            "git_commit": str(rs[0].get("git_commit"))[:7],
            "subq_source": ",".join(sorted({str(r.get("subquestions_source")) for r in rs})),
            "empty_final_answer": sum(1 for r in rs if not (r.get("final_answer") or "").strip()),
            "items_with_errors": sum(1 for r in rs if r.get("errors")),
            "attempts_gt1": sum(1 for r in rs if (r.get("attempts") or 1) > 1),
            "verdict_not_yes_no": sum(1 for r in rs if r.get("verdict") not in ("YES", "NO")),
            "correct_none": sum(1 for r in rs if r.get("correct") is None),
            "oracle_subq_eq_reference": (sum(1 for r in rs if r.get("subquestions")
                                             == r.get("reference_subquestions"))
                                         if c == "decomp_oracle" else None),
        })
    save("t24_decomp_variants_checks", chk,
         "Qwen2.5-32B s160 decomposition variants: integrity of the cells (ids paired 1:1 with direct, "
         "empty answers, errors, judge verdicts)")

    # ---------------- accuracy + cost
    acc = {r["condition"]: r for r in M.acc_rows(recs)}
    eff = {r["condition"]: r for r in M.cost_rows(recs)}
    rows = []
    for c in CONDS:
        rs, a, e = by[c], acc[c], eff[c]
        ctx = (rs[0].get("generation_params") or {}).get("num_ctx")
        mx = (rs[0].get("generation_params") or {}).get("max_tokens")
        rows.append({
            "condition": c, "n": a["n"], "n_traces": a["n_traces"], "accuracy": a["accuracy"],
            "wilson_low": a["wilson_low"], "wilson_high": a["wilson_high"],
            "boot_low": a["boot_low"], "boot_high": a["boot_high"],
            "mean_llm_calls": e["mean_llm_calls"], "mean_tokens_in": e["mean_tokens_in"],
            "mean_tokens_out": e["mean_tokens_out"], "mean_latency_s": e["mean_latency_s"],
            "tokens_in_x_direct": e["mean_tokens_in"] / eff["direct"]["mean_tokens_in"],
            "tokens_out_x_direct": e["mean_tokens_out"] / eff["direct"]["mean_tokens_out"],
            # single-call cells: exact output truncation; multi-call: sum over calls, so
            # this is only an upper bound of the items with one call cut at max_tokens
            "n_tokens_out_ge_max": sum(1 for r in rs if (r["tokens_out"] or 0) >= mx),
            "pct_tokens_out_ge_max": round(100 * sum(1 for r in rs if (r["tokens_out"] or 0) >= mx) / len(rs), 2),
            # expected calls: 1 (direct, CoT); k sub-questions + 2 (decompose, answers, g) or
            # k + 1 (oracle: no decomposition call); more = retried calls (parser re-tries)
            "n_calls_gt_expected": sum(1 for r in rs if (r["llm_calls"] or 0) > (
                1 if c in ("direct", "cot") else len(r.get("subquestions") or [])
                + (1 if c == "decomp_oracle" else 2))),
            "n_max_call_in_gt_ctx": sum(1 for r in rs
                                        if (r["tokens_in"] or 0) / max(1, r["llm_calls"] or 1) > ctx),
            "empty_pct": e["empty_pct"],
            "error_pct": round(100 * sum(1 for r in rs if r.get("errors")) / len(rs), 2),
        })
    save("t24_decomp_variants", rows,
         "Qwen2.5-32B, 160 traces (1440 items/cell), 32k: accuracy (%) with Wilson and trace-bootstrap 95% CI, "
         "mean calls/tokens/latency per item; n_tokens_out_ge_max exact for single-call cells, upper bound "
         "(sum over calls) for multi-call cells; latency: the variants were run in a later campaign than "
         "direct/CoT/decomp (compare only within a campaign)")

    # ---------------- paired comparisons (own Holm family)
    oc = {c: M.outcomes(recs, Q, c) for c in CONDS}
    prs = []
    for a, b in PAIRS:
        r = M.pair_row({"model": Q, "condition": a, "baseline": b}, oc[a], oc[b])
        r["p_cluster"] = cluster_perm(oc[a], oc[b])
        prs.append(r)
    for r, p in zip(prs, holm_adjust([r["p_cluster"] for r in prs])):
        r["p_holm_cluster"] = p
    prs = M.holm(prs)
    for r in prs:
        r["changes_sig"] = (r["p_holm"] < 0.05) != (r["p_holm_cluster"] < 0.05)
    # secondary (descriptive, not in the Holm family): the same comparisons without Q1,
    # where decomp loses 81 pp against direct (Qwen2.5; paper Table 7)
    noq1 = {c: {k: v for k, v in oc[c].items() if k[1] != 1} for c in CONDS}
    for r, (a, b) in zip(prs, PAIRS):
        x = M.pair_row({}, noq1[a], noq1[b])
        r["noQ1_diff_pp"] = round(100 * x["diff_pp"], 2)
        r["noQ1_diff_low"] = round(100 * x["diff_low"], 2)
        r["noQ1_diff_high"] = round(100 * x["diff_high"], 2)
        r["noQ1_p_mcnemar"] = x["p_value"]
        r["noQ1_p_cluster"] = cluster_perm(noq1[a], noq1[b])
    ref = []
    for a, b in (("decomp", "direct"), ("cot", "direct")):
        x = M.pair_row({"model": Q, "condition": a, "baseline": b, "items": "Q2-Q9"}, noq1[a], noq1[b])
        x["p_cluster"] = cluster_perm(noq1[a], noq1[b])
        ref.append(x)
    save("t24_decomp_variants_noQ1_reference", M.pct(ref),
         "Reference pairs without Q1 (descriptive, no Holm): original decomp and CoT vs direct on Q2-Q9")
    save("t24_decomp_variants_paired", prs,
         "Paired differences (pp, condition - baseline) with trace-bootstrap 95% CI; exact McNemar on "
         "(trace, question) and trace-level sign-flip permutation p; Holm over the 7 comparisons of this table")

    # ---------------- per question
    pq = []
    for c in CONDS:
        row = {"condition": c}
        for k in range(1, 10):
            v = [r["correct"] is True for r in by[c] if r["question_index"] == k]
            row[f"Q{k}"] = round(100 * st.mean(v), 1) if v else None
        pq.append(row)
    for a, b in (("decomp_trace", "decomp"), ("decomp_oracle", "decomp"),
                 ("decomp_trace", "direct"), ("decomp_oracle", "direct")):
        ra = next(x for x in pq if x["condition"] == a)
        rb = next(x for x in pq if x["condition"] == b)
        pq.append({"condition": f"{a} - {b} (pp)",
                   **{f"Q{k}": round(ra[f"Q{k}"] - rb[f"Q{k}"], 1) for k in range(1, 10)}})
    for c in CONDS:
        v = [r["correct"] is True for r in by[c] if r["question_index"] != 1]
        next(x for x in pq if x["condition"] == c)["Q2-Q9"] = round(100 * st.mean(v), 1)
    save("t24_decomp_variants_per_question", pq,
         "Accuracy (%) per core question (160 items each); last rows: differences in pp")

    # ---------------- cost per question / sub-question similarity
    # Q1 failures in which g answers that the count cannot be determined from the sub-answers
    cant = re.compile(r"not (directly )?(provided|given|specified|available|possible)|cannot|can.t be|"
                      r"unable|insufficient|does not (provide|specify|include)", re.I)
    sim = []
    for c in ("decomp", "decomp_trace", "decomp_oracle"):
        rs = by[c]
        q1bad = [r for r in rs if r["question_index"] == 1 and r["correct"] is not True]
        s = [r.get("subq_similarity") for r in rs if isinstance(r.get("subq_similarity"), (int, float))]
        sim.append({"condition": c, "n_with_similarity": len(s),
                    "mean_subq_similarity": round(st.mean(s), 1) if s else None,
                    "mean_n_subquestions": round(st.mean(len(r.get("subquestions") or []) for r in rs), 2),
                    "q1_incorrect": len(q1bad),
                    "q1_incorrect_says_cannot_determine": sum(1 for r in q1bad
                                                              if cant.search(r.get("final_answer") or ""))})
    save("t24_decomp_variants_subq", sim,
         "Sub-questions: judge similarity to the expert reference (%; for decomp_oracle the sub-questions are "
         "the reference), mean number of sub-questions, and Q1 failures whose final answer says the count "
         "cannot be determined (regex)")

    (OUT / "DECOMP_VARIANTS.md").write_text(
        "# Decomposition variants (generated by repo/scripts/decomp_variants.py)\n\n"
        + __doc__ + "\n\nLog:\n\n" + "".join(f"- {x}\n" for x in M.LOG) + "\n" + "\n\n".join(MD))

    # ---------------- TABLES_REV2.md = t11-t18 (make_tables_rev2.py) + t19-t24
    log = (OUT / "rev2_log.txt").read_text().splitlines() if (OUT / "rev2_log.txt").exists() else []
    parts = sorted(OUT.glob("t1[1-8]_*.md")) + sorted(OUT.glob("t19_*.md")) \
        + sorted(p for n in range(20, 25) for p in OUT.glob(f"t{n}_*.md"))
    (OUT / "TABLES_REV2.md").write_text(
        "# Revision tables (t11-t18: repo/scripts/make_tables_rev2.py; t19-t23: "
        "repo/scripts/audit_round3.py; t24: repo/scripts/decomp_variants.py)\n\n"
        "Log (make_tables_rev2.py):\n\n" + "".join(f"- {x}\n" for x in log if x) + "\n"
        + "\n\n".join(p.read_text() for p in parts))
    print("\n".join(M.LOG))


if __name__ == "__main__":
    main()
