"""Evaluator sensitivity of the decomposition variants (paper Table 9) and of the
ReAct / DeepSeek-R1 baselines (paper Table 15), plus the per-question agreement
between the LLM judge and the deterministic scorers (no new LLM calls).

    .venv/bin/python scripts/baselines_sensitivity.py
        -> results/tables/t26_baselines_sensitivity.{csv,md}
           results/tables/t26_judge_vs_scorers_per_question.{csv,md}

The correctness label of every record is taken from one of three evaluators: the
LLM judge (as in the paper) or the deterministic scorers ``last`` / ``concl`` of
``audit_round3.py`` (the scorer code is executed from that file, not copied, as in
``routing_sensitivity.py``). Records the scorer cannot parse (None) keep the judge
label (counted in ``n_fallback``).

Cells (160-trace subset, 1440 items each):
* Qwen2.5-32B, 32k context: direct, cot, decomp (main_s160_c32k) and the
  variants decomp_trace (decomp+trace) and decomp_oracle (decomp+ref)
  (dec_s160_c32k);
* ReAct (react_s160a + react_s160b, two runs of 720 items each) for the five
  models, compared with direct / CoT of the same model on the same items
  (main restricted to the 160 traces; Qwen2.5 = 32k cells);
* DeepSeek-R1-Distill 14B / 32B direct and decomp (reason_s160a + reason_s160b),
  compared with their own direct cell and with Qwen2.5 direct / CoT.

Differences are paired on (trace, question); p = trace-level sign-flip
permutation test (5000 permutations, seed 20261213), unadjusted.

The per-question table pools the core items used for t20 (main, all conditions,
318 traces, + Qwen2.5 32k cells and decomp+declared, 160 traces).
"""

import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_tables_rev2 as M  # noqa: E402
from make_tables import OUT, S160  # noqa: E402

SRC = (Path(__file__).resolve().parent / "audit_round3.py").read_text()
block = SRC[SRC.index("# ================================================================= 2 deterministic scorer"):
            SRC.index("def kappa(")]
NS = {}
exec("import re\n" + block, NS)  # noqa: S102
score = NS["score"]

Q = "qwen2.5-32b"
SEED, B = 20261213, 5000
EVS = ("judge", "last", "concl")


def label(r, ev):
    """Correctness of a record under an evaluator; (value, used_fallback)."""
    if ev == "judge":
        return r.get("correct") is True, False
    s = score(r)
    if s is None:
        return r.get("correct") is True, True
    return bool(s[0 if ev == "last" else 1]), False


def perm(a, b):
    common = sorted(a.keys() & b.keys())
    d = defaultdict(float)
    for f, q in common:
        d[f] += float(a[(f, q)]) - float(b[(f, q)])
    v = np.array([d[f] for f in sorted(d)])
    if not v.any():
        return 1.0
    s = np.random.default_rng(SEED).integers(0, 2, size=(B, len(v)), dtype=np.int8) * 2 - 1
    return float((1 + np.sum(np.abs(s @ v) >= abs(v.sum()) - 1e-9)) / (B + 1))


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    M.EXPECTED["dec_s160_c32k"] = 1440
    main318 = M.load("main")
    qwen32 = M.load("main_s160_c32k")
    declared = [r for r in M.load("main_s160") if r["condition"] == "decomp+declared"]
    variants = M.load("dec_s160_c32k")
    react = M.load("react_s160a", "react_s160b", tag="react_s160")
    reason = M.load("reason_s160a", "reason_s160b", tag="reason_s160")

    s160 = [r for r in main318 if r["file"] in S160] + qwen32 + variants + react + reason
    cells = defaultdict(dict)  # (model, condition) -> {(file, q): record}
    for r in s160:
        cells[(r["model"], r["condition"])][(r["file"], r["question_index"])] = r
    names = {"decomp_trace": "decomp+trace", "decomp_oracle": "decomp+ref", "react+tools": "react"}

    def lab(cell, ev):
        out, nf = {}, 0
        for k, r in cells[cell].items():
            out[k], f = label(r, ev)
            nf += f
        return out, nf

    comps = []  # (panel, model, condition, reference cells)
    for c in ("direct", "cot", "decomp", "decomp_trace", "decomp_oracle"):
        comps.append(("Qwen2.5 variants (Table 9)", Q, c, [(Q, "direct"), (Q, "cot"), (Q, "decomp")]))
    for m in M.MODELS:
        comps.append(("ReAct (Table 15a)", m, "react+tools", [(m, "direct"), (m, "cot")]))
    for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
        for c in ("direct", "decomp"):
            comps.append(("R1-Distill (Table 15b)", m, c, [(m, "direct"), (Q, "direct"), (Q, "cot")]))

    rows = []
    for panel, m, c, refs in comps:
        if (m, c) not in cells:
            M.LOG.append(f"missing cell {m} {c}")
            continue
        for ev in EVS:
            a, nf = lab((m, c), ev)
            row = {"panel": panel, "model": m, "strategy": names.get(c, c), "evaluator": ev, "n": len(a),
                   "n_fallback": nf, "acc": round(100 * st.mean(a.values()), 1)}
            for ref in refs:
                if ref == (m, c):
                    continue
                b, _ = lab(ref, ev)
                ks = a.keys() & b.keys()
                tag = ("" if ref[0] == m else "qwen_") + names.get(ref[1], ref[1])
                row[f"d_vs_{tag}"] = round(100 * st.mean(float(a[k]) - float(b[k]) for k in ks), 1)
                row[f"p_vs_{tag}"] = round(perm({k: a[k] for k in ks}, {k: b[k] for k in ks}), 4)
            rows.append(row)
    M.save("t26_baselines_sensitivity", rows,
           "Evaluator sensitivity of the decomposition variants (Qwen2.5, 160 traces, 32k) and of the ReAct / "
           "R1-Distill baselines (160 traces): accuracy (%) and paired differences (pp) under the LLM judge and "
           "the deterministic scorers last / concl of audit_round3.py; p = trace-level sign-flip permutation "
           f"({B} permutations), unadjusted; qwen_*: Qwen2.5-32B 32k cells")

    # per-question agreement judge vs last / concl (pooled core items, as t20)
    core = [r for r in main318 + qwen32 + declared if r.get("correct") is not None]
    core = [(r, score(r)) for r in core]
    core = [(r, s) for r, s in core if s is not None]
    pq = []
    for qi in range(1, 10):
        xs = [(r, s) for r, s in core if r["question_index"] == qi]
        j = [r["correct"] is True for r, _ in xs]
        row = {"question": f"Q{qi}", "n": len(xs), "acc_judge": round(100 * st.mean(j), 1)}
        for k, nm in ((0, "last"), (1, "concl")):
            d = [s[k] for _, s in xs]
            row[f"acc_{nm}"] = round(100 * st.mean(d), 1)
            row[f"agree_{nm}"] = round(100 * st.mean([x == y for x, y in zip(j, d)]), 1)
            row[f"kappa_{nm}"] = round(kappa(j, d), 2)
            row[f"judgeYES_{nm}NO"] = sum(x and not y for x, y in zip(j, d))
            row[f"judgeNO_{nm}YES"] = sum(y and not x for x, y in zip(j, d))
        pq.append(row)
    M.save("t26_judge_vs_scorers_per_question", pq,
           "Judge vs deterministic scorers last / concl per question (pooled core items: 4 models x 318 traces "
           "+ Qwen2.5 32k x 160): accuracy (%), agreement (%), Cohen's kappa and disagreement counts")
    print("\n".join(M.LOG))


if __name__ == "__main__":
    main()
