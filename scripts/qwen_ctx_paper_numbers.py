"""Qwen2.5 32k-based statistics for the paper (supplement to make_tables_rev2.py)."""
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path("/home/hossam/Projects/NetExplAIner/repo")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import make_tables_rev2 as M  # noqa
from make_tables import S160, OUT, derive_mixed, BOOT  # noqa
from netexplainer.evaluation.metrics import accuracy_table, mcnemar_exact  # noqa
from netexplainer.evaluation.routing import (TASK_TYPES, derive_policies, evaluate, load_split,  # noqa
                                             make_split, pair_items, run_protocol)
from netexplainer.evaluation.stats import efficiency_table  # noqa

q = "qwen2.5-32b"
main318 = M.load("main")
qwen8 = M.load("main_s160")
qwen32 = M.load("main_s160_c32k")
react = M.load("react_s160a", "react_s160b", tag="react_s160")
reason = M.load("reason_s160a", "reason_s160b", tag="reason_s160")
ext80_32 = M.load("ext_s80_c32k")
t0s = M.load("temp0_s160")
t0 = M.load("temp0")
declared = [r for r in qwen8 if r["condition"] == "decomp+declared"]
base = [r for r in main318 if r["file"] in S160] + qwen32 + declared
s160 = base + derive_mixed(base)


def P(title, rows, keys=None):
    print(f"\n## {title}")
    for r in rows:
        if r is None:
            continue
        if keys:
            r = {k: r.get(k) for k in keys}
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


PK = ["model", "condition", "baseline", "traces", "pairs", "acc_baseline", "acc_condition", "p_value",
      "diff_pp", "diff_low", "diff_high", "p_holm"]

# 1 accuracy
P("Qwen32 accuracy s160", [r for r in M.acc_rows(s160) if r["model"] == q],
  ["condition", "n", "accuracy", "boot_low", "boot_high"])
# 2 Table 7 s160 family
rows = [M.pair_row({"set": "s160", "model": m, "condition": c, "baseline": "direct"},
                   M.outcomes(s160, m, c), M.outcomes(s160, m, "direct"))
        for m in M.MODELS for c in ("cot", "decomp", "decomp+declared", "decomp+tools", "mixed",
                                    "mixed+declared", "mixed+tools")]
P("Table7 s160 (Qwen 32k)", M.holm(rows), PK)
# 3 per question
byq = defaultdict(dict)
for r in accuracy_table([x for x in s160 if x["model"] == q], ("model", "condition", "question_index")):
    byq[r["condition"]][r["question_index"]] = round(100 * r["accuracy"], 1)
P("Qwen32 per question", [{"c": c, **dict(sorted(v.items()))} for c, v in byq.items()])

# 4 routing (paper method: splits over 318 traces)
packets = {r["file"]: r["n_packets"] for r in main318}
split0 = load_split(OUT / "split_30_70.json", packets)
for dec in ("decomp", "decomp+tools"):
    items, _ = pair_items(s160, q, "direct", dec)
    cot = {(r["file"], r["question_index"]): r.get("correct") is True for r in s160
           if r["model"] == q and r["condition"] == "cot"}
    calls = {c: {(r["file"], r["question_index"]): r["llm_calls"] for r in s160
                 if r["model"] == q and r["condition"] == c} for c in ("direct", dec)}
    accs = defaultdict(list)
    ncalls = []
    for seed in range(10):
        sp = {**split0, **make_split(packets, seed=seed)}
        for r in run_protocol(items, sp, n_boot=100, seed=seed)["results"]:
            accs[r["policy"]].append(100 * r["accuracy"])
        test = set(sp["test"])
        pq = derive_policies(items, set(sp["validation"]), TASK_TYPES, n_boot=100, seed=seed)[0]
        dd = evaluate(items, test, lambda qq: False)
        accs["cot"].append(100 * sum(cot[k] for k in dd) / len(dd))
        routed = [calls[dec if pq.get(qq, False) else "direct"][(t, qq)] for (t, qq) in dd]
        ncalls.append(sum(routed) / len(routed))
    f = lambda v: f"{st.mean(v):.1f}+-{st.pstdev(v):.1f}"  # noqa
    print(f"\n## routing {dec} 10 splits:", {k: f(v) for k, v in accs.items()})
    L = accs["mixed_per_question"]
    for ref in ("direct", "decomp", "cot", "mixed_paper"):
        print("  learned minus", ref, f([a - b for a, b in zip(L, accs[ref])]))
    print("  calls", round(st.mean(ncalls), 2))
    out = run_protocol(items, split0, n_boot=1000)
    print("  seed0 policy", out["policy"]["per_question"])
    val0 = set(split0["validation"])
    loqo = {qq: derive_policies(items, val0, TASK_TYPES, exclude=qq, n_boot=1000)[1].get(TASK_TYPES[qq])
            for qq in sorted({qq for _, qq in items})}
    print("  seed0 loqo decomposed", [qq for qq, v in loqo.items() if v])
    pq0 = derive_policies(items, val0, TASK_TYPES, n_boot=1000, seed=0)[0]
    test0 = set(split0["test"])
    m0 = evaluate(items, test0, lambda qq: pq0.get(qq, False))
    d0 = evaluate(items, test0, lambda qq: False)
    c0 = {k: cot[k] for k in m0}
    dc0 = evaluate(items, test0, lambda qq: True)
    for nm, o in (("direct", d0), ("cot", c0), ("decomp", dc0)):
        print("  seed0 p vs", nm, round(mcnemar_exact(sum(1 for k in m0 if m0[k] and not o[k]),
                                                    sum(1 for k in m0 if o[k] and not m0[k])), 4))

# 5 tools table
tool_rows = []
for m, recs, cs in (("cogito-8b", main318, ("decomp+declared", "decomp+tools")),
                    ("mistral-7b", main318, ("decomp+declared", "decomp+tools")),
                    (q, s160, ("decomp+declared", "decomp+tools"))):
    for c in cs:
        tool_rows.append(M.pair_row({"model": m, "condition": c, "baseline": "decomp"},
                                    M.outcomes(recs, m, c), M.outcomes(recs, m, "decomp")))
P("tools vs decomp (Qwen 32k)", M.holm(tool_rows), PK)
rs = [r for r in qwen32 if r["condition"] == "decomp+tools"]
print("qwen32 tools calls", sum(r.get("tool_calls") or 0 for r in rs),
      sum(1 for r in rs if (r.get("tool_calls") or 0) > 0))
P("declared vs tools32", [M.pair(**{}) if False else M.pair_row(
    {"c": "declared-tools"}, M.outcomes(s160, q, "decomp+declared"), M.outcomes(s160, q, "decomp+tools"))], PK)

# 6 temperature (Qwen T0.8 at 32k)
s_main = [r for r in main318 if r["file"] in S160] + qwen32
trows = []
for m, c, hot, cold in (("cogito-8b", "decomp", main318, t0), ("phi4-q4", "direct", s_main, t0s),
                        ("phi4-q4", "decomp", s_main, t0s), ("mistral-7b", "direct", s_main, t0s),
                        ("mistral-7b", "decomp", s_main, t0s), ("llama2-7b", "direct", s_main, t0s),
                        ("llama2-7b", "decomp", s_main, t0s), (q, "direct", s_main, t0s),
                        (q, "decomp", s_main, t0s)):
    trows.append(M.pair_row({"model": m, "condition": c + "@T0"}, M.outcomes(cold, m, c),
                            M.outcomes(hot, m, c)))
P("temperature (Qwen 32k)", M.holm(trows), PK)
for m in ("mistral-7b",):
    P("mistral decomp vs direct T0", [M.pair_row({"m": m}, M.outcomes(t0s, m, "decomp"),
                                                M.outcomes(t0s, m, "direct"))], PK)

# 7 efficiency Qwen 32k
eff = efficiency_table([r for r in s160 if r["model"] == q])
b = next(r for r in eff if r["condition"] == "direct")
for r in eff:
    r["lat_x"] = r["mean_latency_s"] / b["mean_latency_s"]
    r["tin_x"] = r["mean_tokens_in"] / b["mean_tokens_in"]
    r["tout_x"] = r["mean_tokens_out"] / b["mean_tokens_out"]
P("Qwen32 efficiency", eff, ["condition", "mean_llm_calls", "mean_tokens_in", "mean_tokens_out",
                             "mean_latency_s", "lat_x", "tin_x", "tout_x"])
print("dates", {c: min(str(r.get("timestamp"))[:10] for r in qwen32 if r["condition"] == c)
                for c in ("direct", "cot", "decomp", "decomp+tools")})

# 8 extended 32k
P("ext80 32k acc", M.acc_rows(ext80_32), ["condition", "n", "accuracy", "boot_low", "boot_high"])
P("ext80 32k mcnemar", M.holm([M.pair_row({"condition": c}, M.outcomes(ext80_32, q, c),
                                          M.outcomes(ext80_32, q, "direct"))
                               for c in ("cot", "decomp", "decomp+tools")]), PK)
byq = defaultdict(dict)
for r in accuracy_table(ext80_32, ("model", "condition", "question_index")):
    byq[r["condition"]][r["question_index"]] = f"{100 * r['accuracy']:.1f}({r['n']})"
P("ext80 32k per q", [{"c": c, **dict(sorted(v.items()))} for c, v in byq.items()])

# 9 ReAct vs Qwen32 (Holm over full react table)
rrows = []
for m in M.MODELS:
    ra = M.outcomes(react, m, "react+tools")
    for bb in ("direct", "cot", "decomp", "decomp+tools"):
        rrows.append(M.pair_row({"model": m, "baseline": bb}, ra, M.outcomes(s160, m, bb)))
P("react table (Qwen 32k)", M.holm(rrows), PK)

# 10 R1 vs Qwen32
rbase = reason + derive_mixed(reason)
rows = []
for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
    for c in ("decomp", "mixed"):
        rows.append(M.pair_row({"model": m, "condition": c, "baseline": "direct"},
                               M.outcomes(rbase, m, c), M.outcomes(rbase, m, "direct")))
for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
    for bb in ("direct", "cot"):
        rows.append(M.pair_row({"model": m, "condition": "direct", "baseline": f"qwen32:{bb}"},
                               M.outcomes(rbase, m, "direct"), M.outcomes(s160, q, bb)))
rows.append(M.pair_row({"model": "r1-32", "condition": "direct", "baseline": "r1-14 direct"},
                       M.outcomes(rbase, "deepseek-r1-32b", "direct"),
                       M.outcomes(rbase, "deepseek-r1-14b", "direct")))
rows.append(M.pair_row({"model": "r1-32", "condition": "direct", "baseline": "qwen react"},
                       M.outcomes(rbase, "deepseek-r1-32b", "direct"), M.outcomes(react, q, "react+tools")))
P("R1 table (Qwen 32k)", M.holm(rows), PK)
P("Qwen32 decomp/mixed vs direct", [M.pair_row({"c": c}, M.outcomes(s160, q, c), M.outcomes(s160, q, "direct"))
                                    for c in ("decomp", "mixed")], PK)
print("qwen32 react ctx check: react num_ctx", (react[0].get("generation_params") or {}).get("num_ctx"))
