"""Round-3 validity audit from results/judged_final (no new LLM calls).

    .venv/bin/python scripts/audit_round3.py  -> results/tables/t19_*..t23_*.{csv,md}, AUDIT_ROUND3.md

t19 tokens / truncation (Llama2 context), t20 deterministic re-scoring vs the LLM
judge, t21 trace-clustered permutation p-values, t22 learned-mixed summary,
t23 confounders per model. Qwen2.5 main cells = 32k (main_s160_c32k) + declared
(main_s160, already 32k), as in the paper.

Cluster permutation test: per trace t, d_t = sum over its paired questions of
(correct_a - correct_b); statistic T = sum_t d_t; null = independent sign flips of
whole-trace d_t (exchangeability of the two conditions within a trace);
p = (1 + #{|T*| >= |T|}) / (B + 1), B = 20000, numpy seed 20261213.
"""

import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_tables_rev2 as M  # noqa: E402
from make_tables import BOOT, OUT, S160, derive_mixed, pct  # noqa: E402

from netexplainer.evaluation.metrics import mcnemar_exact  # noqa: E402
from netexplainer.evaluation.routing import (  # noqa: E402
    TASK_TYPES, derive_policies, evaluate, load_split, make_split, pair_items)
from netexplainer.evaluation.stats import holm_adjust, ratio_bootstrap_ci, trace_clusters  # noqa: E402

B_PERM, SEED = 20000, 20261213
Q = "qwen2.5-32b"
MD = []  # sections of AUDIT_ROUND3.md


def save(name, rows, title):
    M.save(name, rows, title)
    MD.append((OUT / f"{name}.md").read_text())


# ----------------------------------------------------------------- data
main318 = M.load("main")
qwen8 = M.load("main_s160")
qwen32 = M.load("main_s160_c32k")
declared = [r for r in qwen8 if r["condition"] == "decomp+declared"]
qwenM = qwen32 + declared
react = M.load("react_s160a", "react_s160b", tag="react_s160")
reason = M.load("reason_s160a", "reason_s160b", tag="reason_s160")
ext160, ext80_32 = M.load("ext_s160"), M.load("ext_s80_c32k")
t0, t0s = M.load("temp0"), M.load("temp0_s160")
all318 = main318 + derive_mixed(main318)
s160 = [r for r in main318 if r["file"] in S160] + qwenM
s160 += derive_mixed(s160)
s160_8 = [r for r in main318 if r["file"] in S160] + qwen8
s160_8 += derive_mixed(s160_8)


def gp(r):
    return r.get("generation_params") or {}


# ================================================================= 1 tokens
LLAMA_CTX = 4096  # Ollama default num_ctx observed (prompts > 4096 cut to ~2051 tokens)


def pctl(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


rows = []
for grp, recs in (("main(318)", main318), ("main_s160_c32k", qwen32), ("main_s160(8k)", qwen8)):
    by = defaultdict(list)
    for r in recs:
        by[(r["model"], r["condition"])].append(r)
    for (m, c), rs in sorted(by.items()):
        ctx = gp(rs[0]).get("num_ctx") or LLAMA_CTX
        t = [r["tokens_in"] or 0 for r in rs]
        per_call = [(r["tokens_in"] or 0) / max(1, r["llm_calls"]) for r in rs]
        rows.append({"group": grp, "model": m, "condition": c, "n": len(rs),
                     "num_ctx_eff": ctx if gp(rs[0]).get("num_ctx") else f"{LLAMA_CTX} (Ollama default)",
                     "mean_tokens_in": round(st.mean(t)), "median": st.median(t), "p95": pctl(t, .95),
                     "max": max(t), "mean_per_call": round(st.mean(per_call)),
                     "n_gt_4096": sum(x > 4096 for x in t), "pct_gt_4096": round(100 * sum(x > 4096 for x in t) / len(t), 1),
                     "n_gt_ctx": sum(x > ctx for x in t),
                     "n_per_call_gt_ctx": sum(x > ctx for x in per_call),
                     "n_ge_4000": sum(x >= 4000 for x in t),
                     "mean_tokens_out": round(st.mean(r["tokens_out"] or 0 for r in rs), 1)})
save("t19_tokens_in", rows,
     "tokens_in per item (sum over calls; single-call strategies = prompt length) by model/condition. "
     "n_gt_ctx is exact only for single-call strategies (direct, cot); n_per_call_gt_ctx uses tokens_in/llm_calls")

# Llama2 truncation: per-trace prompt of Q1 direct, Llama2 (no Info column, default ctx) vs Mistral (Info, 32k)
tin = {m: {r["file"]: r["tokens_in"] for r in main318 if r["model"] == m and r["condition"] == "direct"
           and r["question_index"] == 1} for m in ("llama2-7b", "mistral-7b", "phi4-q4")}
npk = {r["file"]: r["n_packets"] for r in main318}
ratio = {f: tin["llama2-7b"][f] / tin["mistral-7b"][f] for f in tin["llama2-7b"]}
trunc_ratio = {f for f, x in ratio.items() if x <= 0.4}
# truncated = prompt cut by Ollama: Llama2 count pinned at ~2051 while the full-context prompt is far larger
TRUNC = {f for f in ratio if 2000 <= tin["llama2-7b"][f] <= 2100 and tin["mistral-7b"][f] > 5000}
near = {f for f in ratio if tin["llama2-7b"][f] >= 4000}
# items of every Llama2 cell whose trace is truncated, and accuracy split
lrows = []
for c in ("direct", "cot", "decomp", "decomp+tools", "mixed"):
    rs = [r for r in all318 if r["model"] == "llama2-7b" and r["condition"] == c]
    if not rs:
        continue
    a = [r["correct"] is True for r in rs if r["file"] in TRUNC]
    b = [r["correct"] is True for r in rs if r["file"] not in TRUNC]
    lrows.append({"condition": c, "n_trunc_items": len(a), "acc_trunc": round(100 * st.mean(a), 2),
                  "n_ok_items": len(b), "acc_not_trunc": round(100 * st.mean(b), 2),
                  "acc_all": round(100 * st.mean(a + b), 2)})


def cluster_perm(a, b, rng_seed=SEED, B=B_PERM):
    """Sign-flip permutation p on whole-trace differences of paired outcomes."""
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
    Ts = s @ v
    return float((1 + np.sum(np.abs(Ts) >= abs(T) - 1e-9)) / (B + 1))


def pr(label, a, b, **kw):
    r = M.pair_row(label, a, b, **kw)
    if r:
        r["p_cluster"] = cluster_perm(a, b)
    return r


def holm2(rows):
    rows = [r for r in rows if r]
    for r, p in zip(rows, holm_adjust([r["p_cluster"] for r in rows])):
        r["p_holm_cluster"] = p
    rows = M.holm(rows)
    for r in rows:
        r["changes_sig"] = (r["p_holm"] < 0.05) != (r["p_holm_cluster"] < 0.05)
    return rows


# CoT vs direct for Llama2 on non-truncated / truncated traces (paired, cluster p)
L = "llama2-7b"
sub = []
for lab, tr in (("all318", None), (f"not_truncated({318 - len(TRUNC)})", set(npk) - TRUNC),
                (f"truncated({len(TRUNC)})", TRUNC),
                ("llama2_prompt<2000", {f for f in npk if tin[L][f] < 2000})):
    for c, bse in (("cot", "direct"), ("decomp", "direct"), ("cot", "decomp")):
        sub.append(pr({"traces": lab, "model": L, "condition": c, "baseline": bse},
                      M.outcomes(all318, L, c, tr), M.outcomes(all318, L, bse, tr)))
sub = holm2(sub)
for r in lrows:
    r.update({"n_truncated_traces": len(TRUNC), "n_traces_ratio_le_0.4": len(trunc_ratio),
              "n_traces_llama2_prompt_ge_4000": len(near),
              "items_llama2_direct_ge_4000": sum(1 for r2 in main318 if r2["model"] == L
                                                 and r2["condition"] == "direct" and r2["tokens_in"] >= 4000)})
save("t19_llama2_truncation", lrows,
     "Llama2 (context small, Ollama default num_ctx=4096): Ollama truncates longer prompts to ~2051 tokens "
     "(keeps the END of the prompt, i.e. drops the instruction and the first packets). Truncated trace = Llama2 "
     "Q1 prompt in [2000,2100] tokens while Mistral's > 5000. Accuracy (%) on truncated vs other traces")
save("t19_llama2_cot_by_truncation", sub,
     "Llama2 CoT/decomp vs direct restricted to non-truncated traces: item McNemar and trace-cluster permutation, "
     "Holm over the table")

# single-call cells: prompt + generated tokens beyond the context window (generation cut / context shift)
ov = []
by = defaultdict(list)
for r in main318 + qwenM + reason + t0s:
    if r["condition"] in ("direct", "cot"):
        by[(r["model"], r["condition"], gp(r).get("temperature"))].append(r)
for (m, c, temp), rs in sorted(by.items(), key=str):
    ctx = gp(rs[0]).get("num_ctx") or LLAMA_CTX
    o = [r for r in rs if (r["tokens_in"] or 0) + (r["tokens_out"] or 0) > ctx]
    ov.append({"model": m, "condition": c, "temperature": temp, "n": len(rs), "num_ctx": ctx,
               "n_in_plus_out_gt_ctx": len(o),
               "acc_those": round(100 * st.mean([r["correct"] is True for r in o]), 1) if o else None,
               "acc_rest": round(100 * st.mean([r["correct"] is True for r in rs if r not in o]), 1)})
save("t19_ctx_overflow", ov, "Single-call cells: items whose prompt + output exceed num_ctx (Llama2: 4096)")

# tokens per packet: OLS of Q1 direct prompt tokens on n_packets (only non-truncated prompts)
tp = []
for m in ("llama2-7b", "mistral-7b", "phi4-q4", "cogito-8b"):
    xs = [(npk[r["file"]], r["tokens_in"]) for r in main318 if r["model"] == m and r["condition"] == "direct"
          and r["question_index"] == 1 and not (m == L and r["file"] in TRUNC)]
    x, y = np.array([a for a, _ in xs], float), np.array([b for _, b in xs], float)
    slope, icpt = np.polyfit(x, y, 1)
    tp.append({"model": m, "context": "small (no Info)" if m == L else "big (Info column)",
               "n_traces": len(xs), "tokens_per_packet_ols": round(float(slope), 1), "intercept": round(float(icpt)),
               "median_tokens_per_packet": round(float(np.median((y - icpt) / x)), 1),
               "mean_prompt_tokens": round(float(y.mean())), "mean_packets": round(float(x.mean()), 1),
               "max_prompt_tokens": int(y.max())})
qx = [(npk[r["file"]], r["tokens_in"]) for r in qwen32 if r["condition"] == "direct" and r["question_index"] == 1]
x, y = np.array([a for a, _ in qx], float), np.array([b for _, b in qx], float)
slope, icpt = np.polyfit(x, y, 1)
tp.append({"model": Q, "context": "big (Info column)", "n_traces": len(qx),
           "tokens_per_packet_ols": round(float(slope), 1), "intercept": round(float(icpt)),
           "median_tokens_per_packet": round(float(np.median((y - icpt) / x)), 1),
           "mean_prompt_tokens": round(float(y.mean())), "mean_packets": round(float(x.mean()), 1),
           "max_prompt_tokens": int(y.max())})
save("t19_tokens_per_packet", tp,
     "Real tokens per packet (slope of Q1 direct prompt tokens on packets). Paper: '30 words ~ 24 tokens' "
     "(note 30 words at 0.75 words/token = 40 tokens, not 24)")

# ================================================================= 2 deterministic scorer
NUM = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d.])|(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
IP4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IP6 = re.compile(r"(?<![\w:])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}(?![\w:])")
CUE = re.compile(r"final answer|the answer is|answer\s*:|answer is|\\boxed\{", re.I)
CONCL = re.compile(r"therefore|thus|hence|\bso\b|in summary|in conclusion|in total|overall|final|"
                   r"approximately|roughly|≈|=", re.I)
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WRE = re.compile(r"\b(" + "|".join(WORDS) + r")\b", re.I)
ZERO = re.compile(r"\b(?:there (?:are|is|were) no|none\b|no (?:tcp|dns|packets?|source|ips?|such|rst|syn|"
                  r"queries|query)|not any|not (?:explicitly )?(?:present|shown|found|observed|seen|set))", re.I)
NEG14 = re.compile(r"\bnone\b|\bno (?:host|ip|single|such|source)|\bnot? (?:any|find|identify)|"
                   r"there (?:is|are) no|does not|doesn't|do not", re.I)
PROTO = re.compile(r"\b(icmpv6|icmp|tcp|udp)\b", re.I)
PRED = re.compile(r"predomin|dominat|most|majority|prevalent|primar|main", re.I)
NUMERIC = {1, 2, 4, 5, 7, 8, 9, 11, 12, 15}
SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _f(s):
    return float(s.replace(",", ""))


def clean(text):
    t = IP4.sub(" <IP> ", text or "")
    t = IP6.sub(" <IP> ", t)
    return WRE.sub(lambda m: str(WORDS[m.group(1).lower()]), t)


def nums(text, q):
    """[(pos, value)] numbers of a cleaned text (+0 for 'there are no ...' in count questions)."""
    out = [(m.start(), _f(m.group())) for m in NUM.finditer(text)]
    if q in (11, 12, 15):
        out += [(m.start(), 0.0) for m in ZERO.finditer(text)]
    return sorted(out)


def close(x, g, tol=0.01):
    return abs(x - g) <= max(0.01, tol * abs(g))


NEGALL = re.compile(r"\bnone\b|\bno (?:host|single host|port scan)|\bno (?:ip|icmp|tcp|udp|communicat|packets?|traffic|such|valid|data)|"
                    r"not (?:possible|applicable|defined|be (?:calculated|determined|computed))|cannot|can't|"
                    r"undefined|only (?:one|1|a single) packet|n/a|there (?:are|is|were) no|does not contain|"
                    r"division by zero|zero duration", re.I)


def negative(raw):
    """Ground truth 'No IP communications found' / 'No ICMP...' / 'only one packet': the answer must say so."""
    ss = [s for s in SENT.split(raw.strip()) if s.strip()] or [""]
    tail = " ".join(ss[-2:])
    n_any = bool(NEGALL.search(raw))
    return (bool(NEGALL.search(tail)), bool(NEGALL.search(ss[0]) or NEGALL.search(ss[-1])), n_any,
            bool(NEGALL.search(ss[0]) or NEGALL.search(ss[-1])))


def after_cue(text, finder):
    cues = list(CUE.finditer(text))
    if not cues:
        return None
    seg = text[cues[-1].end(): cues[-1].end() + 120]
    v = finder(seg)
    return v[0] if v else None


def concl_sentence(text, has):
    """Last sentence with a conclusion cue that contains a candidate, else the first with a candidate."""
    ss = [s for s in SENT.split(text) if s.strip()]
    cs = [s for s in ss if CONCL.search(s) and has(s)]
    if cs:
        return cs[-1]
    cs = [s for s in ss if has(s)]
    return cs[0] if cs else None


def score(r):
    """(strict_last, strict_concl, lax, concl_5pct) for one record; None if not scorable."""
    q, raw, gt = r["question_index"], r.get("final_answer") or "", str(r.get("ground_truth") or "")
    if not raw.strip():
        return (False, False, False, False)
    if gt.startswith(("No ", "There is only one packet")):
        return negative(raw)
    low = raw.lower()
    if q in NUMERIC:
        try:
            g = _f(gt)
        except ValueError:
            return None
        t = clean(raw)
        ns = nums(t, q)
        if not ns:
            return (False, False, False, False)
        cue = after_cue(t, lambda s: [v for _, v in nums(s, q)])
        last = cue if cue is not None else ns[-1][1]
        s = concl_sentence(t, lambda s: bool(nums(s, q)))
        cn = cue if cue is not None else (nums(s, q)[-1][1] if s and CONCL.search(s) else nums(s, q)[0][1])
        return (close(last, g), close(cn, g), any(close(v, g) for _, v in ns), close(cn, g, 0.05))
    if q in (3, 13):
        gs = {x.strip().lower() for x in gt.split(" or ")}
        ips = [m.group().lower() for m in IP4.finditer(raw)] + [m.group().lower() for m in IP6.finditer(raw)]
        ips = [i for i in ips if i.count(":") >= 2 or "." in i]
        if not ips:
            return (False, False, False, False)
        cue = after_cue(low, lambda s: [m.group() for m in IP4.finditer(s)] + [m.group() for m in IP6.finditer(s)])
        last = cue or [m.group().lower() for m in sorted(list(IP4.finditer(raw)) + list(IP6.finditer(raw)),
                                                         key=lambda m: m.start())][-1]
        s = concl_sentence(raw, lambda s: bool(IP4.search(s) or IP6.search(s)))
        m0 = sorted(list(IP4.finditer(s or "")) + list(IP6.finditer(s or "")), key=lambda m: m.start())
        cn = cue or (m0[0].group().lower() if m0 else last)
        return (last in gs, cn in gs, any(i in gs for i in ips), cn in gs)
    if q == 6:
        g = gt.strip().lower()
        norm = lambda p: "icmp" if p.lower().startswith("icmp") else p.lower()  # noqa: E731
        ps = [norm(m.group()) for m in PROTO.finditer(raw)]
        if not ps:
            return (False, False, False, False)
        ss = [s for s in SENT.split(raw) if PRED.search(s) and PROTO.search(s)]
        last = norm(PROTO.search(ss[-1]).group()) if ss else ps[-1]
        cn = norm(PROTO.search(ss[0]).group()) if ss else ps[0]
        return (last == g, cn == g, g in ps, cn == g)
    if q == 10:
        try:
            gs = {int(x) for x in gt.split(" or ")}
        except ValueError:
            return None
        t = clean(raw)
        ports = [int(m.group(1)) for m in re.finditer(r"port\s*(?:number\s*)?[:#]?\s*[*`]*(\d+)", t, re.I)]
        allv = [v for _, v in nums(t, q)]
        cue = after_cue(t, lambda s: [v for _, v in nums(s, q)])
        last = cue if cue is not None else (ports[-1] if ports else (allv[-1] if allv else None))
        cn = cue if cue is not None else (ports[0] if ports else (allv[0] if allv else None))
        return (last in gs, cn in gs, any(v in gs for v in allv), cn in gs)
    if q == 14:
        neg_any = bool(NEG14.search(raw))
        first = SENT.split(raw.strip())[0]
        ips = {m.group().lower() for m in IP4.finditer(raw)}
        if gt.strip().lower() == "none":
            return negative(raw)
        gs = {x.strip().lower() for x in gt.split(" or ")}
        ok_s = gs <= ips and not NEG14.search(first)
        return (ok_s, ok_s, bool(gs & ips), ok_s)
    return None


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def det_rows(recs, setname):
    by = defaultdict(list)
    for r in recs:
        s = score(r)
        if s is None or r.get("correct") is None:
            continue
        by[(r["model"], r["condition"])].append((r, s))
    out = []
    for (m, c), xs in sorted(by.items()):
        j = [r["correct"] is True for r, _ in xs]
        row = {"set": setname, "model": m, "condition": c, "n": len(xs), "acc_judge": 100 * st.mean(j)}
        for k, name in enumerate(("last", "concl", "lax", "concl5")):
            d = [s[k] for _, s in xs]
            row[f"acc_{name}"] = 100 * st.mean(d)
            row[f"agree_{name}"] = 100 * st.mean([x == y for x, y in zip(j, d)])
            row[f"kappa_{name}"] = round(kappa(j, d), 3)
            row[f"judgeYES_detNO_{name}"] = 100 * st.mean([x and not y for x, y in zip(j, d)])
            row[f"judgeNO_detYES_{name}"] = 100 * st.mean([y and not x for x, y in zip(j, d)])
        out.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
    return out


DETSETS = (("core318", [r for r in main318 if r["condition"] in ("direct", "cot", "decomp", "decomp+tools",
                                                                 "decomp+declared")]),
           ("core_s160_qwen32k", [r for r in qwenM]),
           ("react_s160", react), ("reason_s160", reason),
           ("ext_s160", ext160), ("ext_s80_qwen32k", ext80_32))
drows = []
for name, recs in DETSETS:
    drows += det_rows(recs, name)
save("t20_judge_vs_deterministic", drows,
     "LLM judge vs deterministic scorer. last = number/IP after 'answer is|final answer|answer:|\\boxed' if "
     "present else the LAST number/IP of the answer; concl = cue, else last number of the last 'conclusion' "
     "sentence (therefore/thus/so/total/=...), else first number of the first sentence with one; lax = ANY "
     "number/IP of the answer equal to the ground truth; concl5 = concl with 5% tolerance. Numeric match: "
     "|x-g| <= max(0.01, 1%|g|). Negative ground truths ('No IP communications found', 'No ICMP...', 'only one "
     "packet'): a negation/impossibility phrase in the last two sentences (last), first/last sentence (concl) or "
     "anywhere (lax). Q6: protocol "
     "of the sentence with predominat*/most/majority (last/first such sentence) vs any mention. Q14 approximate")

# pooled by strategy (core)
pool = []
core = [(r, score(r)) for r in [r for r in main318] + qwenM if r.get("correct") is not None]
core = [(r, s) for r, s in core if s is not None]
for c in ("direct", "cot", "decomp", "decomp+tools", "decomp+declared"):
    xs = [(r, s) for r, s in core if r["condition"] == c]
    j = [r["correct"] is True for r, _ in xs]
    row = {"condition": c, "n": len(xs), "acc_judge": round(100 * st.mean(j), 2)}
    for k, nm in enumerate(("last", "concl", "lax", "concl5")):
        d = [s[k] for _, s in xs]
        row[f"acc_{nm}"] = round(100 * st.mean(d), 2)
        row[f"kappa_{nm}"] = round(kappa(j, d), 3)
        row[f"judgeYES_detNO_{nm}"] = round(100 * st.mean([x and not y for x, y in zip(j, d)]), 2)
        row[f"judgeNO_detYES_{nm}"] = round(100 * st.mean([y and not x for x, y in zip(j, d)]), 2)
    pool.append(row)
save("t20_judge_bias_by_strategy", pool,
     "Judge leniency by strategy, all core items (4 models x 318 + Qwen 32k x 160): % judge YES & deterministic NO")

# per question disagreements (core, concl criterion)
pq, ex = [], defaultdict(list)
for qi in range(1, 10):
    xs = [(r, s) for r, s in core if r["question_index"] == qi]
    yn = [(r, s) for r, s in xs if r["correct"] is True and not s[1]]
    ny = [(r, s) for r, s in xs if r["correct"] is not True and s[1]]
    j = [r["correct"] is True for r, _ in xs]
    pq.append({"question": f"Q{qi}", "n": len(xs), "acc_judge": round(100 * st.mean(j), 1),
               "acc_concl": round(100 * st.mean([s[1] for _, s in xs]), 1),
               "acc_lax": round(100 * st.mean([s[2] for _, s in xs]), 1),
               "kappa_concl": round(kappa(j, [s[1] for _, s in xs]), 3),
               "judgeYES_detNO": len(yn), "judgeNO_detYES": len(ny),
               "judgeYES_detNO_lax": sum(1 for r, s in xs if r["correct"] is True and not s[2]),
               **{f"YESNO_{c}": sum(1 for r, _ in yn if r["condition"] == c) for c in ("direct", "cot", "decomp")}})
    for r, s in yn[:400]:
        ex[qi].append(r)
save("t20_disagreement_per_question", pq, "Judge vs deterministic (concl) per question, core items")
exrows = []
rng = np.random.default_rng(SEED)
for qi in sorted(range(1, 10), key=lambda q: -pq[q - 1]["judgeYES_detNO"])[:5]:
    cands = [r for r, s in core if r["question_index"] == qi and r["correct"] is True and not s[2]]
    if not cands:
        cands = ex[qi]
    r = cands[int(rng.integers(len(cands)))]
    exrows.append({"q": f"Q{qi}", "model": r["model"], "condition": r["condition"], "gt": r["ground_truth"][:40],
                   "answer_tail": re.sub(r"\s+", " ", (r["final_answer"] or "")[-160:])})
save("t20_disagreement_examples", exrows,
     "Examples (random, seed fixed) of judge=YES while NO ground-truth number/IP/protocol appears anywhere "
     "in the answer (lax criterion), the 5 questions with most judge-YES/det-NO")

# ranking + paired tests under each scorer
rank = []
for name, recs, models in (("318", main318, M.MODELS[:4]), ("s160", s160, M.MODELS)):
    sc = {}
    for r in recs:
        s = score(r)
        if s is not None and r.get("correct") is not None:
            sc[(r["model"], r["condition"], r["file"], r["question_index"])] = (r["correct"] is True,) + tuple(s)
    for m in models:
        row = {"set": name, "model": m}
        for k, nm in enumerate(("judge", "last", "concl", "lax", "concl5")):
            o = {c: {(f, qq): v[k] for (mm, cc, f, qq), v in sc.items() if mm == m and cc == c}
                 for c in ("direct", "cot", "decomp")}
            acc = {c: 100 * st.mean(o[c].values()) for c in o if o[c]}
            row[f"{nm}_order"] = " > ".join(sorted(acc, key=lambda c: -acc[c]))
            for c in ("cot", "decomp"):
                row[f"{nm}_{c}_minus_direct"] = round(acc[c] - acc["direct"], 2)
                row[f"{nm}_{c}_p_cluster"] = round(cluster_perm(o[c], o["direct"], B=5000), 4)
        rank.append(row)
save("t20_ranking_by_scorer", rank,
     "Ranking direct/CoT/decomp per model under the judge and the deterministic scorers (diff pp vs direct, "
     "trace-cluster permutation p with 5000 sign flips, unadjusted)")

# ================================================================= 3 clustered p-values
fams = {}
T7 = ("cot", "decomp", "decomp+declared", "decomp+tools", "mixed", "mixed+declared", "mixed+tools")
for setname, recs, models in (("318", all318, M.MODELS[:4]), ("s160", s160, M.MODELS)):
    fams[f"T7_vs_direct_{setname}"] = [pr({"set": setname, "model": m, "condition": c, "baseline": "direct"},
                                          M.outcomes(recs, m, c), M.outcomes(recs, m, "direct"))
                                       for m in models for c in T7]
fams["cot_vs_decomp"] = [pr({"model": m, "condition": "cot", "baseline": "decomp"},
                            M.outcomes(all318 if m != Q else s160, m, "cot"),
                            M.outcomes(all318 if m != Q else s160, m, "decomp")) for m in M.MODELS]
tool = []
for m, recs in (("cogito-8b", main318), ("mistral-7b", main318), (Q, s160)):
    for c in ("decomp+declared", "decomp+tools"):
        tool.append(pr({"model": m, "condition": c, "baseline": "decomp"}, M.outcomes(recs, m, c),
                       M.outcomes(recs, m, "decomp")))
fams["T10_tools_vs_decomp"] = tool
fams["T11_react"] = [pr({"model": m, "condition": "react+tools", "baseline": b},
                        M.outcomes(react, m, "react+tools"), M.outcomes(s160, m, b))
                     for m in M.MODELS for b in ("direct", "cot", "decomp", "decomp+tools")]
rbase = reason + derive_mixed(reason)
r1 = []
for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
    for c in ("decomp", "mixed"):
        r1.append(pr({"model": m, "condition": c, "baseline": f"{m}:direct"},
                     M.outcomes(rbase, m, c), M.outcomes(rbase, m, "direct")))
for m in ("deepseek-r1-14b", "deepseek-r1-32b"):
    for b in ("direct", "cot"):
        r1.append(pr({"model": m, "condition": "direct", "baseline": f"{Q}:{b}"},
                     M.outcomes(rbase, m, "direct"), M.outcomes(s160, Q, b)))
r1.append(pr({"model": "deepseek-r1-32b", "condition": "direct", "baseline": "deepseek-r1-14b:direct"},
             M.outcomes(rbase, "deepseek-r1-32b", "direct"), M.outcomes(rbase, "deepseek-r1-14b", "direct")))
r1.append(pr({"model": "deepseek-r1-32b", "condition": "direct", "baseline": f"{Q}:react+tools"},
             M.outcomes(rbase, "deepseek-r1-32b", "direct"), M.outcomes(react, Q, "react+tools")))
fams["T_R1"] = r1
s_main = [r for r in main318 if r["file"] in S160] + qwenM
temp = []
for m, c, hot, cold in (("cogito-8b", "decomp", main318, t0), ("phi4-q4", "direct", s_main, t0s),
                        ("phi4-q4", "decomp", s_main, t0s), ("mistral-7b", "direct", s_main, t0s),
                        ("mistral-7b", "decomp", s_main, t0s), ("llama2-7b", "direct", s_main, t0s),
                        ("llama2-7b", "decomp", s_main, t0s), (Q, "direct", s_main, t0s),
                        (Q, "decomp", s_main, t0s)):
    temp.append(pr({"model": m, "condition": f"{c}@T0", "baseline": f"{c}@T0.8"},
                   M.outcomes(cold, m, c), M.outcomes(hot, m, c)))
fams["T11_temperature"] = temp
ctx = []
ext80 = M.load("ext_s80")
for setname, r8, r32 in (("core_s160", qwen8, qwen32), ("ext_s80", ext80, ext80_32)):
    for c in ("direct", "cot", "decomp", "decomp+tools"):
        ctx.append(pr({"set": setname, "model": Q, "condition": f"{c}@32k", "baseline": f"{c}@8k"},
                      M.outcomes(r32, Q, c), M.outcomes(r8, Q, c)))
fams["Qwen_32k_vs_8k"] = ctx
for name, recs in (("phi4", [r for r in ext160 if r["model"] == "phi4-q4"]),
                   ("cogito", [r for r in ext160 if r["model"] == "cogito-8b"]),
                   ("mistral", [r for r in ext160 if r["model"] == "mistral-7b"]), ("qwen32k", ext80_32)):
    m = recs[0]["model"]
    fams[f"T13_extended_{name}"] = [pr({"model": m, "condition": c, "baseline": "direct"},
                                       M.outcomes(recs, m, c), M.outcomes(recs, m, "direct"))
                                    for c in sorted({r["condition"] for r in recs}) if c != "direct"]
allp = []
for fam, rows in fams.items():
    allp += [{"family": fam, **r} for r in holm2(rows)]
keep = ("family", "set", "model", "condition", "baseline", "pairs", "acc_baseline", "acc_condition", "diff_pp",
        "diff_low", "diff_high", "p_value", "p_cluster", "p_holm", "p_holm_cluster", "changes_sig")
save("t21_cluster_pvalues", [{k: r.get(k) for k in keep} for r in allp],
     f"Item-level exact McNemar (p_value, p_holm = as in the paper) vs trace-cluster sign-flip permutation "
     f"(p_cluster, B={B_PERM}, seed {SEED}; p_holm_cluster), Holm within each family; diff CI = trace bootstrap. "
     f"changes_sig = significance at 0.05 after Holm differs")

# ================================================================= 4 learned mixed summary
packets = {r["file"]: r["n_packets"] for r in main318}
split0 = load_split(OUT / "split_30_70.json", packets)
lm, gain_rows = [], []
for model in ("llama2-7b", "mistral-7b", "cogito-8b", "phi4-q4", Q):
    for dec in ("decomp", "decomp+tools"):
        recs = s160 if model == Q else main318
        items, _ = pair_items(recs, model, "direct", dec)
        if not items or (model in ("llama2-7b", "phi4-q4") and dec == "decomp+tools"):
            continue
        cot = {(r["file"], r["question_index"]): r.get("correct") is True for r in recs
               if r["model"] == model and r["condition"] == "cot"}
        acc = defaultdict(list)
        per_tr = {k: defaultdict(list) for k in ("direct", "cot", "loqo_direct")}
        for seed in range(10):
            sp = make_split(packets, seed=seed)
            val, test = set(sp["validation"]), set(sp["test"])
            pq_ = derive_policies(items, val, TASK_TYPES, n_boot=100, seed=seed)[0]
            loqo = {q: derive_policies(items, val, TASK_TYPES, exclude=q, n_boot=100, seed=seed)[1]
                    .get(TASK_TYPES[q]) for q in {q for _, q in items}}
            o = {"direct": evaluate(items, test, lambda q: False),
                 "learned": evaluate(items, test, lambda q: pq_.get(q, False)),
                 "loqo": evaluate(items, test, lambda q: bool(loqo.get(q)))}
            o["cot"] = {k: cot[k] for k in o["direct"]}
            for k, v in o.items():
                acc[k].append(100 * sum(v.values()) / len(v))
            for ref, a, b in (("direct", "learned", "direct"), ("cot", "learned", "cot"),
                              ("loqo_direct", "loqo", "direct")):
                d = defaultdict(float)
                for (f, q) in o["direct"]:
                    d[f] += float(o[a][(f, q)]) - float(o[b][(f, q)])
                for f, v in d.items():
                    per_tr[ref][f].append(v)
        row = {"model": model, "tools": dec != "decomp", "learned_acc": round(st.mean(acc["learned"]), 1)}
        for ref, a in (("direct", "learned"), ("cot", "learned"), ("loqo_direct", "loqo")):
            b = "direct" if ref == "loqo_direct" else ref
            g = [x - y for x, y in zip(acc[a], acc[b])]
            # per-trace mean over the splits where the trace is in test; pooled gain + cluster test
            D = {f: st.mean(v) for f, v in per_tr[ref].items()}
            cl = [(D[f], 9) for f in sorted(D)]
            lo, hi = ratio_bootstrap_ci(cl, BOOT)
            v = np.array([D[f] for f in sorted(D)])
            rng = np.random.default_rng(SEED)
            s = rng.integers(0, 2, size=(B_PERM, len(v)), dtype=np.int8) * 2 - 1
            p = float((1 + np.sum(np.abs(s @ v) >= abs(v.sum()) - 1e-9)) / (B_PERM + 1)) if v.any() else 1.0
            row.update({f"gain_{ref}_mean": round(st.mean(g), 2), f"gain_{ref}_sd": round(st.pstdev(g), 2),
                        f"gain_{ref}_min": round(min(g), 2), f"gain_{ref}_max": round(max(g), 2),
                        f"gain_{ref}_pooled_ci": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                        f"gain_{ref}_p_cluster": round(p, 5)})
        lm.append(row)
for r, p in zip(lm, holm_adjust([r["gain_direct_p_cluster"] for r in lm])):
    r["gain_direct_p_holm"] = round(p, 5)
for r, p in zip(lm, holm_adjust([r["gain_cot_p_cluster"] for r in lm])):
    r["gain_cot_p_holm"] = round(p, 5)
save("t22_learned_mixed_summary", lm,
     "Learned mixed (per-question policy) vs direct / CoT on the same test items, 10 splits (seeds 0-9, as "
     "routing_learned.py; Qwen 32k). min/max over splits; pooled_ci = trace bootstrap of the per-trace mean gain "
     "(each trace averaged over the splits where it is in test); p_cluster = sign-flip permutation of those "
     "per-trace gains (conditional on the learned policies), Holm over the 8 configurations; loqo = "
     "leave-one-question-out per-type policy")
g = [r["gain_direct_mean"] for r in lm]
gc = [r["gain_cot_mean"] for r in lm]
save("t22_learned_mixed_headline", [{
    "configs": len(lm), "gain_vs_direct_median": round(st.median(g), 2), "gain_vs_direct_min": min(g),
    "gain_vs_direct_max": max(g), "n_gain_direct_p_holm_lt_0.05": sum(r["gain_direct_p_holm"] < 0.05 for r in lm),
    "gain_vs_cot_median": round(st.median(gc), 2), "gain_vs_cot_min": min(gc), "gain_vs_cot_max": max(gc),
    "n_above_cot": sum(x > 0 for x in gc),
    "loqo_gain_vs_direct_range": f"{min(r['gain_loqo_direct_mean'] for r in lm)} to "
                                 f"{max(r['gain_loqo_direct_mean'] for r in lm)}"}],
     "Headline numbers for the abstract (learned mixed)")

# ================================================================= 5 confounders
SPEC = {"llama2-7b": ("small", None, "-"), "mistral-7b": ("big", 32768, "-"), "cogito-8b": ("big", 32000, "reasoning=True"),
        "phi4-q4": ("big", 16000, "-"), Q: ("big", 32768, "-"), "deepseek-r1-14b": ("big", 16384, "reasoning=True"),
        "deepseek-r1-32b": ("big", 16384, "reasoning=True")}
conf = []
allrecs = main318 + qwenM + reason + react
for m in SPEC:
    rs = [r for r in allrecs if r["model"] == m]
    cells = defaultdict(set)
    for r in rs:
        g_ = gp(r)
        cells["max_tokens"].add(str(g_.get("max_tokens")))
        cells["num_ctx"].add(str(g_.get("num_ctx")))
        cells["temperature"].add(str(g_.get("temperature")))
    to = {c: st.mean(r["tokens_out"] or 0 for r in rs if r["condition"] == c) for c in ("direct", "cot")
          if any(r["condition"] == c for r in rs)}
    dr = [r for r in rs if r["condition"] == "direct"]
    conf.append({"model": m, "context_render": SPEC[m][0], "num_ctx_registry": SPEC[m][1],
                 "num_ctx_rows": "/".join(sorted(cells["num_ctx"])), "max_tokens_rows": "/".join(sorted(cells["max_tokens"])),
                 "temperature_rows": "/".join(sorted(cells["temperature"])) + " (None = Ollama default 0.8)",
                 "models.py_extra": SPEC[m][2],
                 "thinking_effective": ("no (langchain-ollama 0.2.3 ignores 'reasoning'; cogito template has no "
                                        "thinking support)" if m == "cogito-8b" else
                                        "server-side <think> (stripped from content, counted in tokens_out)"
                                        if m.startswith("deepseek") else "n/a"),
                 "tokens_out_direct": round(to.get("direct", float("nan")), 1),
                 "tokens_out_direct_median": st.median(r["tokens_out"] or 0 for r in dr) if dr else None,
                 "tokens_out_cot": round(to["cot"], 1) if "cot" in to else None,
                 "think_tag_in_answers": sum("<think>" in (r.get("final_answer") or "") for r in rs),
                 "ollama_version_in_rows": "not recorded",
                 "campaign_dates": f"{min(str(r['timestamp'])[:10] for r in rs)}..{max(str(r['timestamp'])[:10] for r in rs)}"})
save("t23_confounders", conf,
     "Per-model confounders from the result rows and repo/netexplainer/llm/models.py (all cells incl. ReAct/R1). "
     "Ollama server version is not stored in the rows (server README: 0.20.x)")

LOG = M.LOG
(OUT / "AUDIT_ROUND3.md").write_text("# Round-3 audit (generated by repo/scripts/audit_round3.py)\n\n"
                                     + __doc__ + "\n\n" + "\n\n".join(MD))
print("\n".join(LOG))
