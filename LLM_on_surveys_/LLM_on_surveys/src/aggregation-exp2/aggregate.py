import os, re, json, itertools, math
from collections import defaultdict, Counter, OrderedDict
from pathlib import Path

import numpy as np
from scipy.stats import shapiro
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from config import OUT, INPUT_DIR, QUESTION_TYPES, BAYES_A, BAYES_B, BAYES_THRESHOLD
from parsers import build_run_level_answers
from gsa import call_gsa_api

smooth = SmoothingFunction().method1

# ---------- Utility ----------
def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

def plurality(values):
    return Counter(values).most_common(1)[0][0] if values else None

def majority_op(x, y, z):
    if x == y or x == z:
        return x
    return y

def minority_op(x, y, z):
    if x == y:
        return z
    if y == z:
        return x
    if x == z:
        return y
    return x

def generate_triplets(lst):
    return list(itertools.combinations(lst, 3))

def aggregate_non_dictatorial(responses, domain_values):
    # Supportive, issue-wise majority/minority operation over feasible values
    if len(responses) < 3:
        return Counter(responses).most_common(1)[0][0]
    support_maj = support_min = True
    for x, y, z in generate_triplets(responses):
        if majority_op(x, y, z) not in domain_values:
            support_maj = False
        if minority_op(x, y, z) not in domain_values:
            support_min = False
    if support_maj:
        op = majority_op
    elif support_min:
        op = minority_op
    else:
        return Counter(responses).most_common(1)[0][0]
    agg = responses[0]
    for r in responses[1:]:
        agg = op(agg, r, r)
    return agg

def likert_numbers(texts):
    nums = []
    for t in texts:
        m = re.search(r"\d+", str(t))
        if m:
            nums.append(int(m.group()))
    return nums

def text_to_optionset(t):
    return tuple(sorted(x.strip() for x in re.split(r'[;,]', str(t)) if x.strip()))

def tokens(s):
    return re.findall(r"\w+", s.lower())

# ---------- Load run-level answers & raw distributions ----------
def load_all():
    run_level = build_run_level_answers(Path(INPUT_DIR), OUT["run_level"])
    distributions = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for model, runs in run_level.items():
        for run, qmap in runs.items():
            for Q, per in qmap.items():
                for pid, txt in per.items():
                    distributions[model][Q][int(pid)][txt] += 1
    for model, qs in distributions.items():
        out = OrderedDict()
        for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
            out[Q] = OrderedDict((str(pid), dict(qs[Q][pid])) for pid in sorted(qs[Q]))
        write_json(OUT["distributions_raw"] / f"{model}_dist.json", out)
    return run_level, distributions

# ---------- Metrics on raw distributions ----------
def compute_raw_metrics(distributions):
    for model, qs in distributions.items():
        raw_metrics = OrderedDict()
        for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
            base = Q.split('.',1)[0]
            qtype = QUESTION_TYPES.get(Q) or QUESTION_TYPES.get(base, 'categorical')
            for pid, ctr in qs[Q].items():
                vals = list(ctr.elements())
                N = len(vals)
                m = {}
                if N == 0:
                    raw_metrics[f"{Q}.{pid}"] = m; continue
                if qtype == 'categorical':
                    freq = Counter(vals)
                    mode, mc = freq.most_common(1)[0]
                    pairs = list(itertools.combinations(vals, 2))
                    em = [1.0 if a == b else 0.0 for a, b in pairs]
                    m = {
                        'mode': mode,
                        'frequency_table': dict(freq),
                        'distribution': {c: cnt/N for c, cnt in freq.items()},
                        'consistency': mc/N,
                        'diversity': len(freq),
                        'exact_match_agreement': float(np.mean(em)) if em else None
                    }
                elif qtype == 'multiple':
                    picks = [text_to_optionset(t) for t in vals]
                    opts = sorted({o for b in picks for o in b})
                    vecs = [[1 if o in b else 0 for o in opts] for b in picks]
                    hs = [sum(a==b for a,b in zip(v1,v2))/len(v1) for v1,v2 in itertools.combinations(vecs,2)]
                    oc = Counter(itertools.chain.from_iterable(picks))
                    m = {
                        'hamming_similarity': float(np.mean(hs)) if hs else None,
                        'option_counts': dict(oc),
                        'option_distribution': {o: oc[o]/N for o in opts},
                        'cooccurrence': {f"{i}|{j}": sum(1 for b in picks if i in b and j in b)
                                         for i,j in itertools.combinations(opts,2)},
                        'cardinality_distribution': dict(Counter(len(b) for b in picks))
                    }
                elif qtype == 'likert':
                    iv = likert_numbers(vals)
                    if iv:
                        arr = np.array(iv)
                        m = {
                            'mean': float(arr.mean()),
                            'median': float(np.median(arr)),
                            'mode': Counter(iv).most_common(1)[0][0],
                            'std_dev': float(arr.std(ddof=1)) if len(arr)>1 else 0.0,
                            'shapiro_p': float(shapiro(iv).pvalue) if len(iv)>=3 and arr.std()>0 else None
                        }
                    else:
                        m = {k: None for k in ['mean','median','mode','std_dev','shapiro_p']}
                else:
                    toksets = [set(tokens(t)) for t in vals]
                    js = [len(a&b)/len(a|b) if a|b else 0 for a,b in itertools.combinations(toksets,2)]
                    mode_text = Counter(vals).most_common(1)[0][0]
                    bleus = [sentence_bleu([tokens(mode_text)], tokens(t), smoothing_function=smooth) for t in vals]
                    uni, bi = Counter(), Counter()
                    for t in vals:
                        tok = tokens(t)
                        uni.update(tok)
                        bi.update(zip(tok, tok[1:]))
                    m = {
                        'avg_lexical_jaccard': float(np.mean(js)) if js else None,
                        'avg_bleu_against_mode': float(np.mean(bleus)),
                        'top_unigrams': uni.most_common(20),
                        'top_bigrams': bi.most_common(20)
                    }
                raw_metrics[f"{Q}.{pid}"] = m
        write_json(OUT["metrics_raw"] / f"{model}_raw_metrics.json", raw_metrics)
        print(f"[raw] metrics written for {model}")

# ---------- Aggregation: Categorical ----------
def agg_categorical(distributions):
    # Prepare output dirs
    for mode in ("categorical_plurality", "categorical_nd"):
        (OUT["aggregated"] / mode).mkdir(parents=True, exist_ok=True)
        (OUT["aggregated_distributions"] / mode).mkdir(parents=True, exist_ok=True)
        (OUT["metrics_aggregated"] / mode).mkdir(parents=True, exist_ok=True)

    for model, qs in distributions.items():
        agg_plur = OrderedDict()
        agg_nd   = OrderedDict()
        dist_plur = defaultdict(Counter)
        dist_nd   = defaultdict(Counter)

        for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
            base = Q.split('.',1)[0]
            if (QUESTION_TYPES.get(Q) or QUESTION_TYPES.get(base)) != "categorical":
                continue
            agg_plur[Q] = OrderedDict()
            agg_nd[Q]   = OrderedDict()

            for pid, ctr in qs[Q].items():
                texts = list(ctr.elements())
                total = sum(ctr.values())
                if not texts:
                    agg_plur[Q][str(pid)] = {'aggregated_text': None, 'count': 0, 'total_runs': total}
                    agg_nd[Q][str(pid)]   = {'aggregated_text': None, 'count': 0, 'total_runs': total}
                    continue

                sel_p = plurality(texts); cnt_p = ctr[sel_p]
                agg_plur[Q][str(pid)] = {'aggregated_text': sel_p, 'count': cnt_p, 'total_runs': total}
                dist_plur[Q][sel_p] += 1

                sel_nd = aggregate_non_dictatorial(texts, set(texts)); cnt_nd = ctr[sel_nd]
                agg_nd[Q][str(pid)] = {'aggregated_text': sel_nd, 'count': cnt_nd, 'total_runs': total}
                dist_nd[Q][sel_nd] += 1

        # write aggregates
        write_json(OUT["aggregated"]/ "categorical_plurality" / f"{model}.json", agg_plur)
        write_json(OUT["aggregated"]/ "categorical_nd"        / f"{model}.json", agg_nd)

        # write per-question aggregated distributions
        dp = OrderedDict((Q, OrderedDict(sorted(ctr.items(), key=lambda x: x[1], reverse=True)))
                         for Q, ctr in dist_plur.items())
        dn = OrderedDict((Q, OrderedDict(sorted(ctr.items(), key=lambda x: x[1], reverse=True)))
                         for Q, ctr in dist_nd.items())
        write_json(OUT["aggregated_distributions"]/ "categorical_plurality" / f"{model}.json", dp)
        write_json(OUT["aggregated_distributions"]/ "categorical_nd"        / f"{model}.json", dn)

        # metrics on aggregated (per Q across personas)
        for name, agg in (("categorical_plurality", agg_plur), ("categorical_nd", agg_nd)):
            metrics = {}
            for Q, per in agg.items():
                vals = [r['aggregated_text'] or '' for r in per.values()]
                if not vals:
                    continue
                freq = Counter(vals)
                N = len(vals)
                pairs = list(itertools.combinations(vals,2))
                em = [1.0 if a==b else 0.0 for a,b in pairs] if pairs else []
                metrics[Q] = {
                    "mode": freq.most_common(1)[0][0],
                    "frequency_table": dict(freq),
                    "distribution": {k: v/N for k,v in freq.items()},
                    "consistency": freq.most_common(1)[0][1]/N,
                    "exact_match_agreement": float(np.mean(em)) if em else None
                }
            write_json(OUT["metrics_aggregated"]/ name / f"{model}.json", metrics)

# ---------- Aggregation: Multiple-choice ----------
def agg_multiple(distributions):
    VARS = ("multiple_exactset", "multiple_peroption_majority", "multiple_bayes_peroption")
    for v in VARS:
        (OUT["aggregated"]/v).mkdir(parents=True, exist_ok=True)
        (OUT["aggregated_distributions"]/v).mkdir(parents=True, exist_ok=True)
        (OUT["metrics_aggregated"]/v).mkdir(parents=True, exist_ok=True)

    for model, qs in distributions.items():
        A = {v: OrderedDict() for v in VARS}
        D = {v: defaultdict(Counter) for v in VARS}

        for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
            base = Q.split('.',1)[0]
            if (QUESTION_TYPES.get(Q) or QUESTION_TYPES.get(base)) != "multiple":
                continue
            for v in VARS:
                A[v][Q] = OrderedDict()

            for pid, ctr in qs[Q].items():
                texts = list(ctr.elements())
                total = sum(ctr.values())
                sets = [text_to_optionset(t) for t in texts]

                # exact option-set
                sel_tup, cnt = Counter(sets).most_common(1)[0] if sets else (tuple(), 0)
                sel = ",".join(sel_tup)
                A["multiple_exactset"][Q][str(pid)] = {'aggregated_text': sel, 'count': cnt, 'total_runs': total}
                D["multiple_exactset"][Q][sel] += 1

                # per-option majority
                opts = sorted({o for s in sets for o in s})
                present_counts = Counter(itertools.chain.from_iterable(sets))
                chosen = [o for o in opts if present_counts[o] >= math.ceil(total/2)] if total>0 else []
                sel2 = ",".join(chosen)
                cnt2 = min(present_counts[o] for o in chosen) if chosen else 0
                A["multiple_peroption_majority"][Q][str(pid)] = {'aggregated_text': sel2, 'count': cnt2, 'total_runs': total}
                D["multiple_peroption_majority"][Q][sel2] += 1

                # Bayesian per-option (Beta prior)
                chosen_b = []
                post = {}
                for o in opts:
                    s = present_counts[o]
                    mean = (BAYES_A + s) / (BAYES_A + BAYES_B + total) if total>=0 else 0.0
                    post[o] = {"posterior_mean": mean, "s": s, "N": total}
                    if mean >= BAYES_THRESHOLD:
                        chosen_b.append(o)
                sel3 = ",".join(sorted(chosen_b))
                cnt3 = min(present_counts[o] for o in chosen_b) if chosen_b else 0
                A["multiple_bayes_peroption"][Q][str(pid)] = {
                    'aggregated_text': sel3, 'count': cnt3, 'total_runs': total, 'posterior': post
                }
                D["multiple_bayes_peroption"][Q][sel3] += 1

        # write aggregates & distributions & metrics
        for v in VARS:
            write_json(OUT["aggregated"]/v / f"{model}.json", A[v])
            dist = OrderedDict((Q, OrderedDict(sorted(ctr.items(), key=lambda x: x[1], reverse=True)))
                               for Q, ctr in D[v].items())
            write_json(OUT["aggregated_distributions"]/v / f"{model}.json", dist)

            # metrics on aggregated sets (pairwise Jaccard across personas)
            metrics = {}
            for Q, per in A[v].items():
                vals = []
                for rec in per.values():
                    s = set(x for x in rec['aggregated_text'].split(",") if x)
                    vals.append(s)
                if not vals:
                    continue
                J = [len(a&b)/len(a|b) if a|b else 1.0 for a,b in itertools.combinations(vals,2)] if len(vals)>1 else []
                metrics[Q] = {
                    "avg_pairwise_jaccard": float(np.mean(J)) if J else None,
                    "median_pairwise_jaccard": float(np.median(J)) if J else None,
                    "avg_set_size": float(np.mean([len(s) for s in vals]))
                }
            write_json(OUT["metrics_aggregated"]/v / f"{model}.json", metrics)

# ---------- Aggregation: Likert (median) ----------
def agg_likert(distributions):
    name = "likert_median"
    (OUT["aggregated"]/name).mkdir(parents=True, exist_ok=True)
    (OUT["aggregated_distributions"]/name).mkdir(parents=True, exist_ok=True)
    (OUT["metrics_aggregated"]/name).mkdir(parents=True, exist_ok=True)

    for model, qs in distributions.items():
        A = OrderedDict()
        D = defaultdict(Counter)
        for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
            base = Q.split('.',1)[0]
            if (QUESTION_TYPES.get(Q) or QUESTION_TYPES.get(base)) != "likert":
                continue
            A[Q] = OrderedDict()
            for pid, ctr in qs[Q].items():
                texts = list(ctr.elements())
                nums = likert_numbers(texts)
                total = sum(ctr.values())
                if nums:
                    med = float(np.median(nums))
                    sel = str(med)
                    rounded = int(round(med))
                    count = sum(1 for t in nums if t == rounded)
                else:
                    sel, count = None, 0
                A[Q][str(pid)] = {'aggregated_text': sel, 'count': count, 'total_runs': total}
                if sel is not None:
                    D[Q][sel] += 1

        write_json(OUT["aggregated"]/name / f"{model}.json", A)
        dist = OrderedDict((Q, OrderedDict(sorted(ctr.items(), key=lambda x: x[1], reverse=True)))
                           for Q, ctr in D.items())
        write_json(OUT["aggregated_distributions"]/name / f"{model}.json", dist)

        metrics = {}
        for Q, per in A.items():
            vals = [float(r['aggregated_text']) for r in per.values() if r['aggregated_text'] is not None]
            if vals:
                arr = np.array(vals)
                metrics[Q] = {
                    "median_of_medians": float(np.median(arr)),
                    "mean_of_medians": float(np.mean(arr)),
                    "std_of_medians": float(np.std(arr, ddof=1)) if len(arr)>1 else 0.0
                }
        write_json(OUT["metrics_aggregated"]/name / f"{model}.json", metrics)

# ---------- Open-ended (GSA only; no TF-IDF fallback) ----------
def open_ended(distributions, run_level):
    """
    Open-ended synthesis per (Q, persona):
      - Collect texts from run-level; if none, backfill from per-person distribution (top-k).
      - De-duplicate.
      - GSA: API -> module -> OpenAI
      - If all fail, record null with gsa_source="unavailable".
    Output: aggregated/open_gsa/<model>.json
    """
    payload_by_model = {}
    for model, qs in distributions.items():
        out = OrderedDict()
        for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
            base = Q.split('.', 1)[0]
            qtype = (QUESTION_TYPES.get(Q) or QUESTION_TYPES.get(base))
            if qtype != "open":
                continue
            out[Q] = OrderedDict()
            for pid in sorted(qs[Q]):
                # 1) Collect from run-level (preferred)
                texts = []
                for run, qmap in run_level[model].items():
                    if Q in qmap and str(pid) in qmap[Q]:
                        t = (qmap[Q][str(pid)] or "").strip()
                        if t:
                            texts.append(t)
                # 2) If empty, backfill from distribution (top-k most frequent)
                if not texts:
                    ctr = qs[Q][pid]
                    k = int(os.getenv("GSA_MAX_ANSWERS", "5"))
                    texts = [txt for (txt, _) in ctr.most_common(k) if (txt or "").strip()]
                # 3) De-duplicate, preserve order
                seen = set(); deduped = []
                for t in texts:
                    if t not in seen and t.strip():
                        deduped.append(t); seen.add(t)
                texts = deduped
                # 4) Final guard
                if not texts:
                    out[Q][str(pid)] = {
                        "inputs_count": 0,
                        "aggregated_text_gsa": None,
                        "gsa_source": "no_texts"
                    }
                    continue
                # 5) Call GSA (api -> module -> openai). No TF-IDF fallback.
                agg_text, source = call_gsa_api(Q, texts, model, str(pid))
                out[Q][str(pid)] = {
                    "inputs_count": len(texts),
                    "aggregated_text_gsa": agg_text if (agg_text and agg_text.strip()) else None,
                    "gsa_source": source if (agg_text and agg_text.strip()) else "unavailable"
                }
        payload_by_model[model] = out
        write_json(OUT["open_gsa"] / f"{model}.json", out)
    return payload_by_model

# ---------- MAIN ----------
if __name__ == "__main__":
    run_level, distributions = load_all()
    compute_raw_metrics(distributions)
    agg_categorical(distributions)
    agg_multiple(distributions)
    agg_likert(distributions)
    open_ended(distributions, run_level)
    print("All aggregation variants complete.")

