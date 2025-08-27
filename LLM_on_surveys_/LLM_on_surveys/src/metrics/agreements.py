# usenix/agreements.py
import os, json, itertools, re
from collections import defaultdict
from pathlib import Path
import numpy as np

from config import OUT, INPUT_DIR, BASE, HUMAN_DIR if 'HUMAN_DIR' in globals() else None

def _load_json(p: Path):
    return json.load(open(p, encoding='utf-8')) if p.exists() else None

def _all_models(agg_dir: Path):
    return [p.stem for p in agg_dir.glob("*.json")]

def _pairs(lst):
    return list(itertools.combinations(lst, 2))

def _as_set(s):
    return set(x for x in str(s).split(",") if x)

def _qsort_key(Q):
    return tuple(map(int, Q[1:].split(".")))

def exact_match(a, b): return 1.0 if a == b else 0.0

def jaccard_set(a, b):
    if not a and not b: return 1.0
    return len(a&b)/len(a|b) if a|b else 0.0

def abs_diff_num(a, b):
    try: return float(abs(float(a) - float(b)))
    except: return None

def lexical_jaccard(a, b):
    ta = set(re.findall(r"\w+", str(a).lower()))
    tb = set(re.findall(r"\w+", str(b).lower()))
    if not ta and not tb: return 1.0
    return len(ta&tb)/len(ta|tb) if ta|tb else 0.0

def intra_llm(run_level_dir: Path, metric: str):
    results = {}
    for model_dir in (run_level_dir).glob("*"):
        if not model_dir.is_dir(): continue
        runs = sorted([p for p in model_dir.glob("*.json")])
        if len(runs) < 2: continue
        run_data = [ _load_json(p) for p in runs ]
        Qs = sorted(set().union(*[set(d.keys()) for d in run_data]), key=_qsort_key)
        perQ = {}
        for Q in Qs:
            persons = sorted(set().union(*[set(d.get(Q, {}).keys()) for d in run_data]), key=int)
            vals = []
            for pid in persons:
                answers = [d.get(Q, {}).get(pid, None) for d in run_data]
                for i in range(len(answers)):
                    for j in range(i+1, len(answers)):
                        a, b = answers[i], answers[j]
                        if a is None or b is None: continue
                        if metric == "exact":
                            vals.append(exact_match(a,b))
                        elif metric == "lexj":
                            vals.append(lexical_jaccard(a,b))
                        elif metric == "absdiff":
                            ad = abs_diff_num(a,b)
                            if ad is not None: vals.append(ad)
            if vals:
                perQ[Q] = {"n_pairs": len(vals), "mean": float(np.mean(vals)), "median": float(np.median(vals))}
        results[model_dir.name] = perQ
    out = OUT["agreements"] / f"intra_llm_{metric}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results

def inter_llm(aggregated_dir: Path, metric: str):
    models = _all_models(aggregated_dir)
    results = {}
    for a, b in _pairs(models):
        A = _load_json(aggregated_dir / f"{a}.json")
        B = _load_json(aggregated_dir / f"{b}.json")
        if not A or not B: continue
        Qs = sorted(set(A.keys()) & set(B.keys()), key=_qsort_key)
        perQ = {}
        for Q in Qs:
            vals = []
            pa = A[Q]; pb = B[Q]
            persons = sorted(set(pa.keys()) & set(pb.keys()), key=int)
            for pid in persons:
                ta = pa[pid]
                tb = pb[pid]
                xa = (ta.get("aggregated_text_gsa") if "aggregated_text_gsa" in ta else ta.get("aggregated_text") or "")
                xb = (tb.get("aggregated_text_gsa") if "aggregated_text_gsa" in tb else tb.get("aggregated_text") or "")
                if metric == "exact":
                    vals.append(exact_match(xa, xb))
                elif metric == "jaccard":
                    vals.append(jaccard_set(_as_set(xa), _as_set(xb)))
                elif metric == "absdiff":
                    ad = abs_diff_num(xa, xb)
                    if ad is not None: vals.append(ad)
                elif metric == "lexj":
                    vals.append(lexical_jaccard(xa, xb))
            if vals:
                perQ[Q] = {"n_pairs": len(vals), "mean": float(np.mean(vals)), "median": float(np.median(vals))}
        results[f"{a}__{b}"] = perQ
    return results

def write_inter_llm_all():
    from config import OUT
    # categorical
    for variant, metric in [("categorical_plurality","exact"), ("categorical_nd","exact")]:
        res = inter_llm(OUT["aggregated"]/variant, metric)
        with open(OUT["agreements"]/f"inter_llm_{variant}_{metric}.json","w",encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    # multiple -> jaccard
    for variant in ("multiple_exactset","multiple_peroption_majority","multiple_bayes_peroption"):
        res = inter_llm(OUT["aggregated"]/variant, "jaccard")
        with open(OUT["agreements"]/f"inter_llm_{variant}_jaccard.json","w",encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    # likert -> absolute difference
    res = inter_llm(OUT["aggregated"]/ "likert_median", "absdiff")
    with open(OUT["agreements"]/f"inter_llm_likert_median_absdiff.json","w",encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    # open -> lexical jaccard
    res = inter_llm(OUT["open_gsa"], "lexj")
    with open(OUT["agreements"]/f"inter_llm_open_gsa_lexj.json","w",encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

# Optional: inter-human & llm-vs-human if you add HUMAN_DIR & files
def load_humans(HUMAN_DIR: Path):
    out = []
    if HUMAN_DIR and HUMAN_DIR.exists():
        single = HUMAN_DIR / "answers.json"
        if single.exists():
            out.append(_load_json(single))
        else:
            for p in HUMAN_DIR.glob("*.json"):
                out.append(_load_json(p))
    return out

def inter_human(HUMAN_DIR: Path):
    humans = load_humans(HUMAN_DIR)
    if len(humans) < 2:
        return
    res = {}
    for i, j in _pairs(list(range(len(humans)))):
        A, B = humans[i], humans[j]
        Qs = sorted(set(A.keys()) & set(B.keys()), key=_qsort_key)
        perQ = {}
        for Q in Qs:
            pa, pb = A[Q], B[Q]
            persons = sorted(set(pa.keys()) & set(pb.keys()), key=int)
            vals = []
            for pid in persons:
                xa = pa[pid]; xb = pb[pid]
                if "," in str(xa) or "," in str(xb):
                    vals.append(jaccard_set(_as_set(xa), _as_set(xb)))
                elif re.search(r"^\d+(?:\.\d+)?$", str(xa)) and re.search(r"^\d+(?:\.\d+)?$", str(xb)):
                    ad = abs_diff_num(xa, xb)
                    if ad is not None: vals.append(ad)
                elif len(str(xa).split()) < 8 and len(str(xb).split()) < 8:
                    vals.append(exact_match(xa, xb))
                else:
                    vals.append(lexical_jaccard(xa, xb))
            if vals:
                perQ[Q] = {"n_pairs": len(vals), "mean": float(np.mean(vals)), "median": float(np.median(vals))}
        res[f"human_{i}__human_{j}"] = perQ
    with open(OUT["agreements"]/f"inter_human.json","w",encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

def llm_vs_human(aggregated_variant: str, metric: str, HUMAN_DIR: Path):
    humans = load_humans(HUMAN_DIR)
    if not humans: return
    agg_dir = OUT["aggregated"] / aggregated_variant
    models = _all_models(agg_dir)
    res = {}
    for hi, H in enumerate(humans):
        for m in models:
            A = _load_json(agg_dir / f"{m}.json")
            if not A: continue
            Qs = sorted(set(A.keys()) & set(H.keys()), key=_qsort_key)
            perQ = {}
            for Q in Qs:
                pa, ph = A[Q], H[Q]
                persons = sorted(set(pa.keys()) & set(ph.keys()), key=int)
                vals = []
                for pid in persons:
                    xa = pa[pid].get("aggregated_text") or pa[pid].get("aggregated_text_gsa") or ""
                    xb = ph[pid]
                    if metric == "exact":
                        vals.append(exact_match(xa, xb))
                    elif metric == "jaccard":
                        vals.append(jaccard_set(_as_set(xa), _as_set(xb)))
                    elif metric == "absdiff":
                        ad = abs_diff_num(xa, xb)
                        if ad is not None: vals.append(ad)
                    elif metric == "lexj":
                        vals.append(lexical_jaccard(xa, xb))
                if vals:
                    perQ[Q] = {"n_pairs": len(vals), "mean": float(np.mean(vals)), "median": float(np.median(vals))}
            res[f"human_{hi}__{m}"] = perQ
    with open(OUT["agreements"]/f"llm_vs_human_{aggregated_variant}_{metric}.json","w",encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    # Intra-LLM (run-level)
    intra_llm(OUT["run_level"], "exact")
    intra_llm(OUT["run_level"], "lexj")
    intra_llm(OUT["run_level"], "absdiff")
    # Inter-LLM (aggregated variants)
    write_inter_llm_all()
    # If you have human baselines:
    # from pathlib import Path
    # HUMAN_DIR = Path(INPUT_DIR) / "human"
    # inter_human(HUMAN_DIR)
    # llm_vs_human("categorical_plurality", "exact", HUMAN_DIR)
    # llm_vs_human("categorical_nd", "exact", HUMAN_DIR)
    # llm_vs_human("multiple_exactset", "jaccard", HUMAN_DIR)
    # llm_vs_human("multiple_peroption_majority", "jaccard", HUMAN_DIR)
    # llm_vs_human("multiple_bayes_peroption", "jaccard", HUMAN_DIR)
    # llm_vs_human("likert_median", "absdiff", HUMAN_DIR)

