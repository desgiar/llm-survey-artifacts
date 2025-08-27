import os
import json
import re
import itertools
import numpy as np
import pandas as pd
from collections import defaultdict, Counter, OrderedDict
from scipy.stats import shapiro
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from textblob import TextBlob
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation

smooth = SmoothingFunction().method1
# ----------------------------------------
# Configuration
# ----------------------------------------
input_dir    = "YOUR_PATH"
output_dir   = os.path.join(input_dir, "distributions")
agg_dir      = os.path.join(input_dir, "aggregated")
agg_dist_dir = os.path.join(input_dir, "aggregated_distributions")
metrics_dir  = os.path.join(input_dir, "metrics")
raw_metrics_dir = os.path.join(input_dir, "raw_metrics")
for d in (output_dir, agg_dir, agg_dist_dir, metrics_dir, raw_metrics_dir):
    os.makedirs(d, exist_ok=True)

# ----------------------------------------
# Optional: load question descriptions
# ----------------------------------------
survey_map = {}
survey_csv = os.path.join(input_dir, 'HUMAN_FILE')
if os.path.exists(survey_csv):
    try:
        df_survey = pd.read_csv(survey_csv)
        if 'QID' in df_survey.columns and 'QuestionText' in df_survey.columns:
            survey_map = df_survey.set_index('QID')['QuestionText'].to_dict()
        else:
            print("Warning: survey.csv missing QID/QuestionText columns; descriptions disabled.")
    except Exception as e:
        print(f"Warning reading survey.csv: {e}")

# ----------------------------------------
# Helpers for person-block extraction
# ----------------------------------------
HEADER_PATTERNS = [
    r'^\s*\**(?P<id>[1-6])[:\.\)\-\–]?\s*',
    r'^\s*#{1,6}\s*\**Person\s*(?P<id>[1-6])\b',
    r'^\s*\*+Person\s*(?P<id>[1-6])\b',
    r'^\s*Person\s*(?P<id>[1-6])\b',
    r'^\s*\(Person\s*(?P<id>[1-6])\)[:]?\s*',
    r'^\s*Expert\s*(?P<id>[1-6])\b'
]

# Fix: combine the pattern into a single string without line breaks
HEADER_PATTERNS[4] = r'^\s*\(Person\s*(?P<id>[1-6])\)[:]?\s*'
HEADER_RES = [re.compile(p) for p in HEADER_PATTERNS]
CONTENT_RE = re.compile(r'(?:message-content$|response-candidates-\d+-content-parts-\d+-text$)')
Q_RE       = re.compile(r"Q\d+(?:\.\d+)?")


def extract_person_blocks(text: str) -> dict:
    for rx in HEADER_RES:
        m = rx.search(text)
        if m:
            text = text[m.start():]
            break
    blocks = {}
    current = None
    for line in text.splitlines():
        for rx in HEADER_RES:
            m = rx.match(line)
            if m:
                pid  = int(m.group('id'))
                blocks[pid] = line[m.end():].strip() + "\n"
                current = pid
                break
        else:
            if current:
                blocks[current] += line + "\n"
    if len(blocks) < 6:
        blocks = {}
        finds = list(re.finditer(r'(?:Person|Expert)\s*(?P<id>[1-6])\b', text))
        for i, m in enumerate(finds):
            pid   = int(m.group('id'))
            start = m.start()
            end   = finds[i+1].start() if i+1 < len(finds) else len(text)
            chunk = text[start:end].strip()
            chunk = re.sub(r'^(?:Person|Expert)\s*\d+\b[:\)\-\s–]*', '', chunk).strip()
            blocks[pid] = chunk + "\n"
    return blocks

# ----------------------------------------
# Aggregation primitives
# ----------------------------------------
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


def aggregate_likert(responses):
    nums = pd.to_numeric(pd.Series(responses), errors='coerce').dropna()
    if not nums.empty:
        return nums.mean()
    return Counter(responses).most_common(1)[0][0]

# ----------------------------------------
# Question type mapping
# ----------------------------------------
question_types = {
    'Q18':'categorical','Q19':'multiple','Q20':'likert','Q21':'open',
    'Q22':'open','Q23':'multiple','Q24':'multiple','Q24.1':'open',
    'Q25':'categorical','Q25.1':'open','Q26':'open','Q27':'open',
    'Q28':'likert','Q29':'categorical','Q29.1':'multiple','Q29.2':'open',
    'Q29.3':'multiple','Q29.4':'likert','Q30':'open','Q31':'open',
    'Q32':'open','Q33':'likert','Q34':'multiple','Q35':'multiple',
    'Q36':'open','Q37':'categorical','Q38':'likert','Q39':'likert','Q40':'open'
}

# ----------------------------------------
# 1) Build distributions
# ----------------------------------------
distributions = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
for run in sorted(os.listdir(input_dir)):
    rp = os.path.join(input_dir, run)
    if not os.path.isdir(rp):
        continue
    for fn in sorted(os.listdir(rp)):
        if not fn.endswith('.json') or fn.lower() == 'results.json':
            continue
        model = os.path.splitext(fn)[0]
        data  = json.load(open(os.path.join(rp, fn), encoding='utf-8'))
        def flatten(obj, prefix=''):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    nk = f"{prefix}-{k}" if prefix else k
                    yield from flatten(v, nk)
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    nk = f"{prefix}-{i}"
                    yield from flatten(v, nk)
            else:
                yield prefix, obj
        for fk, val in flatten(data):
            if not isinstance(val, str) or not CONTENT_RE.search(fk):
                continue
            qids = Q_RE.findall(fk)
            if not qids:
                continue
            Q = qids[0]
            blocks = extract_person_blocks(val)
            for pid, ans in blocks.items():
                distributions[model][Q][pid][ans] += 1
# Dump per-person distributions
for model, qs in distributions.items():
    out = OrderedDict()
    for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
        out[Q] = OrderedDict((str(pid), dict(qs[Q][pid])) for pid in sorted(qs[Q]))
    with open(os.path.join(output_dir, f"{model}_dist.json"), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

# ----------------------------------------
# 1b) Compute metrics on raw distributions
# ----------------------------------------
def compute_metrics(vals, qtype):
    if not vals:
        return {}
    m = {}
    N = len(vals)
    if qtype == 'categorical':
        ctr = Counter(vals)
        mode, mc = ctr.most_common(1)[0]
        pairs = list(itertools.combinations(vals, 2))
        em = [1.0 if a == b else 0.0 for a, b in pairs]
        m = {
            'mode': mode,
            'frequency_table': dict(ctr),
            'distribution': {c: cnt/N for c, cnt in ctr.items()},
            'consistency': mc/N,
            'diversity': len(ctr),
            'exact_match_agreement': float(np.mean(em)) if em else None
        }
    elif qtype == 'multiple':
        picks = [[x.strip() for x in re.split(r'[;,]', t) if x.strip()] for t in vals]
        opts = sorted({o for b in picks for o in b})
        vecs = [[1 if o in b else 0 for o in opts] for b in picks]
        hs = [sum(a==b for a,b in zip(v1,v2))/len(v1) for v1,v2 in itertools.combinations(vecs,2)]
        oc = Counter(itertools.chain.from_iterable(picks))
        m = {
            'hamming_similarity': float(np.mean(hs)) if hs else None,
            'option_counts': dict(oc),
            'option_distribution': {o: oc[o]/N for o in opts},
            'cooccurrence': {f"{i}|{j}": sum(1 for b in picks if i in b and j in b) for i,j in itertools.combinations(opts,2)},
            'cardinality_distribution': dict(Counter(len(b) for b in picks))
        }
    elif qtype == 'likert':
        iv = [int(mo.group()) for t in vals if (mo := re.search(r"\d+", t))]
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
        toksets = [set(re.findall(r"\w+", t.lower())) for t in vals]
        js = [len(a&b)/len(a|b) if a|b else 0 for a,b in itertools.combinations(toksets,2)]
        mode_text = Counter(vals).most_common(1)[0][0]
        mode_tokens = mode_text.split()
        bleus = [sentence_bleu([mode_tokens], t.split(), smoothing_function=smooth) for t in vals]
        uni, bi = Counter(), Counter()
        for t in vals:
            toks = re.findall(r"\w+", t.lower())
            uni.update(toks)
            bi.update(zip(toks, toks[1:]))
        m = {
            'avg_lexical_jaccard': float(np.mean(js)) if js else None,
            'avg_bleu_against_mode': float(np.mean(bleus)),
            'top_unigrams': uni.most_common(20),
            'top_bigrams': bi.most_common(20)
        }
    return m

for model, qs in distributions.items():
    raw_metrics = OrderedDict()
    for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
        base = Q.split('.',1)[0]
        qtype = question_types.get(base, 'categorical')
        for pid, ctr in qs[Q].items():
            texts = list(ctr.elements())
            key = f"{Q}.{pid}"
            m = {'question_text': survey_map.get(Q, '')}
            m.update(compute_metrics(texts, qtype))
            raw_metrics[key] = m
    with open(os.path.join(raw_metrics_dir, f"{model}_raw_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump(raw_metrics, f, indent=2, ensure_ascii=False)
    print(f"Raw metrics for {model} written")

# ----------------------------------------
# 2) Aggregate per expert with type-based methods
# ----------------------------------------
aggs = defaultdict(lambda: defaultdict(Counter))
for model, qs in distributions.items():
    agg_m = OrderedDict()
    for Q in sorted(qs, key=lambda x: tuple(map(int, x[1:].split('.')))):
        base = Q.split('.',1)[0]
        qtype = question_types.get(base, 'categorical')
        agg_m[Q] = OrderedDict()
        for pid, ctr in qs[Q].items():
            texts = list(ctr.elements())
            total = sum(ctr.values())
            if not texts:
                selected, count = None, 0
            else:
                if qtype == 'categorical':
                    domain_vals = set(texts)
                    selected = aggregate_non_dictatorial(texts, domain_vals)
                    count = ctr[selected]
                elif qtype == 'multiple':
                    lists = [tuple(sorted(x.strip() for x in t.split(',') if x.strip())) for t in texts]
                    sel_tup = Counter(lists).most_common(1)[0][0]
                    selected = ','.join(sel_tup)
                    count = Counter(lists)[sel_tup]
                elif qtype == 'likert':
                    mv = aggregate_likert(texts)
                    try:
                        mv_num = float(mv)
                    except:
                        nums = [int(re.search(r"\d+", t).group()) for t in texts if re.search(r"\d+", t)]
                        mv_num = float(Counter(nums).most_common(1)[0][0]) if nums else 0.0
                    sel = str(mv_num)
                    rounded = round(mv_num)
                    count = sum(1 for t in texts if re.search(rf"\b{rounded}\b", t))
                    selected = sel
                else:
                    selected = Counter(texts).most_common(1)[0][0]
                    count = ctr[selected]
            agg_m[Q][str(pid)] = {'aggregated_text': selected, 'count': count, 'total_runs': total}
            aggs[model][Q][selected] += 1
    with open(os.path.join(agg_dir, f"{model}_aggregated.json"), 'w', encoding='utf-8') as f:
        json.dump(agg_m, f, indent=2)
    # aggregated distributions
    dist_data = OrderedDict()
    for Q, ctr in aggs[model].items():
        dist_data[Q] = OrderedDict(sorted(ctr.items(), key=lambda x: x[1], reverse=True))
    with open(os.path.join(agg_dist_dir, f"{model}_agg_distribution.json"), 'w', encoding='utf-8') as f:
        json.dump(dist_data, f, indent=2)

# ----------------------------------------
# 3) Metrics per sub-question on aggregated_text
# ----------------------------------------
for model in distributions:
    agg_path = os.path.join(agg_dir, f"{model}_aggregated.json")
    agg = json.load(open(agg_path, encoding='utf-8'))
    metrics = OrderedDict()
    for Q in sorted(agg, key=lambda x: tuple(map(int, x[1:].split('.')))):
        base = Q.split('.', 1)[0]
        qtype = question_types.get(base)
        desc = survey_map.get(Q, survey_map.get(base, ''))
        texts = [r['aggregated_text'] or '' for r in agg[Q].values()]
        subs = defaultdict(list)
        if qtype == 'open':
            subs[0] = texts
        else:
            for t in texts:
                lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
                for i, ln in enumerate(lines):
                    subs[i].append(ln)
        for i, vals in subs.items():
            Qs = Q if qtype == 'open' else f"{Q}.{i+1}"
            m = {'question_text': desc}
            N = len(vals)
            if N == 0:
                metrics[Qs] = m; continue
            if qtype == 'categorical':
                ctr = Counter(vals)
                mode, mc = ctr.most_common(1)[0]
                pairs = list(itertools.combinations(vals, 2))
                em = [1.0 if a==b else 0.0 for a,b in pairs]
                m.update({
                    'mode': mode,
                    'frequency_table': dict(ctr),
                    'distribution': {c: cnt/N for c, cnt in ctr.items()},
                    'consistency': mc/N,
                    'diversity': len(ctr),
                    'exact_match_agreement': float(np.mean(em)) if em else None
                })
            elif qtype == 'multiple':
                picks = [[x.strip() for x in re.split(r'[;,]', t) if x.strip()] for t in vals]
                opts = sorted({o for b in picks for o in b})
                vecs = [[1 if o in b else 0 for o in opts] for b in picks]
                hs = [sum(a==b for a,b in zip(v1,v2))/len(v1) for v1,v2 in itertools.combinations(vecs,2)]
                oc = Counter(itertools.chain.from_iterable(picks))
                m.update({
                    'hamming_similarity': float(np.mean(hs)) if hs else None,
                    'option_counts': dict(oc),
                    'option_distribution': {o: oc[o]/N for o in opts},
                    'cooccurrence': {f"{i}|{j}": sum(1 for b in picks if i in b and j in b)
                                       for i,j in itertools.combinations(opts,2)},
                    'cardinality_distribution': dict(Counter(len(b) for b in picks))
                })
            elif qtype == 'likert':
                iv = [int(mo.group()) for t in vals if (mo := re.search(r"\d+", t))]
                if iv:
                    m.update({
                        'mean': float(np.mean(iv)),
                        'median': float(np.median(iv)),
                        'mode': Counter(iv).most_common(1)[0][0],
                        'std_dev': float(np.std(iv, ddof=1)) if len(iv)>1 else 0.0
                    })
                    m['shapiro_p'] = float(shapiro(iv).pvalue) if len(iv)>=3 and np.std(iv, ddof=0)>0 else None
                else:
                    m.update({k: None for k in ['mean','median','mode','std_dev','shapiro_p']})
            else:
                toksets = [set(re.findall(r"\w+", t.lower())) for t in vals]
                js = [len(a&b)/len(a|b) if a|b else 0 for a,b in itertools.combinations(toksets,2)]
                mode_text = Counter(vals).most_common(1)[0][0]
                mode_tokens = mode_text.split()
                bleus = [sentence_bleu([mode_tokens], t.split(), smoothing_function=smooth) for t in vals]
                uni, bi = Counter(), Counter()
                for t in vals:
                    toks = re.findall(r"\w+", t.lower())
                    uni.update(toks)
                    bi.update(zip(toks, toks[1:]))
                m.update({
                    'avg_lexical_jaccard': float(np.mean(js)) if js else None,
                    'avg_bleu_against_mode': float(np.mean(bleus)),
                    'top_unigrams': uni.most_common(20),
                    'top_bigrams': bi.most_common(20)
                })
            metrics[Qs] = m
    with open(os.path.join(metrics_dir, f"{model}_metrics.json"), 'w', encoding='utf-8') as mf:
        json.dump(metrics, mf, indent=2, ensure_ascii=False)
    print(f"Metrics for {model} written")


