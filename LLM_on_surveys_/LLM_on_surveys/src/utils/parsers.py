# usenix/parsers.py
import os, json, re
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path

CONTENT_RE = re.compile(r'(?:message-content$|response-candidates-\d+-content-parts-\d+-text$)')
Q_RE       = re.compile(r"Q\d+(?:\.\d+)?")

HEADER_PATTERNS = [
    r'^\s*\**(?P<id>[1-6])[:\.\)\-\–]?\s*',
    r'^\s*#{1,6}\s*\**Person\s*(?P<id>[1-6])\b',
    r'^\s*\*+Person\s*(?P<id>[1-6])\b',
    r'^\s*Person\s*(?P<id>[1-6])\b',
    r'^\s*\(Person\s*(?P<id>[1-6])\)[:]?\s*',
    r'^\s*Expert\s*(?P<id>[1-6])\b'
]
HEADER_PATTERNS[4] = r'^\s*\(Person\s*(?P<id>[1-6])\)[:]?\s*'
HEADER_RES = [re.compile(p) for p in HEADER_PATTERNS]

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

def load_runs(input_dir: Path):
    for run in sorted(os.listdir(input_dir)):
        rp = input_dir / run
        if not rp.is_dir():
            continue
        for fn in sorted(os.listdir(rp)):
            if not fn.endswith('.json') or fn.lower() == 'results.json':
                continue
            yield run, Path(fn).stem, rp / fn

def build_run_level_answers(input_dir: Path, out_dir: Path):
    run_level = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    out_dir.mkdir(parents=True, exist_ok=True)
    for run, model, path in load_runs(input_dir):
        data = json.load(open(path, encoding='utf-8'))
        answers = defaultdict(dict)  # Q -> {pid: text}
        for fk, val in flatten(data):
            if not isinstance(val, str) or not CONTENT_RE.search(fk):
                continue
            qids = Q_RE.findall(fk)
            if not qids:
                continue
            Q = qids[0]
            blocks = extract_person_blocks(val)
            for pid, ans in blocks.items():
                answers[Q][pid] = ans.strip()
        run_level[model][run] = {Q: {str(pid): txt for pid, txt in per.items()} for Q, per in answers.items()}
    for model, runs in run_level.items():
        mdir = out_dir / model
        mdir.mkdir(parents=True, exist_ok=True)
        for run, payload in runs.items():
            with open(mdir / f"{run}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
    return run_level

