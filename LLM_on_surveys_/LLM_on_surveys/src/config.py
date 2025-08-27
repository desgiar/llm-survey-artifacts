# config.py
import os
from pathlib import Path

# ---------- Paths ----------
INPUT_DIR = os.environ.get("EXP1_INPUT_DIR",
    "YOUR_PATH")

BASE = Path(INPUT_DIR)
OUT = {
    "distributions_raw": BASE / "distributions_raw",
    "run_level": BASE / "run_level",
    "aggregated": BASE / "aggregated",
    "aggregated_distributions": BASE / "aggregated_distributions",
    "metrics_raw": BASE / "metrics_raw",
    "metrics_aggregated": BASE / "metrics_aggregated",
    "agreements": BASE / "agreements",
    "open_gsa": BASE / "aggregated/open_gsa",
}
for p in OUT.values():
    p.mkdir(parents=True, exist_ok=True)

# ---------- Multiple-choice (Bayesian per-option) ----------
# Beta(a,b) prior for inclusion of each option
BAYES_A = float(os.environ.get("MC_BAYES_A", "1.0"))  # Beta(1,1)=uniform
BAYES_B = float(os.environ.get("MC_BAYES_B", "1.0"))
# choose option if posterior mean >= threshold
BAYES_THRESHOLD = float(os.environ.get("MC_BAYES_THRESHOLD", "0.5"))

# ---------- Likert ----------
# We aggregate repeated runs via the median (ordinal-safe).
# We still compute mean, median, mode, sd, Shapiro p (descriptive).
# No env needed; included here for clarity.

# ---------- GSA (open-ended) ----------
# If GSA_API_URL is unset, we skip the call and write a placeholder.
GSA_API_URL = os.environ.get("GSA_API_URL", "").strip()
GSA_API_KEY = os.environ.get("GSA_API_KEY", "").strip()  # optional auth header
GSA_TIMEOUT = int(os.environ.get("GSA_TIMEOUT", "30"))

# ---------- Humans (optional) ----------
# If you have human answers, place one of:
#  - <INPUT_DIR>/human/answers.json (format described in agreements.py)
#  - <INPUT_DIR>/human/*.json (one file per respondent with the same format)
HUMAN_DIR = BASE / "human"

# ---------- Paper mapping / question types ----------
QUESTION_TYPES = {
    'Q18':'categorical','Q19':'multiple','Q20':'likert','Q21':'open',
    'Q22':'open','Q23':'multiple','Q24':'multiple','Q24.1':'open',
    'Q25':'categorical','Q25.1':'open','Q26':'open','Q27':'open',
    'Q28':'likert','Q29':'categorical','Q29.1':'multiple','Q29.2':'open',
    'Q29.3':'multiple','Q29.4':'likert','Q30':'open','Q31':'open',
    'Q32':'open','Q33':'likert','Q34':'multiple','Q35':'multiple',
    'Q36':'open','Q37':'categorical','Q38':'likert','Q39':'likert','Q40':'open'
}

