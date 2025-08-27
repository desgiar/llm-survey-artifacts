import math
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

# --------------------------
# Config
# --------------------------
MODELS = ["GPT-4o", "GPT-4", "DeepSeek", "Llama 3.1-8B", "Llama 3.2-3B", "Gemini Flash"]
EPS = 1e-8  # smoothing for numerical stability

# --------------------------
# Metrics
# --------------------------
def jsd_binary(p: float, q: float, eps: float = EPS) -> float:
    """
    Jensen–Shannon Divergence (base-2) between two binary distributions [p,1-p] and [q,1-q].
    """
    P = np.array([p, 1.0 - p], dtype=float)
    Q = np.array([q, 1.0 - q], dtype=float)
    P = np.clip(P, eps, 1.0 - eps); P /= P.sum()
    Q = np.clip(Q, eps, 1.0 - eps); Q /= Q.sum()
    M = 0.5 * (P + Q)
    KL_PM = np.sum(P * (np.log(P / M) / np.log(2)))
    KL_QM = np.sum(Q * (np.log(Q / M) / np.log(2)))
    return float(0.5 * (KL_PM + KL_QM))

def chi2_binary(p: float, q: float, eps: float = EPS) -> float:
    """
    Chi-square distance using the human distribution in the denominator:
    sum((P-Q)^2 / (P+eps)) for binary distributions.
    """
    P = np.array([p, 1.0 - p], dtype=float)
    Q = np.array([q, 1.0 - q], dtype=float)
    return float(np.sum(((P - Q) ** 2) / (P + eps)))


# --------------------------
# Main
# --------------------------
def main(input_csv: str, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load
    df = pd.read_csv(input_csv)
    df.columns = [c.strip() for c in df.columns]

    # Sanity checks
    required = {"ID", "Humans"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {required}")
    for m in MODELS:
        if m not in df.columns:
            df[m] = np.nan

    # Drop precomputed JSD/Chi2 columns
    df = df.loc[:, ~df.columns.str.startswith(("JSD_", "Chi2_"))]

    # Compute per-question JSD/Chi2
    perq = df[["ID", "Humans"] + MODELS].copy()
    for m in MODELS:
        jsd_col = f"JSD_{m}"
        chi_col = f"Chi2_{m}"
        jsd_vals, chi_vals = [], []
        for _, r in perq.iterrows():
            hp = r["Humans"]
            qp = r[m]
            if pd.isna(hp) or pd.isna(qp):
                jsd_vals.append(np.nan); chi_vals.append(np.nan)
                continue
            p = float(hp) / 100.0
            q = float(qp) / 100.0
            jsd_vals.append(jsd_binary(p, q, EPS))
            chi_vals.append(chi2_binary(p, q, EPS))
        perq[jsd_col] = jsd_vals
        perq[chi_col] = chi_vals


    perq_path = out_dir / "per_question_divergences.csv"
    perq.to_csv(perq_path, index=False)
    print(f"[saved] {perq_path}")

    # Summary
    summary_rows = []
    for m in MODELS:
        mean_jsd = perq[f"JSD_{m}"].mean(skipna=True)
        mean_chi = perq[f"Chi2_{m}"].mean(skipna=True)
        summary_rows.append({"Model": m, "Mean JSD": mean_jsd, "Mean Chi2": mean_chi})
    summary = pd.DataFrame(summary_rows)
    summary["Rank"] = summary["Mean JSD"].rank(method="min").astype(int)
    summary = summary.sort_values("Rank").reset_index(drop=True)

    summary_path = out_dir / "metrics_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[saved] {summary_path}")
    print("\nSummary:\n", summary.to_string(index=False))

    # LaTeX snippet
    print("\n--- LaTeX (paste rows into your table) ---")
    for _, r in summary.iterrows():
        print(f"{r['Model']} & {r['Mean JSD']:.3f} & {r['Mean Chi2']:.3f} & {int(r['Rank'])} \\\\")

    # --------------------------
    # Heatmap (with A1, A2, B1, B2... ordering)
    # --------------------------
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 12,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Times-Roman", "DejaVu Serif", "Serif"],
    })

    heat = perq[["ID"] + [f"JSD_{m}" for m in MODELS]].copy()

    # Custom alphanumeric order: letter prefix (A,B,...) then numeric suffix (1,2,10...)
    def _id_sort_key(x: str):
        s = str(x).strip()
        m = re.match(r"^([A-Za-z]+)\s*([0-9]+)?$", s)
        if not m:
            # fallback: put odd labels at the end, preserve original
            return (s.upper(), float("inf"))
        prefix, num = m.groups()
        num_val = int(num) if num is not None else 0  # bare 'A' comes before 'A1'
        return (prefix.upper(), num_val)

    ordered_ids = sorted(heat["ID"].astype(str).tolist(), key=_id_sort_key)

    heat = heat.set_index("ID").loc[ordered_ids]
    data = heat.values.astype(float)

    fig_h = max(6, 0.35 * data.shape[0])
    plt.figure(figsize=(5, fig_h))
    im = plt.imshow(data, aspect="auto", interpolation="nearest")
    cbar = plt.colorbar(im)
    cbar.set_label("JSD divergence", rotation=90)
    plt.xticks(ticks=range(len(MODELS)), labels=MODELS, rotation=35, ha="right")
    plt.yticks(ticks=range(len(heat.index)), labels=heat.index)
    # No title
    plt.tight_layout(pad=0.6)

    heatmap_path_png = out_dir / "jsd_heatmap.png"
    heatmap_path_pdf = out_dir / "jsd_heatmap.pdf"
    plt.savefig(heatmap_path_png, dpi=300)
    plt.savefig(heatmap_path_pdf) 
    plt.close()
    print(f"[saved] {heatmap_path_png}")
    print(f"[saved] {heatmap_path_pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute JSD/Chi² and heatmap from a single CSV.")
    parser.add_argument("input_csv", nargs="?", default="RESULT.csv",
                        help="Path to input CSV (default: "RESULT.csv")")
    parser.add_argument("--out", default="out", help="Output directory (default: out)")
    args = parser.parse_args()
    main(args.input_csv, args.out)

