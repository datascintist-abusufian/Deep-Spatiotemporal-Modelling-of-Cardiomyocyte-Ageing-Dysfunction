import os, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = r"G:\CBM\CBM_R2_Revision_2026-12\03_retrain"
REF = "repro_all"
tabs = {os.path.basename(os.path.dirname(p)): pd.read_csv(p) for p in glob.glob(os.path.join(R, "*", "run_metrics.csv"))}
base = tabs[REF]
M = ["accuracy", "macro_f1", "macro_auc"]
rows = []
for tag, d in sorted(tabs.items()):
    s = {"run": tag}
    for m in M:
        s[m] = f"{d[m].mean():.3f} +/- {d[m].std():.3f}"
    if tag != REF:
        z = base[["fold", "seed"] + M].merge(d[["fold", "seed"] + M], on=["fold", "seed"], suffixes=("_ref", "_new"))
        for m in ["macro_f1", "macro_auc"]:
            diff = z[m + "_new"] - z[m + "_ref"]
            fold_diff = diff.groupby(z["fold"]).mean()
            s[m + " diff vs paper"] = f"{diff.mean():+.3f}"
            s[m + " runs better"] = f"{(diff > 0).sum()}/{len(diff)}"
            s[m + " folds better"] = f"{(fold_diff > 0).sum()}/{len(fold_diff)}"
            s[m + " Wilcoxon p (25 pairs)"] = round(wilcoxon(diff).pvalue, 4) if np.any(diff != 0) else 1.0
    rows.append(s)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(R, "comparison_vs_paper.csv"), index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
print(out.T.to_string(header=False))
print("\nSaved:", os.path.join(R, "comparison_vs_paper.csv"))
