import os, numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_recall_fscore_support, confusion_matrix)

SRC = r"G:\CBM\Functionl_data_folder\clean_revision_analysis\results\run1_oof_predictions.csv"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\01_perclass_metrics"
os.makedirs(OUT, exist_ok=True)

CLASSES = ["Healthy", "Aged", "Damaged"]
PCOLS = ["p_Healthy", "p_Aged", "p_Damage"]
LAB = [0, 1, 2]
HIGH_FPS = {"FOV-1", "FOV-2", "FOV-3", "FOV-4", "FOV-5", "FOV-6", "FOV-8", "FOV-14"}

d = pd.read_csv(SRC)
d["y_pred"] = d[PCOLS].to_numpy().argmax(1)

# 1) Metrics for each of the 25 fold x seed runs (+ majority-class baseline)
rows = []
for (seed, fold), g in d.groupby(["seed", "fold"]):
    y, p, P = g["y_true"].to_numpy(), g["y_pred"].to_numpy(), g[PCOLS].to_numpy()
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=LAB, zero_division=0)
    r = dict(seed=seed, fold=fold, n=len(g),
             accuracy=accuracy_score(y, p),
             macro_f1=f1_score(y, p, average="macro", labels=LAB, zero_division=0),
             macro_auc=roc_auc_score(y, P, multi_class="ovr", average="macro", labels=LAB),
             majority_accuracy=(y == 2).mean(),
             majority_macro_f1=f1_score(y, np.full_like(y, 2), average="macro", labels=LAB, zero_division=0))
    for k, c in enumerate(CLASSES):
        r[c + "_precision"], r[c + "_recall"], r[c + "_f1"], r[c + "_n"] = pr[k], rc[k], f1[k], sup[k]
    rows.append(r)
runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(OUT, "per_run_metrics.csv"), index=False)

cols = [c for c in runs.columns if c not in ("seed", "fold", "n") and not c.endswith("_n")]
summ = pd.DataFrame({
    "mean": runs[cols].mean(),
    "sd_25runs_ddof1": runs[cols].std(ddof=1),
    "sd_25runs_ddof0": runs[cols].std(ddof=0),
    "sd_over_folds": runs.groupby("fold")[cols].mean().std(ddof=1),
}).round(3)
summ.to_csv(os.path.join(OUT, "summary_mean_sd.csv"))
print("\n=== 1) SANITY CHECK + PER-CLASS (mean and SD) ===")
print(summ.to_string())

# 2) Confusion matrix (average over the 5 seeds)
cm = confusion_matrix(d["y_true"], d["y_pred"], labels=LAB) / d["seed"].nunique()
cm_df = pd.DataFrame(cm, index=["true_" + c for c in CLASSES], columns=["pred_" + c for c in CLASSES])
cm_pct = cm_df.div(cm_df.sum(axis=1), axis=0) * 100
cm_df.round(1).to_csv(os.path.join(OUT, "confusion_matrix_counts_avg_seeds.csv"))
cm_pct.round(1).to_csv(os.path.join(OUT, "confusion_matrix_row_percent.csv"))
print("\n=== 2) CONFUSION MATRIX (counts, averaged over seeds) ===")
print(cm_df.round(1).to_string())
print("\n=== 2b) CONFUSION MATRIX (row %, = recall per class) ===")
print(cm_pct.round(1).to_string())

# 3) Frame-rate groups: class counts and performance
d["fps_group"] = np.where(d["video_id"].isin(HIGH_FPS), "60fps", "16-18fps")
once = d[d["seed"] == d["seed"].min()]
counts = pd.crosstab(once["fps_group"], once["y_true"].map(dict(enumerate(CLASSES))), margins=True)
counts.to_csv(os.path.join(OUT, "class_counts_by_fps_group.csv"))
perf = []
for (grp, seed), g in d.groupby(["fps_group", "seed"]):
    perf.append(dict(fps_group=grp, seed=seed,
                     accuracy=accuracy_score(g["y_true"], g["y_pred"]),
                     macro_f1=f1_score(g["y_true"], g["y_pred"], average="macro", labels=LAB, zero_division=0)))
perf = pd.DataFrame(perf).groupby("fps_group")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
perf.to_csv(os.path.join(OUT, "performance_by_fps_group.csv"))
print("\n=== 3) CLASS COUNTS BY FRAME-RATE GROUP (sequences) ===")
print(counts.to_string())
print("\n=== 3b) PERFORMANCE BY FRAME-RATE GROUP (pooled per seed) ===")
print(perf.to_string())
print("\nSaved to:", OUT)
