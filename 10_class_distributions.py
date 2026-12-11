"""Per-class distributions of the ten sequence-level features (reviewer point 7).

Each sequence is summarised by the temporal median of each feature over its
eight transitions (same summary as Table 5). For every class the median and
interquartile range are reported. Kruskal-Wallis H is recomputed so the
feature order can be checked against Table 5.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kruskal

ROOT = r"G:\CBM\Functionl_data_folder\clean_revision_analysis"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\07_class_distributions"
os.makedirs(OUT, exist_ok=True)


def find(name):
    hits = glob.glob(os.path.join(ROOT, "**", name), recursive=True)
    if not hits:
        sys.exit("not found: " + name)
    print("using", hits[0])
    return hits[0]


X = np.load(find("X_feature_sequences.npy"))
meta = pd.read_csv(find("sequence_meta_model_ready.csv"))
print("X shape", X.shape, "| meta shape", meta.shape)
print("meta columns:", list(meta.columns))
if X.ndim == 3 and X.shape[1] == 10 and X.shape[2] == 8:
    X = X.transpose(0, 2, 1)

classes = ["Healthy", "Aged", "Damaged"]
label_col = "class_name"
for c in meta.columns:
    vals = set(meta[c].astype(str).unique())
    if vals and vals <= set(classes):
        label_col = c
        break
if label_col is None:
    sys.exit("label column not found")
print("raw labels:", meta[label_col].unique()); y = meta[label_col].astype(str).str.strip().str.capitalize().replace({"Damage": "Damaged"}).values
print("label column:", label_col, {c: int((y == c).sum()) for c in classes})

names = ["Mean_Magnitude", "Std_Magnitude", "Max_Magnitude", "Min_Magnitude",
         "Median_Magnitude", "Active_Pixel_Ratio", "Motion_Entropy",
         "Direction_Variability", "ROI_Area", "ROI_Aspect_Ratio"]
table5_H = [0.36, 137.09, 189.97, 137.62, 47.45, 69.09, 177.60, 179.08, 225.52, 83.13]

S = np.median(X, axis=1)  # (n_sequences, 10)


def fmt(v):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 0.01:
        return f"{v:.3f}"
    return f"{v:.2e}"


rows, tex = [], []
for j, n in enumerate(names):
    groups = [S[y == c, j] for c in classes]
    H = kruskal(*groups).statistic
    r = {"feature": n, "H": round(float(H), 2), "Table5_H": table5_H[j]}
    cells = []
    for c, g in zip(classes, groups):
        q1, md, q3 = np.percentile(g, [25, 50, 75])
        r[c + "_median"], r[c + "_Q1"], r[c + "_Q3"] = md, q1, q3
        cells.append(f"{fmt(md)} [{fmt(q1)}, {fmt(q3)}]")
    rows.append(r)
    tex.append(n.replace("_", " ") + " & " + " & ".join(cells) + r" \\")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "class_distributions.csv"), index=False)
with open(os.path.join(OUT, "class_distributions_rows.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(tex) + "\n")

print("\nH check (recomputed vs Table 5):")
for r in rows:
    print(f"  {r['feature']:<22} {r['H']:>8}  vs {r['Table5_H']}")
print("\nLATEX ROWS (median [Q1, Q3]; Healthy & Aged & Damaged):")
print("\n".join(tex))
print("\nsaved to", OUT)
