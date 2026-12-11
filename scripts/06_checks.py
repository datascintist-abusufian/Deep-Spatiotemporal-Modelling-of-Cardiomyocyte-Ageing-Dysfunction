import os, pandas as pd
from sklearn.metrics import roc_auc_score
B = r"G:\CBM\Functionl_data_folder\clean_revision_analysis"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\05_checks"

# 1) Export timing: native frames between consecutive Roboflow frames (uniform 5 fps export check)
m = pd.read_csv(B + r"\metadata\roboflow_to_native_frame_map.csv").sort_values(["video_id", "rf_frame_index"])
v = pd.read_csv(B + r"\metadata\manifest.csv")[["video_id", "fps", "frame_count", "duration_s"]]
m["d_rf"] = m.groupby("video_id").rf_frame_index.diff(); m["d_nat"] = m.groupby("video_id").native_frame_index.diff()
n_exp = m.groupby("video_id").rf_frame_index.agg(["min", "max", "count"]).reset_index()
c = (m[m.d_rf == 1].groupby("video_id").agg(median_step=("d_nat", "median"), min_step=("d_nat", "min"),
     max_step=("d_nat", "max"), match_mae=("match_mae_48x48", "median")).reset_index()
     .merge(v, on="video_id").merge(n_exp, on="video_id"))
c["exported_frames_per_second"] = (c["count"] / c["duration_s"]).round(2)
c.to_csv(os.path.join(OUT, "export_timing_check.csv"), index=False)
print("=== 1) Export timing (exported frames / video duration) ===")
print(c[["video_id", "fps", "duration_s", "count", "exported_frames_per_second", "median_step", "min_step", "max_step"]].to_string(index=False))

# 2) Farneback grid row for the settings actually used for the features
g = pd.read_csv(B + r"\results\run4_farneback_grid.csv")
used = g[(g.winsize == 15) & (g.levels == 3) & (g.poly_n == 5) & (g.poly_sigma == 1.2) & (g.iterations == 3)]
used.to_csv(os.path.join(OUT, "farneback_used_settings_grid_row.csv"), index=False)
print("\n=== 2) Grid row for USED Farneback settings ===")
print(used.to_string(index=False))

# 3) Per-class one-vs-rest AUC from the paper OOF predictions
d = pd.read_csv(B + r"\results\run1_oof_predictions.csv")
P = ["p_Healthy", "p_Aged", "p_Damage"]
r = [{"seed": s, "fold": f, **{cn: roc_auc_score((g2.y_true == k).astype(int), g2[P[k]])
      for k, cn in enumerate(["Healthy", "Aged", "Damaged"])}} for (s, f), g2 in d.groupby(["seed", "fold"])]
x = pd.DataFrame(r); x.to_csv(os.path.join(OUT, "per_class_auc.csv"), index=False)
print("\n=== 3) Per-class one-vs-rest AUC (25 runs) ===")
print(x[["Healthy", "Aged", "Damaged"]].agg(["mean", "std", "min", "max"]).round(3).to_string())
print("\nSaved to:", OUT)
