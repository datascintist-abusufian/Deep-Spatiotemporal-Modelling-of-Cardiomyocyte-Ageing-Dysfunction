import os, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = r"G:\CBM\Functionl_data_folder\clean_revision_analysis"
OLD, NEW = r"C:\Users\sufi\Downloads\Functionl_data_folder", r"G:\CBM\Functionl_data_folder"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\figurediagram"
FB = dict(pyr_scale=.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
FEATS = ["Mean mag", "SD mag", "Max mag", "Min mag", "Median mag", "Active px", "Entropy", "Dir. var.", "ROI area", "ROI aspect"]
fix = lambda p: p if os.path.exists(str(p)) else str(p).replace(OLD, NEW)
meta = pd.read_csv(B + r"\cache\sequence_meta_model_ready.csv")
tf = pd.read_csv(B + r"\metadata\roi_track_frames.csv")
look = {(int(r.track_id), int(r.rf_frame_index)): r for r in tf.itertuples(index=False)}
X = np.load(B + r"\cache\X_feature_sequences.npy")
prov = pd.read_csv(OUT + r"\asset_provenance.csv")
i = int(prov.loc[prov.class_name == "Healthy", "sequence_index"].iloc[0]); s = meta.iloc[i]

# 1) Descriptor matrix: per-feature standardisation over all 448 x 8 transitions, clipped to +/-3
flat = X.reshape(-1, 10); mu, sd = flat.mean(0), flat.std(0) + 1e-12
Z = np.clip((X[i] - mu) / sd, -3, 3)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
im = ax.imshow(Z, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(10)); ax.set_xticklabels(FEATS, rotation=55, ha="right", fontsize=9)
ax.set_yticks(range(8)); ax.set_yticklabels([f"t{k+1}" for k in range(8)], fontsize=9)
ax.set_xlabel("Descriptor", fontsize=9); ax.set_ylabel("Transition", fontsize=9)
cb = fig.colorbar(im, ax=ax, fraction=0.045); cb.set_label("z-score", fontsize=9); cb.ax.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(OUT + r"\Healthy_descriptor_matrix_8x10_v2.svg"); fig.savefig(OUT + r"\Healthy_descriptor_matrix_8x10_v2.pdf"); plt.close(fig)

# 2) Flow: same ROI, wider padding, arrows scaled for visibility (factor reported)
r0, r1 = look[(int(s.track_id), int(s.start_rf_frame))], look[(int(s.track_id), int(s.start_rf_frame) + 1)]
a = cv2.imread(fix(r0.image_path), cv2.IMREAD_GRAYSCALE); b = cv2.imread(fix(r1.image_path), cv2.IMREAD_GRAYSCALE)
h, w = a.shape; cx, cy = r0.x_center * w, r0.y_center * h; half = int(max(r0.width * w, r0.height * h) * 0.75)
x1, x2, y1, y2 = max(0, int(cx - half)), min(w, int(cx + half)), max(0, int(cy - half)), min(h, int(cy + half))
A, Bf = a[y1:y2, x1:x2], b[y1:y2, x1:x2]
f = cv2.calcOpticalFlowFarneback(A, Bf, None, **FB); mag = np.hypot(f[..., 0], f[..., 1])
step = max(6, min(A.shape) // 12)
yy, xx = np.mgrid[step // 2:A.shape[0]:step, step // 2:A.shape[1]:step]
p95 = float(np.percentile(mag, 95)); k = (0.9 * step) / max(p95, 1e-6)
fig, ax = plt.subplots(figsize=(3.2, 3.2 * A.shape[0] / A.shape[1]))
ax.imshow(A, cmap="gray")
ax.quiver(xx, yy, f[yy, xx, 0] * k, f[yy, xx, 1] * k, color="#009E73", angles="xy", scale_units="xy", scale=1, width=0.012, headwidth=4, headlength=4)
bx0, by0 = int(r0.x_center * w - r0.width * w / 2) - x1, int(r0.y_center * h - r0.height * h / 2) - y1
ax.add_patch(plt.Rectangle((bx0, by0), r0.width * w, r0.height * h, fill=False, ec="#0072B2", lw=1.5))
ax.axis("off"); fig.savefig(OUT + r"\Healthy_flow_quiver_v2.svg", bbox_inches="tight", pad_inches=0); fig.savefig(OUT + r"\Healthy_flow_quiver_v2.pdf", bbox_inches="tight", pad_inches=0); plt.close(fig)
print(f"Flow: 95th-percentile magnitude = {p95:.2f} px per 0.2 s; arrows scaled x{k:.1f} for visibility")
print("Saved: Healthy_descriptor_matrix_8x10_v2.svg/.pdf and Healthy_flow_quiver_v2.svg/.pdf in", OUT)
