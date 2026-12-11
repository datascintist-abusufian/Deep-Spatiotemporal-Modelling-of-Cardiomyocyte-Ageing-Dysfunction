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

# pick the Healthy sequence/transition with the largest mean flow magnitude, among reasonably large ROIs
H = meta.index[meta.class_name == "Healthy"].to_numpy()
area = np.array([X[i, 0, 8] for i in H]); keep = H[area >= np.median(area)]
best = max(((i, t) for i in keep for t in range(8)), key=lambda it: X[it[0], it[1], 0])
i, t = best; s = meta.iloc[i]
recs = [look[(int(s.track_id), int(s.start_rf_frame) + k)] for k in range(9)]
fr = [cv2.imread(fix(r.image_path), cv2.IMREAD_GRAYSCALE) for r in recs]
h, w = fr[0].shape

def box(r, pad=0.05):
    x1, x2 = (r.x_center - r.width / 2) * w, (r.x_center + r.width / 2) * w
    y1, y2 = (r.y_center - r.height / 2) * h, (r.y_center + r.height / 2) * h
    return int(x1), int(y1), int(x2), int(y2)

# Step 1 assets: three consecutive frames starting at the chosen transition + frame with ROI
for k in range(3):
    cv2.imwrite(os.path.join(OUT, f"stack_frame_t{k+1}_v3.png"), fr[min(t + k, 8)])
vis = cv2.cvtColor(fr[t], cv2.COLOR_GRAY2BGR); x1, y1, x2, y2 = box(recs[t]); cv2.rectangle(vis, (x1, y1), (x2, y2), (178, 114, 0), 3)
cv2.imwrite(os.path.join(OUT, "Healthy_frame_with_ROI_v3.png"), vis)

# Step 2 asset: flow on the exact ROI used for the features (union of boxes t and t+1, 5% pad)
def pbox(r, pad=0.05):
    x1, y1, x2, y2 = box(r); px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py))
p1, p2 = pbox(recs[t]), pbox(recs[t + 1])
X1, Y1, X2, Y2 = min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[2], p2[2]), max(p1[3], p2[3])
A, Bf = fr[t][Y1:Y2, X1:X2], fr[t + 1][Y1:Y2, X1:X2]
f = cv2.calcOpticalFlowFarneback(A, Bf, None, **FB); mag = np.hypot(f[..., 0], f[..., 1])
step = max(5, min(A.shape) // 10)
yy, xx = np.mgrid[step // 2:A.shape[0]:step, step // 2:A.shape[1]:step]
p95 = float(np.percentile(mag, 95)); k = max(1.0, round((0.8 * step) / max(p95, 1e-6)))
fig, ax = plt.subplots(figsize=(3.2, 3.2 * A.shape[0] / A.shape[1]))
ax.imshow(A, cmap="gray")
ax.quiver(xx, yy, f[yy, xx, 0] * k, f[yy, xx, 1] * k, color="#009E73", angles="xy", scale_units="xy", scale=1, width=0.012, headwidth=4, headlength=4)
ax.axis("off"); fig.savefig(OUT + r"\Healthy_flow_quiver_v3.svg", bbox_inches="tight", pad_inches=0); fig.savefig(OUT + r"\Healthy_flow_quiver_v3.pdf", bbox_inches="tight", pad_inches=0); plt.close(fig)

# Step 3 asset: descriptor matrix of the same sequence
flat = X.reshape(-1, 10); mu, sd = flat.mean(0), flat.std(0) + 1e-12
Z = np.clip((X[i] - mu) / sd, -3, 3)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
im = ax.imshow(Z, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(10)); ax.set_xticklabels(FEATS, rotation=55, ha="right", fontsize=9)
ax.set_yticks(range(8)); ax.set_yticklabels([f"t{q+1}" for q in range(8)], fontsize=9)
ax.set_xlabel("Descriptor", fontsize=9); ax.set_ylabel("Transition", fontsize=9)
cb = fig.colorbar(im, ax=ax, fraction=0.045); cb.set_label("z-score", fontsize=9); cb.ax.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(OUT + r"\Healthy_descriptor_matrix_8x10_v3.svg"); fig.savefig(OUT + r"\Healthy_descriptor_matrix_8x10_v3.pdf"); plt.close(fig)

pd.DataFrame([dict(asset="v3 Step1-3", class_name="Healthy", sequence_index=i, video_id=s.video_id, track_id=int(s.track_id),
                   transition=f"t{t+1}->t{t+2}", image=os.path.basename(fix(recs[t].image_path)),
                   p95_flow_px=round(p95, 3), arrow_scale=k)]).to_csv(OUT + r"\asset_provenance_v3.csv", index=False)
print(f"Chosen: sequence {i}, {s.video_id}, track {int(s.track_id)}, transition t{t+1}->t{t+2}")
print(f"Flow: mean magnitude {X[i,t,0]:.2f} px, 95th percentile {p95:.2f} px per 0.2 s; arrows scaled x{k:.0f} for visibility")
print("Saved v3 assets to", OUT)
