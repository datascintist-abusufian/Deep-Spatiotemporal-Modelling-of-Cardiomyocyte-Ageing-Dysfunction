import os, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

B = r"G:\CBM\Functionl_data_folder\clean_revision_analysis"
OLD, NEW = r"C:\Users\sufi\Downloads\Functionl_data_folder", r"G:\CBM\Functionl_data_folder"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\06_figure1_assets"
COL = {"Healthy": (178, 114, 0), "Aged": (0, 159, 230), "Damage": (0, 94, 213)}   # BGR, Okabe-Ito
FEATS = ["Mean mag", "SD mag", "Max mag", "Min mag", "Median mag", "Active px", "Entropy", "Dir. var.", "ROI area", "ROI aspect"]
FB = dict(pyr_scale=.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

def fix(p):
    p = str(p)
    return p if os.path.exists(p) else p.replace(OLD, NEW)

meta = pd.read_csv(B + r"\cache\sequence_meta_model_ready.csv")
tf = pd.read_csv(B + r"\metadata\roi_track_frames.csv")
look = {(int(r.track_id), int(r.rf_frame_index)): r for r in tf.itertuples(index=False)}
X = np.load(B + r"\cache\X_feature_sequences.npy")

def box(r, w, h, pad=0.05):
    x1, x2 = (r.x_center - r.width / 2) * w, (r.x_center + r.width / 2) * w
    y1, y2 = (r.y_center - r.height / 2) * h, (r.y_center + r.height / 2) * h
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py))

log = []
for cls in ["Healthy", "Aged", "Damage"]:
    rows = meta[meta.class_name == cls]
    areas = [look[(int(s.track_id), int(s.start_rf_frame))].width * look[(int(s.track_id), int(s.start_rf_frame))].height for s in rows.itertuples()]
    s = rows.iloc[int(np.argmax(areas))]; i = int(s.name)
    recs = [look[(int(s.track_id), int(s.start_rf_frame) + k)] for k in range(9)]
    frames = [cv2.imread(fix(r.image_path), cv2.IMREAD_GRAYSCALE) for r in recs]
    h, w = frames[0].shape
    x1, y1, x2, y2 = box(recs[0], w, h)
    tag = "Damaged" if cls == "Damage" else cls
    cv2.imwrite(os.path.join(OUT, f"{tag}_frame_raw.png"), frames[0])
    vis = cv2.cvtColor(frames[0], cv2.COLOR_GRAY2BGR); cv2.rectangle(vis, (x1, y1), (x2, y2), COL[cls], 2)
    cv2.imwrite(os.path.join(OUT, f"{tag}_frame_with_ROI.png"), vis)
    cv2.imwrite(os.path.join(OUT, f"{tag}_ROI_crop.png"), frames[0][y1:y2, x1:x2])
    if cls == "Healthy":
        for k in range(3):
            cv2.imwrite(os.path.join(OUT, f"stack_frame_t{k+1}.png"), frames[k])
    a, b = frames[0][y1:y2, x1:x2], frames[1][y1:y2, x1:x2]
    f = cv2.calcOpticalFlowFarneback(a, b, None, **FB)
    step = max(4, min(a.shape) // 14)
    yy, xx = np.mgrid[step // 2:a.shape[0]:step, step // 2:a.shape[1]:step]
    fig, ax = plt.subplots(figsize=(3, 3 * a.shape[0] / a.shape[1]))
    ax.imshow(a, cmap="gray"); ax.quiver(xx, yy, f[yy, xx, 0], f[yy, xx, 1], color="#009E73", angles="xy", scale_units="xy", scale=0.5, width=0.006)
    ax.axis("off"); fig.savefig(os.path.join(OUT, f"{tag}_flow_quiver.svg"), bbox_inches="tight", pad_inches=0); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 3.2))
    Z = (X[i] - np.median(X, axis=(0, 1))) / (np.subtract(*np.percentile(X, [75, 25], axis=(0, 1))) + 1e-9)
    im = ax.imshow(Z, cmap="viridis", aspect="auto"); ax.set_xticks(range(10)); ax.set_xticklabels(FEATS, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(8)); ax.set_yticklabels([f"t{k+1}" for k in range(8)], fontsize=7); fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{tag}_descriptor_matrix_8x10.svg")); plt.close(fig)
    log.append(dict(class_name=tag, sequence_index=i, video_id=s.video_id, track_id=int(s.track_id), start_rf_frame=int(s.start_rf_frame), image=os.path.basename(fix(recs[0].image_path))))

pd.DataFrame(log).to_csv(os.path.join(OUT, "asset_provenance.csv"), index=False)
print(pd.DataFrame(log).to_string(index=False))
print("\nFiles:"); [print(" ", f) for f in sorted(os.listdir(OUT))]
