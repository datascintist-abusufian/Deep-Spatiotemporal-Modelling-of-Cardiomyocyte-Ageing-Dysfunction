# Re-extraction of the 10 sequence features (copy of v2 notebook cell 10) with switchable flow method and pixel grid.
import os, math, argparse, time, numpy as np, pandas as pd, cv2
from scipy.stats import spearmanr

BASE = r"G:\CBM\Functionl_data_folder\clean_revision_analysis"
OLD, NEW = r"C:\Users\sufi\Downloads\Functionl_data_folder", r"G:\CBM\Functionl_data_folder"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\04_features"
EXPORT_FPS = 5.0
FEATS = ["Mean_Magnitude", "Std_Magnitude", "Max_Magnitude", "Min_Magnitude", "Median_Magnitude",
         "Active_Pixel_Ratio", "Motion_Entropy", "Direction_Variability", "ROI_Area", "ROI_Aspect_Ratio"]
FB = dict(pyr_scale=.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

ap = argparse.ArgumentParser()
ap.add_argument("--flow", choices=["farneback", "dis"], default="farneback")
ap.add_argument("--grid", choices=["export640", "native"], default="export640")
args = ap.parse_args()
TAG = f"{args.flow}_{args.grid}"

def fix(p):
    p = str(p)
    if os.path.exists(p): return p
    q = p.replace(OLD, NEW)
    if os.path.exists(q): return q
    raise FileNotFoundError(p)

meta = pd.read_csv(BASE + r"\cache\sequence_meta_model_ready.csv")
tf = pd.read_csv(BASE + r"\metadata\roi_track_frames.csv")
lookup = {(int(r.track_id), int(r.rf_frame_index)): r for r in tf.itertuples(index=False)}
man = pd.read_csv(BASE + r"\metadata\manifest.csv").set_index("video_id")

if hasattr(cv2, "DISOpticalFlow_create"):
    DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
else:
    DIS = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

def flow(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if args.flow == "farneback":
        return cv2.calcOpticalFlowFarneback(a, b, None, **FB)
    return DIS.calc(a, b, None)

def box_px(r, w, h, pad=0.05):
    xc, yc, bw, bh = r.x_center, r.y_center, r.width, r.height
    x1 = (xc - bw / 2) * w; x2 = (xc + bw / 2) * w
    y1 = (yc - bh / 2) * h; y2 = (yc + bh / 2) * h
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return (max(0, int(math.floor(x1 - px))), max(0, int(math.floor(y1 - py))),
            min(w, int(math.ceil(x2 + px))), min(h, int(math.ceil(y2 + py))))

def norm_entropy(mag, bins=32):
    v = mag[np.isfinite(mag)].ravel()
    if len(v) == 0: return 0.0
    hist, _ = np.histogram(v, bins=bins); p = hist.astype(float); p = p[p > 0]; p /= p.sum()
    return float(-np.sum(p * np.log2(p)) / np.log2(bins))

def circ_std(theta):
    s, c = np.mean(np.sin(theta)), np.mean(np.cos(theta)); R = np.sqrt(s * s + c * c)
    return float(np.sqrt(max(0, -2 * np.log(max(R, 1e-12)))))

def transition(a, b, r1, r2):
    h, w = a.shape
    p1, p2 = box_px(r1, w, h), box_px(r2, w, h)
    x1, y1, x2, y2 = min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[2], p2[2]), max(p1[3], p2[3])
    if x2 - x1 < 8 or y2 - y1 < 8: raise ValueError("ROI too small")
    f = flow(a[y1:y2, x1:x2], b[y1:y2, x1:x2])
    mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
    area = ((r1.width * r1.height) + (r2.width * r2.height)) / 2
    aspect = ((r1.width / max(r1.height, 1e-9)) + (r2.width / max(r2.height, 1e-9))) / 2
    return np.array([np.mean(mag), np.std(mag), np.max(mag), np.min(mag), np.median(mag),
                     np.mean(mag > 1.0), norm_entropy(mag), circ_std(ang), area, aspect], dtype=np.float32)

X = np.full((len(meta), 8, 10), np.nan, dtype=np.float32)
t0 = time.time(); fails = 0
for vid, rows in meta.groupby("video_id", sort=False):
    frames = None
    if args.grid == "native":
        fps = float(man.loc[vid, "fps"]); cap = cv2.VideoCapture(fix(man.loc[vid, "video_path"])); frames = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        cap.release()
    def get(r):
        if args.grid == "export640":
            return cv2.imread(fix(r.image_path), cv2.IMREAD_GRAYSCALE)
        return frames[min(int(round(r.rf_frame_index * fps / EXPORT_FPS)), len(frames) - 1)]
    for i, seq in rows.iterrows():
        tid, start = int(seq.track_id), int(seq.start_rf_frame)
        try:
            recs = [lookup[(tid, start + k)] for k in range(9)]
            imgs = [get(r) for r in recs]
            for k in range(8):
                X[i, k] = transition(imgs[k], imgs[k + 1], recs[k], recs[k + 1])
        except Exception as e:
            fails += 1; print("FAILED seq", i, vid, e)
    extra = f" | native frames {len(frames)} {frames[0].shape}" if frames else ""
    print(f"{vid}: {len(rows)} sequences done{extra}  [{time.time()-t0:.0f}s]")

np.save(os.path.join(OUT, f"X_{TAG}.npy"), X)
print(f"\nSaved X_{TAG}.npy  shape {X.shape}  failed sequences: {fails}")

orig = np.load(BASE + r"\cache\X_feature_sequences.npy")
if TAG == "farneback_export640":
    print("CHECK vs original features: max abs difference =", float(np.nanmax(np.abs(X - orig))))
a, b = np.median(orig, axis=1), np.nanmedian(X, axis=1)
agree = pd.DataFrame({"feature": FEATS,
                      "spearman_rho_vs_original": [spearmanr(a[:, j], b[:, j], nan_policy="omit")[0] for j in range(10)],
                      "median_ratio_new_over_original": [np.nanmedian(b[:, j]) / np.median(a[:, j]) if np.median(a[:, j]) != 0 else np.nan for j in range(10)]})
agree.to_csv(os.path.join(OUT, f"agreement_{TAG}.csv"), index=False)
print("\n=== Agreement with original (sequence-level temporal median) ===")
print(agree.round(3).to_string(index=False))
