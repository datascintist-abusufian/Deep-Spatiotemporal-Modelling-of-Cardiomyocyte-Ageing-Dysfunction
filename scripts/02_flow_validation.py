import os, numpy as np, pandas as pd, cv2

SRC = r"G:\CBM\Functionl_data_folder\clean_revision_analysis\cache\raw_roi_sequences.npy"
OUT = r"G:\CBM\CBM_R2_Revision_2026-12\02_flow_validation"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

a = np.load(SRC)[:, :, 0]                      # (448, 9, 96, 96) uint8
N, T, H, W = a.shape
gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
M = 8                                          # ignore 8-px border in all metrics
inner = (slice(M, H - M), slice(M, W - M))

def make_dis():
    if hasattr(cv2, "DISOpticalFlow_create"):
        return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
dis = make_dis()

METHODS = {
    "ZeroFlow (baseline)":         lambda a0, a1: np.zeros((H, W, 2), np.float32),
    "Farneback USED (n5,s1.2)":    lambda a0, a1: cv2.calcOpticalFlowFarneback(a0, a1, None, 0.5, 3, 15, 3, 5, 1.2, 0),
    "Farneback ALT (n7,s1.5)":     lambda a0, a1: cv2.calcOpticalFlowFarneback(a0, a1, None, 0.5, 3, 15, 3, 7, 1.5, 0),
    "DIS (medium)":                lambda a0, a1: dis.calc(a0, a1, None),
}

def warp(img, flow):
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def metrics(a0, a1, f, b):
    i0, i1 = a0.astype(np.float32) / 255.0, a1.astype(np.float32) / 255.0
    photo = np.abs(warp(i1, f) - i0)[inner].mean()
    b_at = np.dstack([warp(b[..., 0], f), warp(b[..., 1], f)])
    fb = np.linalg.norm(f + b_at, axis=2)[inner].mean()
    mag = np.linalg.norm(f, axis=2)[inner].mean()
    return photo, fb, mag

# 1) Real frame pairs: all 448 sequences x 8 transitions
rows = []
for s in range(N):
    for t in range(T - 1):
        a0, a1 = np.ascontiguousarray(a[s, t]), np.ascontiguousarray(a[s, t + 1])
        for name, fn in METHODS.items():
            f, b = fn(a0, a1).astype(np.float32), fn(a1, a0).astype(np.float32)
            p, fb, mag = metrics(a0, a1, f, b)
            rows.append(dict(method=name, seq=s, t=t, photometric_mae=p, fb_error_px=fb, mean_flow_px=mag))
real = pd.DataFrame(rows)
real.to_csv(os.path.join(OUT, "real_pairs_all_methods.csv"), index=False)

# 2) Synthetic pairs with KNOWN motion (smooth translation + small scaling)
syn = []
for k in range(200):
    s, t = rng.integers(N), rng.integers(T)
    a0 = np.ascontiguousarray(a[s, t])
    tx, ty = rng.uniform(-2, 2, 2)
    sc = rng.uniform(-0.02, 0.02)
    dx = (tx + sc * (gx - W / 2)).astype(np.float32)
    dy = (ty + sc * (gy - H / 2)).astype(np.float32)
    a1 = cv2.remap(a0, gx - dx, gy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    true = np.dstack([dx, dy])
    for name, fn in METHODS.items():
        f = fn(a0, a1).astype(np.float32)
        epe = np.linalg.norm(f - true, axis=2)[inner].mean()
        syn.append(dict(method=name, pair=k, epe_px=epe))
syn = pd.DataFrame(syn)
syn.to_csv(os.path.join(OUT, "synthetic_pairs_all_methods.csv"), index=False)

# 3) Summary
zero = real[real.method == "ZeroFlow (baseline)"].set_index(["seq", "t"])["photometric_mae"]
summ = []
for name in METHODS:
    r = real[real.method == name]
    pm = r.set_index(["seq", "t"])["photometric_mae"]
    summ.append(dict(
        method=name,
        n_real_pairs=len(r),
        photometric_mae=r.photometric_mae.mean(),
        improvement_vs_zero_pct=100 * (1 - r.photometric_mae.mean() / zero.mean()),
        pct_pairs_better_than_zero=100 * (pm < zero.loc[pm.index]).mean(),
        fb_error_px=r.fb_error_px.mean(),
        mean_flow_px=r.mean_flow_px.mean(),
        fb_relative_to_flow=r.fb_error_px.mean() / max(r.mean_flow_px.mean(), 1e-9),
        synthetic_epe_px=syn[syn.method == name].epe_px.mean(),
        synthetic_epe_sd=syn[syn.method == name].epe_px.std(),
    ))
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(OUT, "flow_validation_summary.csv"), index=False)
pd.set_option("display.width", 250)
print(summ.round(5).to_string(index=False))
print("\nSaved to:", OUT)
