# Faithful re-implementation of CardioFlow_MANUSCRIPT_ALIGNED_FINAL_ANALYSIS_v2 cells 11-12
# (nested grouped CV, identical folds/seeds/grid/early stopping), with selectable feature sets.
import os, json, random, argparse, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

BASE = r"G:\CBM\Functionl_data_folder\clean_revision_analysis"
OUTROOT = r"G:\CBM\CBM_R2_Revision_2026-12\03_retrain"
FEATS = ["Mean_Magnitude", "Std_Magnitude", "Max_Magnitude", "Min_Magnitude", "Median_Magnitude",
         "Active_Pixel_Ratio", "Motion_Entropy", "Direction_Variability", "ROI_Area", "ROI_Aspect_Ratio"]
PRESETS = {"all": FEATS, "motion": FEATS[:8], "geometry": FEATS[8:]}

ap = argparse.ArgumentParser()
ap.add_argument("--x", default=BASE + r"\cache\X_feature_sequences.npy")
ap.add_argument("--features", default="all")
ap.add_argument("--tag", required=True)
args = ap.parse_args()

cols = PRESETS.get(args.features) or args.features.split(",")
idx = [FEATS.index(c) for c in cols]
X_FEATURE = np.load(args.x).astype(np.float32)[:, :, idx]
meta = pd.read_csv(BASE + r"\cache\sequence_meta_model_ready.csv")
assert len(meta) == X_FEATURE.shape[0], "X and metadata length differ"
CLASS_TO_INT = {"Healthy": 0, "Aged": 1, "Damage": 2}
Y = meta.class_name.map(CLASS_TO_INT).to_numpy(np.int64)
GROUPS = meta.video_id.to_numpy()
fold_records = json.load(open(BASE + r"\metadata\folds.json"))

T_FLOW, INNER_FOLDS, BATCH_SIZE, EPOCHS = 8, 3, 64, 20
MODEL_SEEDS = [42, 101, 202, 303, 404]
GRID = [
    {"d_model": 64, "nhead": 4, "layers": 2, "ff": 256, "dropout": .1, "lr": 1e-3},
    {"d_model": 64, "nhead": 4, "layers": 2, "ff": 256, "dropout": .2, "lr": 1e-3},
    {"d_model": 64, "nhead": 4, "layers": 2, "ff": 256, "dropout": .1, "lr": 5e-4},
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def fit_scale_3d(Xtr, *Xothers):
    sc = RobustScaler(); sc.fit(Xtr.reshape(-1, Xtr.shape[-1]))
    outs = [sc.transform(Xtr.reshape(-1, Xtr.shape[-1])).reshape(Xtr.shape).astype(np.float32)]
    for X in Xothers:
        outs.append(sc.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32))
    return (sc, *outs)

def multiclass_metrics(y, prob):
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    try:
        aucv = roc_auc_score(label_binarize(y, classes=[0, 1, 2]), prob, average="macro", multi_class="ovr")
    except Exception:
        aucv = np.nan
    out = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"), "macro_auc": aucv}
    for k, c in enumerate(["Healthy", "Aged", "Damage"]):
        out["precision_" + c], out["recall_" + c], out["f1_" + c] = p[k], r[k], f[k]
    return out

def fold_indices(fr):
    tr = np.where(np.isin(GROUPS, fr["train_groups"]))[0]
    te = np.where(np.isin(GROUPS, fr["test_groups"]))[0]
    assert not (set(GROUPS[tr]) & set(GROUPS[te]))
    return tr, te

class AttentionPooling(nn.Module):
    def __init__(self, d):
        super().__init__(); self.a = nn.Linear(d, 1)
    def forward(self, x):
        w = torch.softmax(self.a(x), dim=1); return (w * x).sum(1)

class FeatureTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, layers=2, ff=256, dropout=.1):
        super().__init__()
        self.emb = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, T_FLOW, d_model) * .02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.pool = AttentionPooling(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, 3))
    def forward(self, x):
        z = self.emb(x) + self.pos[:, :x.shape[1]]
        return self.head(self.pool(self.tr(z)))

def predict_model(model, X):
    model.eval(); out = []
    dl = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for (xb,) in dl:
            out.append(torch.softmax(model(xb.to(DEVICE)), 1).cpu().numpy())
    return np.vstack(out)

def train_model(Xtr, ytr, Xva, yva, cfg, seed):
    set_seed(seed)
    model = FeatureTransformer(Xtr.shape[-1], cfg["d_model"], cfg["nhead"], cfg["layers"], cfg["ff"], cfg["dropout"]).to(DEVICE)
    cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEVICE))
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=BATCH_SIZE, shuffle=True)
    best, bestf = None, -1
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        mf = f1_score(yva, predict_model(model, Xva).argmax(1), average="macro")
        if mf > bestf:
            bestf = mf; best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return model, bestf

def inner_select(X, y, groups, seed):
    gkf = GroupKFold(n_splits=min(INNER_FOLDS, len(np.unique(groups))))
    scores = []
    for cfg in GRID:
        ss = []
        for a, b in gkf.split(X, y, groups):
            _, Xa, Xb = fit_scale_3d(X[a], X[b])
            m, _ = train_model(Xa, y[a], Xb, y[b], cfg, seed)
            ss.append(f1_score(y[b], predict_model(m, Xb).argmax(1), average="macro"))
        scores.append((np.mean(ss), cfg))
    return max(scores, key=lambda z: z[0])[1]

OUT = os.path.join(OUTROOT, args.tag); os.makedirs(OUT, exist_ok=True)
print("Tag:", args.tag, "| features:", cols, "| X:", X_FEATURE.shape, "| device:", DEVICE)
t0 = time.time(); rows = []; oof = []
for fr in fold_records:
    tr, te = fold_indices(fr)
    for seed in MODEL_SEEDS:
        cfg = inner_select(X_FEATURE[tr], Y[tr], GROUPS[tr], seed)
        inner = GroupKFold(n_splits=min(INNER_FOLDS, len(np.unique(GROUPS[tr]))))
        ia, ib = next(inner.split(X_FEATURE[tr], Y[tr], GROUPS[tr]))
        fit, val = tr[ia], tr[ib]
        _, Xfit, Xval, Xte = fit_scale_3d(X_FEATURE[fit], X_FEATURE[val], X_FEATURE[te])
        model, _ = train_model(Xfit, Y[fit], Xval, Y[val], cfg, seed)
        prob = predict_model(model, Xte)
        met = multiclass_metrics(Y[te], prob)
        rows.append({"fold": fr["fold"], "seed": seed, "hyperparams": json.dumps(cfg), **met})
        for j, ix in enumerate(te):
            oof.append({"fold": fr["fold"], "seed": seed, "sequence_index": int(ix), "video_id": GROUPS[ix],
                        "y_true": int(Y[ix]), "p_Healthy": prob[j, 0], "p_Aged": prob[j, 1], "p_Damage": prob[j, 2]})
        print(f"fold {fr['fold']} seed {seed}: macroF1={met['macro_f1']:.4f} AUC={met['macro_auc']:.4f}  [{time.time()-t0:.0f}s]")

runs = pd.DataFrame(rows); runs.to_csv(os.path.join(OUT, "run_metrics.csv"), index=False)
pd.DataFrame(oof).to_csv(os.path.join(OUT, "oof_predictions.csv"), index=False)
keep = ["accuracy", "macro_f1", "macro_auc", "recall_Healthy", "recall_Aged", "recall_Damage", "f1_Aged"]
summ = runs[keep].agg(["mean", "std"]).T.round(3)
summ.to_csv(os.path.join(OUT, "summary.csv"))
print("\n=== SUMMARY:", args.tag, "===")
print(summ.to_string())
print("Saved to:", OUT)
