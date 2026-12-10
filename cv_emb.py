"""CV on PLM embeddings, engineered features, and their union."""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
import features as F

SEED = 0
tr = pd.read_csv("data/train.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
y = tr.label.values
Xf = F.build(tr.sequence.tolist()).values.astype(np.float64)
LO, HI = y.min(), y.max()

blocks = {"feat": Xf}
for k in ("esm35", "esm150", "esm650"):
    blocks[k] = np.load(f"emb_{k}_train.npy").astype(np.float64)
blocks["feat+esm650"] = np.hstack([Xf, blocks["esm650"]])
blocks["feat+esm150"] = np.hstack([Xf, blocks["esm150"]])

# sqrt target: compromise between raw-scale metric and skew
fwd, inv = (lambda v: v), (lambda p: p)

def models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 40))),
        "svr": make_pipeline(StandardScaler(), SVR(C=30, epsilon=0.5)),
        "et": ExtraTreesRegressor(n_estimators=600, min_samples_leaf=2,
                                  n_jobs=-1, random_state=SEED),
    }

kf = KFold(10, shuffle=True, random_state=SEED)
store = {}
print(f"{'block':13} {'model':6} {'R2raw':>8}")
for bname, X in blocks.items():
    for mname in models():
        oof = np.zeros(len(y))
        for i_tr, i_va in kf.split(X):
            m = models()[mname]
            m.fit(X[i_tr], fwd(y[i_tr]))
            oof[i_va] = np.asarray(m.predict(X[i_va])).ravel()
        pred = np.clip(inv(oof), LO, HI)
        store[f"{bname}|{mname}"] = oof
        print(f"{bname:13} {mname:6} {r2_score(y, pred):8.4f}", flush=True)

np.savez("oof_emb.npz", **store)
