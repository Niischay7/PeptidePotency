"""Which target transform maximises raw-scale R2?"""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
import lightgbm as lgb
import features as F

SEED = 0
tr = pd.read_csv("data/train.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
y = tr.label.values
X = F.build(tr.sequence.tolist()).values.astype(np.float64)
LO, HI = y.min(), y.max()

TRANSFORMS = {
    "raw":   (lambda v: v,            lambda p: p),
    "log":   (np.log,                 np.exp),
    "sqrt":  (np.sqrt,                lambda p: np.clip(p, 0, None) ** 2),
    "cbrt":  (np.cbrt,                lambda p: p ** 3),
    "p0.25": (lambda v: v ** 0.25,    lambda p: np.clip(p, 0, None) ** 4),
}

def make(kind):
    if kind == "et":
        return ExtraTreesRegressor(n_estimators=800, min_samples_leaf=2,
                                   n_jobs=-1, random_state=SEED)
    return lgb.LGBMRegressor(n_estimators=1200, learning_rate=0.02, num_leaves=15,
                             min_child_samples=15, colsample_bytree=0.5,
                             subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                             random_state=SEED, verbose=-1, n_jobs=-1)

kf = KFold(10, shuffle=True, random_state=SEED)
print(f"{'model':5} {'target':7} {'R2raw':>8} {'R2clip':>8} {'R2smear':>8}")
for kind in ("et", "lgbm"):
    for name, (fwd, inv) in TRANSFORMS.items():
        oof = np.zeros(len(y)); resid = []
        for i_tr, i_va in kf.split(X):
            m = make(kind)
            z = fwd(y[i_tr])
            m.fit(X[i_tr], z)
            pv = m.predict(X[i_va])
            oof[i_va] = pv
            resid.append(z - m.predict(X[i_tr]))
        pred = inv(oof)
        clip = np.clip(pred, LO, HI)
        # Duan smearing: corrects the bias of inverting a nonlinear transform
        r = np.concatenate(resid)
        smear = np.clip(np.mean([inv(oof + d) for d in
                                 np.random.default_rng(0).choice(r, 200)], axis=0), LO, HI)
        print(f"{kind:5} {name:7} {r2_score(y, pred):8.4f} "
              f"{r2_score(y, clip):8.4f} {r2_score(y, smear):8.4f}")
