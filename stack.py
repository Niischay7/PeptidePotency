"""Final model: per-block base learners -> ridge stack -> submission."""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score
import lightgbm as lgb
import features as F

SEED = 0
tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
te["sequence"] = te.sequence.str.strip().str.upper()
y = tr.label.values
LO, HI = y.min(), y.max()

# ---- feature blocks, built once over train+test together ----
seqs = tr.sequence.tolist() + te.sequence.tolist()
n = len(tr)
Fall = F.build(seqs).values.astype(np.float64)
blocks = {"feat": (Fall[:n], Fall[n:])}
for k in ("esm35", "esm150", "esm650"):
    a = np.load(f"emb_{k}_train.npy").astype(np.float64)
    b = np.load(f"emb_{k}_test.npy").astype(np.float64)
    blocks[k] = (a, b)
blocks["feat+esm650"] = (np.hstack([blocks["feat"][0], blocks["esm650"][0]]),
                         np.hstack([blocks["feat"][1], blocks["esm650"][1]]))


def scaled(est):
    """Standardize y so margin-based losses see a sane scale."""
    return TransformedTargetRegressor(est, transformer=StandardScaler())


def learners():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 50))),
        "svr": make_pipeline(StandardScaler(),
                             scaled(SVR(C=10, epsilon=0.05, gamma="scale"))),
        "krr": make_pipeline(StandardScaler(),
                             scaled(KernelRidge(alpha=1.0, kernel="rbf",
                                                gamma=1e-3))),
        "et": ExtraTreesRegressor(n_estimators=1000, min_samples_leaf=1,
                                  max_features=0.4, n_jobs=-1, random_state=SEED),
        "rf": RandomForestRegressor(n_estimators=800, min_samples_leaf=1,
                                    max_features=0.3, n_jobs=-1, random_state=SEED),
        "lgbm": lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.02,
                                  num_leaves=15, min_child_samples=10,
                                  colsample_bytree=0.4, subsample=0.8,
                                  subsample_freq=1, reg_lambda=1.0,
                                  random_state=SEED, verbose=-1, n_jobs=-1),
    }

# tree models on 1280-d embeddings are slow and weak; keep combos sensible
COMBOS = [(b, m) for b in blocks for m in learners()
          if not (b.startswith("esm") and m in ("rf",))]

kf = KFold(10, shuffle=True, random_state=SEED)
oof = {}
test_pred = {}
print(f"{'block':13} {'model':6} {'R2raw':>8}", flush=True)
for bname, (Xtr, Xte) in blocks.items():
    for mname in learners():
        if (bname, mname) not in COMBOS:
            continue
        o = np.zeros(len(y))
        tp = np.zeros((kf.get_n_splits(), len(Xte)))
        for f, (i_tr, i_va) in enumerate(kf.split(Xtr)):
            m = learners()[mname]
            m.fit(Xtr[i_tr], y[i_tr])
            o[i_va] = np.asarray(m.predict(Xtr[i_va])).ravel()
            tp[f] = np.asarray(m.predict(Xte)).ravel()
        key = f"{bname}|{mname}"
        oof[key] = o
        test_pred[key] = tp.mean(0)
        print(f"{bname:13} {mname:6} {r2_score(y, np.clip(o, LO, HI)):8.4f}", flush=True)

keys = sorted(oof)
P = np.column_stack([oof[k] for k in keys])
T = np.column_stack([test_pred[k] for k in keys])
np.savez("stack_level1.npz", P=P, T=T, keys=np.array(keys), y=y)

# ---- level 2: non-negative-ish ridge stack, itself cross-validated ----
meta_oof = np.zeros(len(y))
for i_tr, i_va in kf.split(P):
    s = Ridge(alpha=1.0, positive=True).fit(P[i_tr], y[i_tr])
    meta_oof[i_va] = s.predict(P[i_va])
print(f"\nstack        meta   {r2_score(y, np.clip(meta_oof, LO, HI)):8.4f}")
print(f"mean-of-all         {r2_score(y, np.clip(P.mean(1), LO, HI)):8.4f}")

final = Ridge(alpha=1.0, positive=True).fit(P, y)
w = pd.Series(final.coef_, index=keys).sort_values(ascending=False)
print("\nstack weights:\n", w[w > 1e-6].round(3).to_string())

pred = np.clip(final.predict(T), LO, HI)
sub = pd.DataFrame({"id": te.id.values, "label": pred})
sub.to_csv("submission.csv", index=False)
print("\nwrote submission.csv", sub.shape)
print(sub.label.describe().round(2).to_dict())
