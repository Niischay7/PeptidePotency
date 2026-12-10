"""Cross-validated baselines on engineered features."""
import numpy as np, pandas as pd, sys
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.cross_decomposition import PLSRegression
import lightgbm as lgb
import features as F

SEED = 0
tr = pd.read_csv("data/train.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
y_raw = tr.label.values
y = np.log(y_raw)                     # model in log space
X = F.build(tr.sequence.tolist()).values.astype(np.float64)
print("features:", X.shape)

def models():
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40))),
        "svr": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.1, gamma="scale")),
        "pls": make_pipeline(StandardScaler(), PLSRegression(n_components=20)),
        "rf": RandomForestRegressor(n_estimators=600, min_samples_leaf=2,
                                    n_jobs=-1, random_state=SEED),
        "et": ExtraTreesRegressor(n_estimators=800, min_samples_leaf=2,
                                  n_jobs=-1, random_state=SEED),
        "lgbm": lgb.LGBMRegressor(n_estimators=1200, learning_rate=0.02,
                                  num_leaves=15, min_child_samples=15,
                                  colsample_bytree=0.5, subsample=0.8,
                                  subsample_freq=1, reg_lambda=1.0,
                                  random_state=SEED, verbose=-1, n_jobs=-1),
    }

kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
names = list(models())
oof = {m: np.zeros(len(y)) for m in names}
for fold, (i_tr, i_va) in enumerate(kf.split(X)):
    for name, mdl in models().items():
        mdl.fit(X[i_tr], y[i_tr])
        oof[name][i_va] = np.asarray(mdl.predict(X[i_va])).ravel()

print(f"\n{'model':8} {'R2(log)':>9} {'R2(raw)':>9}")
for name in names:
    p = oof[name]
    print(f"{name:8} {r2_score(y, p):9.4f} {r2_score(y_raw, np.exp(p)):9.4f}")

# simple average of the best performers
P = np.column_stack([oof[m] for m in names])
avg = P.mean(1)
print(f"{'avg-all':8} {r2_score(y, avg):9.4f} {r2_score(y_raw, np.exp(avg)):9.4f}")
np.save("oof_base.npy", P)
with open("oof_base_names.txt", "w") as f:
    f.write("\n".join(names))
