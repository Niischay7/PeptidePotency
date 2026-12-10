"""Does the extra descriptor set (CTD/autocorr/PseAAC/QSO) help?"""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
import features as F, features2 as F2

SEED = 0
tr = pd.read_csv("data/train.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
y = tr.label.values
seqs = tr.sequence.tolist()
X1 = F.build(seqs).values.astype(np.float64)
X2 = F2.build2(seqs).values.astype(np.float64)
LO, HI = y.min(), y.max()

sets = {"feat1": X1, "feat2": X2, "feat1+2": np.hstack([X1, X2])}
kf = KFold(10, shuffle=True, random_state=SEED)
for name, X in sets.items():
    oof = np.zeros(len(y))
    for i_tr, i_va in kf.split(X):
        m = ExtraTreesRegressor(n_estimators=600, min_samples_leaf=1,
                                max_features=0.4, n_jobs=4, random_state=SEED)
        m.fit(X[i_tr], y[i_tr])
        oof[i_va] = m.predict(X[i_va])
    print(f"{name:9} {X.shape[1]:5d} feats   R2={r2_score(y, np.clip(oof, LO, HI)):.4f}",
          flush=True)
    np.save(f"oof_et_{name.replace('+','_')}.npy", oof)
