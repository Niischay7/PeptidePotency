"""How much label disagreement exists between near-identical peptides?

If two sequences differing by one residue carry very different labels, no model
can separate them -- that gap is an upper bound on achievable R2.
"""
import numpy as np, pandas as pd
from difflib import SequenceMatcher

tr = pd.read_csv("data/train.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
S = tr.sequence.tolist(); y = tr.label.values
n = len(S)

pairs = []
for i in range(n):
    for j in range(i + 1, n):
        if abs(len(S[i]) - len(S[j])) > 3:
            continue
        r = SequenceMatcher(None, S[i], S[j]).ratio()
        if r >= 0.9:
            pairs.append((i, j, r))
print(f"pairs with similarity >= 0.90: {len(pairs)}")

for lo, hi in [(0.9, 0.95), (0.95, 0.99), (0.99, 1.01)]:
    sel = [(i, j) for i, j, r in pairs if lo <= r < hi]
    if not sel:
        continue
    a = np.array([y[i] for i, _ in sel]); b = np.array([y[j] for _, j in sel])
    ratio = np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-9)
    print(f"\nsim {lo:.2f}-{hi:.2f}  n={len(sel)}")
    print(f"  median fold-difference in label: {np.median(ratio):.2f}x")
    print(f"  90th pct fold-difference:        {np.quantile(ratio, 0.9):.2f}x")
    # R2 if a model predicted each peptide's near-twin's label
    print(f"  R2 of twin-as-prediction:        {1 - ((a-b)**2).sum()/((a-a.mean())**2).sum():.3f}")

# Variance explainable if we knew the true mean of each near-duplicate cluster:
# cluster by >=0.95 similarity via union-find, then measure within-cluster spread
parent = list(range(n))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for i, j, r in pairs:
    if r >= 0.95:
        parent[find(i)] = find(j)
lab = np.array([find(i) for i in range(n)])
df = pd.DataFrame({"c": lab, "y": y})
grp = df.groupby("c").y
within = ((df.y - grp.transform("mean")) ** 2).sum()
total = ((df.y - df.y.mean()) ** 2).sum()
sizes = grp.size()
print(f"\nclusters (sim>=0.95): {len(sizes)}, largest {sizes.max()}, "
      f"singletons {(sizes==1).sum()}")
print(f"ceiling R2 if every cluster predicted perfectly at its mean: "
      f"{1 - within/total:.3f}")
