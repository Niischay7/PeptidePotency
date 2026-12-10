"""Additional peptide descriptors: CTD, autocorrelation, PseAAC, QSO."""
import numpy as np, pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"

# Seven standard property classes used for CTD (composition/transition/distribution)
CTD_CLASSES = {
    "hydrophob": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "vdw":       ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity":  ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizab": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge":    ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "ss":        ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvacc":   ("ALFCGIVW", "RKQEND", "MPSTHY"),
}

# normalized scales for autocorrelation descriptors
SCALES = {
    "hydro": dict(A=0.62, R=-2.53, N=-0.78, D=-0.90, C=0.29, Q=-0.85, E=-0.74,
                  G=0.48, H=-0.40, I=1.38, L=1.06, K=-1.50, M=0.64, F=1.19,
                  P=0.12, S=-0.18, T=-0.05, W=0.81, Y=0.26, V=1.08),
    "vol": dict(A=27.5, R=105.0, N=58.7, D=40.0, C=44.6, Q=80.7, E=62.0,
                G=0.0, H=79.0, I=93.5, L=93.5, K=100.0, M=94.1, F=115.5,
                P=41.9, S=29.3, T=51.6, W=145.5, Y=117.3, V=71.5),
    "polarity": dict(A=8.1, R=10.5, N=11.6, D=13.0, C=5.5, Q=10.5, E=12.3,
                     G=9.0, H=10.4, I=5.2, L=4.9, K=11.3, M=5.7, F=5.2,
                     P=8.0, S=9.2, T=8.6, W=5.4, Y=6.2, V=5.9),
    "sasa": dict(A=1.181, R=2.560, N=1.655, D=1.587, C=1.461, Q=1.932,
                 E=1.862, G=0.881, H=2.025, I=1.810, L=1.931, K=2.258,
                 M=2.034, F=2.228, P=1.468, S=1.298, T=1.525, W=2.663,
                 Y=2.368, V=1.645),
    "flex": dict(A=0.360, R=0.530, N=0.460, D=0.510, C=0.350, Q=0.490,
                 E=0.500, G=0.540, H=0.320, I=0.460, L=0.370, K=0.470,
                 M=0.300, F=0.310, P=0.510, S=0.510, T=0.440, W=0.310,
                 Y=0.420, V=0.390),
}
# z-score each scale so autocorrelations are comparable
NORM = {}
for name, d in SCALES.items():
    v = np.array([d[a] for a in AA], float)
    v = (v - v.mean()) / v.std()
    NORM[name] = dict(zip(AA, v))

# Schneider-Wrede distance matrix proxy for quasi-sequence-order:
# use normalized euclidean distance between residues in scale space
_M = np.array([[NORM[s][a] for s in NORM] for a in AA])
_DIST = np.sqrt(((_M[:, None, :] - _M[None, :, :]) ** 2).sum(-1))
_DIST /= _DIST.max()
_IDX = {a: i for i, a in enumerate(AA)}


def ctd(seq, out):
    n = len(seq)
    for prop, groups in CTD_CLASSES.items():
        enc = []
        for a in seq:
            for gi, g in enumerate(groups):
                if a in g:
                    enc.append(gi)
                    break
            else:
                enc.append(1)
        enc = np.array(enc)
        # Composition
        for gi in range(3):
            out[f"ctdC_{prop}{gi}"] = (enc == gi).mean()
        # Transition between classes
        for p in [(0, 1), (0, 2), (1, 2)]:
            t = sum(1 for i in range(n - 1)
                    if {enc[i], enc[i + 1]} == set(p))
            out[f"ctdT_{prop}{p[0]}{p[1]}"] = t / max(n - 1, 1)
        # Distribution: where the first/25/50/75/100% of each class occurs
        for gi in range(3):
            pos = np.where(enc == gi)[0]
            if len(pos) == 0:
                for q in (0, 25, 50, 75, 100):
                    out[f"ctdD_{prop}{gi}_{q}"] = 0.0
            else:
                for q in (0, 25, 50, 75, 100):
                    k = int(np.ceil(q / 100 * len(pos))) - 1
                    k = max(k, 0)
                    out[f"ctdD_{prop}{gi}_{q}"] = (pos[k] + 1) / n


def autocorr(seq, out, lags=(1, 2, 3, 4, 5, 6, 7)):
    n = len(seq)
    for sname, sc in NORM.items():
        v = np.array([sc.get(a, 0.0) for a in seq])
        mu = v.mean()
        for lag in lags:
            if n - lag <= 0:
                out[f"moran_{sname}_{lag}"] = 0.0
                out[f"geary_{sname}_{lag}"] = 0.0
                out[f"nmb_{sname}_{lag}"] = 0.0
                continue
            d = v - mu
            denom = (d ** 2).sum() / n
            # normalized Moreau-Broto
            out[f"nmb_{sname}_{lag}"] = (v[:-lag] * v[lag:]).sum() / (n - lag)
            # Moran
            out[f"moran_{sname}_{lag}"] = (
                (d[:-lag] * d[lag:]).sum() / (n - lag) / denom if denom > 0 else 0.0)
            # Geary
            out[f"geary_{sname}_{lag}"] = (
                ((v[:-lag] - v[lag:]) ** 2).sum() / (2 * (n - lag)) / denom
                if denom > 0 else 0.0)


def pseaac(seq, out, lam=8, w=0.05):
    """Chou's pseudo amino acid composition: AAC plus sequence-order factors."""
    n = len(seq)
    tau = []
    for lag in range(1, lam + 1):
        if n - lag <= 0:
            tau.append(0.0)
            continue
        vals = []
        for i in range(n - lag):
            a, b = seq[i], seq[i + lag]
            diffs = [(NORM[s][a] - NORM[s][b]) ** 2 for s in NORM]
            vals.append(np.mean(diffs))
        tau.append(float(np.mean(vals)))
    tau = np.array(tau)
    denom = 1 + w * tau.sum()
    for a in AA:
        out[f"pse_{a}"] = (seq.count(a) / n) / denom
    for i, t in enumerate(tau, 1):
        out[f"pse_tau{i}"] = w * t / denom


def qso(seq, out, maxlag=6, w=0.1):
    """Quasi-sequence-order descriptors from the residue distance matrix."""
    n = len(seq)
    tau = []
    for lag in range(1, maxlag + 1):
        if n - lag <= 0:
            tau.append(0.0)
            continue
        s = sum(_DIST[_IDX[seq[i]], _IDX[seq[i + lag]]] ** 2
                for i in range(n - lag))
        tau.append(s / (n - lag))
    tau = np.array(tau)
    for i, t in enumerate(tau, 1):
        out[f"qso_tau{i}"] = t
    denom = sum(seq.count(a) / n for a in AA) + w * tau.sum()
    for a in AA:
        out[f"qso_{a}"] = (seq.count(a) / n) / denom


def build2(seqs):
    rows = []
    for s in seqs:
        out = {}
        ctd(s, out)
        autocorr(s, out)
        pseaac(s, out)
        qso(s, out)
        rows.append(out)
    return pd.DataFrame(rows)
