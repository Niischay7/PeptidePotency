"""Sequence-derived features for peptide regression."""
import numpy as np, pandas as pd
from itertools import product

AA = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydrophobicity
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2,
          I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9,
          Y=-1.3, V=4.2)
# Eisenberg consensus hydrophobicity (for hydrophobic moment)
EIS = dict(A=0.62, R=-2.53, N=-0.78, D=-0.90, C=0.29, Q=-0.85, E=-0.74, G=0.48,
           H=-0.40, I=1.38, L=1.06, K=-1.50, M=0.64, F=1.19, P=0.12, S=-0.18,
           T=-0.05, W=0.81, Y=0.26, V=1.08)
CHARGE = dict(K=1, R=1, H=0.1, D=-1, E=-1)
MW = dict(A=89.1, R=174.2, N=132.1, D=133.1, C=121.2, Q=146.2, E=147.1, G=75.1,
          H=155.2, I=131.2, L=131.2, K=146.2, M=149.2, F=165.2, P=115.1,
          S=105.1, T=119.1, W=204.2, Y=181.2, V=117.1)
FLEX = dict(A=0.36, R=0.53, N=0.46, D=0.51, C=0.35, Q=0.49, E=0.50, G=0.54,
            H=0.32, I=0.46, L=0.37, K=0.47, M=0.30, F=0.31, P=0.51, S=0.51,
            T=0.44, W=0.31, Y=0.42, V=0.39)
BULK = dict(A=11.5, R=14.28, N=12.82, D=11.68, C=13.46, Q=14.45, E=13.57,
            G=3.4, H=13.69, I=21.4, L=21.4, K=15.71, M=16.25, F=19.8, P=17.43,
            S=9.47, T=15.77, W=21.67, Y=18.03, V=21.57)
# pKa values for isoelectric point
PKA_POS = dict(K=10.5, R=12.5, H=6.0)
PKA_NEG = dict(D=3.9, E=4.3, C=8.3, Y=10.1)

GROUPS = {
    "aliphatic": "AVLIMC", "aromatic": "FWYH", "polar": "STNQ",
    "positive": "KRH", "negative": "DE", "tiny": "AGCS",
    "charged": "KRHDE", "hydrophobic": "AVLIMFWC",
}


def net_charge(seq, ph=7.0):
    c = 0.0
    for aa, pka in PKA_POS.items():
        c += seq.count(aa) / (1 + 10 ** (ph - pka))
    for aa, pka in PKA_NEG.items():
        c -= seq.count(aa) / (1 + 10 ** (pka - ph))
    c += 1 / (1 + 10 ** (ph - 9.0))      # N-terminus
    c -= 1 / (1 + 10 ** (2.3 - ph))      # C-terminus
    return c


def isoelectric_point(seq):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def hydrophobic_moment(seq, angle=100.0, window=11):
    """Max mu_H over sliding windows: amphipathicity of a helix."""
    rad = np.deg2rad(angle)
    h = np.array([EIS.get(a, 0.0) for a in seq])
    best = 0.0
    w = min(window, len(seq))
    for i in range(len(seq) - w + 1):
        seg = h[i:i + w]
        k = np.arange(w)
        mu = np.hypot((seg * np.cos(k * rad)).sum(), (seg * np.sin(k * rad)).sum())
        best = max(best, mu / w)
    return best


def _scale_stats(seq, scale, prefix, out):
    v = np.array([scale.get(a, 0.0) for a in seq])
    out[f"{prefix}_mean"] = v.mean()
    out[f"{prefix}_std"] = v.std()
    out[f"{prefix}_min"] = v.min()
    out[f"{prefix}_max"] = v.max()
    out[f"{prefix}_sum"] = v.sum()
    # terminal windows: ends drive membrane interaction
    out[f"{prefix}_nterm5"] = v[:5].mean()
    out[f"{prefix}_cterm5"] = v[-5:].mean()
    # strongest hydrophobic/charged stretch
    w = min(5, len(v))
    roll = np.convolve(v, np.ones(w) / w, mode="valid")
    out[f"{prefix}_win5max"] = roll.max()
    out[f"{prefix}_win5min"] = roll.min()


def featurize_one(seq):
    n = len(seq)
    out = {"length": n, "log_length": np.log(n)}

    # amino acid composition
    for a in AA:
        out[f"aac_{a}"] = seq.count(a) / n
    # group composition
    for g, members in GROUPS.items():
        out[f"grp_{g}"] = sum(seq.count(a) for a in members) / n

    # physicochemical scale summaries
    _scale_stats(seq, KD, "kd", out)
    _scale_stats(seq, EIS, "eis", out)
    _scale_stats(seq, FLEX, "flex", out)
    _scale_stats(seq, BULK, "bulk", out)

    out["mw"] = sum(MW.get(a, 0.0) for a in seq) - 18.0 * (n - 1)
    out["charge_ph7"] = net_charge(seq)
    out["charge_density"] = out["charge_ph7"] / n
    out["pI"] = isoelectric_point(seq)
    out["moment100"] = hydrophobic_moment(seq, 100.0)
    out["moment160"] = hydrophobic_moment(seq, 160.0)  # beta-sheet periodicity
    out["moment_x_charge"] = out["moment100"] * out["charge_ph7"]

    # aliphatic index and instability-style ratios
    out["aliphatic_index"] = (
        100 * (seq.count("A") + 2.9 * seq.count("V")
               + 3.9 * (seq.count("I") + seq.count("L"))) / n
    )
    out["boman"] = -sum(EIS.get(a, 0.0) for a in seq) / n

    # terminal identity (free N-term residue matters for activity)
    for a in AA:
        out[f"nt_{a}"] = float(seq[0] == a)
        out[f"ct_{a}"] = float(seq[-1] == a)

    # longest run of same residue and of hydrophobic residues
    runs, cur = 1, 1
    for i in range(1, n):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        runs = max(runs, cur)
    out["max_repeat"] = runs
    hyd = [a in GROUPS["hydrophobic"] for a in seq]
    best = cur = 0
    for v in hyd:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    out["max_hydrophobic_run"] = best
    out["distinct_aa"] = len(set(seq)) / n
    # Shannon entropy of composition
    p = np.array([seq.count(a) for a in AA], dtype=float)
    p = p[p > 0] / n
    out["entropy"] = float(-(p * np.log2(p)).sum())
    return out


def build(seqs, dipeptides=True, min_df=10):
    """Dense feature frame. Dipeptide counts are added only if frequent enough."""
    X = pd.DataFrame([featurize_one(s) for s in seqs])
    if dipeptides:
        pairs = ["".join(p) for p in product(AA, repeat=2)]
        D = np.zeros((len(seqs), len(pairs)), dtype=np.float32)
        col = {p: i for i, p in enumerate(pairs)}
        for r, s in enumerate(seqs):
            for i in range(len(s) - 1):
                D[r, col[s[i:i + 2]]] += 1
            D[r] /= max(len(s) - 1, 1)
        keep = (D > 0).sum(0) >= min_df
        D = pd.DataFrame(D[:, keep], columns=[f"dp_{p}" for p, k in zip(pairs, keep) if k])
        X = pd.concat([X, D], axis=1)
    return X
