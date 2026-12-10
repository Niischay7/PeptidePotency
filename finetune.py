"""Fine-tune ESM-2 with a regression head, cross-validated.

Usage: finetune.py <model-key> [n_folds] [epochs] [seed]
Writes oof_ft_<key>.npy and test_ft_<key>.npy for stacking.
"""
import sys, time, numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup

REPOS = {
    "f35": "facebook/esm2_t12_35M_UR50D",
    "f150": "facebook/esm2_t30_150M_UR50D",
    "f650": "facebook/esm2_t33_650M_UR50D",
}
key = sys.argv[1] if len(sys.argv) > 1 else "f35"
NFOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 5
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
repo = REPOS[key]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(SEED)

tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
tr["sequence"] = tr.sequence.str.strip().str.upper()
te["sequence"] = te.sequence.str.strip().str.upper()
y = tr.label.values.astype(np.float32)
LO, HI = y.min(), y.max()
# standardize the target for stable optimisation; metric stays raw-scale
MU, SD = y.mean(), y.std()

tok = AutoTokenizer.from_pretrained(repo)


class Seqs(Dataset):
    def __init__(self, seqs, targets=None):
        self.seqs = list(seqs)
        self.t = targets

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return self.seqs[i], (0.0 if self.t is None else float(self.t[i]))


def collate(batch):
    seqs, targets = zip(*batch)
    enc = tok(list(seqs), return_tensors="pt", padding=True)
    return enc, torch.tensor(targets, dtype=torch.float32)


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(repo)
        h = self.enc.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(h), nn.Dropout(0.1), nn.Linear(h, 256),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1),
        )

    def forward(self, enc):
        out = self.enc(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1)
        return self.head(pooled).squeeze(-1)


def predict(model, loader):
    model.eval()
    ps = []
    with torch.no_grad():
        for enc, _ in loader:
            enc = {k: v.to(dev) for k, v in enc.items()}
            ps.append(model(enc).float().cpu().numpy())
    return np.concatenate(ps)


test_loader = DataLoader(Seqs(te.sequence), batch_size=64,
                         collate_fn=collate, shuffle=False)
kf = KFold(NFOLD, shuffle=True, random_state=SEED)
oof = np.zeros(len(y))
test_folds = np.zeros((NFOLD, len(te)))

for fold, (i_tr, i_va) in enumerate(kf.split(y)):
    t0 = time.time()
    model = Regressor().to(dev)
    # lower LR for the pretrained encoder, higher for the fresh head
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": 3e-5},
        {"params": model.head.parameters(), "lr": 1e-3},
    ], weight_decay=0.01)
    dl = DataLoader(Seqs(tr.sequence.values[i_tr], (y[i_tr] - MU) / SD),
                    batch_size=16, collate_fn=collate, shuffle=True)
    steps = len(dl) * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
    lossf = nn.HuberLoss(delta=1.0)   # robust to the extreme tail
    for ep in range(EPOCHS):
        model.train()
        for enc, target in dl:
            enc = {k: v.to(dev) for k, v in enc.items()}
            opt.zero_grad()
            loss = lossf(model(enc), target.to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    va_loader = DataLoader(Seqs(tr.sequence.values[i_va]), batch_size=64,
                           collate_fn=collate, shuffle=False)
    oof[i_va] = predict(model, va_loader) * SD + MU
    test_folds[fold] = predict(model, test_loader) * SD + MU
    print(f"fold {fold}  R2={r2_score(y[i_va], np.clip(oof[i_va], LO, HI)):.4f}"
          f"  {time.time()-t0:.0f}s", flush=True)
    del model
    if dev == "mps":
        torch.mps.empty_cache()

print(f"\n{key} OOF R2 = {r2_score(y, np.clip(oof, LO, HI)):.4f}")
np.save(f"oof_ft_{key}.npy", oof)
np.save(f"test_ft_{key}.npy", test_folds.mean(0))
