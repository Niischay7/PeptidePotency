"""Mean-pooled embeddings from cached protein language models."""
import sys, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel

NAMES = {
    "esm35": "facebook/esm2_t12_35M_UR50D",
    "esm150": "facebook/esm2_t30_150M_UR50D",
    "esm650": "facebook/esm2_t33_650M_UR50D",
}
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def load_sequences():
    tr = pd.read_csv("data/train.csv")
    te = pd.read_csv("data/test.csv")
    clean = lambda d: d.sequence.str.strip().str.upper().tolist()
    return clean(tr), clean(te)


def encode(repo, seqs, batch=32):
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(dev).eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            enc = tok(seqs[i:i + batch], return_tensors="pt", padding=True)
            enc = {k: v.to(dev) for k, v in enc.items()}
            h = model(**enc).last_hidden_state
            # mask out padding and special tokens before averaging
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1)
            chunks.append(pooled.float().cpu().numpy())
    del model
    return np.concatenate(chunks)


if __name__ == "__main__":
    train_seqs, test_seqs = load_sequences()
    n = len(train_seqs)
    for key in sys.argv[1:]:
        E = encode(NAMES[key], train_seqs + test_seqs)
        np.save(f"emb_{key}_train.npy", E[:n])
        np.save(f"emb_{key}_test.npy", E[n:])
        print(key, E.shape, flush=True)
