"""
word2vec.py
Section 1.2 – Skip-Gram Word2Vec with Negative Sampling
Trains on the Brown Corpus and saves embeddings to embeddings/skipgram.pt

Usage:
    python word2vec.py          # train with default hyperparameters
    python word2vec.py --tune   # run hyperparameter tuning, save best model
"""

import os
import sys
import math
import random
import argparse
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk

   
# 0.  Hyper-parameters 
WINDOW_SIZE = 5       
EMB_DIM  = 100    
NEG_SAMPLES  = 10    
SUBSAMPLE_T  = 1e-4   
MIN_FREQ  = 5      
BATCH_SIZE= 4096
EPOCHS = 10
LR = 0.001
NUM_WORKERS = 0
SEED  = 42
SAVE_DIR  = "embeddings"
SAVE_PATH  = os.path.join(SAVE_DIR, "skipgram.pt")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Skip-Gram] Using device: {DEVICE}")

   
# 1.  Load corpus
def load_brown_corpus():
    nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    sentences = brown.sents()
    return [[w.lower() for w in sent] for sent in sentences]
  
# 2.  Vocabulary
def build_vocab(sentences, min_freq=MIN_FREQ):
    counter = collections.Counter(w for sent in sentences for w in sent)
    vocab   = {w: i for i, (w, c) in
               enumerate(counter.most_common()) if c >= min_freq}
    counts  = {w: c for w, c in counter.items() if w in vocab}
    print(f"[Skip-Gram] Vocab size: {len(vocab)}")
    return vocab, counts
 
# 3.  Subsampling
def subsample_prob(counts, t=SUBSAMPLE_T):
    total = sum(counts.values())
    prob  = {}
    for w, c in counts.items():
        f= c /total
        p_keep= min(1.0, (math.sqrt(f / t) + 1) * (t / f))
        prob[w] = p_keep
    return prob


# 4.  Negative sampling distribution  (unigram^(3/4))
def build_neg_table(vocab, counts, table_size=int(1e7)):
    """Pre-compute a noise distribution table for fast negative sampling."""
    freq_pow = np.zeros(len(vocab), dtype=np.float32)
    for w, idx in vocab.items():
        freq_pow[idx] = counts.get(w, 0) ** 0.75
    freq_pow /= freq_pow.sum()
    table = np.random.choice(len(vocab), size=table_size, p=freq_pow)
    return table
  
# 5.  Dataset
class SkipGramDataset(Dataset):
    """Generates (center, context) pairs with subsampling."""

    def __init__(self, sentences, vocab, counts, window=WINDOW_SIZE):
        self.pairs  = []
        keep_prob   = subsample_prob(counts)
        for sent in sentences:
            tokens =[w for w in sent
                      if w in vocab and random.random() < keep_prob.get(w, 1.0)]
            ids =[vocab[w] for w in tokens]
            for i, center in enumerate(ids):
                lo =max(0, i - window)
                hi =min(len(ids), i + window + 1)
                for j in range(lo, hi):
                    if j != i:
                        self.pairs.append((center, ids[j]))
        print(f"[Skip-Gram] Training pairs: {len(self.pairs):,}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]
 
# 6.  Model
class SkipGramNS(nn.Module):
    """Skip-Gram with Negative Sampling (Mikolov 2013)."""

    def __init__(self, vocab_size, emb_dim=EMB_DIM):
        super().__init__()
        self.center_emb = nn.Embedding(vocab_size, emb_dim, sparse=True)
        self.context_emb = nn.Embedding(vocab_size, emb_dim, sparse=True)
        nn.init.uniform_(self.center_emb.weight,  -0.5 / emb_dim, 0.5 / emb_dim)
        nn.init.zeros_(self.context_emb.weight)

    def forward(self, center, pos_context, neg_context):
        """
        center:(B,)
        pos_context:(B,)
        neg_context: (B, K)
        Returns scalar loss.
        """
        c_emb =self.center_emb(center)                               # (B, D)
        p_emb =self.context_emb(pos_context)                         # (B, D)
        n_emb = self.context_emb(neg_context)                         # (B, K, D)

        pos_score = torch.sum(c_emb * p_emb, dim=1)                  # (B,)
        pos_loss = -torch.nn.functional.logsigmoid(pos_score)

        neg_score = torch.bmm(n_emb, c_emb.unsqueeze(2)).squeeze(2)  # (B, K)
        neg_loss = -torch.nn.functional.logsigmoid(-neg_score).sum(dim=1)

        return (pos_loss+neg_loss).mean()

# 7.  Collate function (samples negatives inline)
def make_collate_fn(neg_table, vocab_size, neg_samples=NEG_SAMPLES):
    def collate_fn(batch):
        centers = torch.tensor([b[0] for b in batch], dtype=torch.long)
        contexts =torch.tensor([b[1] for b in batch],dtype=torch.long)
        negs =torch.tensor(
            neg_table[np.random.randint(0, len(neg_table), size=(len(batch), neg_samples))],
            dtype=torch.long,
        )
        return centers, contexts, negs
    return collate_fn

# 8.  Training loop
def train(model, loader, epochs=EPOCHS, lr=LR):
    optimizer = optim.SparseAdam(list(model.parameters()), lr=lr)
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch_idx, (center, pos_ctx, neg_ctx) in enumerate(loader):
            center= center.to(DEVICE)
            pos_ctx = pos_ctx.to(DEVICE)
            neg_ctx = neg_ctx.to(DEVICE)

            optimizer.zero_grad()
            loss= model(center, pos_ctx, neg_ctx)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (batch_idx + 1) % 500 == 0:
                avg = total_loss /(batch_idx + 1)
                print(f"  Epoch {epoch} | Step {batch_idx+1}/{len(loader)} | Loss {avg:.4f}")

        avg_loss = total_loss / len(loader)
        print(f"[Skip-Gram] Epoch {epoch}/{epochs}  avg loss: {avg_loss:.4f}")

# 9.  Save
def save_embeddings(model, vocab, path=SAVE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    embeddings = model.center_emb.weight.detach().cpu()
    norms      = embeddings.norm(dim=1, keepdim=True).clamp(min=1e-12)
    embeddings = embeddings / norms
    payload = {
        "embeddings":embeddings,   # (V, D)
        "vocab": vocab,
        "word2idx":vocab,    # alias – used by pos_tagger.py
        "dim":embeddings.shape[1],
    }
    torch.save(payload, path)
    print(f"[Skip-Gram] Saved embeddings --> {path}")


# 10. Analogy score helper  (objective for tuning)
def _analogy_score(emb_np, vocab):
    """
    Fraction of standard analogies where the correct answer lands in top-5.
    Used as the selection criterion during hyperparameter tuning.
    """
    ANALOGIES = [
        ("king",  "man", "woman", "queen"),
        ("paris", "france", "delhi", "india"),
        ("swim",  "swimming", "run", "running"),
    ]
    hit = 0
    for a, b, c, expected in ANALOGIES:
        if any(w not in vocab for w in (a, b, c, expected)):
            continue
        vec = emb_np[vocab[b]] - emb_np[vocab[a]] + emb_np[vocab[c]]
        vec = vec / (np.linalg.norm(vec) + 1e-12)
        sims = emb_np @ vec
        for w in (a, b, c):
            sims[vocab[w]] = -1.0
        top5 = np.argsort(-sims)[:5]
        if vocab[expected] in top5:
            hit += 1
    return hit / len(ANALOGIES)


   
# 11. Hyperparameter tuning  (invoked with --tune flag)
   
def run_tuning(sentences, vocab, counts, neg_table):

    print("\n" + "="*60)
    print("  HYPERPARAMETER TUNING  (Skip-Gram + NS)")
    print("="*60)

    TUNE_WINDOW = [3, 5, 8]
    TUNE_DIM  = [50, 100, 200]
    TUNE_NEG = [5, 10, 15]
    TUNE_EPOCHS = 8

    best_score = -1.0
    best_cfg  = None
    total_runs = len(TUNE_WINDOW) * len(TUNE_DIM) * len(TUNE_NEG)
    run_no  = 0

    for window in TUNE_WINDOW:
        for dim in TUNE_DIM:
            for neg in TUNE_NEG:
                run_no += 1
                print(f"\n── Run {run_no}/{total_runs}:  "
                      f"window={window}  dim={dim}  neg={neg} ──")

                dataset = SkipGramDataset(sentences, vocab, counts, window=window)
                collate = make_collate_fn(neg_table, len(vocab), neg_samples=neg)
                loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,num_workers=NUM_WORKERS, collate_fn=collate)

                model= SkipGramNS(len(vocab), emb_dim=dim).to(DEVICE)
                train(model, loader, epochs=TUNE_EPOCHS, lr=LR)

                emb_np = model.center_emb.weight.detach().cpu().numpy()
                norms= np.linalg.norm(emb_np, axis=1, keepdims=True)
                emb_np = emb_np / np.where(norms == 0, 1.0, norms)

                score = _analogy_score(emb_np, vocab)
                print(f"  --> Analogy score: {score:.4f}")

                if score > best_score:
                    best_score = score
                    best_cfg   = dict(window=window, dim=dim, neg=neg)

    #  Print best config clearly
    print("\n" + "="*60)
    print(f"  TUNING COMPLETE  –  best analogy score: {best_score:.4f}")
    print("  Best hyperparameters (use these in report):")
    print(f"  window_size  : {best_cfg['window']}")
    print(f"  embedding_dim  : {best_cfg['dim']}")
    print(f"  neg_samples  : {best_cfg['neg']}")
    print(f"  learning_rate : {LR}   (fixed)")
    print(f"  batch_size  : {BATCH_SIZE}   (fixed)")
    print(f"  epochs : {EPOCHS}   (full re-train)")
    print("="*60)

    #  Re-train best config for full EPOCHS and save
    print(f"\n[Tuning] Re-training best config for {EPOCHS} full epochs …")
    dataset = SkipGramDataset(sentences, vocab, counts, window=best_cfg["window"])
    collate = make_collate_fn(neg_table, len(vocab), neg_samples=best_cfg["neg"])
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         num_workers=NUM_WORKERS, collate_fn=collate)
    model = SkipGramNS(len(vocab), emb_dim=best_cfg["dim"]).to(DEVICE)
    train(model, loader, epochs=EPOCHS, lr=LR)
    save_embeddings(model, vocab)
    print("[Tuning] Best model saved.")

# 12. Main
def main():
    tune = "--tune" in sys.argv

    sentences  = load_brown_corpus()
    vocab, counts = build_vocab(sentences)
    neg_table  = build_neg_table(vocab, counts)

    if tune:
        run_tuning(sentences, vocab, counts, neg_table)
    else:
        print("\n" + "="*60)
        print("  Skip-Gram with Negative Sampling  –  Brown Corpus")
        print("="*60)
        print("  Hyperparameters:")
        print(f"  window_size  : {WINDOW_SIZE}")
        print(f" embedding_dim : {EMB_DIM}")
        print(f"  neg_samples  : {NEG_SAMPLES}")
        print(f"  subsample_t  : {SUBSAMPLE_T}")
        print(f"  min_freq    : {MIN_FREQ}")
        print(f" learning_rate  : {LR}")
        print(f"   batch_size   : {BATCH_SIZE}")
        print(f"  epochs    : {EPOCHS}")
        print("="*60 + "\n")

        dataset = SkipGramDataset(sentences, vocab, counts)
        collate_fn = make_collate_fn(neg_table, len(vocab))
        loader = DataLoader(
            dataset,
            batch_size = BATCH_SIZE,
            shuffle  = True,
            num_workers = NUM_WORKERS,
            collate_fn = collate_fn,
            pin_memory = (DEVICE.type == "cuda"),
        )

        model = SkipGramNS(len(vocab), EMB_DIM).to(DEVICE)
        print(f"[Skip-Gram] Model params: {sum(p.numel() for p in model.parameters()):,}")

        train(model, loader)
        save_embeddings(model, vocab)
        print("[Skip-Gram] Done.")


if __name__ == "__main__":
    main()