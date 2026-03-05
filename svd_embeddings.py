"""
svd_embeddings.py
Section 1.1 – SVD-based Word Embeddings
Trains word embeddings on the Brown Corpus using a co-occurrence matrix + truncated SVD.
Saves final embeddings to embeddings/svd.pt
"""

import os
import math
import collections
import numpy as np
import torch
import nltk
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import svds

# 0.  Hyper-parameters 
WINDOW_SIZE= 5      
EMB_DIM = 100     
MIN_FREQ  = 5      
WEIGHTING= "ppmi"  
SAVE_DIR= "embeddings"
SAVE_PATH = os.path.join(SAVE_DIR, "svd.pt")

  
# 1.  Load corpus
def load_brown_corpus():
    nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    sentences = brown.sents()
    # lower-case every token
    return [[w.lower() for w in sent] for sent in sentences]


  
# 2.  Build vocabulary
def build_vocab(sentences, min_freq=MIN_FREQ):
    counter = collections.Counter()
    for sent in sentences:
        counter.update(sent)
    vocab = {w: i for i, (w, c) in
             enumerate(counter.most_common()) if c >= min_freq}
    print(f"[SVD] Vocabulary size (min_freq={min_freq}): {len(vocab)}")
    return vocab
  
# 3.  Build co-occurrence matrix  (sparse) 
def build_cooccurrence(sentences, vocab, window=WINDOW_SIZE):
    V = len(vocab)
    mat = lil_matrix((V, V), dtype=np.float32)

    for sent in sentences:
        ids = [vocab[w] for w in sent if w in vocab]
        for i, center in enumerate(ids):
            lo = max(0, i - window)
            hi = min(len(ids), i + window + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                context = ids[j]
    
                weight = 1.0 / abs(i - j)
                mat[center, context] += weight

    print(f"[SVD] Co-occurrence matrix built: {V}×{V}")
    return mat.tocsr()

# 4.  Apply PPMI weighting

def apply_ppmi(mat):
    """Positive Pointwise Mutual Information transform."""
    total      = mat.sum()
    row_sums   = np.array(mat.sum(axis=1)).flatten()
    col_sums   = np.array(mat.sum(axis=0)).flatten()

    # Convert to COO for fast iteration
    coo = mat.tocoo()
    data_pmi = []
    for val, r, c in zip(coo.data, coo.row, coo.col):
        expected = (row_sums[r] * col_sums[c]) / total
        pmi = math.log2(val / expected) if expected > 0 and val > 0 else 0.0
        data_pmi.append(max(pmi, 0.0))  

    from scipy.sparse import csr_matrix
    ppmi_mat = csr_matrix(
        (np.array(data_pmi, dtype=np.float32), (coo.row, coo.col)),
        shape=mat.shape
    )
    print("[SVD] PPMI weighting applied.")
    return ppmi_mat
  
# 5.  Truncated SVD
  
def run_svd(mat, k=EMB_DIM):
    """Return word embeddings as the left singular vectors scaled by root(Σ)."""
    print(f"[SVD] Running truncated SVD (k={k}) …")
    U, S, Vt = svds(mat.astype(np.float64), k=k)
    # Eigenvalue scaling: U * sqrt(S) 
    embeddings = U * np.sqrt(S)[np.newaxis, :]

    # Normalise rows to unit length
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    embeddings = embeddings / norms
    print(f"[SVD] Embeddings shape: {embeddings.shape}")
    return embeddings.astype(np.float32)
  
# 6.  Save
def save_embeddings(embeddings, vocab, path=SAVE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "embeddings": torch.tensor(embeddings),   # (V, D)
        "vocab": vocab,                       # word -> index
        "dim": embeddings.shape[1],
    }
    torch.save(payload, path)
    print(f"[SVD] Saved embeddings --> {path}")

# 7.  Main
def main():
    sentences  = load_brown_corpus()
    vocab      = build_vocab(sentences)
    cooc_mat   = build_cooccurrence(sentences, vocab)

    if WEIGHTING == "ppmi":
        cooc_mat = apply_ppmi(cooc_mat)

    embeddings = run_svd(cooc_mat, k=EMB_DIM)
    save_embeddings(embeddings, vocab)
    print("[SVD] Done.")


if __name__ == "__main__":
    main()