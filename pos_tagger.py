"""
pos_tagger.py
Section 2  – Analogy tests & Bias checks
Section 3  – POS Tagging with a Multi-Layer Perceptron
Section 4  – Error Analysis (all 3 variants)

Usage:
    python pos_tagger.py               # full run: train + evaluate + error analysis
    python pos_tagger.py --analysis    # Section 2 only (analogy + bias)
"""

import os
import sys
import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk

# 0.  Global hyper-parameters
WINDOW_SIZE = 2        # context window C
HIDDEN_DIM = 256      # first hidden layer
HIDDEN_DIM2 = 128      # second hidden layer
DROPOUT = 0.3
BATCH_SIZE = 512
EPOCHS  = 20
LR  = 1e-3
WEIGHT_DECAY= 1e-5
SEED  = 42

EMB_DIM_SVD = 100
EMB_DIM_SG = 100

PRETRAINED_NAME = "glove-wiki-gigaword-100"   # gensim key; 100-d GloVe
PRETRAINED_DIM = 100
 

# Hard-coded paths — change these if your files are elsewhere
SVD_PATH = os.path.join("embeddings", "svd.pt")
SG_PATH  = os.path.join("embeddings", "skipgram.pt")
SAVE_DIR = "embeddings"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
print(f"[POS] Using device: {DEVICE}")


# UTILITIES  
def load_brown_tagged():
    nltk.download("brown", quiet=True)
    nltk.download("universal_tagset", quiet=True)
    from nltk.corpus import brown
    return list(brown.tagged_sents(tagset="universal"))

def train_val_test_split(data, train_ratio=0.8, val_ratio=0.1, seed=SEED):
    data = list(data)
    random.seed(seed)
    random.shuffle(data)
    n  = len(data)
    t_end = int(n * train_ratio)
    v_end = t_end + int(n * val_ratio)
    return data[:t_end], data[t_end:v_end], data[v_end:]


def build_tag_vocab(sentences):
    tags   = sorted({tag for sent in sentences for _, tag in sent})
    tag2id = {t: i for i, t in enumerate(tags)}
    id2tag = {i: t for t, i in tag2id.items()}
    return tag2id, id2tag

# Load embeddings from .pt file  
def load_pt_embeddings(path):
    payload = torch.load(path, map_location="cpu")
    embeddings = payload["embeddings"]

    # support both SVD and SkipGram formats
    if "word2idx" in payload:
        vocab = payload["word2idx"]
    elif "vocab" in payload:
        vocab = payload["vocab"]
    else:
        raise ValueError(f"Unknown vocab key in {path}. Keys: {payload.keys()}")

    return embeddings, vocab
   
# Load pre-trained GloVe via gensim
def load_pretrained_embeddings(name=PRETRAINED_NAME):
    try:
        import gensim.downloader as api
        print(f"[POS] Downloading / loading '{name}' …")
        wv = api.load(name)
        dim = wv.vector_size
        vocab = {w: i for i, w in enumerate(wv.index_to_key)}
        mat  = torch.tensor(wv.vectors, dtype=torch.float32)
        print(f"[POS] Pre-trained vocab: {len(vocab):,}  dim: {dim}")
        return mat, vocab, dim
    except Exception as e:
        raise RuntimeError(
            f"Could not load '{name}' via gensim: {e}\n"
            "Install with:  pip install gensim")

#  DATASET        
class POSDataset(Dataset):
    """
    Sliding-window POS dataset.
    For each target word wt, concatenates embeddings of [wt-C … wt … wt+C].
    OOV and boundary tokens use a zero <PAD> vector.
    """

    def __init__(self, sentences, tag2id, emb_matrix, word2id, window=WINDOW_SIZE):
        self.samples = []
        V, D  = emb_matrix.shape
        pad_vec  = torch.zeros(D)

        def get_vec(word):
            idx = word2id.get(word.lower())
            return pad_vec if idx is None else emb_matrix[idx]

        for sent in sentences:
            words= [w.lower() for w, y in sent]
            tags  = [tag2id[t]  for z, t  in sent]
            n  = len(words)
            for i in range(n):
                ctx = [get_vec(words[i + off]) if 0 <= i + off < n else pad_vec
                       for off in range(-window, window + 1)]
                self.samples.append((torch.cat(ctx), tags[i]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return x, torch.tensor(y, dtype=torch.long)
     
# MODEL  
class MLPTagger(nn.Module):
    """Two hidden layers + ReLU + Dropout → logits (CrossEntropy handles softmax)."""

    def __init__(self, input_dim, hidden1, hidden2, num_tags, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_tags),
        )

    def forward(self, x):
        return self.net(x)
     
#  TRAINING & EVAL 
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, id2tag):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        preds = model(x.to(DEVICE)).argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(y.tolist())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1, all_labels, all_preds


def save_pos_model(model, name, tag2id, id2tag):
    """Save the trained MLP tagger weights + tag vocab."""
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, f"pos_{name.lower().replace('-', '_')}.pt")
    torch.save({
        "model_state": model.state_dict(),
        "tag2id"  : tag2id,
        "id2tag" : id2tag,
        "input_dim": model.net[0].in_features,
        "hidden1" : model.net[0].out_features,
        "hidden2" : model.net[3].out_features,
        "num_tags" : model.net[-1].out_features,
    }, path)
    print(f"  [saved] POS model → {path}")

def train_and_evaluate(name, emb_matrix, word2id, emb_dim,train_sents, val_sents, test_sents,
                       tag2id, id2tag):
    print(f"\n{'='*60}")
    print(f"[POS] Training MLP with {name} embeddings …")
    print(f"{'='*60}")

    def make_dl(sents, shuffle=False):
        ds = POSDataset(sents, tag2id, emb_matrix, word2id, WINDOW_SIZE)
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)

    train_dl = make_dl(train_sents, shuffle=True)
    val_dl = make_dl(val_sents)
    test_dl  = make_dl(test_sents)

    input_dim = emb_dim * (2 * WINDOW_SIZE + 1)
    num_tags = len(tag2id)
    model  = MLPTagger(input_dim, HIDDEN_DIM, HIDDEN_DIM2, num_tags, DROPOUT).to(DEVICE)
    optimizer= optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_f1, best_state = -1.0, None

    for epoch in range(1, EPOCHS + 1):
        tr_loss  = train_epoch(model, train_dl, optimizer, criterion)
        val_acc, val_f1, y, z = evaluate(model, val_dl, id2tag)
        scheduler.step(1 - val_f1)
        print(f"  Epoch {epoch:02d}/{EPOCHS} | loss {tr_loss:.4f} "
              f"| val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    test_acc, test_f1, labels, preds = evaluate(model, test_dl, id2tag)
    print(f"\n[POS] {name} → Test Accuracy: {test_acc:.4f}  Macro-F1: {test_f1:.4f}")

    # Save model
    save_pos_model(model, name, tag2id, id2tag)

    # Confusion matrix (saved for every variant; report the best one)
    tags_list = [id2tag[i] for i in range(len(id2tag))]

    # Print confusion matrix to console as well
    cm = confusion_matrix(labels, preds)
    print(f"\n[POS] Confusion Matrix ({name}):")
    print("Tags:", tags_list)
    print(cm)

    return test_acc, test_f1, labels, preds, model, test_dl


     
# SECTION 4: ERROR ANALYSIS 
     

def error_analysis(name, model, test_sents, emb_matrix, word2id, tag2id, id2tag,
                   n_examples=5):
    """
    Collect mis-predicted tokens with full sentence context.
    Uses the already-trained model — no re-training.
    """
    print(f"\n{'─'*60}")
    print(f"[Error Analysis]  {name}")
    print(f"{'─'*60}")

    # Re-build sentence-aligned predictions
    WINDOW = WINDOW_SIZE
    V, D = emb_matrix.shape
    pad_v = torch.zeros(D)

    def get_vec(word):
        idx = word2id.get(word.lower())
        return pad_v if idx is None else emb_matrix[idx]

    model.eval()
    errors = []   # each entry: (sentence_words, i, true_tag, pred_tag)

    with torch.no_grad():
        for sent in test_sents:
            words = [w.lower() for w, y in sent]
            true_ids = [tag2id[t] for z, t in sent]
            n = len(words)

            # Build input for every token in the sentence in one shot
            xs =[]
            for i in range(n):
                ctx =[get_vec(words[i + off]) if 0 <= i + off < n else pad_v
                       for off in range(-WINDOW, WINDOW + 1)]
                xs.append(torch.cat(ctx))

            batch = torch.stack(xs).to(DEVICE)          # (n, input_dim)
            preds = model(batch).argmax(dim=1).cpu().tolist()

            for i, (true_id, pred_id) in enumerate(zip(true_ids, preds)):
                if true_id != pred_id:
                    errors.append((words, i, id2tag[true_id], id2tag[pred_id]))

    if not errors:
        print("  No errors found on test set!")
        return

    # Top confusion pairs
    conf = collections.Counter((t, p) for y, z, t, p in errors).most_common(5)
    print(f" Total errors: {len(errors)}")
    print(f" Top confusion pairs (true → pred):")
    for (true_t, pred_t), cnt in conf:
        print(f"    {true_t:<8} --> {pred_t:<8}  ({cnt}×)")

    # Sample n_examples diverse errors
    random.shuffle(errors)
    shown = errors[:n_examples]

    print(f"\n  Sample error sentences ({len(shown)} shown):")
    for k, (words, i, true_t, pred_t) in enumerate(shown, 1):
        # Show sentence with the target word in brackets
        lo, hi  = max(0, i - 3), min(len(words), i + 4)
        snippet = " ".join(
            f"[{words[j].upper()}]" if j == i else words[j]
            for j in range(lo, hi)
        )
        print(f"\n  [{k}] word='{words[i]}'   true={true_t}   pred={pred_t}")
        print(f"       context: … {snippet} …")
        print(f"       analysis: {_error_reason(words[i], true_t, pred_t)}")


def _error_reason(word, true_tag, pred_tag):
    pair = {true_tag, pred_tag}
    if pair <= {"NOUN", "VERB"}:
        return ("Noun/verb ambiguity — many English words function as both "
                f"(e.g. '{word}' can be either). Fixed window lacks long-range cues.")
    if "ADJ" in pair and "ADV" in pair:
        return ("ADJ/ADV confusion — both modify other words; "
                "local context alone is often insufficient.")
    if true_tag == "NOUN" and pred_tag == "ADJ":
        return ("Noun used as pre-nominal modifier looks adjective-like "
                "to the model (e.g. 'stone wall').")
    if true_tag in (".", "X") or pred_tag in (".", "X"):
        return "Punctuation / unknown-word class at sentence boundary."
    if len(word) <= 3:
        return ("Short / rare word — embedding may be low quality or missing; "
                "defaulting to zero PAD vector.")
    return (f"Insufficient local context to distinguish {true_tag} from {pred_tag}; "
            "possible OOV or rare surface form.")


     
# ANALOGY TEST 
     

def run_analogy_test(name, emb_matrix, vocab):
    """A : B :: C : ?  →  argmax cos(x, vec(B) − vec(A) + vec(C)). Top-5."""
    print(f"\n{'─'*50}")
    print(f"[Analogy] {name}")
    print(f"{'─'*50}")

    norms = emb_matrix.norm(dim=1, keepdim=True).clamp(min=1e-12)
    emb_n = emb_matrix / norms
    id2word = {v: k for k, v in vocab.items()}

    analogies = [
        ("paris", "france", "delhi",   "Capital city"),
        ("king",  "man",  "queen",   "Gender analogy"),
        ("swim", "swimming", "run",     "Morphological"),
    ]

    for a, b, c, desc in analogies:
        missing = [w for w in (a, b, c) if w not in vocab]
        if missing:
            print(f"  [{desc}] Skipped – OOV: {missing}")
            continue
        query = emb_n[vocab[b]] - emb_n[vocab[a]] + emb_n[vocab[c]]
        query = query / query.norm().clamp(min=1e-12)
        scores = emb_n @ query
        for w in (a, b, c):
            scores[vocab[w]] = -1e9
        top5_ids = scores.topk(5).indices.tolist()
        top5_words = [id2word[i] for i in top5_ids]
        top5_scos  = scores[top5_ids].tolist()
        print(f"\n  {a} : {b} :: {c} : ?  [{desc}]")
        for rank, (w, s) in enumerate(zip(top5_words, top5_scos), 1):
            print(f"    {rank}. {w:20s} (cos={s:.4f})")
    
# BIAS CHECK  
def run_bias_check(name, emb_matrix, vocab):
    print(f"\n{'─'*50}")
    print(f"[Bias] {name}")
    print(f"{'─'*50}")

    norms = emb_matrix.norm(dim=1, keepdim=True).clamp(min=1e-12)
    emb_n = emb_matrix / norms

    def cos(w1, w2):
        if w1 not in vocab or w2 not in vocab:
            return float("nan")
        return (emb_n[vocab[w1]] * emb_n[vocab[w2]]).sum().item()

    pairs = [("doctor", "Pair A"), ("nurse", "Pair B"), ("homemaker", "Pair C")]
    for prof, label in pairs:
        sm  = cos(prof, "man")
        sf  = cos(prof, "woman")
        d   = sm - sf
        tag = ("→ biased toward MAN"   if d >  0.01 else
               "→ biased toward WOMAN" if d < -0.01 else
               "→ roughly neutral")
        print(f"\n  {label}: '{prof}'")
        print(f"  cos('{prof}', 'man')   = {sm:.4f}")
        print(f"  cos('{prof}', 'woman') = {sf:.4f}")
        print(f" delta = {d:+.4f}  {tag}")

#   MAIN 
def main():
    # Load embeddings
    svd_mat, svd_vocab = load_pt_embeddings(SVD_PATH)
    sg_mat, sg_vocab = load_pt_embeddings(SG_PATH)
    glove_mat, glove_vocab, glove_dim = load_pretrained_embeddings()
    ONLY_ANALYSIS = False 

    #  Section 2.1: Analogy Tests 
    print("\n" + "="*60)
    print("  SECTION 2.1  –  ANALOGY TESTS")
    print("="*60)

    run_analogy_test("SVD", svd_mat, svd_vocab)
    run_analogy_test("Skip-Gram", sg_mat, sg_vocab)
    run_analogy_test("GloVe (pre-trained)", glove_mat, glove_vocab)

    #  Section 2.2: Bias Check 
    print("\n" + "="*60)
    print("  SECTION 2.2  –  BIAS CHECK")
    print("="*60)

    run_bias_check("GloVe (pre-trained)", glove_mat, glove_vocab)

    # Stop here if analysis-only mode
    if ONLY_ANALYSIS:
        print("\n[INFO] ONLY_ANALYSIS=True → skipping POS training.")
        return

    #  Section 3: POS Tagging 
    print("\n" + "="*60)
    print("  SECTION 3  –  POS TAGGING")
    print("="*60)

    all_sents = load_brown_tagged()
    train_s, val_s, test_s = train_val_test_split(all_sents)
    tag2id, id2tag = build_tag_vocab(all_sents)

    print(f"[POS] Tags ({len(tag2id)}): {list(tag2id.keys())}")
    print(f"[POS] Train/Val/Test: {len(train_s)}/{len(val_s)}/{len(test_s)} sentences")

    results = {}
    trained_models = {}

    # Train SVD model
    acc, f1, labels, preds, model, y = train_and_evaluate(
        "SVD", svd_mat, svd_vocab, EMB_DIM_SVD,
        train_s, val_s, test_s, tag2id, id2tag
    )
    results["SVD"] = (acc, f1)
    trained_models["SVD"] = (model, svd_mat, svd_vocab)

    #Train Skip-Gram model 
    acc, f1, labels, preds, model, y = train_and_evaluate(
        "Skip-Gram", sg_mat, sg_vocab, EMB_DIM_SG,
        train_s, val_s, test_s, tag2id, id2tag
    )
    results["Skip-Gram"] = (acc, f1)
    trained_models["Skip-Gram"] = (model, sg_mat, sg_vocab)

    #  Train GloVe model 
    acc, f1, labels, preds, model, y = train_and_evaluate(
        "GloVe", glove_mat, glove_vocab, glove_dim,
        train_s, val_s, test_s, tag2id, id2tag
    )
    results["GloVe"] = (acc, f1)
    trained_models["GloVe"] = (model, glove_mat, glove_vocab)

    #  Results Summary 
    print("\n" + "="*60)
    print("  FINAL RESULTS SUMMARY")
    print("="*60)

    print(f"{'Model':<15} {'Accuracy':>10} {'Macro-F1':>10}")
    print("-" * 37)

    best_name, best_result = max(results.items(), key=lambda kv: kv[1][0])

    for name, (acc, f1) in results.items():
        star = "  <-- best" if name == best_name else ""
        print(f"{name:<15} {acc:>10.4f} {f1:>10.4f}{star}")

    print("="*60)

    #  Section 4: Error Analysis   
    print("\n" + "="*60)
    print("  SECTION 4  –  ERROR ANALYSIS")
    print("="*60)

    for name, (model, emb_mat, vocab) in trained_models.items():
        error_analysis(name, model, test_s,emb_mat, vocab, tag2id, id2tag, n_examples=5 )


if __name__ == "__main__":
    main()