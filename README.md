# DAT09-06 — Tokenization and Language Identification

**Question:** Holding data, architecture, and training budget fixed, which tokenization method (`byte`, `BPE`, `Unigram`, `char n-gram`) best preserves language identity in unsupervised sentence representations, especially on short sentences and same-script language clusters?

- **Submission (only graded file):** [`DAT09-06-Greene.ipynb`](DAT09-06-Greene.ipynb) (executed, outputs saved; due Wed 9 Dec 2026, 23:59)
- **Full methodology & caveats:** [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)

## Brief Deliverables Map

| Brief Requirement | Where It Lives |
|---|---|
| **1. The question** (falsifiable, 3–5 lines) | `DAT09-06-Greene.ipynb` §1 |
| **2. The data** (what, how much, source, artifacts) | `DAT09-06-Greene.ipynb` §2 · `scripts/filter_languages.py`, `scripts/make_split.py`, `notebooks/02_eda.ipynb`, `notebooks/03_sample_size_screen.ipynb` |
| **3. Why this method + honest baseline** (`KL-NMF`) | `DAT09-06-Greene.ipynb` §3 · `src/.../model.py`, `src/.../baselines.py`, `docs/METHODOLOGY.md` |
| **4. What you did** (tokenizers, models, arms) | `DAT09-06-Greene.ipynb` §4 · `scripts/build_tokenizers.py`, `scripts/run_shared_arm.py`, `scripts/tune.py`, `notebooks/04`–`05` |
| **5. What you measured** (frozen probes vs. baseline) | `DAT09-06-Greene.ipynb` §5 · `src/.../evaluation.py`, `scripts/evaluate_probes.py`, `scripts/evaluate_operational.py` |
| **6. What you found** (results, `what did not work`, next week) | `DAT09-06-Greene.ipynb` §6 (§6.6 `what did not work`, §6.7 conclusion + next-week paragraph) · `results/what_did_not_work.md`, `results/summary_table.md`, `results/figures/` |
| **"Comment the why" / own-voice prose** (25% rubric) | Prose cells & inline comments in `DAT09-06-Greene.ipynb` |

## Setup

| Component | Specification |
|---|---|
| **Data** | [Tatoeba](https://tatoeba.org/en/downloads) (downloaded 2026-11-16), 32 languages (7 same-script clusters + 10 distinct), script-filtered, `N = 2,000`/lang (70/15/15 stratified: `44,800 / 9,600 / 9,600`), no truncation |
| **Tokenizers** | `byte` (`V=257`), SentencePiece `bpe` (`V=4,000`), `unigram` (`V=4,000`), `char_ngram` (`V=4,002`; `n=1` for CJK/Hangul/Japanese with 300-slot floor, `n=3` overlapping otherwise) — fit on `train` only |
| **Encoders (`d=128`)** | **Dense** (`LanguageAutoencoder`): `Emb(V,128) → mean-pool → Linear(128,V)` under sentence-averaged bag-of-tokens CE. **Sparse** (`SparseLanguageAutoencoder`): adds `Linear(128,128)+ReLU`, L1 penalty (`λ ||c||_1`), and unit-L2-normalized decoder columns |
| **Baseline** | Length-normalized **KL-NMF** (`d=128`, `beta_loss="kullback-leibler"`, `solver="mu"`) per tokenizer |
| **Training** | `AdamW` (no decay on embeddings/biases), `batch_size=256`, `max_epochs=60`, `patience=5`, 3 seeds (`0, 1, 2`). **Shared** (`lr=1e-3, wd=0`, `λ=1e-3` for sparse) vs. **Tuned** (val recon loss; sparse gated at `val_active_frac <= 0.50`) |
| **Evaluation** | Frozen-probe **within-cluster & overall macro-F1** (full 44,800 train), cosine k-NN (`k=5`), L2-normalized k-means (NMI/ARI), exact cosine silhouette, `srp`/`tat` digraphia & shared character-length-tercile breakdowns, class-stratified paired bootstrap (`B=10,000`, Holm-Bonferroni) |

## Repository & Pipeline

- `src/language_classifier_modeling/` — tokenizers, packed `F.embedding_bag` autoencoders, training loop, KL-NMF baseline, frozen-probe evaluation, operational analysis, reporting
- `notebooks/` — EDA (`02_eda.ipynb`) and pre-training empirical screens (`03`–`05`)
- `scripts/` — runnable pipeline stages; `tests/` — unit test suite (`pytest -q`)

```bash
python scripts/filter_languages.py
python scripts/make_split.py
python scripts/build_tokenizers.py
python scripts/tokenize_splits.py
python scripts/run_shared_arm.py --architecture dense   # and --architecture sparse
python scripts/tune.py --architecture dense             # and --architecture sparse
python scripts/baseline_nmf.py
python scripts/evaluate_probes.py
python scripts/evaluate_operational.py
python scripts/evaluate_breakdowns.py
python scripts/build_report.py
```
