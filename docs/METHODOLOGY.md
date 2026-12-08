# Methodology

Concise technical specification of data, tokenization screens, model architectures, baselines, and evaluation protocol.

## 1. Corpus, Filtering, and Split

- **32 languages** (Tatoeba, downloaded 2026-11-16; post-filter reservoir cap 10,000/lang; `kaz` = 4,191 is the binding ceiling; `wuu` = 4,715, `est` = 6,539, `glg` = 8,212):
  - **Romance**: `spa`, `por`, `ita`, `fra`, `cat`, `glg` · **East Slavic**: `rus`, `ukr`, `bel` · **Indo-Aryan**: `hin`, `mar` · **Turkic**: `tur`, `aze` (Oghuz), `tat`, `kaz` (Kipchak) · **Sinitic**: `cmn`, `yue`, `wuu` · **Scandinavian**: `swe`, `nob` · **Uralic**: `fin`, `est` · **Distinct**: `eng`, `deu`, `ara`, `srp`, `kab`, `pes`, `jpn`, `ell`, `kor`, `ind`.
  - Scripts are intentionally shared across multiple languages (Latin, Cyrillic, Perso-Arabic, Devanagari, Han) so script detection alone cannot separate within-cluster languages.
- **Expected-script filter** (`script_filter.py`, `config.expected_script_keywords`): Every letter in a sentence must belong to that language's allowed script(s) (digits/punctuation/whitespace ignored). Digraphic `srp` and `tat` allow `LATIN ∪ CYRILLIC` by design. Applied uniformly before sampling, removing the `ara` mislabel (Kabyle in Latin) and `yue` Latin code-switching at the source; one verbatim `ukr`/`bel` cross-label duplicate is excluded via `config.excluded_sentence_ids`.
- **Remaining disclosed artifacts** (guarded by `tests/test_duplicates.py`, not hand-cleaned): `51` cross-language exact-duplicate groups (`102` rows, ~0.03%) concentrated in close pairs (`wuu`/`cmn`, `swe`/`nob`, etc.) and `2,257` within-language normalized near-duplicates (~0.74%, e.g. optional Arabic tashkeel/punctuation).
- **Sample size (`N = 2,000`/lang)**: Screened on `{1k, 2k, 4k}` (`notebooks/03_sample_size_screen.ipynb`, 8 fresh stratified replicates, overlapping char-trigram NB accuracy + MI). Accuracy stabilized at `0.8117 → 0.8177 → 0.8215` (delta `0.0060 < 0.01`, std `0.0030` at 2k; MI `1.536 → 1.515 → 1.502` nats). *Caveat*: screened on char-trigram NB, not re-verified per tokenizer.
- **Split**: Single shared 70/15/15 stratified split (`44,800 / 9,600 / 9,600`, fixed seed `config.seed`) written as raw tab-separated text (`scripts/make_split.py`).

## 2. Tokenizers & Pre-Training Screens

Four independent tokenizers fit on `train.csv` only (`scripts/build_tokenizers.py`); each gets its own independently trained model because token IDs are vocabulary-specific.

### Subword vocabulary size (BPE / Unigram)

Shared multilingual vocabulary across all 32 languages. `character_coverage=1.0` needs 5,562 chars (exceeding 4k before any merge); `0.998` is the highest round coverage fitting 4k (leaving ~264 BPE / ~340 Unigram multi-char merges) and is held fixed across 4k vs. 8k.

**Result** (`notebooks/05_vocab_size_screen.ipynb`):

| metric | 4k | 8k |
|---|---|---|
| fertility gap (train→val) | 0.0026–0.0027 | 0.0054–0.0067 |
| rare-piece usage rate | 0.0057–0.0058 | 0.0089–0.0091 |
| byte-fallback rate | 0.0117–0.0120 | 0.0167–0.0171 |
| script-starvation ratio | 0.032 (both) | 0.083 (BPE), 0.035 (unigram) |

Script-starvation ratio = (Latin's share of bottom-20% rarest pieces) / (Latin's overall share); `<< 1` means Latin keeps frequent slots while non-Latin scripts occupy the rare tail. **Decision: 4,000** for both BPE and Unigram — 8k degrades 3 of 4 metrics and still fails to fix script starvation (a disclosed limit of a shared budget across 8 scripts).

### Character n-gram tokenization

Overlapping vs. non-overlapping trigrams (`n=3`, `V=4,000`) screened on train/val (`notebooks/04_ngram_style_screen.ipynb`):

**Result**: overlapping wins decisively on accuracy (0.8159 vs. 0.7730), while non-overlapping has higher per-token MI (1.6031 vs. 1.5143) because it emits far fewer tokens/sentence (11.6 vs. 31.7) — each token is slightly more informative individually, but less total signal is available per sentence. **Decision: overlapping** (stride 1), prioritizing classification accuracy.

### Character n-gram script order and coverage

A single, fixed trigram window (n=3) applied uniformly to all 32 languages collapses logographic scripts: Latin takes 64.2% of the top-4,000 slots and Cyrillic 22.2%, leaving CJK 0.2% and Hangul 0.1% (`100%` OOV for `cmn`/`wuu`, `98.6%` `yue`, `~97.5%` `jpn`/`kor`). Unlimited-vocabulary ceiling check proves `n=3` is the wrong unit for logographic scripts (a 3-Han window acts like a 3-word phrase):

| language | ceiling at n=3 (trigrams) | ceiling at n=1 (single characters) |
|---|---|---|
| `cmn` | 14.0% | 95.6% |
| `wuu` | 20.1% | 96.4% |
| `yue` | 32.6% | 99.2% |
| `jpn` | 46.0% | 98.2% |
| `kor` | 59.8% | 99.3% |
| `ara` / `rus` (n=3) | 88.5% / 95.9% | — |

**Decision**: character n-gram order is per-script, not uniform — `n=1` for CJK, Hangul, and Japanese (`CJK+Hiragana+Katakana`), `n=3` for alphabetic scripts, plus a 300-slot per-script-group floor (screened over `{0, 100, 300, 500}`; costs 792 unique slots due to 103 shared Han chars + 5 punctuation overlaps). This brings `jpn` to 9.5% UNK and `kor` to 7.1%, with `cmn`/`wuu`/`yue` at 33%/34%/26%.

**Honest remaining limitation**: the floor's budget has to come from somewhere, leaving non-Latin alphabetic scripts without a floor (`ara` 83.9% UNK, `ell` 75.7%, Devanagari/Perso-Arabic/Cyrillic 60–70%). A parallel unbounded-vocab Sinitic check (`cmn`/`yue`/`wuu`, 4,200 train / 900 test) confirms every tokenizer hits a script-specific structural limit:

| granularity (unbounded) | vocab size | Sinitic macro-F1 |
|---|---|---|
| byte unigram | 99 | 0.806 |
| char unigram | 3,644 | **0.910** |
| char bigram | 49,989 | 0.892 |
| char trigram | 90,766 | 0.622 |

UTF-8 continuation bytes (`0x80`–`0xBF`) are shared across unrelated Han characters, capping bag-of-bytes even with no budget limit, while unbounded `n=3` overfits on singletons.

### Tokenizer-level robustness & final descriptors

- Empty-sequence fallback: `CharNgramTokenizer.encode()` returns `[UNK_ID]` for `<3`-char alphabetic inputs.
- Dedicated `pad_id` per tokenizer: `byte=256` (`V=257`), `bpe/unigram=3` (`V=4,000`), `char_ngram=1` (`V=4,002`).
- **No truncation** (`data/tokenized/<tok>/{train,val,test}.jsonl`). `yue` has the longest outliers (`byte` p99=798, max=1,298).

| tokenizer | `V` | fertility (tok/char) | mean len | p99 len | max len | `embedding_params` (`V×128`) |
|---|---:|---:|---:|---:|---:|---:|
| `byte` | 257 | 1.537 | 51.1 | 285 | 1,298 | 32,896 |
| `bpe` | 4,000 | 0.707 | 23.5 | 111 | 643 | 512,000 |
| `unigram` | 4,000 | 0.727 | 24.2 | 113 | 632 | 512,000 |
| `char_ngram` | 4,002 | 0.949 | 31.6 | 144 | 1,193 | 512,256 |

## 3. Architectures, Objective, and Training Protocol

Both architectures share `BagOfTokensAutoencoderBase` (`src/language_classifier_modeling/model.py`), trained strictly without language labels to reconstruct each sentence's empirical token distribution $\hat{p}_i$ under sentence-macro-averaged categorical cross-entropy (pad logit masked out):

- **Dense (`LanguageAutoencoder`, `d=128`)**: `Embedding(V, 128) → mean-pool → Linear(128, V)`. A rank-128 log-linear multinomial model (not bounded by squared-error PCA; Baldi & Hornik applies only to MSE).
- **Sparse (`SparseLanguageAutoencoder`, `d=128`)**: `Embedding(V, 128) → mean-pool → Linear(128, 128) + ReLU → unit-L2-column Linear(128, V)`, adding $\lambda \cdot \text{mean}(\|c\|_1)$ (an Exponential / half-Laplace prior on nonnegative codes $c \ge 0$). Unit-norm decoder columns (`dim=0`) block ReLU positive-homogeneity scale-cheating.
- **Batching & execution**: Both architectures expose identical `state_dict` keys across a fast zero-padding **packed 1D path** (`PackedBatchLoader` + `F.embedding_bag(..., mode="mean")` + exact `logsumexp` `reconstruction_loss_packed`) and the mathematically equivalent 2D padded path (`BucketBatchSampler` + masked mean-pool, used when the current checkpoints were trained).
- **Optimizer & stopping** (`training.py`): `AdamW` (weight decay exempted on `embedding` and `.bias`), `batch_size=256`, `max_epochs=60`, `patience=5` (`EarlyStopping` tracks best finite `val_loss` + `best_epoch`/`best_val_recon_loss`/`best_val_active_frac`/`best_state` atomically, ignoring `NaN`/`inf`).
- **Arms & seeds** (`experiment.py`, `scripts/run_shared_arm.py`, `scripts/tune.py`, `--architecture {dense,sparse}`; `*_sparse.py` shims; 3 seeds `[0, 1, 2]` → 48 runs total, checkpoints `<tok>_<arm>[_sparse]_seed<n>.pt`):
  - **Shared**: `dim=128, lr=1e-3, wd=0.0` (`+ sparsity_weight=1e-3` for sparse).
  - **Tuned**: Screened at seed 0 (`15` epochs, `patience=3`) on `lr ∈ {1e-3, 3e-3, 1e-2}` × `wd ∈ {0.0, 1e-4}` (× `sw ∈ {3e-4, 1e-3, 3e-3}` for sparse, selecting lowest `val_recon_loss` subject to `val_active_frac <= 0.50`), then retrained 3 seeds at `60/5`.
- **Disclosed sparse-tuning caveats**:
  1. Checking `val_active_frac <= 0.50` at epoch 15 can disqualify slower-LR configs that sparsify below 0.50 by epoch 60 (e.g., `byte` `lr=1e-3, sw=1e-3` is `0.59` at epoch 15 vs. `0.44` at epoch 59).
  2. When `wd = 1e-4` in `SparseLanguageAutoencoder`, AdamW applies radial decay to L2-normalized `decoder.weight`, slightly shifting effective angular step size rather than directly regularizing logits (exempting `decoder.weight` + post-step projection is the clean fix for future runs).
  3. Sequence/contextual encoders remain out of scope by design so model capacity does not mask tokenizer differences.

## 4. Unsupervised Baseline (`KL-NMF`)

- **KL-NMF (`d=128`)** (`baselines.py`, `scripts/baseline_nmf.py`): `NMF(n_components=128, beta_loss="kullback-leibler", solver="mu", init="nndsvda", max_iter=500)` fit on train length-normalized sparse CSR bag-of-token frequencies (`normalize_length=True`, label-free script dispatch), clamping multiplicative-update numerical dust `< 1e-12` to `0.0`.
- **Why KL-NMF (not PCA)**: At optimality on length-normalized rows, generalized KL simplifies to sentence-macro-averaged KL divergence $\sum_i D_{\mathrm{KL}}(\hat{p}_i \,\|\, (WH)_{i,:})$ (equal-sentence-weighted PLSA / multinomial mixture) — matching both the autoencoder's KL/multinomial family and its point-estimate nature (remaining structural differences: additive nonnegative mixture without bias + iterative `transform()` vs. log-linear softmax with bias + amortized `encode()`). Fully Bayesian Gamma-Poisson factorization is future work.

## 5. Frozen-Probe Evaluation & Statistical Protocol

Mirrors the course's `common/evaluation.py` (`train → freeze → probe → compare`; labels appear only here) with multilingual-text upgrades (`evaluation.py`, `results_analysis.py`, `operational_analysis.py`, `reporting.py`):

- **Primary metric**: Frozen `StandardScaler` (`scale_ < 1e-8 → 1.0` guard) + multinomial `LogisticRegression(C=1.0, max_iter=1000)` on full `44,800` train rows (`MAX_PROBE_TRAIN = 50,000`), scored by **within-cluster macro-F1** (fresh linear probe per cluster in `config.evaluation_clusters`) and **overall macro-F1** (`float64` single fit reused for all breakdowns).
- **Secondary geometry metrics**: Cosine `k-NN` (`k=5`, `n_jobs=-1`), k-means on L2-normalized vectors (`NMI`, `ARI`), exact $O(NCd)$ cosine `silhouette`, and `zero_norm_frac` diagnostics in `report.extra`.
- **Significance**: Class-stratified vectorized multinomial paired bootstrap (`B = 10,000`, null-centered Davison-Hinkley two-sided p-values, 95% percentile CIs) with Holm-Bonferroni correction (`m = 20` meaningful pairs per `(architecture, scope)`, minimum adjusted p = `0.0020`). Overall tests score the 32-class probe; within-cluster tests score each cluster's dedicated per-cluster probe so `observed_diff` matches `cluster_breakdown.csv` identically.
- **Diagnostics & operational metrics**: Within-language character-length terciles (`short`/`med`/`long`, shared across all tokenizers and KL-NMF); `srp`/`tat` digraphia per-slice recall/accuracy (`macro_f1_or_equivalent` mirrors recall/accuracy for schema parity — within a single-true-class slice, precision is 1.0 for `TP > 0` and F1 is `2·acc/(1+acc)`); `embedding_params`, `encoder_params` (adds `d(d+1)` for sparse), `total_params` (adds `V(d+1)` decoder), `macro_f1 / log10(embedding_params)`, shared-vs-tuned gap, and 32-language batched CPU inference latency.
