# What did not work

Pulled verbatim from `docs/METHODOLOGY.md`, where each finding is recorded in full with its supporting numbers.

## Shared subword vocabulary never fixes script starvation

**Result** (`notebooks/05_vocab_size_screen.ipynb`):

| metric | 4k | 8k |
|---|---|---|
| fertility gap (train→val) | 0.0026–0.0027 | 0.0054–0.0067 |
| rare-piece usage rate | 0.0057–0.0058 | 0.0089–0.0091 |
| byte-fallback rate | 0.0117–0.0120 | 0.0167–0.0171 |
| script-starvation ratio | 0.032 (both) | 0.083 (BPE), 0.035 (unigram) |

Script-starvation ratio = (Latin's share of bottom-20% rarest pieces) / (Latin's overall share); `<< 1` means Latin keeps frequent slots while non-Latin scripts occupy the rare tail. **Decision: 4,000** for both BPE and Unigram — 8k degrades 3 of 4 metrics and still fails to fix script starvation (a disclosed limit of a shared budget across 8 scripts).

## Non-overlapping character trigrams lose accuracy despite higher mutual information

**Result**: overlapping wins decisively on accuracy (0.8159 vs. 0.7730), while non-overlapping has higher per-token MI (1.6031 vs. 1.5143) because it emits far fewer tokens/sentence (11.6 vs. 31.7) — each token is slightly more informative individually, but less total signal is available per sentence. **Decision: overlapping** (stride 1), prioritizing classification accuracy.

## Uniform n=3 trigrams collapse logographic-script embeddings to near-identical `<unk>`-only vectors

A single, fixed trigram window (n=3) applied uniformly to all 32 languages collapses logographic scripts: Latin takes 64.2% of the top-4,000 slots and Cyrillic 22.2%, leaving CJK 0.2% and Hangul 0.1% (`100%` OOV for `cmn`/`wuu`, `98.6%` `yue`, `~97.5%` `jpn`/`kor`). Unlimited-vocabulary ceiling check proves `n=3` is the wrong unit for logographic scripts (a 3-Han window acts like a 3-word phrase):

| language | ceiling at n=3 (trigrams) | ceiling at n=1 (single characters) |
|---|---|---|
| `cmn` | 14.0% | 95.6% |
| `wuu` | 20.1% | 96.4% |
| `yue` | 32.6% | 99.2% |
| `jpn` | 46.0% | 98.2% |
| `kor` | 59.8% | 99.3% |
| `ara` / `rus` (n=3) | 88.5% / 95.9% | — |

## Per-script n=1 order (plus a 300-slot floor) fixes logographic collapse where a floor alone could not

**Decision**: character n-gram order is per-script, not uniform — `n=1` for CJK, Hangul, and Japanese (`CJK+Hiragana+Katakana`), `n=3` for alphabetic scripts, plus a 300-slot per-script-group floor (screened over `{0, 100, 300, 500}`; costs 792 unique slots due to 103 shared Han chars + 5 punctuation overlaps). This brings `jpn` to 9.5% UNK and `kor` to 7.1%, with `cmn`/`wuu`/`yue` at 33%/34%/26%.

## Fixing the logographic collapse shifted the burden onto other under-resourced scripts

**Honest remaining limitation**: the floor's budget has to come from somewhere, leaving non-Latin alphabetic scripts without a floor (`ara` 83.9% UNK, `ell` 75.7%, Devanagari/Perso-Arabic/Cyrillic 60–70%). A parallel unbounded-vocab Sinitic check (`cmn`/`yue`/`wuu`, 4,200 train / 900 test) confirms every tokenizer hits a script-specific structural limit:

| granularity (unbounded) | vocab size | Sinitic macro-F1 |
|---|---|---|
| byte unigram | 99 | 0.806 |
| char unigram | 3,644 | **0.910** |
| char bigram | 49,989 | 0.892 |
| char trigram | 90,766 | 0.622 |

UTF-8 continuation bytes (`0x80`–`0xBF`) are shared across unrelated Han characters, capping bag-of-bytes even with no budget limit, while unbounded `n=3` overfits on singletons.
