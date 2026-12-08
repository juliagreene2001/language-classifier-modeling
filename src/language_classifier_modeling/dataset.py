"""Loads the pre-tokenized `.jsonl` splits (see `scripts/tokenize_splits.py`)
into contiguous 1D tensors for zero-padding `PackedBatchLoader` batches
(`F.embedding_bag`), while retaining `BucketBatchSampler` and `make_collate_fn`
for 2D padded compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler


class TokenizedSplit(Dataset):
    """One tokenizer's view of one split. Stores token IDs contiguously in 1D
    (`flat_ids`, `offsets`) for zero-copy packed slicing while preserving the
    `(ids: list[int], lang: str)` `Dataset` interface."""

    def __init__(self, path: Path):
        self.ids: list[list[int]] = []
        self.langs: list[str] = []
        self.lengths: list[int] = []
        flat: list[int] = []
        offsets: list[int] = [0]
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids = row["ids"]
                self.ids.append(ids)
                self.langs.append(row["lang"])
                self.lengths.append(len(ids))
                flat.extend(ids)
                offsets.append(len(flat))
        self.flat_ids = torch.tensor(flat, dtype=torch.long)
        self.offsets_np = np.asarray(offsets, dtype=np.int64)
        self.offsets = torch.from_numpy(self.offsets_np)
        self.lengths_tensor = torch.tensor(self.lengths, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[list[int], str]:
        return self.ids[index], self.langs[index]


class PackedBatchLoader:
    """Zero-padding batch iterator over a `TokenizedSplit` yielding packed 1D
    `{"flat_ids", "offsets", "bag_ids", "lengths", "lang"}` batches.

    - `shuffle=False` (validation / frozen embedding extraction): O(1) zero-copy
      views directly into `split.flat_ids` in original row order (no sorting,
      no unsorting, no padding).
    - `shuffle=True` (training): i.i.d. per-epoch shuffle via `SeedSequence`
      with zero padding waste.
    """

    def __init__(
        self,
        split: TokenizedSplit,
        batch_size: int = 256,
        shuffle: bool = False,
        seed: int = 0,
    ):
        self.split = split
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.split)
        return (n + self.batch_size - 1) // self.batch_size if n > 0 else 0

    def __iter__(self):
        split = self.split
        n = len(split)
        if n == 0:
            return

        if not self.shuffle:
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                tok_start = int(split.offsets_np[start])
                tok_end = int(split.offsets_np[end])
                flat_ids = split.flat_ids[tok_start:tok_end]
                offsets = split.offsets[start:end] - tok_start
                lengths = split.lengths_tensor[start:end]
                bag_ids = torch.repeat_interleave(
                    torch.arange(end - start, dtype=torch.long), lengths
                )
                yield {
                    "flat_ids": flat_ids,
                    "offsets": offsets,
                    "bag_ids": bag_ids,
                    "lengths": lengths,
                    "lang": split.langs[start:end],
                }
            return

        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self._epoch]))
        self._epoch += 1
        perm = rng.permutation(n)
        offsets_np = split.offsets_np
        for start in range(0, n, self.batch_size):
            idx = perm[start : start + self.batch_size]
            b = len(idx)
            idx_t = torch.from_numpy(idx.astype(np.int64, copy=False))
            lengths = split.lengths_tensor[idx_t]
            offsets = torch.zeros(b, dtype=torch.long)
            if b > 1:
                offsets[1:] = lengths[:-1].cumsum(0)
            chunks = [split.flat_ids[int(offsets_np[i]) : int(offsets_np[i + 1])] for i in idx]
            flat_ids = torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long)
            bag_ids = torch.repeat_interleave(torch.arange(b, dtype=torch.long), lengths)
            yield {
                "flat_ids": flat_ids,
                "offsets": offsets,
                "bag_ids": bag_ids,
                "lengths": lengths,
                "lang": [split.langs[int(i)] for i in idx],
            }


class BucketBatchSampler(Sampler[list[int]]):
    """Length-bucketed batch sampler for 2D padded DataLoaders."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        pool_factor: int = 50,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.pool_factor = pool_factor
        self._epoch = 0

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.lengths)
        if not self.shuffle:
            ordered = sorted(range(n), key=self.lengths.__getitem__)
            for start in range(0, n, self.batch_size):
                yield ordered[start : start + self.batch_size]
            return

        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self._epoch]))
        self._epoch += 1
        perm = rng.permutation(n).tolist()
        pool_size = self.batch_size * self.pool_factor
        batches: list[list[int]] = []
        for pool_start in range(0, n, pool_size):
            pool = perm[pool_start : pool_start + pool_size]
            pool.sort(key=self.lengths.__getitem__)
            for start in range(0, len(pool), self.batch_size):
                batches.append(pool[start : start + self.batch_size])
        batch_order = rng.permutation(len(batches))
        for idx in batch_order:
            yield batches[int(idx)]


def make_collate_fn(pad_id: int):
    """Returns a 2D padded `collate_fn` closed over this tokenizer's `pad_id`."""

    def collate(batch: list[tuple[list[int], str]]) -> dict[str, Tensor | list[str]]:
        if not batch:
            raise ValueError("cannot collate an empty batch")
        ids_batch, langs = zip(*batch)
        max_len = max(len(ids) for ids in ids_batch)
        n = len(ids_batch)

        padded = np.full((n, max_len), pad_id, dtype=np.int64)
        mask = np.zeros((n, max_len), dtype=np.int64)
        for row, ids in enumerate(ids_batch):
            ln = len(ids)
            if ln > 0:
                padded[row, :ln] = ids
                mask[row, :ln] = 1

        return {"ids": torch.from_numpy(padded), "mask": torch.from_numpy(mask), "lang": list(langs)}

    return collate
