"""Unit tests for TokenizedSplit and the dynamic-padding collate_fn."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from language_classifier_modeling.dataset import (
    BucketBatchSampler,
    PackedBatchLoader,
    TokenizedSplit,
    make_collate_fn,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_tokenized_split_loads_ids_and_langs(tmp_path: Path) -> None:
    path = tmp_path / "split.jsonl"
    write_jsonl(path, [
        {"id": 1, "lang": "eng", "ids": [5, 6, 7]},
        {"id": 2, "lang": "spa", "ids": [1, 2]},
    ])

    data = TokenizedSplit(path)
    assert len(data) == 2
    assert data[0] == ([5, 6, 7], "eng")
    assert data[1] == ([1, 2], "spa")


def test_collate_pads_to_batch_max_not_a_global_max() -> None:
    collate = make_collate_fn(pad_id=99)
    batch = [([1, 2, 3], "eng"), ([4, 5], "spa")]
    out = collate(batch)

    assert out["ids"].shape == (2, 3)
    assert torch.equal(out["ids"][0], torch.tensor([1, 2, 3]))
    assert torch.equal(out["ids"][1], torch.tensor([4, 5, 99]))
    assert out["lang"] == ["eng", "spa"]


def test_collate_mask_marks_real_tokens_only() -> None:
    collate = make_collate_fn(pad_id=99)
    batch = [([1, 2, 3], "eng"), ([4, 5], "spa")]
    out = collate(batch)

    assert torch.equal(out["mask"][0], torch.tensor([1, 1, 1]))
    assert torch.equal(out["mask"][1], torch.tensor([1, 1, 0]))


def test_collate_single_batch_needs_no_padding_when_lengths_match() -> None:
    collate = make_collate_fn(pad_id=99)
    batch = [([1, 2], "eng"), ([3, 4], "spa")]
    out = collate(batch)

    assert out["ids"].shape == (2, 2)
    assert (out["mask"] == 1).all()


def test_bucket_batch_sampler_covers_all_indices_and_reduces_padding_waste() -> None:
    lengths = [2, 50, 3, 49, 1, 48, 4, 47]
    sampler = BucketBatchSampler(lengths, batch_size=2, shuffle=True, seed=0, pool_factor=10)
    batches = list(sampler)

    seen = [idx for batch in batches for idx in batch]
    assert sorted(seen) == list(range(len(lengths)))
    assert len(batches) == 4
    # Within the megabatch sorted by length, short items stay grouped together
    max_span = max(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches)
    assert max_span <= 3


def test_packed_batch_loader_preserves_order_and_tokens(tmp_path: Path) -> None:
    path = tmp_path / "split.jsonl"
    write_jsonl(path, [
        {"id": 1, "lang": "eng", "ids": [5, 6, 7]},
        {"id": 2, "lang": "spa", "ids": [1, 2]},
        {"id": 3, "lang": "fra", "ids": [9]},
    ])
    split = TokenizedSplit(path)
    batches = list(PackedBatchLoader(split, batch_size=2, shuffle=False))
    assert len(batches) == 2
    assert batches[0]["flat_ids"].tolist() == [5, 6, 7, 1, 2]
    assert batches[0]["offsets"].tolist() == [0, 3]
    assert batches[0]["bag_ids"].tolist() == [0, 0, 0, 1, 1]
    assert batches[0]["lengths"].tolist() == [3, 2]
    assert batches[0]["lang"] == ["eng", "spa"]
    assert batches[1]["flat_ids"].tolist() == [9]
    assert batches[1]["lang"] == ["fra"]
