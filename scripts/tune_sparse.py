"""Thin compatibility wrapper for `scripts/tune.py --architecture sparse`."""

from __future__ import annotations

import sys
from pathlib import Path

from language_classifier_modeling.experiment import select_best_sparse_candidate  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune  # noqa: E402


if __name__ == "__main__":
    tune.main(["--architecture", "sparse", *sys.argv[1:]])
