"""Step 9b: KL-NMF(d<=128) on each tokenizer's own bag-of-tokens counts --
the unsupervised anchor (see docs/METHODOLOGY.md, "Evaluation: frozen-probe
metrics": KL-NMF is the maximum-likelihood solution to a Poisson/multinomial
count model, the same likelihood family as the autoencoder's vocabulary logits
-- replacing an earlier PCA baseline, which assumed Gaussian data). Fit on
train only, transformed onto val and test through that same fitted
factorization, for all four tokenizers.

Usage: python scripts/baseline_nmf.py
"""

from __future__ import annotations

import json

import numpy as np

from language_classifier_modeling import config
from language_classifier_modeling.baselines import fit_nmf_baseline
from language_classifier_modeling.experiment import TOKENIZER_FILES, load_tokenizer


def main() -> None:
    train_df = config.load_split("train")
    val_df = config.load_split("val")
    test_df = config.load_split("test")
    if train_df is None or val_df is None or test_df is None:
        raise FileNotFoundError(f"{config.splits_dir}/{{train,val,test}}.csv not found -- run scripts/make_split.py first.")

    embeddings_dir = config.results_dir / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    descriptors = {}
    for tokenizer_name in TOKENIZER_FILES:
        tokenizer = load_tokenizer(tokenizer_name)
        result = fit_nmf_baseline(
            tokenizer,
            train_df["text"],
            train_df["lang"].astype(str),
            other_splits={
                "val": (val_df["text"], val_df["lang"].astype(str)),
                "test": (test_df["text"], test_df["lang"].astype(str)),
            },
        )

        out_path = embeddings_dir / f"nmf_{tokenizer_name}.npz"
        np.savez(
            out_path,
            z_train=result["z_train"], y_train=result["y_train"],
            z_val=result["z_val"], y_val=result["y_val"],
            z_test=result["z_test"], y_test=result["y_test"],
        )

        descriptors[tokenizer_name] = {
            "n_components_used": result["n_components_used"],
            "reconstruction_err_": result["reconstruction_err_"],
            "vocab_size": tokenizer.vocab_size,
        }
        print(f"wrote {out_path} (n_components={result['n_components_used']}, "
              f"reconstruction_err_={result['reconstruction_err_']:.4f})")

    descriptors_path = config.results_dir / "baseline_nmf_descriptors.json"
    with descriptors_path.open("w", encoding="utf-8") as f:
        json.dump(descriptors, f, indent=2)
    print(f"wrote {descriptors_path}")


if __name__ == "__main__":
    main()
