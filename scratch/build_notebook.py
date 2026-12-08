"""One-off generator for DAT09-06-Greene.ipynb -- not part of the package,
just a convenience so the notebook's cells are written once, correctly,
rather than hand-edited as raw JSON. Re-run to regenerate the whole
notebook. Does not execute the notebook it writes -- every code cell
reads real results/ paths produced by steps 9-11's scripts, which
haven't been run yet, so cells print a "not found yet" message rather
than output until those scripts are actually run."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def placeholder(text: str) -> str:
    return f"> **Your commentary:** {text}"


# ---------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------
cells.append(md(
    "# DAT09-06 — Tokenization and Language Identification\n\n"
    "**Julia Greene** · DAT09-06, Representation Learning (M2 Advanced)\n\n"
    "*Placeholder: a 2-3 sentence abstract, your own words — what this notebook asks, "
    "what it does, what it finds.*"
))

# ---------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------
cells.append(md("## 0 · Setup"))
cells.append(code(
    "from pathlib import Path\n"
    "\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "from IPython.display import Image, Markdown, display\n"
    "\n"
    "from language_classifier_modeling import config\n"
    "from language_classifier_modeling.tokenizers import (\n"
    "    ByteTokenizer,\n"
    "    CharNgramTokenizer,\n"
    "    SentencePieceTokenizer,\n"
    ")\n"
    "from language_classifier_modeling.model import LanguageAutoencoder\n"
    "from language_classifier_modeling.evaluation import evaluate_representation, compare_reports\n"
    "\n"
    "pd.set_option(\"display.max_columns\", 50)\n"
    "pd.set_option(\"display.width\", 120)"
))

# ---------------------------------------------------------------------
# 1. Question
# ---------------------------------------------------------------------
cells.append(md(
    "## 1 · Question\n\n"
    "Holding data, architecture and training budget fixed, which tokenization method "
    "(byte, BPE, unigram, character n-gram) best preserves language identity? "
    "Focus on short sentences and closely related language clusters.\n\n"
    + placeholder(
        "why this question, why it is genuinely falsifiable, what result would have "
        "surprised you going in."
    )
))

# ---------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------
cells.append(md(
    "## 2 · Data\n\n"
    + placeholder("why Tatoeba, why these 32 languages/clusters, why short sentences.")
))

cells.append(md("### 2.1 · Languages, clusters, and scripts"))
cells.append(code(
    "cluster_names = {\n"
    "    \"romance\": config.romance,\n"
    "    \"east_slavic\": config.east_slavic,\n"
    "    \"indo_aryan\": config.indo_aryan,\n"
    "    \"turkic\": config.turkic,\n"
    "    \"sinitic\": config.sinitic,\n"
    "    \"scandinavian\": config.scandinavian,\n"
    "    \"uralic\": config.uralic,\n"
    "    \"distinct\": config.distinct,\n"
    "}\n"
    "rows = [\n"
    "    {\"lang\": lang, \"cluster\": cluster, \"script\": \"/\".join(config.expected_script_keywords[lang])}\n"
    "    for cluster, langs in cluster_names.items()\n"
    "    for lang in langs\n"
    "]\n"
    "languages_df = pd.DataFrame(rows)\n"
    "languages_df"
))

cells.append(code(
    "df = config.load_df()\n"
    "if df is None:\n"
    "    print(\"data/filtered/sentences_filtered.csv not found -- run scripts/filter_languages.py first.\")\n"
    "else:\n"
    "    display(df.groupby(\"lang\", observed=True).size().rename(\"n_sentences\"))"
))

cells.append(md(
    "### 2.2 · Known data artifacts\n\n"
    "Fixed at the source, via a per-language expected-script filter applied before sampling "
    "(`src/language_classifier_modeling/script_filter.py`), rather than three one-off patches:\n\n"
    "- `ara` mislabel (a Kabyle sentence tagged Arabic)\n"
    "- `yue` code-switching\n"
    "- one `bel`/`ukr` cross-label duplicate (same text, two labels — excluded, not arbitrarily assigned)\n\n"
    "Disclosed, not cleaned, by design:\n\n"
    "- `srp`/`tat` script-mixing — both are genuinely digraphic (Cyrillic + Latin), not a data error\n"
    "- residual cross-language and within-language near-duplicates (bounded, quantified in `docs/METHODOLOGY.md`)\n\n"
    "See `docs/METHODOLOGY.md` and `audit.md` for the full accounting."
))

# ---------------------------------------------------------------------
# 3. Why this method
# ---------------------------------------------------------------------
cells.append(md(
    "## 3 · Why this method\n\n"
    + placeholder(
        "the autoencoder-not-classifier design and the course's \"labels measure a "
        "representation, never train it\" rule; why a linear decoder with a categorical/"
        "multinomial reconstruction loss (and why that means KL-NMF, not PCA, is the honest "
        "unsupervised anchor -- see docs/METHODOLOGY.md and audit.md finding 1); why four "
        "independently trained models rather than "
        "one shared embedding; why macro-F1 over accuracy as the probe's headline metric."
    )
))

# ---------------------------------------------------------------------
# 4. What you did
# ---------------------------------------------------------------------
cells.append(md("## 4 · What you did"))

cells.append(md("### 4.1 · Four tokenizers"))
cells.append(code(
    "descriptors_path = config.results_dir / \"tokenizer_descriptors.csv\"\n"
    "if descriptors_path.exists():\n"
    "    display(pd.read_csv(descriptors_path))\n"
    "else:\n"
    "    print(f\"{descriptors_path} not found -- run scripts/build_tokenizers.py first.\")"
))

cells.append(md("### 4.2 · One architecture"))
cells.append(code(
    "# illustrative only -- an untrained model, just to show the shapes involved\n"
    "demo_model = LanguageAutoencoder(vocab_size=257, pad_id=256, dim=128)\n"
    "n_params = sum(p.numel() for p in demo_model.parameters())\n"
    "print(demo_model)\n"
    "print(f\"\\nparameters at vocab_size=257, dim=128: {n_params:,}\")"
))

cells.append(md("### 4.3 · Shared vs. tuned hyperparameter arms"))
cells.append(code(
    "print(\"shared arm:\", config.shared_arm)\n"
    "print(\"tuned grid:\", config.tuned_grid)\n"
    "print(\"seeds:\", config.training_seeds)"
))

# ---------------------------------------------------------------------
# 5. What you measured
# ---------------------------------------------------------------------
cells.append(md(
    "## 5 · What you measured\n\n"
    "### 5.1 · Frozen-probe suite\n\n"
    "- **Linear probe macro-F1** (overall and within-cluster) — the headline metric. "
    "Overall accuracy is dominated by trivial cross-script discrimination (Cyrillic vs. "
    "Han vs. Arabic is almost free), which would flatter every method equally and hide "
    "what this project is actually about.\n"
    "- **k-NN accuracy, silhouette, ARI** — secondary geometry/retrieval metrics, the "
    "course's own session 2 protocol.\n"
    "- **KL-NMF(128)** — the one unsupervised anchor (shares the real model's own Poisson/"
    "multinomial likelihood, unlike PCA's Gaussian assumption), run on all four tokenizers "
    "under the same recipe, without ever touching the trained embedding's own training.\n\n"
    "### 5.2 · Significance and breakdowns\n\n"
    "- Paired bootstrap (B=1,000) overall and within-cluster on shared test probe predictions with "
    "Holm-Bonferroni correction across pairwise comparisons, plus across-seed mean±std\n"
    "- Sentence-length terciles, computed *within* each language's own distribution, not globally\n"
    "- `srp`/`tat` predictions tagged Cyrillic vs. Latin, to separate orthographic confusion "
    "from genuine language-identity error\n"
    "- Shared-vs-tuned gap per method, reported as its own result (grouped by architecture)"
))

# ---------------------------------------------------------------------
# 6. What you found
# ---------------------------------------------------------------------
cells.append(md("## 6 · What you found"))

cells.append(md("### 6.1 · Headline comparison: macro-F1 vs. the KL-NMF baseline"))
cells.append(code(
    "probes_path = config.results_dir / \"evaluation_representation_probes.csv\"\n"
    "if probes_path.exists():\n"
    "    display(pd.read_csv(probes_path).sort_values(\"probe_macro_f1\", ascending=False))\n"
    "else:\n"
    "    print(f\"{probes_path} not found -- run scripts/evaluate_probes.py (step 10a-c) first.\")\n"
    "\n"
    "fig_path = config.results_dir / \"figures\" / \"macro_f1_by_tokenizer.png\"\n"
    "if fig_path.exists():\n"
    "    display(Image(filename=str(fig_path)))"
))

cells.append(md(
    "### 6.2 · Within-cluster breakdown\n\n"
    + placeholder(
        "where does the headline number come from -- which clusters separate easily, "
        "which don't, and whether that matches what you'd expect from the tokenizers' "
        "own vocabularies."
    )
))
cells.append(code(
    "cluster_path = config.results_dir / \"cluster_breakdown.csv\"\n"
    "if cluster_path.exists():\n"
    "    cluster_df = pd.read_csv(cluster_path)\n"
    "    display(cluster_df.pivot_table(index=\"cluster\", columns=[\"tokenizer\", \"arm\"], values=\"macro_f1\"))\n"
    "else:\n"
    "    print(f\"{cluster_path} not found -- run scripts/evaluate_probes.py (step 10a-c) first.\")\n"
    "\n"
    "fig_path = config.results_dir / \"figures\" / \"within_cluster_macro_f1.png\"\n"
    "if fig_path.exists():\n"
    "    display(Image(filename=str(fig_path)))"
))

cells.append(md("### 6.3 · Is the difference real? (paired bootstrap significance)"))
cells.append(code(
    "significance_path = config.results_dir / \"evaluation_significance.csv\"\n"
    "if significance_path.exists():\n"
    "    display(pd.read_csv(significance_path))\n"
    "else:\n"
    "    print(f\"{significance_path} not found -- run scripts/evaluate_probes.py (step 10a-c) first.\")"
))

cells.append(md(
    "### 6.4 · Operational trade-offs: parameters, fertility, speed, tuning sensitivity\n\n"
    + placeholder(
        "whether the best-performing method is also the cheapest one, and which method "
        "needed tuning to be competitive vs. which worked out of the box (the shared-vs-tuned gap)."
    )
))
cells.append(code(
    "descriptors_path = config.results_dir / \"evaluation_descriptors.csv\"\n"
    "if descriptors_path.exists():\n"
    "    display(pd.read_csv(descriptors_path))\n"
    "else:\n"
    "    print(f\"{descriptors_path} not found -- run scripts/evaluate_operational.py (step 10d-f) first.\")\n"
    "\n"
    "gap_path = config.results_dir / \"evaluation_tuning_gap.csv\"\n"
    "if gap_path.exists():\n"
    "    display(pd.read_csv(gap_path))\n"
    "\n"
    "fig_path = config.results_dir / \"figures\" / \"macro_f1_vs_params.png\"\n"
    "if fig_path.exists():\n"
    "    display(Image(filename=str(fig_path)))"
))

cells.append(md("### 6.5 · The srp/tat digraphia check: script confusion, or genuine language-identity error?"))
cells.append(code(
    "digraphia_path = config.results_dir / \"evaluation_digraphia_breakdown.csv\"\n"
    "if digraphia_path.exists():\n"
    "    display(pd.read_csv(digraphia_path))\n"
    "else:\n"
    "    print(f\"{digraphia_path} not found -- run scripts/evaluate_operational.py (step 10d-f) first.\")"
))

cells.append(md("### 6.6 · What did not work"))
cells.append(code(
    "wdnw_path = config.results_dir / \"what_did_not_work.md\"\n"
    "if wdnw_path.exists():\n"
    "    display(Markdown(wdnw_path.read_text(encoding=\"utf-8\")))\n"
    "else:\n"
    "    print(f\"{wdnw_path} not found -- run scripts/build_report.py (step 11) first.\")"
))

cells.append(md(
    "### 6.7 · Conclusion\n\n"
    + placeholder(
        "answer the question from section 1 directly: which tokenizer best preserved "
        "language identity, was the hypothesis falsified or supported, and what would "
        "you try next with a bigger compute budget or a second architecture."
    )
))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}

out_path = Path = __import__("pathlib").Path("DAT09-06-Greene.ipynb")
nbf.write(nb, out_path)
print(f"wrote {out_path.resolve()} ({len(cells)} cells, sections 0-6)")
