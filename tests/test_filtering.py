"""Unit tests for reservoir_sample_by_language.

Uses tiny synthetic files instead of the real 727MB raw dump, so these run
in milliseconds and don't depend on data being downloaded.
"""

from __future__ import annotations

from pathlib import Path

from language_classifier_modeling.filtering import reservoir_sample_by_language


def write_rows(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        for sent_id, lang, text in rows:
            f.write(f"{sent_id}\t{lang}\t{text}\n")


def test_cap_is_respected(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [(str(i), "eng", f"sentence {i}") for i in range(100)]
    write_rows(raw, rows)

    reservoirs = reservoir_sample_by_language(raw, ["eng"], cap=10, seed=0)

    assert len(reservoirs["eng"]) == 10


def test_under_cap_returns_everything(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [(str(i), "glg", f"sentence {i}") for i in range(5)]
    write_rows(raw, rows)

    reservoirs = reservoir_sample_by_language(raw, ["glg"], cap=100, seed=0)

    assert len(reservoirs["glg"]) == 5
    assert {row[0] for row in reservoirs["glg"]} == {str(i) for i in range(5)}


def test_only_requested_languages_are_kept(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [("1", "eng", "hello"), ("2", "fra", "bonjour"), ("3", "deu", "hallo")]
    write_rows(raw, rows)

    reservoirs = reservoir_sample_by_language(raw, ["eng", "fra"], cap=10, seed=0)

    assert set(reservoirs.keys()) == {"eng", "fra"}
    assert len(reservoirs["eng"]) == 1
    assert len(reservoirs["fra"]) == 1


def test_same_seed_is_reproducible(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [(str(i), "eng", f"sentence {i}") for i in range(100)]
    write_rows(raw, rows)

    first = reservoir_sample_by_language(raw, ["eng"], cap=10, seed=0)
    second = reservoir_sample_by_language(raw, ["eng"], cap=10, seed=0)

    assert first["eng"] == second["eng"]


def test_different_seeds_can_differ(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [(str(i), "eng", f"sentence {i}") for i in range(1000)]
    write_rows(raw, rows)

    first = reservoir_sample_by_language(raw, ["eng"], cap=10, seed=0)
    second = reservoir_sample_by_language(raw, ["eng"], cap=10, seed=1)

    assert first["eng"] != second["eng"]


def test_excluded_ids_never_enter_a_reservoir(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [(str(i), "eng", f"sentence {i}") for i in range(10)]
    write_rows(raw, rows)

    reservoirs = reservoir_sample_by_language(
        raw, ["eng"], cap=100, seed=0, excluded_ids=frozenset({"3", "7"})
    )

    kept_ids = {row[0] for row in reservoirs["eng"]}
    assert kept_ids == {str(i) for i in range(10) if i not in (3, 7)}


def test_off_script_sentences_never_enter_a_reservoir(tmp_path: Path) -> None:
    raw = tmp_path / "raw.csv"
    rows = [
        ("1", "eng", "hello"),
        ("2", "eng", "привет"),  # Cyrillic, off-script for eng
        ("3", "eng", "world"),
    ]
    write_rows(raw, rows)

    reservoirs = reservoir_sample_by_language(
        raw, ["eng"], cap=100, seed=0, expected_script={"eng": ("LATIN",)}
    )

    kept_ids = {row[0] for row in reservoirs["eng"]}
    assert kept_ids == {"1", "3"}
