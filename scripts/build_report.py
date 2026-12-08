"""Step 11a/11b: assembles the summary table, comparison figures, and the
"what did not work" section from whatever step 9/10 result files exist.

Usage: python scripts/build_report.py
"""

from __future__ import annotations

from language_classifier_modeling.reporting import (
    build_figures,
    build_summary_table,
    build_what_did_not_work,
)


def main() -> None:
    table_path, missing_table = build_summary_table()
    print(f"wrote {table_path}")
    if missing_table:
        print(f"  skipped (not found yet): {', '.join(missing_table)}")

    figure_paths, missing_figures = build_figures()
    for path in figure_paths:
        print(f"wrote {path}")
    if missing_figures:
        print(f"  skipped (not found yet): {', '.join(missing_figures)}")

    what_did_not_work_path = build_what_did_not_work()
    print(f"wrote {what_did_not_work_path}")


if __name__ == "__main__":
    main()
