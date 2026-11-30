"""Create a party-blind review CSV to upload to Codex/Luna (no API call).

Example (run from the project root in PowerShell):
    python ./src/02_filter/03_prepare_codex_review.py
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qwen_csv", type=Path, nargs="?", default=Path("output/filtered_texts/ideological_qwen_results.csv"))
    p.add_argument("review_csv", type=Path, nargs="?", default=Path("output/filtered_texts/codex_review.csv"))
    args = p.parse_args()
    data = pd.read_csv(args.qwen_csv)
    if not {"para_id", "text", "qwen_label"}.issubset(data.columns):
        raise ValueError("Qwen CSV must contain para_id, text, and qwen_label columns")
    review = pd.DataFrame({
        "review_id": range(1, len(data) + 1),
        "para_id": data["para_id"],
        "text": data["text"].fillna(""),
        "codex_label": "",
        "codex_note": "",
    })
    if args.review_csv.exists():
        saved = pd.read_csv(args.review_csv)
        if {"para_id", "codex_label"}.issubset(saved.columns):
            prior = saved.drop_duplicates("para_id").set_index("para_id")
            for column in ("codex_label", "codex_note"):
                if column in prior:
                    review[column] = review["para_id"].map(prior[column]).fillna(review[column])
        elif {"review_id", "codex_label"}.issubset(saved.columns):
            # Keep labels from older review files that predate the stable para_id column.
            prior = saved.drop_duplicates("review_id").set_index("review_id")
            if "text" in prior.columns:
                prior_texts = prior["text"].to_dict()
                for row in review.itertuples(index=False):
                    previous_text = prior_texts.get(row.review_id)
                    if previous_text is not None and str(previous_text) != str(row.text):
                        raise ValueError(f"Legacy review row {row.review_id} no longer matches the Qwen text order")
            for column in ("codex_label", "codex_note"):
                if column in prior:
                    review[column] = review["review_id"].map(prior[column]).fillna(review[column])
    args.review_csv.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(args.review_csv, index=False)
    print(f"Prepared {len(review)} blind review rows: {args.review_csv}")


if __name__ == "__main__":
    main()
