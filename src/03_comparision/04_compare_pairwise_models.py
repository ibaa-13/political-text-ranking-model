"""Align Luna and Qwen pairwise decisions and report agreement on shared pairs."""
import argparse
from pathlib import Path

import pandas as pd


def canonical_pairwise_decision(row):
    decision = str(row.decision).strip().upper()
    a, b = int(row.text_A_id), int(row.text_B_id)
    if decision == "A":
        winner = a
    elif decision == "B":
        winner = b
    elif decision in {"TIE", "UNCLEAR"}:
        return decision
    else:
        raise ValueError(f"Unexpected pairwise decision: {decision!r}")
    return "LOWER_ID_MORE_RIGHT" if winner == min(a, b) else "HIGHER_ID_MORE_RIGHT"


def load_pairs(path, label):
    data = pd.read_csv(path)
    required = {"text_A_id", "text_B_id", "decision"}
    if not required.issubset(data.columns):
        raise ValueError(f"{path} must contain {sorted(required)}")
    data = data[data.decision.astype(str).str.upper().isin(["A", "B", "TIE", "UNCLEAR"])].copy()
    data["pair_low"] = data[["text_A_id", "text_B_id"]].min(axis=1).astype(int)
    data["pair_high"] = data[["text_A_id", "text_B_id"]].max(axis=1).astype(int)
    if data.duplicated(["pair_low", "pair_high"]).any():
        raise ValueError(f"{path} contains repeated unordered text pairs")
    data[f"{label}_decision"] = [canonical_pairwise_decision(row) for row in data.itertuples()]
    return data[["pair_low", "pair_high", f"{label}_decision"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--luna", type=Path, default=Path("output/comparisons/comparisons.csv"))
    parser.add_argument("--qwen", type=Path, default=Path("output/comparisons_qwen/comparisons.csv"))
    parser.add_argument("--output", type=Path, default=Path("output/comparisons_qwen/luna_qwen_pair_agreement.csv"))
    args = parser.parse_args()

    luna = load_pairs(args.luna, "luna")
    qwen = load_pairs(args.qwen, "qwen")
    aligned = luna.merge(qwen, on=["pair_low", "pair_high"], how="inner", validate="one_to_one")
    aligned["agree"] = aligned.luna_decision.eq(aligned.qwen_decision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(args.output, index=False)
    agreement = 100 * aligned.agree.mean() if len(aligned) else float("nan")
    print(f"Luna pairs: {len(luna)}; Qwen pairs: {len(qwen)}; shared pairs: {len(aligned)}")
    print(f"Agreement on shared pairs: {agreement:.2f}% ({int(aligned.agree.sum())}/{len(aligned)})")
    print(f"Pair-level results: {args.output}")


if __name__ == "__main__":
    main()
