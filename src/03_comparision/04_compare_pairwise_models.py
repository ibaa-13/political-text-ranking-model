"""Align Luna and Qwen pairwise decisions and report agreement on shared pairs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DECISIONS = ["LOWER_ID_MORE_RIGHT", "HIGHER_ID_MORE_RIGHT", "TIE", "UNCLEAR"]
DECISION_LABELS = ["Lower ID more right", "Higher ID more right", "Tie", "Unclear"]
PARTY_COLORS = {"D": "#3977c3", "R": "#d6534f"}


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


def load_text_scores(luna_path, qwen_path):
    if not luna_path.exists() or not qwen_path.exists():
        return pd.DataFrame()
    luna = pd.read_csv(luna_path)
    qwen = pd.read_csv(qwen_path)
    required = {"text_id", "ideology_score", "party"}
    if not required.issubset(luna.columns) or not required.issubset(qwen.columns):
        return pd.DataFrame()
    keep = ["text_id", "ideology_score", "party"]
    if "para_id" in luna.columns and "para_id" in qwen.columns:
        keep.append("para_id")
    luna = luna[keep].rename(columns={"ideology_score": "luna_score", "party": "luna_party"})
    qwen = qwen[keep].rename(columns={"ideology_score": "qwen_score", "party": "qwen_party"})
    texts = luna.merge(qwen, on=[c for c in ("text_id", "para_id") if c in luna.columns and c in qwen.columns],
                       how="inner", validate="one_to_one")
    texts["luna_score"] = pd.to_numeric(texts.luna_score, errors="coerce")
    texts["qwen_score"] = pd.to_numeric(texts.qwen_score, errors="coerce")
    texts["party"] = texts.luna_party.fillna(texts.qwen_party).astype(str).str.upper().str.strip()
    return texts.dropna(subset=["luna_score", "qwen_score"])


def create_figure(aligned, luna_count, qwen_count, text_scores, output):
    fig, (score_ax, matrix_ax) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.patch.set_facecolor("#f7f8fc")
    for ax in (score_ax, matrix_ax):
        ax.set_facecolor("#ffffff")

    if not text_scores.empty:
        for party in ("D", "R"):
            group = text_scores[text_scores.party == party]
            if not group.empty:
                score_ax.scatter(group.luna_score, group.qwen_score, s=34, alpha=.75,
                                 color=PARTY_COLORS[party], edgecolors="white", linewidths=.5,
                                 label=f"{party} (n={len(group)})")
        unknown = text_scores[~text_scores.party.isin(PARTY_COLORS)]
        if not unknown.empty:
            score_ax.scatter(unknown.luna_score, unknown.qwen_score, s=34, alpha=.65,
                             color="#888888", edgecolors="white", linewidths=.5,
                             label=f"Other/unknown (n={len(unknown)})")
        score_ax.plot([0, 100], [0, 100], linestyle="--", color="#7b8498", linewidth=1.2)
        rho = text_scores.luna_score.rank().corr(text_scores.qwen_score.rank())
        rho_label = "undefined" if pd.isna(rho) else f"{rho:.2f}"
        score_ax.set_title(f"Individual ideology scores\nSpearman correlation = {rho_label} (n={len(text_scores)})")
        score_ax.legend(frameon=False, loc="upper left")
    else:
        score_ax.text(.5, .5, "Score files unavailable", ha="center", va="center", color="#6b7280")
        score_ax.set_title("Individual ideology scores")
    score_ax.set_xlim(-3, 103)
    score_ax.set_ylim(-3, 103)
    score_ax.set_xlabel("Luna score (0 = left, 100 = right)")
    score_ax.set_ylabel("Qwen score (0 = left, 100 = right)")
    score_ax.grid(alpha=.16)

    counts = np.zeros((len(DECISIONS), len(DECISIONS)), dtype=int)
    if not aligned.empty:
        row_index = {decision: index for index, decision in enumerate(DECISIONS)}
        col_index = row_index
        for row in aligned.itertuples(index=False):
            counts[row_index[row.luna_decision], col_index[row.qwen_decision]] += 1
    image = matrix_ax.imshow(counts, cmap="Blues", vmin=0, vmax=max(1, int(counts.max())))
    matrix_ax.set_xticks(range(len(DECISIONS)), DECISION_LABELS, rotation=18, ha="right")
    matrix_ax.set_yticks(range(len(DECISIONS)), DECISION_LABELS)
    matrix_ax.set_xlabel("Qwen decision")
    matrix_ax.set_ylabel("Luna decision")
    matrix_ax.set_title("Decisions on the same text pairs")
    row_totals = counts.sum(axis=1)
    for i in range(len(DECISIONS)):
        for j in range(len(DECISIONS)):
            count = counts[i, j]
            row_pct = 100 * count / row_totals[i] if row_totals[i] else 0
            matrix_ax.text(j, i, f"{count}\n{row_pct:.0f}%", ha="center", va="center",
                           color="white" if count > counts.max() * .48 else "#1f2937", fontsize=9)
    fig.colorbar(image, ax=matrix_ax, fraction=.046, pad=.04, label="Shared pair count")
    agreement = 100 * aligned.agree.mean() if len(aligned) else float("nan")
    agreement_label = f"{agreement:.1f}%" if len(aligned) else "n/a"
    fig.suptitle(
        f"Luna vs Qwen  |  shared pairs: {len(aligned):,}  |  agreement: {agreement_label}\n"
        f"Luna pairs: {luna_count:,}  •  Qwen pairs: {qwen_count:,}",
        fontsize=15, fontweight="bold", color="#1f2937", y=1.02,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--luna", type=Path, default=Path("output/comparisons/comparisons.csv"))
    parser.add_argument("--qwen", type=Path, default=Path("output/comparisons_qwen/comparisons.csv"))
    parser.add_argument("--output", type=Path, default=Path("output/comparisons_qwen/luna_qwen_pair_agreement.csv"))
    parser.add_argument("--luna-texts", type=Path, default=Path("output/comparisons/texts.csv"))
    parser.add_argument("--qwen-texts", type=Path, default=Path("output/comparisons_qwen/texts.csv"))
    parser.add_argument("--image", type=Path, default=Path("output/comparisons_qwen/luna_qwen_model_comparison.png"))
    args = parser.parse_args()

    luna = load_pairs(args.luna, "luna")
    qwen = load_pairs(args.qwen, "qwen")
    aligned = luna.merge(qwen, on=["pair_low", "pair_high"], how="inner", validate="one_to_one")
    aligned["agree"] = aligned.luna_decision.eq(aligned.qwen_decision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(args.output, index=False)
    score_data = load_text_scores(args.luna_texts, args.qwen_texts)
    create_figure(aligned, len(luna), len(qwen), score_data, args.image)
    agreement = 100 * aligned.agree.mean() if len(aligned) else float("nan")
    print(f"Luna pairs: {len(luna)}; Qwen pairs: {len(qwen)}; shared pairs: {len(aligned)}")
    print(f"Agreement on shared pairs: {agreement:.2f}% ({int(aligned.agree.sum())}/{len(aligned)})")
    print(f"Pair-level results: {args.output}")
    print(f"Comparison figure: {args.image}")


if __name__ == "__main__":
    main()
