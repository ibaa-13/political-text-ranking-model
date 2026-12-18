"""Rebuild pairwise graph artifacts for Luna, Qwen, or both from saved CSVs.

By default, rebuilds output/comparisons and output/comparisons_qwen.
On Euler, select its Qwen folder with:
    python 99_reconstruct_graph.py --directory ~/comparisons_qwen
"""
import argparse
import pickle
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


PARTY_COLORS = {"D": "#3977c3", "R": "#d6534f"}


def rebuild(directory):
    directory = directory.expanduser()
    text_path = directory / "texts.csv"
    comparison_path = directory / "comparisons.csv"
    if not text_path.exists() or not comparison_path.exists():
        print(f"Skipping {directory}: texts.csv or comparisons.csv is missing.")
        return False

    texts = pd.read_csv(text_path)
    comparisons = pd.read_csv(comparison_path)
    if not {"text_id", "party", "ideology_score"}.issubset(texts.columns):
        raise ValueError(f"{text_path} must contain text_id, party, and ideology_score")
    required = {"text_A_id", "text_B_id", "decision"}
    if not required.issubset(comparisons.columns):
        raise ValueError(f"{comparison_path} must contain {sorted(required)}")

    graph = nx.DiGraph()
    texts = texts.copy()
    texts["text_id"] = pd.to_numeric(texts["text_id"], errors="raise").astype(int)
    if texts["text_id"].duplicated().any():
        raise ValueError(f"{text_path} contains duplicate text_id values")
    known_ids = set(texts.text_id)
    graph.add_nodes_from(known_ids)
    seen_pairs = set()
    for row in comparisons.itertuples(index=False):
        a, b = int(row.text_A_id), int(row.text_B_id)
        decision = str(row.decision).strip().upper()
        if a not in known_ids or b not in known_ids:
            raise ValueError(f"Comparison references a text_id missing from {text_path}: {a}/{b}")
        pair = tuple(sorted((a, b)))
        if pair in seen_pairs:
            raise ValueError(f"Repeated unordered pair in {comparison_path}: {pair}")
        seen_pairs.add(pair)
        if decision == "A":
            loser, winner = b, a
        elif decision == "B":
            loser, winner = a, b
        elif decision in {"TIE", "UNCLEAR"}:
            continue
        else:
            raise ValueError(f"Unexpected decision {decision!r} for pair {a}/{b}")
        graph.add_edge(loser, winner, decision=decision)

    output = directory
    with (output / "comparison_graph.pkl").open("wb") as handle:
        pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
    nx.write_graphml(graph, output / "comparison_graph.graphml")
    draw_graph(graph, texts, output)
    print(
        f"{directory}: rebuilt from {len(comparisons)} comparisons; "
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} decisive edges."
    )
    return True


def draw_graph(graph, texts, output):
    model_label = "Qwen" if "qwen" in str(output).lower() else "Luna"
    party_by_id = texts.set_index("text_id")["party"].astype(str).str.upper().to_dict()
    score_by_id = pd.to_numeric(
        texts.set_index("text_id")["ideology_score"], errors="coerce"
    ).to_dict()
    rng = random.Random(42)
    selected = []
    for party in ("D", "R"):
        ids = sorted(int(text_id) for text_id, value in party_by_id.items() if value == party)
        selected.extend(rng.sample(ids, min(10, len(ids))))
    if not selected:
        selected = sorted(int(text_id) for text_id in graph.nodes)[:20]

    sample = graph.subgraph(selected).copy()
    scores = {
        node: (float(score_by_id[node]) if pd.notna(score_by_id.get(node)) else 50.0)
        for node in sample.nodes
    }
    colors = [PARTY_COLORS.get(party_by_id.get(node, ""), "#888888") for node in sample.nodes]
    levels = [5 + 5 * i for i in range(19)]
    placement_order = list(sample.nodes)
    rng.shuffle(placement_order)
    positions = {}
    for node in placement_order:
        x = scores[node]
        candidates = levels.copy()
        rng.shuffle(candidates)
        y = candidates[0] if not positions else max(
            candidates,
            key=lambda candidate: min(
                ((x - px) ** 2 + (candidate - py) ** 2) ** 0.5
                for px, py in positions.values()
            ),
        )
        positions[node] = (x, y)

    fig, ax = plt.subplots(figsize=(13, 10))
    nx.draw_networkx_edges(sample, positions, alpha=.48, width=1.1, edge_color="#454545",
                           arrows=True, arrowstyle="-|>", arrowsize=19, ax=ax)
    nx.draw_networkx_nodes(sample, positions, node_color=colors, node_size=1500,
                           edgecolors="white", linewidths=1.5, ax=ax)
    labels = {node: f"ID {node}\nScore {scores[node]:.0f}" for node in sample.nodes}
    nx.draw_networkx_labels(sample, positions, labels=labels, font_size=8,
                            font_color="white", font_weight="bold", ax=ax)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-3, 103)
    ax.set_xlabel(f"Initial {model_label} ideology score (0 = left, 100 = right)")
    ax.set_yticks([])
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    ax.set_title(f"{model_label} comparison subgraph: {sample.number_of_edges()} decisive comparisons")
    fig.tight_layout()
    fig.savefig(output / "comparison_graph.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, action="append", default=None,
        help="results directory; repeat to rebuild more than one (default: Luna and Qwen folders)",
    )
    args = parser.parse_args()
    directories = args.directory or [Path("output/comparisons"), Path("output/comparisons_qwen")]
    rebuilt = sum(bool(rebuild(directory)) for directory in directories)
    if not rebuilt:
        raise SystemExit("No graph rebuilt; provide a directory containing texts.csv and comparisons.csv.")


if __name__ == "__main__":
    main()
