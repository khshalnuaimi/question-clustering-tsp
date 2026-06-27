"""Run the full clustering + TSP-ordering pipeline on a question corpus.

By default it uses the bundled synthetic questions so the demo works offline.
Point ``--corpus`` at a text file (one question per line) to run on your own
data. If ``sentence-transformers`` is installed it is used automatically;
otherwise the deterministic hashing embedder keeps the demo fully offline.

Examples
--------
    # Bundled synthetic questions, auto-selected k, save the cluster scatter.
    uv run python examples/run_pipeline.py

    # Your own corpus, fixed number of clusters, rank against a topic.
    uv run python examples/run_pipeline.py --corpus questions.txt --k 5 \
        --query "capital allocation"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the repo-root `data` package importable when run from a checkout.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from question_clustering import (  # noqa: E402
    cluster_and_order,
    get_embedder,
    rank_by_relevance,
    sentence_transformers_available,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_corpus(path: Path | None) -> list[str]:
    """Load questions from a file (one per line) or the bundled sample."""
    if path is None:
        from data.sample_questions import SAMPLE_QUESTIONS

        return list(SAMPLE_QUESTIONS)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln]


def save_scatter(result, out_path: Path) -> bool:
    """Save a 2-D PCA scatter of the clusters. Returns False if matplotlib absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    from sklearn.decomposition import PCA

    coords = PCA(n_components=2, random_state=0).fit_transform(result.embeddings)
    labels = result.clustering.labels

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=70, alpha=0.85
    )
    # Mark the medoids.
    medoids = result.clustering.medoids
    ax.scatter(
        coords[medoids, 0],
        coords[medoids, 1],
        marker="*",
        s=320,
        c="black",
        label="medoid",
        zorder=3,
    )
    ax.set_title("Question clusters (PCA projection)")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(loc="best")
    legend1 = ax.legend(*scatter.legend_elements(), title="cluster", loc="upper right")
    ax.add_artist(legend1)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Text file of questions, one per line. Defaults to the bundled sample.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Fixed number of clusters. Omit to select k by silhouette.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional topic; print the most relevant questions to it.",
    )
    parser.add_argument(
        "--scatter",
        type=Path,
        default=OUTPUT_DIR / "clusters.png",
        help="Where to save the 2-D cluster scatter.",
    )
    args = parser.parse_args()

    questions = load_corpus(args.corpus)
    backend = (
        "sentence-transformers" if sentence_transformers_available() else "hashing"
    )
    print(f"Loaded {len(questions)} questions. Embedding backend: {backend}.")
    if backend == "hashing":
        print(
            "  (sentence-transformers not installed -- using the deterministic "
            "offline fallback. Install with: uv sync --extra embed)"
        )

    embedder = get_embedder()
    result = cluster_and_order(questions, embedder=embedder, k=args.k)

    if result.silhouette_scores:
        ranked = ", ".join(
            f"k={k}:{s:.3f}" for k, s in sorted(result.silhouette_scores.items())
        )
        print(f"\nSilhouette by k: {ranked}")
    print(f"Selected k = {result.clustering.k}\n")

    for cluster in result.clusters:
        medoid_q = result.questions[cluster.medoid_index]
        print(f"=== Cluster {cluster.cluster_id} "
              f"({cluster.member_indices.size} questions) ===")
        print(f"  Representative (medoid): {medoid_q}")
        print(
            f"  TSP tour length: {cluster.tour_length:.4f} "
            f"(nearest-neighbor seed: {cluster.nn_tour_length:.4f})"
        )
        print("  Ordered reading sequence:")
        for rank, idx in enumerate(cluster.order, start=1):
            print(f"    {rank:>2}. {result.questions[int(idx)]}")
        print()

    print("Cross-cluster reading order (TSP over medoids): "
          f"{result.medoid_order.tolist()}\n")

    if args.query is not None:
        print(f"=== Relevance to query: {args.query!r} ===")
        ranking = rank_by_relevance(args.query, questions, embedder, top_k=5)
        for idx, score in ranking:
            print(f"  {score:+.3f}  {questions[idx]}")
        print()

    if save_scatter(result, args.scatter):
        print(f"Saved cluster scatter to {args.scatter}")
    else:
        print("matplotlib not installed -- skipped the scatter "
              "(install with: uv sync --extra viz)")


if __name__ == "__main__":
    main()
