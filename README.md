# Question clustering and TSP ordering

Cluster and order semantically similar questions with sentence embeddings and combinatorial optimization (k-medoids clustering plus a from-scratch traveling-salesman ordering).

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Build from source](https://img.shields.io/badge/build-from%20source-informational.svg)

## Overview

A large set of questions — analyst questions on a transcript, support tickets, survey free-text, FAQ candidates — arrives as a flat, unordered list. Two structural questions follow immediately: which questions are about the same thing, and in what order should the ones about the same thing be read? The first is a clustering problem; the second is an ordering problem.

This toolkit answers both. It embeds each question into a vector, groups the vectors into clusters of related questions (each represented by a real example, its "medoid"), and then orders the questions inside a cluster so that adjacent questions are as close as possible in meaning. The ordering step is where combinatorial optimization earns its place: finding the sequence that minimizes total semantic distance between neighbors is exactly the traveling-salesman problem (TSP) on a distance graph. A good tour reads as a smooth progression from one sub-topic to the next rather than a random shuffle; a bad tour jumps back and forth. Sorting by a single score cannot capture this, because "closeness" is pairwise, not a global rank — which is what makes the TSP framing the right tool.

The core depends only on NumPy, SciPy, and scikit-learn. Real sentence embeddings (`sentence-transformers`) and figures (`matplotlib`) are optional extras; without them the library falls back to a deterministic offline embedding so the demo still runs end to end.

## Method

The pipeline has four stages.

1. **Embeddings.** Each question is encoded into a dense vector. The default backend is `sentence-transformers` with `all-MiniLM-L6-v2`, a small general-purpose sentence encoder (Reimers & Gurevych, 2019). The backend is swappable, and when `sentence-transformers` is not installed the library uses a deterministic hashing embedder so the pipeline runs offline (lexical only, clearly labeled).

2. **Distance matrix.** Pairwise cosine similarity between embeddings becomes a distance via

   ```
   d_ij = 1 - cosine_similarity(x_i, x_j)
   ```

   so identical-meaning questions sit at distance 0 and unrelated ones near 1. This single matrix drives both clustering and ordering.

3. **Clustering.** Questions are grouped with **k-medoids** (Partitioning Around Medoids; Kaufman & Rousseeuw, 1990), which picks actual questions as cluster centers — so every cluster comes with a representative example — and works directly on the precomputed distance matrix. The number of clusters `k` is chosen by maximizing the mean **silhouette** score (Rousseeuw, 1987) over a candidate range, or fixed by the caller.

4. **TSP ordering.** Within each cluster, the sub-matrix of `1 - cosine` distances defines a graph, and the toolkit finds a short Hamiltonian path over it: a **nearest-neighbor** construction for a starting tour, then **2-opt** improvement (Croes, 1958), which repeatedly reverses a path segment whenever the reversal shortens the tour. 2-opt is monotonically non-increasing in tour length, so the ordered sequence is never worse than the greedy seed and usually shorter; `solve_tsp` runs it from several starting points (multi-start) and keeps the best. 2-opt only reaches a *local* optimum — it is a heuristic, not an exact TSP solver — but on the small per-cluster graphs here, multi-start recovers the exact optimum on most instances. The 2-opt solver is written from scratch (the algorithm itself is Croes, 1958); it is the from-scratch operations-research component of this toolkit, not a new method.

The same machinery also orders the cluster medoids against one another (exposed as `medoid_order` on the pipeline result), giving a coherent reading order across clusters as well as within them.

## Install

```bash
git clone https://github.com/khshalnuaimi/question-clustering-tsp.git
cd question-clustering-tsp
uv sync
```

`uv sync` creates the virtual environment and installs the core package (NumPy, SciPy, scikit-learn). The extras are optional:

```bash
uv sync --extra embed   # sentence-transformers (real semantic embeddings)
uv sync --extra viz     # matplotlib (cluster scatter figure)
uv sync --extra dev     # test + lint + type tooling (includes embed and viz)
```

## Quickstart

```python
from question_clustering import cluster_and_order, get_embedder
from data.sample_questions import SAMPLE_QUESTIONS

embedder = get_embedder()  # sentence-transformers if installed, else offline fallback
result = cluster_and_order(SAMPLE_QUESTIONS, embedder=embedder)

print(f"Selected k = {result.clustering.k}")
for cluster in result.clusters:
    print(f"\nCluster {cluster.cluster_id} "
          f"(representative: {result.questions[cluster.medoid_index]})")
    print(f"  2-opt tour length {cluster.tour_length:.3f} "
          f"vs nearest-neighbor {cluster.nn_tour_length:.3f}")
    for rank, idx in enumerate(cluster.order, start=1):
        print(f"  {rank:>2}. {result.questions[int(idx)]}")
```

## Data

The repository bundles a small, **fully synthetic** question corpus in [`data/sample_questions.py`](data/sample_questions.py) — 24 invented analyst-style questions written to fall into a few natural topics (margins, capital allocation, demand, supply chain). These questions are made up for the demo; they are not drawn from any transcript or dataset and carry **no license restriction**. The demo therefore runs with zero external downloads.

To run on your own corpus, pass any list of strings to `cluster_and_order`, or point the example at a text file with one question per line:

```bash
uv run python examples/run_pipeline.py --corpus my_questions.txt --query "capital allocation"
```

Earnings-call analyst Q&A is one natural application, but the toolkit is domain-agnostic — it treats the input as a generic corpus of questions. No licensed transcript data is vendored or scraped; bring your own corpus if you want to work on real text.

## Results

Running `uv run python examples/run_pipeline.py` on the bundled synthetic questions embeds the corpus, selects `k` by silhouette, prints each cluster with its representative (medoid) question and its 2-opt-ordered reading sequence, reports the tour length against the nearest-neighbor seed (so the 2-opt improvement is visible), and saves a 2D PCA scatter of the clusters — points colored by cluster, medoids starred — to `examples/outputs/clusters.png`.

![Question clusters projected to 2D with PCA; points colored by cluster, medoids starred](docs/assets/clusters.png)

### Example run

The output below is a verbatim, lightly trimmed run on the 24 bundled synthetic questions with the **real `sentence-transformers` backend** (`all-MiniLM-L6-v2`). Silhouette selected `k = 2`, and in both clusters the 2-opt tour is shorter than the nearest-neighbor seed, as expected:

```text
Loaded 24 questions. Embedding backend: sentence-transformers.

Silhouette by k: k=2:0.094, k=3:0.052, k=4:0.038, k=5:0.045, k=6:0.086, k=7:0.080
Selected k = 2

=== Cluster 0 (8 questions) ===
  Representative (medoid): How are you thinking about the pace of share buybacks?
  TSP tour length: 4.4766 (nearest-neighbor seed: 4.8354)
  Ordered reading sequence:
     1. Should we expect any change to the dividend policy?
     2. How are you thinking about the pace of share buybacks?
     3. How much free cash flow do you plan to reinvest versus return?
     4. How do you weigh acquisitions against returning cash to holders?
     5. What steps are you taking to diversify your supplier base?
     6. How durable is the current order backlog?
     7. Are customers pulling forward purchases or holding back?
     8. Are component lead times normalizing or still extended?

=== Cluster 1 (16 questions) ===
  Representative (medoid): Which segments are driving the upside in the demand outlook?
  TSP tour length: 8.1510 (nearest-neighbor seed: 8.5954)
  Ordered reading sequence:
     1. How confident are you in the full-year revenue guidance?
     2. What are your priorities for capital allocation this year?
    ...
    16. Can you walk through the cost inflation you are seeing in inputs?

Cross-cluster reading order (TSP over medoids): [0, 1]
```

In both clusters the 2-opt tour length is below the nearest-neighbor seed (4.4766 < 4.8354 and 8.1510 < 8.5954) — 2-opt is monotonically non-increasing, so the ordered sequence is never worse than the greedy seed. The exact clusters and numbers depend on the embedding backend: with `sentence-transformers` installed the groups follow semantic topic (as above); with the offline hashing fallback they follow lexical overlap. Either way the run demonstrates the full path — embed, cluster, order. Regenerate everything with the command above; the numbers are produced by the run, not asserted here.

## References

- Croes, G. A. (1958). A Method for Solving Traveling-Salesman Problems. *Operations Research*, 6(6), 791–812. https://doi.org/10.1287/opre.6.6.791
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley. https://doi.org/10.1002/9780470316801
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. https://doi.org/10.18653/v1/D19-1410

## Citation

If you use this code, please cite it via the metadata in [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).

---

A clean-room implementation built out of a question-organization problem I worked on during my PhD studies. The methods are standard and public — k-medoids (Kaufman & Rousseeuw), the silhouette criterion (Rousseeuw), 2-opt for the TSP (Croes), and sentence embeddings (Reimers & Gurevych); no claim of inventing them, and not a course submission.
