"""A small, fully synthetic question corpus for offline demos.

These questions are invented for demonstration only -- they are NOT drawn from
any transcript, dataset, or third party, and carry no license restriction. They
are written to fall into a few natural topics (margins/costs, capital
allocation, demand outlook, and supply chain) so the clustering step has real
structure to recover, while reading like the kind of questions one might find
in a generic corpus of analyst-style questions.

To run the pipeline on your own corpus instead, pass any list of strings to
:func:`question_clustering.cluster_and_order`. See the README "Data" section.
"""

from __future__ import annotations

__all__ = ["SAMPLE_QUESTIONS", "SAMPLE_TOPICS"]

# (topic label, question). Topics are kept only for reference/inspection; the
# pipeline never sees them -- clustering is fully unsupervised.
_LABELLED: list[tuple[str, str]] = [
    # --- margins and cost structure ---
    ("margins", "How should we think about gross margin trends over the next year?"),
    ("margins", "What is driving the recent compression in operating margins?"),
    ("margins", "Can you walk through the cost inflation you are seeing in inputs?"),
    ("margins", "Where do you expect operating leverage to show up in the model?"),
    ("margins", "How much of the margin pressure is pricing versus cost of goods?"),
    ("margins", "What gets margins back toward prior peak levels?"),
    # --- capital allocation ---
    ("capital", "What are your priorities for capital allocation this year?"),
    ("capital", "How are you thinking about the pace of share buybacks?"),
    ("capital", "Should we expect any change to the dividend policy?"),
    ("capital", "How do you weigh acquisitions against returning cash to holders?"),
    ("capital", "What leverage ratio are you managing the balance sheet toward?"),
    ("capital", "How much free cash flow do you plan to reinvest versus return?"),
    # --- demand and outlook ---
    ("demand", "What are you seeing in end-market demand heading into next quarter?"),
    ("demand", "How durable is the current order backlog?"),
    ("demand", "Are customers pulling forward purchases or holding back?"),
    ("demand", "What does the demand picture look like across your key regions?"),
    ("demand", "How confident are you in the full-year revenue guidance?"),
    ("demand", "Which segments are driving the upside in the demand outlook?"),
    # --- supply chain and operations ---
    ("supply", "How have supply chain constraints affected your ability to ship?"),
    ("supply", "Are component lead times normalizing or still extended?"),
    ("supply", "What steps are you taking to diversify your supplier base?"),
    ("supply", "How are freight and logistics costs trending for you?"),
    ("supply", "Where do inventory levels stand relative to normal?"),
    ("supply", "What is the risk of further disruption to your production lines?"),
]

SAMPLE_QUESTIONS: list[str] = [q for _, q in _LABELLED]
"""Flat list of synthetic questions used by the bundled example."""

SAMPLE_TOPICS: list[str] = [t for t, _ in _LABELLED]
"""Reference topic label for each question (NOT used by the pipeline)."""
