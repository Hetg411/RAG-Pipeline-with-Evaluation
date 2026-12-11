"""Simple retrieval metrics for ranked document IDs."""

import math


def precision_at_k(
    retrieved_documents: list[str],
    relevant_documents: list[str],
    k: int,
) -> float:
    """Return the fraction of the top-k retrieved documents that are relevant."""
    if k <= 0:
        return 0.0

    relevant_retrieved_count = 0

    # Only inspect the first k results in the ranked retrieval list.
    for document_id in retrieved_documents[:k]:
        if document_id in relevant_documents:
            relevant_retrieved_count += 1

    # k is the denominator, even if fewer than k results were returned.
    return relevant_retrieved_count / k


def recall_at_k(
    retrieved_documents: list[str],
    relevant_documents: list[str],
    k: int,
) -> float:
    """Return the fraction of all relevant documents found in the top k."""
    if len(relevant_documents) == 0:
        return 0.0

    relevant_retrieved_count = 0

    # Count relevant IDs among the first k results.
    for document_id in retrieved_documents[:k]:
        if document_id in relevant_documents:
            relevant_retrieved_count += 1

    return relevant_retrieved_count / len(relevant_documents)


def mean_reciprocal_rank(
    retrieved_documents: list[str],
    relevant_documents: list[str],
) -> float:
    """Return the reciprocal rank of the first relevant result for one query.

    To calculate dataset-level MRR, average this value across all queries.
    """
    for rank, document_id in enumerate(retrieved_documents, start=1):
        if document_id in relevant_documents:
            return 1.0 / rank

    # No relevant document was retrieved.
    return 0.0


def ndcg_at_k(
    retrieved_documents: list[str],
    relevant_documents: list[str],
    k: int,
) -> float:
    """Return NDCG@K using binary relevance and 1-based ranking positions."""
    if k <= 0 or len(relevant_documents) == 0:
        return 0.0

    discounted_cumulative_gain = 0.0

    # Add each relevant result's value, discounted by its position.
    for rank, document_id in enumerate(retrieved_documents[:k], start=1):
        if document_id in relevant_documents:
            discounted_cumulative_gain += 1.0 / math.log2(rank + 1)

    ideal_dcg = 0.0
    ideal_relevant_count = min(len(relevant_documents), k)

    # Ideal ranking puts relevant documents first, up to the cutoff k.
    for rank in range(1, ideal_relevant_count + 1):
        ideal_dcg += 1.0 / math.log2(rank + 1)

    if ideal_dcg == 0.0:
        return 0.0

    return discounted_cumulative_gain / ideal_dcg
