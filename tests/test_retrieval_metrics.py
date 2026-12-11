"""Basic examples for the retrieval metric functions."""

import math
import unittest

from src.evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_sample_metrics(self) -> None:
        relevant_documents = ["A", "B", "C"]
        retrieved_documents = ["A", "D", "B"]
        k = 3

        self.assertAlmostEqual(
            precision_at_k(retrieved_documents, relevant_documents, k),
            2 / 3,
        )
        self.assertAlmostEqual(
            recall_at_k(retrieved_documents, relevant_documents, k),
            2 / 3,
        )
        self.assertEqual(
            mean_reciprocal_rank(retrieved_documents, relevant_documents),
            1.0,
        )

        # Retrieved relevance is [1, 0, 1], so DCG is 1 + 0 + 1/log2(4).
        dcg = 1.0 + 1.0 / math.log2(4)
        ideal_dcg = (
            1.0
            + 1.0 / math.log2(3)
            + 1.0 / math.log2(4)
        )
        expected_ndcg = dcg / ideal_dcg
        self.assertAlmostEqual(
            ndcg_at_k(retrieved_documents, relevant_documents, k),
            expected_ndcg,
        )

    def test_empty_relevant_documents_and_zero_k(self) -> None:
        retrieved_documents = ["A", "D"]
        no_relevant_documents: list[str] = []

        self.assertEqual(
            precision_at_k(retrieved_documents, no_relevant_documents, 3),
            0.0,
        )
        self.assertEqual(
            precision_at_k(retrieved_documents, ["A"], 0),
            0.0,
        )
        self.assertEqual(
            recall_at_k(retrieved_documents, no_relevant_documents, 3),
            0.0,
        )
        self.assertEqual(
            mean_reciprocal_rank(retrieved_documents, no_relevant_documents),
            0.0,
        )
        self.assertEqual(
            ndcg_at_k(retrieved_documents, no_relevant_documents, 3),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
