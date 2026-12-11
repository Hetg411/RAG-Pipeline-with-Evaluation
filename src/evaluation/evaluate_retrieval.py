"""Evaluate document retrieval against the project's JSON evaluation dataset."""

import json
from pathlib import Path
from typing import Any

from chromadb.errors import NotFoundError
from langchain_chroma import Chroma

from src.embeddings.embedding_model import create_embedding_model
from src.evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.retrieval.retriever import retrieve_documents
from src.vectorstore.chroma_store import connect_to_chroma

TOP_K = 3
DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "evaluation_dataset.json"
)


def load_evaluation_dataset() -> list[dict[str, Any]]:
    """Read and check the evaluation questions from the JSON file."""
    with DATASET_PATH.open("r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    if not isinstance(dataset, list):
        raise ValueError("The evaluation dataset must contain a JSON list.")

    for record_number, record in enumerate(dataset, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Dataset record {record_number} must be a JSON object.")

        if not isinstance(record.get("question"), str):
            raise ValueError(f"Dataset record {record_number} has no valid question.")

        relevant_document_ids = record.get("relevant_document_ids")
        if not isinstance(relevant_document_ids, list):
            raise ValueError(
                f"Dataset record {record_number} must have a list of relevant_document_ids."
            )

        for document_id in relevant_document_ids:
            if not isinstance(document_id, str):
                raise ValueError(
                    f"Dataset record {record_number} contains a non-string document ID."
                )

    return dataset


def collection_has_document_ids(vector_store: Chroma) -> bool:
    """Check that stored chunk metadata includes document_id values."""
    stored_records = vector_store.get(include=["metadatas"])
    metadata_records = stored_records["metadatas"]
    missing_count = 0

    # Do not infer document IDs from source paths or Chroma's internal IDs.
    for metadata in metadata_records:
        if not metadata or not metadata.get("document_id"):
            missing_count += 1

    if missing_count > 0:
        print(
            "ERROR: Retrieval evaluation requires a 'document_id' metadata field, "
            f"but {missing_count} of {len(metadata_records)} stored chunks are missing it."
        )
        print(
            "The existing collection has source-path metadata, but this runner will not "
            "use filenames or Chroma chunk IDs as document IDs."
        )
        print(
            "Add document_id metadata when storing chunks, then update the existing "
            "collection before running this evaluation."
        )
        return False

    return True


def evaluate_questions(
    dataset: list[dict[str, Any]],
    vector_store: Chroma,
    k: int = TOP_K,
) -> None:
    """Retrieve results, print each question's metrics, and print averages."""
    precision_total = 0.0
    recall_total = 0.0
    reciprocal_rank_total = 0.0
    ndcg_total = 0.0

    for question_number, record in enumerate(dataset, start=1):
        question = record["question"]
        relevant_document_ids = record["relevant_document_ids"]
        results = retrieve_documents(question, vector_store, k=k)

        retrieved_document_ids: list[str] = []
        for document, distance_score in results:
            document_id = document.metadata.get("document_id")

            # Report missing IDs instead of substituting a filename or chunk ID.
            if not isinstance(document_id, str) or not document_id:
                print(
                    f"ERROR: Retrieved result for question {question_number} "
                    "is missing metadata['document_id']; evaluation stopped."
                )
                return

            retrieved_document_ids.append(document_id)

        # Remove repeated document IDs while keeping their first retrieval position.
        unique_retrieved_document_ids: list[str] = []
        for document_id in retrieved_document_ids:
            if document_id not in unique_retrieved_document_ids:
                unique_retrieved_document_ids.append(document_id)

        precision = precision_at_k(
            unique_retrieved_document_ids,
            relevant_document_ids,
            k,
        )
        recall = recall_at_k(
            unique_retrieved_document_ids,
            relevant_document_ids,
            k,
        )
        reciprocal_rank = mean_reciprocal_rank(
            unique_retrieved_document_ids,
            relevant_document_ids,
        )
        ndcg = ndcg_at_k(
            unique_retrieved_document_ids,
            relevant_document_ids,
            k,
        )

        print(f"\nQuestion {question_number}: {question}")
        print(f"Expected relevant document IDs: {relevant_document_ids}")
        print(f"Original retrieved document IDs: {retrieved_document_ids}")
        print(f"Unique retrieved document IDs: {unique_retrieved_document_ids}")
        print(f"Precision@{k}: {precision:.4f}")
        print(f"Recall@{k}: {recall:.4f}")
        print(f"MRR: {reciprocal_rank:.4f}")
        print(f"NDCG@{k}: {ndcg:.4f}")

        # Empty relevant-document lists are included; their metric scores are zero.
        precision_total += precision
        recall_total += recall
        reciprocal_rank_total += reciprocal_rank
        ndcg_total += ndcg

    if len(dataset) == 0:
        print("The evaluation dataset contains no questions.")
        return

    question_count = len(dataset)
    print("\n--- Average scores across all questions ---")
    print(f"Average Precision@{k}: {precision_total / question_count:.4f}")
    print(f"Average Recall@{k}: {recall_total / question_count:.4f}")
    print(f"Average MRR: {reciprocal_rank_total / question_count:.4f}")
    print(f"Average NDCG@{k}: {ndcg_total / question_count:.4f}")


def main() -> None:
    """Load the dataset and existing vector store, then run retrieval metrics."""
    try:
        dataset = load_evaluation_dataset()
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not load evaluation dataset: {error}")
        return

    if len(dataset) == 0:
        print("The evaluation dataset contains no questions.")
        return

    # Reuse the project's embedding model and persistent Chroma connection.
    embedding_model = create_embedding_model()
    try:
        vector_store = connect_to_chroma(
            embedding_model,
            create_collection_if_not_exists=False,
        )
    except NotFoundError as error:
        print(f"The existing Chroma collection could not be opened: {error}")
        return

    if not collection_has_document_ids(vector_store):
        return

    print(f"Running retrieval evaluation with K={TOP_K}.")
    evaluate_questions(dataset, vector_store, k=TOP_K)


if __name__ == "__main__":
    main()
