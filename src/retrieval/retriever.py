"""Retrieve relevant document chunks from the persistent Chroma collection."""

from langchain_chroma import Chroma
from langchain_core.documents import Document


def retrieve_documents(
    question: str,
    vector_store: Chroma,
    k: int = 3,
) -> list[tuple[Document, float]]:
    """Return the top-k documents and their Chroma distance scores.

    The vector store uses its attached embedding model to embed the question.
    A lower distance score means the result is closer to the question.

    Args:
        question: The user's search question.
        vector_store: An open Chroma collection with the embedding model attached.
        k: The maximum number of matching chunks to return.
    """
    results = vector_store.similarity_search_with_score(question, k=k)
    return results
