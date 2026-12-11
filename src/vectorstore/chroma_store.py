"""Connect to a persistent Chroma collection and store document chunks."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

COLLECTION_NAME = "northstar_documents"
PERSIST_DIRECTORY = Path(__file__).resolve().parents[2] / "chroma_db"


def connect_to_chroma(
    embedding_model: HuggingFaceEmbeddings,
    create_collection_if_not_exists: bool = True,
) -> Chroma:
    """Create or connect to the persistent Northstar document collection.

    Args:
        embedding_model: The existing Hugging Face model used to embed text.
        create_collection_if_not_exists: Set to False when the collection must
            already exist, such as when opening it for retrieval.
    """
    # Chroma reuses this collection and local directory on later runs.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(PERSIST_DIRECTORY),
        create_collection_if_not_exists=create_collection_if_not_exists,
    )
    return vector_store


def add_chunks_to_chroma(
    chunks: list[Document],
    vector_store: Chroma,
) -> int:
    """Store chunk text, metadata, and embeddings; return the number stored."""
    if not chunks:
        return 0

    # Chroma asks the attached embedding model to create and store each vector.
    chunk_ids = vector_store.add_documents(chunks)
    return len(chunk_ids)
