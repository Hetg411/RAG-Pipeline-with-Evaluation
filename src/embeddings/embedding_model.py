"""Create text embeddings with a Hugging Face sentence-transformer model."""

from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def create_embedding_model() -> HuggingFaceEmbeddings:
    """Load and return the configured Hugging Face embedding model."""
    # The model may download the first time this function runs.
    embedding_model = HuggingFaceEmbeddings(model=MODEL_NAME)
    return embedding_model


def generate_embeddings(
    texts: list[str],
    embedding_model: HuggingFaceEmbeddings,
) -> list[list[float]]:
    """Generate one numeric vector for each text in a list.

    Args:
        texts: Text content from document chunks.
        embedding_model: A loaded HuggingFaceEmbeddings model to reuse.
    """
    embeddings = embedding_model.embed_documents(texts)
    return embeddings


def generate_single_embedding(
    text: str,
    embedding_model: HuggingFaceEmbeddings,
) -> list[float]:
    """Generate one numeric vector for a single text."""
    embedding = embedding_model.embed_query(text)
    return embedding
