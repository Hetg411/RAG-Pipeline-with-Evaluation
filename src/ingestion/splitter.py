"""Split loaded documents into smaller text chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split documents into chunks while keeping their metadata.

    Args:
        documents: LangChain Documents returned by the document loader.
        chunk_size: Target maximum size of each text chunk, in characters.
        chunk_overlap: Number of characters shared by neighboring chunks.
    """
    # RecursiveCharacterTextSplitter tries natural text boundaries first.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # split_documents returns new Documents and carries over each source's metadata.
    chunks = text_splitter.split_documents(documents)
    return chunks
