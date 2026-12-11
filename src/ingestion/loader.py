"""Load plain-text documents from the project's documents directory."""

import logging
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

DEFAULT_DOCUMENTS_DIR = Path(__file__).resolve().parents[2] / "data" / "documents"


def load_documents(directory: str | Path = DEFAULT_DOCUMENTS_DIR) -> list[Document]:
    """Load each .txt file in a directory into a LangChain Document.

    TextLoader handles one file at a time, so this function collects the
    Documents from each file and skips files that cannot be read.
    """
    documents_dir = Path(directory)

    # Fail clearly for a missing directory or a path that is not a directory.
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")
    if not documents_dir.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {documents_dir}")

    documents: list[Document] = []

    # Sorting makes the output order consistent between runs.
    for file_path in sorted(documents_dir.glob("*.txt")):
        try:
            file_documents = TextLoader(file_path, encoding="utf-8").load()

            # Use the original filename without its extension as a stable ID.
            for document in file_documents:
                document.metadata["document_id"] = file_path.stem
                documents.append(document)
        except (OSError, UnicodeError, RuntimeError) as error:
            # Report the problem and continue so one bad file won't block others.
            logger.warning("Could not load %s: %s", file_path, error)

    return documents
