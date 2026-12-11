"""Add stable document IDs to metadata in the existing Chroma collection."""

from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError

from src.vectorstore.chroma_store import COLLECTION_NAME, PERSIST_DIRECTORY


def update_document_ids(collection) -> int:
    """Update stored metadata using each record's source filename.

    Only metadata is changed. Existing Chroma IDs, document text, embeddings,
    and collection configuration are left in place.
    """
    records = collection.get(include=["metadatas"])
    updated_metadata = []
    change_needed = False

    # Validate and prepare all metadata before making a database update.
    for metadata in records["metadatas"]:
        if not metadata:
            raise ValueError("A stored chunk has no metadata; no changes were made.")

        source = metadata.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError(
                "A stored chunk is missing its source path; no changes were made."
            )

        document_id = Path(source).stem
        if not document_id:
            raise ValueError(
                f"Could not determine a document ID from source: {source}"
            )

        new_metadata = metadata.copy()
        new_metadata["document_id"] = document_id
        updated_metadata.append(new_metadata)

        if metadata.get("document_id") != document_id:
            change_needed = True

    # Supplying only IDs and metadata updates existing records; it does not append.
    if change_needed and records["ids"]:
        collection.update(
            ids=records["ids"],
            metadatas=updated_metadata,
        )

    return len(records["ids"])


def validate_and_print_collection(collection, expected_count: int) -> bool:
    """Check all records and print their document IDs and source paths."""
    records = collection.get(include=["metadatas"])
    valid_records = True
    document_ids_by_source: dict[str, str] = {}

    for metadata in records["metadatas"]:
        if not metadata:
            print("ERROR: A stored chunk has no metadata.")
            valid_records = False
            continue

        source = metadata.get("source")
        document_id = metadata.get("document_id")

        if not isinstance(source, str) or not source:
            print("ERROR: A stored chunk is missing its source path.")
            valid_records = False
            continue

        if not isinstance(document_id, str) or not document_id:
            print(f"ERROR: Missing document_id for source: {source}")
            valid_records = False
            continue

        expected_document_id = Path(source).stem
        if document_id != expected_document_id:
            print(
                f"ERROR: {source} has document_id {document_id!r}; "
                f"expected {expected_document_id!r}."
            )
            valid_records = False

        if source in document_ids_by_source:
            if document_ids_by_source[source] != document_id:
                print(f"ERROR: Chunks from {source} have inconsistent document IDs.")
                valid_records = False
        else:
            document_ids_by_source[source] = document_id

        print(f"document_id: {document_id}, source: {source}")

    actual_count = collection.count()
    print(f"Total stored chunks: {actual_count}")
    if actual_count != expected_count:
        print(
            f"ERROR: Chunk count changed from {expected_count} to {actual_count}."
        )
        valid_records = False

    return valid_records


def main() -> None:
    """Update and validate metadata in the existing named collection."""
    client = chromadb.PersistentClient(path=str(PERSIST_DIRECTORY))

    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except NotFoundError as error:
        print(f"Existing collection {COLLECTION_NAME!r} was not found: {error}")
        return

    original_count = collection.count()
    original_configuration = collection.configuration
    print(f"Updating existing collection: {COLLECTION_NAME}")
    print(f"Stored chunks before update: {original_count}")

    try:
        updated_count = update_document_ids(collection)
    except ValueError as error:
        print(f"Could not update document IDs: {error}")
        return

    print(f"Stored chunks processed: {updated_count}")
    print("Stored document IDs and source paths:")
    records_are_valid = validate_and_print_collection(collection, original_count)

    if collection.configuration != original_configuration:
        print("ERROR: The collection configuration changed unexpectedly.")
        records_are_valid = False

    if records_are_valid:
        print("Validation passed: metadata is consistent and the chunk count is unchanged.")
    else:
        print("Validation failed. Review the errors above.")


if __name__ == "__main__":
    main()
