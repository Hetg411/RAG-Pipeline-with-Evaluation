"""Tests for stable document IDs on loaded documents and split chunks."""

import tempfile
import unittest
from pathlib import Path

from src.ingestion.loader import load_documents
from src.ingestion.splitter import split_documents


class IngestionMetadataTests(unittest.TestCase):
    def test_loader_adds_document_id_and_splitter_preserves_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            documents_directory = Path(temporary_directory)
            source_file = documents_directory / "sample_policy.txt"
            source_file.write_text("A short policy document.", encoding="utf-8")

            documents = load_documents(documents_directory)
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].metadata["document_id"], "sample_policy")
            self.assertEqual(
                Path(documents[0].metadata["source"]).name,
                "sample_policy.txt",
            )

            chunks = split_documents(documents, chunk_size=10, chunk_overlap=2)
            self.assertGreater(len(chunks), 1)
            for chunk in chunks:
                self.assertEqual(chunk.metadata["document_id"], "sample_policy")
                self.assertEqual(
                    Path(chunk.metadata["source"]).name,
                    "sample_policy.txt",
                )


if __name__ == "__main__":
    unittest.main()
