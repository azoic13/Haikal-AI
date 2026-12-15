import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb

from shareea_ai import (
    BOOK_COLLECTION,
    active_book_fingerprint,
    index_book_pdfs,
    load_public_chroma_collection,
    migrate_chroma_documents,
    retrieve_sources,
    safe_extract_chroma_archive,
)


class DeterministicEmbeddings:
    def __call__(self, input):
        return [[float(len(text)), 1.0] for text in input]

    def embed_query(self, input):
        return self(input)

    @staticmethod
    def name():
        return "deterministic_test"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return DeterministicEmbeddings()

    def is_legacy(self):
        return False

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.deleted_filters = []
        self.query_count = 0

    def count(self):
        return len(self.records)

    def upsert(self, ids, documents, metadatas):
        for item_id, document, metadata in zip(ids, documents, metadatas):
            self.records[item_id] = (document, metadata)

    def delete(self, where):
        self.deleted_filters.append(where)

    def query(self, **kwargs):
        self.query_count += 1
        return {
            "documents": [["book text"]],
            "metadatas": [[{"title": "book.pdf", "page": 1}]],
            "distances": [[0.1]],
        }


class FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def get_or_create_collection(self, **kwargs):
        return self.collection


class PdfIndexTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "book.pdf").write_bytes(b"test pdf")
        self.index_dir = self.root / "index"
        self.collection = FakeCollection()
        self.client = FakeClient(self.collection)
        self.reader = SimpleNamespace(
            pages=[SimpleNamespace(extract_text=lambda: "A searchable source passage.")]
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_indexes_pdf_and_reuses_matching_fingerprint(self):
        with patch("shareea_ai.PdfReader", return_value=self.reader) as pdf_reader:
            collection, indexed, skipped = index_book_pdfs(
                self.client, object(), self.source, self.index_dir
            )
            self.assertEqual((indexed, skipped), (1, 0))
            self.assertEqual(collection.count(), 1)

            collection, indexed, skipped = index_book_pdfs(
                self.client, object(), self.source, self.index_dir
            )

        self.assertEqual((indexed, skipped), (1, 0))
        pdf_reader.assert_called_once()

    def test_pdf_read_failure_does_not_delete_existing_index(self):
        self.collection.records["old"] = ("old source", {"kind": "book"})

        with patch("shareea_ai.PdfReader", side_effect=ValueError("broken PDF")):
            with self.assertRaisesRegex(ValueError, "broken PDF"):
                index_book_pdfs(
                    self.client, object(), self.source, self.index_dir
                )

        self.assertIn("old", self.collection.records)
        self.assertEqual(self.collection.deleted_filters, [])

    def test_chroma_index_can_be_queried_by_active_fingerprint(self):
        chroma_dir = self.root / "chroma"
        client = chromadb.PersistentClient(path=str(chroma_dir))
        embeddings = DeterministicEmbeddings()

        with patch("shareea_ai.PdfReader", return_value=self.reader):
            books, indexed, _ = index_book_pdfs(
                client, embeddings, self.source, chroma_dir
            )

        fingerprint = active_book_fingerprint(chroma_dir, self.source)
        videos = client.get_or_create_collection(
            "shareea_videos",
            embedding_function=embeddings,
            metadata={"hnsw:space": "cosine"},
        )
        results = retrieve_sources(
            "source passage",
            books,
            videos,
            selected_kinds=("book",),
            book_fingerprint=fingerprint,
        )

        self.assertEqual(indexed, 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], "A searchable source passage.")

    def test_book_index_is_inactive_for_a_different_source_folder(self):
        chroma_dir = self.root / "chroma"
        client = chromadb.PersistentClient(path=str(chroma_dir))

        with patch("shareea_ai.PdfReader", return_value=self.reader):
            index_book_pdfs(client, DeterministicEmbeddings(), self.source, chroma_dir)

        other_source = self.root / "other_source"
        other_source.mkdir()
        (other_source / "book.pdf").write_bytes(b"test pdf")

        self.assertIsNone(active_book_fingerprint(chroma_dir, other_source))

    def test_migrates_stored_text_from_chroma_archive(self):
        legacy_dir = self.root / "legacy_db"
        legacy_client = chromadb.PersistentClient(path=str(legacy_dir))
        embeddings = DeterministicEmbeddings()
        legacy_collection = legacy_client.get_or_create_collection(
            "religious_knowledge",
            embedding_function=embeddings,
            metadata={"hnsw:space": "cosine"},
        )
        legacy_collection.upsert(
            ids=["legacy-1"],
            documents=["An indexed passage retained in the Chroma database."],
            metadatas=[{"source": "Fatawa Book", "page": 7}],
        )

        archive_path = self.root / "legacy_db.zip"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in legacy_dir.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(legacy_dir))

        extracted_dir = safe_extract_chroma_archive(
            archive_path, self.root / "extracted_db"
        )
        target_dir = self.root / "target_db"
        target_client = chromadb.PersistentClient(path=str(target_dir))
        target_collection = target_client.get_or_create_collection(
            BOOK_COLLECTION,
            embedding_function=embeddings,
            metadata={"hnsw:space": "cosine"},
        )
        target_collection, migrated_count = migrate_chroma_documents(
            target_client,
            embeddings,
            extracted_dir,
            archive_path,
            target_dir,
        )

        results = retrieve_sources(
            "indexed passage",
            target_collection,
            target_client.get_or_create_collection(
                "shareea_videos_v2",
                embedding_function=embeddings,
                metadata={"hnsw:space": "cosine"},
            ),
            selected_kinds=("book",),
            book_fingerprint=active_book_fingerprint(target_dir, extracted_dir),
        )

        self.assertEqual(migrated_count, 1)
        self.assertEqual(results[0]["title"], "Fatawa Book")
        self.assertEqual(results[0]["page"], 7)

    def test_public_loader_opens_existing_index_without_reembedding(self):
        legacy_dir = self.root / "public_legacy_db"
        legacy_client = chromadb.PersistentClient(path=str(legacy_dir))
        embeddings = DeterministicEmbeddings()
        legacy_collection = legacy_client.get_or_create_collection(
            "religious_knowledge",
            embedding_function=embeddings,
            metadata={"hnsw:space": "cosine"},
        )
        legacy_collection.upsert(
            ids=["legacy-1"],
            documents=["A stored passage with its original vector."],
            metadatas=[{"source": "Hadith Book", "page": 12}],
        )
        archive_path = self.root / "public_legacy_db.zip"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in legacy_dir.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(legacy_dir))

        with patch(
            "shareea_ai.download_drive_archive",
            return_value=archive_path,
        ):
            collection, count, collection_name = load_public_chroma_collection(
                "public-file-id",
                embeddings,
                data_dir=self.root / "public-data",
            )

        results = collection.query(
            query_texts=["stored passage"],
            n_results=1,
            include=["documents", "metadatas"],
        )
        self.assertEqual(count, 1)
        self.assertEqual(collection_name, "religious_knowledge")
        self.assertEqual(
            results["documents"][0][0],
            "A stored passage with its original vector.",
        )


class RetrievalScopeTests(unittest.TestCase):
    def test_books_only_does_not_query_video_collection(self):
        books = FakeCollection()
        videos = FakeCollection()
        books.records["book"] = ("book text", {})
        videos.records["video"] = ("video text", {})

        results = retrieve_sources(
            "question",
            books,
            videos,
            selected_kinds=("book",),
            book_fingerprint="current-corpus",
        )

        self.assertEqual([source["kind"] for source in results], ["book"])
        self.assertEqual(videos.query_count, 0)
