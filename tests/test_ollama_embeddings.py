import tempfile
import unittest
from unittest.mock import patch

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction


class OllamaEmbeddingTests(unittest.TestCase):
    def test_chroma_uses_the_local_ollama_embedding_api(self):
        def fake_embed(client, model, input):
            return {"embeddings": [[float(len(text)), 1.0] for text in input]}

        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=directory)
            embedder = OllamaEmbeddingFunction(
                url="http://localhost:11434",
                model_name="bge-m3",
            )
            collection = client.get_or_create_collection(
                "ollama_embedding_smoke",
                embedding_function=embedder,
                metadata={"hnsw:space": "cosine"},
            )

            with patch("ollama.Client.embed", new=fake_embed):
                collection.upsert(
                    ids=["source"],
                    documents=["A local source passage."],
                    metadatas=[{"kind": "book"}],
                )
                result = collection.query(
                    query_texts=["source passage"],
                    n_results=1,
                    include=["documents"],
                )

        self.assertEqual(result["documents"][0], ["A local source passage."])


if __name__ == "__main__":
    unittest.main()
