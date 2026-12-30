import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import chromadb
from streamlit.testing.v1 import AppTest
from shareea_ai import _transcript_excerpt
from search import combine, terms, passage, semantic


class PublicTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(terms("إِفْـطَار، إِفْطَار"), ["افطار"])
        self.assertEqual(terms("هل يجوز؟"), [])

    def test_no_unrelated_captions(self):
        self.assertEqual(_transcript_excerpt("أحكام الزكاة", "السفر"), "")

    def test_fusion(self):
        a = passage("صلاة المسافر", {}, "a")
        b = passage("السفر", {}, "b")
        c = passage("صَلَاة المسافر", {}, "c")
        hits = combine("صلاة المسافر", [c, a], [b, a])
        self.assertEqual([p["key"] for p in hits], ["a", "b"])
        self.assertTrue(hits[-1]["related"])

    def test_ocr_and_contents_demoted(self):
        from search import reading_text
        good = passage("صلاه المسافر في السفر", {}, "a")
        noisy = passage("صلاه المسافر من جنس \u200eDe\u200f القيم", {}, "b")
        toc = passage("صلاة المسافر " + "تفسير سوره 123 44 " * 5, {}, "c")
        hits = combine("صلاة المسافر", [noisy, toc, good], [])
        self.assertEqual([p["flag"] for p in hits], ["", "ocr", "index"])
        self.assertFalse(hits[0]["related"])
        self.assertEqual(reading_text("صَلَاة \u200e12\u200f المسافر"), "صَلَاة 12 المسافر")
        self.assertEqual(hits[1]["text"], noisy["text"])

    def test_taa_marbuta_in_legacy_index(self):
        from search import build_index, lexical
        from unittest.mock import Mock
        col = Mock()
        col.count.return_value = 1
        col.get.return_value = dict(ids=["a"], documents=["صلاه المسافر"])
        with tempfile.TemporaryDirectory() as d:
            index = Path(d) / "example.fts"
            build_index(col, index)
            self.assertEqual(lexical(index, "صلاة")[0]["text"], "صلاه المسافر")

    def test_streamlit_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src"
            client = chromadb.PersistentClient(path=str(src))
            col = client.create_collection("religious_knowledge", embedding_function=None)
            col.add(ids=["1", "2"], documents=["صَلَاة المسافر <script>", "كتاب الزكاة"],
                    embeddings=[[1., 0.], [0., 1.]], metadatas=[{"source":"Book A","page":12},{"title":"B"}])
            class Model:
                def encode(self, text):
                    return [1., 0.]
            self.assertEqual(semantic(col, Model(), "travel")[0]["key"], "1")
            with zipfile.ZipFile(root / "knowledge_source_example.zip", "w") as z:
                for f in src.rglob("*"):
                    if f.is_file():
                        z.write(f, f.relative_to(src))
            with patch("shareea_ai.DATA_DIR", root), patch.dict(os.environ, {
                "LIBRARY_MODE":"legacy", "KNOWLEDGE_ZIP_FILE_ID":"example", "ENABLE_SEMANTIC":"false",
                "KNOWLEDGE_COLLECTION":"religious_knowledge", "YOUTUBE_API_KEY":"",
                "KNOWLEDGE_SHA256":""}):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
                self.assertFalse(app.exception or app.error)
                app.text_input[0].input("صلاة المسافر")
                app.button[0].click().run()
                self.assertFalse(app.exception)
                shown = " ".join(t.value for t in app.text) + " ".join(t.proto.body for t in app.get("html"))
                for value in ("[S1]", "12", "Book A", "صَلَاة المسافر"):
                    self.assertIn(value, shown)
                self.assertNotIn("الزكاة", shown)
                self.assertIn("&lt;script&gt;", shown)
                self.assertIn('dir="auto"', shown)
                app.text_input[0].input("الكواكب")
                app.button[0].click().run()
                self.assertTrue(app.info)
                self.assertFalse(app.exception)
