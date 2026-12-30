from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip
import json
import hashlib
import sqlite3
import unittest

from page_library import book_for, download_index
from search import lexical


class Pages(unittest.TestCase):
    def test_download_and_reuse(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            db = sqlite3.connect(root/"input.fts")
            db.execute("CREATE VIRTUAL TABLE books USING fts5(body,id UNINDEXED,title UNINDEXED,page UNINDEXED,original UNINDEXED)")
            records = []
            for i in range(62):
                db.execute("INSERT INTO books VALUES (?,?,?,?,?)",("صلاه المسافر",f"pdf:{i}:1:ocr",str(i),1,"صلاه المسافر"))
                records.append(dict(path=f"knowledge_source/{i}.pdf", pages=1, skipped=0,digest="1"*64))
            db.commit()
            db.close()
            blob = gzip.compress((root/"input.fts").read_bytes())
            manifest = json.dumps(dict(files=records,count=62,parts=[hashlib.sha256(blob).hexdigest()])).encode()
            with patch("page_library.read_url",side_effect=[manifest,b"corrupt",manifest,blob,manifest]):
                with self.assertRaises(ValueError):
                    download_index(root,"a"*40)
                files,count,target = download_index(root,"a"*40)
                self.assertEqual(count,62)
                self.assertEqual(download_index(root,"a"*40)[2],target)
            row = lexical(target,"صلاة المسافر")[0]
            self.assertEqual(book_for(row,files)["path"],"knowledge_source/"+row["title"]+".pdf")
            row["page"]=50
            self.assertIsNone(book_for(row,files))

    def test_streamlit_page_preview(self):
        from streamlit.testing.v1 import AppTest
        from PIL import Image
        import os
        with TemporaryDirectory() as d:
            path = Path(d) / "page.fts"
            db = sqlite3.connect(path)
            db.execute("CREATE VIRTUAL TABLE books USING fts5(body,id UNINDEXED,title UNINDEXED,page UNINDEXED,original UNINDEXED)")
            db.execute("INSERT INTO books VALUES(?,?,?,?,?)",("صلاة المسافر","pdf:0:103:low","Example",103,"صلاة المسافر"))
            db.commit()
            db.close()
            files = [{"pages":400,"path":"knowledge_source/Example.pdf","lang":"ara"}]
            with patch.dict(os.environ, {"LIBRARY_MODE":"pages"}), patch("page_library.DATA_REVISION","f"*40), \
                    patch("page_library.download_index",return_value=(files,1,path)), \
                    patch("page_library.original_file",return_value="test.pdf"), \
                    patch("originals.page_image", return_value=Image.new("RGB",(40,40))) as preview:
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=20).run()
                app.text_input[0].input("صلاة المسافر")
                app.button[0].click().run()
                self.assertEqual(len(app.expander),1)
                self.assertIn("103",app.toggle[0].label)
                self.assertTrue(app.toggle[0].value)
                self.assertFalse(app.exception)
                preview.assert_called_with("test.pdf",103)
