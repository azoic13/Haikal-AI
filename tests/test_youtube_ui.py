import os
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from streamlit.testing.v1 import AppTest

class YouTubeTests(unittest.TestCase):
    def test_channel_search_without_key_or_database(self):
        with patch.dict(os.environ, {"LIBRARY_MODE":"legacy", "YOUTUBE_API_KEY":"", "KNOWLEDGE_ZIP_FILE_ID":""}), patch("shareea_ai.search_online_video_transcripts") as call:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=20).run()
            app.main.radio[0].set_value("YouTube").run()
            query = "صلاة المسافر & السفر"
            app.text_input[0].input(query)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            urls = [urlsplit(x.proto.url) for x in app.get("link_button")]
            self.assertEqual([u.path for u in urls], ["/@mostafaaladwy/search","/@fatawaaladwy/search"])
            for u in urls:
                self.assertEqual(u.netloc, "www.youtube.com")
                self.assertEqual(parse_qs(u.query), {"query":[query]})
            call.assert_not_called()

    def test_caption_window(self):
        from shareea_ai import timed_excerpt
        from types import SimpleNamespace
        captions = [SimpleNamespace(start=i*5, text="مقدمة") for i in range(16)]
        captions.append(SimpleNamespace(start=80, text="صلاة المسافر"))
        text, start = timed_excerpt(captions,"صلاة المسافر")
        self.assertIn("صلاة المسافر", text)
        self.assertEqual(start, 80)
        self.assertEqual(timed_excerpt(captions,"صيام"), ("",0))
