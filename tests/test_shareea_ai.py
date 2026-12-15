import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import requests

from shareea_ai import (
    CHANNELS,
    _drive_file_id,
    _youtube_api_get,
    _youtube_channel_id,
    cached_drive_source_dir,
    cached_drive_source_kind,
    download_drive_archive,
    safe_extract_pdf_archive,
    save_drive_source_dir,
    search_online_video_transcripts,
    split_text,
)


class SplitTextTests(unittest.TestCase):
    def test_splits_long_text_with_overlap(self):
        text = "word " * 600

        chunks = split_text(text, chunk_size=100, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertIn(chunks[0][-15:], chunks[1])

    def test_rejects_invalid_chunk_sizes(self):
        with self.assertRaises(ValueError):
            split_text("text", chunk_size=10, overlap=10)


class DriveArchiveTests(unittest.TestCase):
    def test_download_uses_explicit_drive_id_without_fuzzy_option(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)

            def fake_download(id, output, quiet):
                with zipfile.ZipFile(output, "w") as archive:
                    archive.writestr("source.pdf", b"pdf")
                return output

            with patch("shareea_ai.gdown.download", side_effect=fake_download) as download:
                archive_path = download_drive_archive(
                    "https://drive.google.com/file/d/example_id/view",
                    data_dir,
                )
                self.assertTrue(zipfile.is_zipfile(archive_path))
                download.assert_called_once_with(
                    id="example_id",
                    output=str(data_dir / "knowledge_source_example_id.zip"),
                    quiet=False,
                )

    def test_imported_drive_source_path_is_reused(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory) / "app-data"
            source_dir = data_dir / "sources" / "version"
            source_dir.mkdir(parents=True)

            save_drive_source_dir(source_dir, data_dir, source_kind="chroma")

            self.assertEqual(cached_drive_source_dir(data_dir), source_dir.resolve())
            self.assertEqual(cached_drive_source_kind(data_dir), "chroma")

    def test_extracts_only_pdf_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "sources.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("books/book.pdf", b"pdf")
                archive.writestr("notes.txt", b"not indexed")

            destination, count = safe_extract_pdf_archive(
                archive_path, root / "extracted"
            )

            self.assertEqual(count, 1)
            self.assertEqual((destination / "books" / "book.pdf").read_bytes(), b"pdf")
            self.assertFalse((destination / "notes.txt").exists())

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../outside.pdf", b"pdf")

            with self.assertRaises(ValueError):
                safe_extract_pdf_archive(archive_path, root / "extracted")

    def test_accepts_drive_file_url_forms(self):
        self.assertEqual(
            _drive_file_id("https://drive.google.com/file/d/example_id/view"),
            "example_id",
        )
        self.assertEqual(
            _drive_file_id("https://drive.google.com/open?id=example_id"),
            "example_id",
        )


class SourceScopeTests(unittest.TestCase):
    def test_only_configured_channels_are_used(self):
        self.assertEqual(
            [channel["url"] for channel in CHANNELS],
            [
                "https://www.youtube.com/@mostafaaladwy",
                "https://www.youtube.com/@fatawaaladwy",
            ],
        )

    def test_video_search_is_constrained_to_configured_channel_ids(self):
        _youtube_channel_id.cache_clear()
        allowed_channel_ids = {
            "@mostafaaladwy": "channel-mostafa",
            "@fatawaaladwy": "channel-fatawa",
        }
        search_channel_ids = []

        def fake_api_get(path, params):
            if path == "channels":
                return {"items": [{"id": allowed_channel_ids[params["forHandle"]]}]}
            search_channel_ids.append(params["channelId"])
            self.assertEqual(params["maxResults"], 1)
            self.assertEqual(params["type"], "video")
            if params["channelId"] == "channel-mostafa":
                video_id, title = "abcdefghijk", "Mostafa video"
            else:
                video_id, title = "lmnopqrstuv", "Fatawa video"
            return {
                "items": [
                    {
                        "id": {"videoId": video_id},
                        "snippet": {
                            "title": title,
                            "channelId": params["channelId"],
                        },
                    },
                    {
                        "id": {"videoId": "zyxwvutsrqp"},
                        "snippet": {
                            "title": "Incorrect channel result",
                            "channelId": "unrelated-channel",
                        },
                    }
                ]
            }

        with patch("shareea_ai._youtube_api_get", side_effect=fake_api_get):
            with patch(
                "shareea_ai._transcript_text",
                return_value="The answer concerns prayer and worship.",
            ) as transcript:
                results, errors = search_online_video_transcripts(
                    "prayer",
                    api_key="test-key",
                    max_per_channel=1,
                )

        self.assertEqual(
            search_channel_ids,
            ["channel-mostafa", "channel-fatawa"],
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(errors, [])
        self.assertEqual(transcript.call_count, 2)
        _youtube_channel_id.cache_clear()

    def test_online_video_lookup_requires_api_key(self):
        results, errors = search_online_video_transcripts(
            "prayer",
            api_key="",
        )

        self.assertEqual(results, [])
        self.assertIn("YOUTUBE_API_KEY", errors[0])

    def test_api_transport_errors_do_not_include_query_credentials(self):
        with patch(
            "shareea_ai.requests.get",
            side_effect=requests.Timeout("key=secret-value"),
        ):
            with self.assertRaises(RuntimeError) as error:
                _youtube_api_get("search", {"key": "secret-value"})

        self.assertNotIn("secret-value", str(error.exception))


if __name__ == "__main__":
    unittest.main()
