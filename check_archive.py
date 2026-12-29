"""Check a trusted Chroma ZIP locally, without uploading or changing the original."""
import argparse
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

from search import build_index, lexical
from shareea_ai import archive_fingerprint, load_public_chroma_collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--collection", default="religious_knowledge")
    parser.add_argument("--query", default="الصلاة")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        print("Uncompressed MiB:", round(sum(f.file_size for f in z.infolist()) / 2**20))
    print('KNOWLEDGE_SHA256 = "' + archive_fingerprint(args.archive) + '"')
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        with patch("shareea_ai.download_drive_archive", return_value=args.archive):
            collection, count, name = load_public_chroma_collection(
                "local", None, data_dir=Path(d), collection_name=args.collection)
        index = Path(d) / "check.fts"
        build_index(collection, index)
        print(name, count, "records. Search index MiB:", round(index.stat().st_size / 2**20))
        print("Sample keyword hits (up to 30):", len(lexical(index, args.query)))
        print("Archive and keyword index opened successfully.")


if __name__ == "__main__":
    main()
