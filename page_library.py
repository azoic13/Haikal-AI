"""Read the page index from an immutable GitHub data commit."""
import gzip
import hashlib
import io
import json
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import requests

DATA_REVISION = "3f701b25ae70702f7ccf8fc31b392688f6635a81"
ROOT = "https://raw.githubusercontent.com/azoic13/Haikal-AI"
SOURCE = Path(__file__).resolve().parent


def read_url(url):
    r = requests.get(url, timeout=(7, 90))
    r.raise_for_status()
    return r.content


def download_index(root, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected immutable repository revision")
    base = f"{ROOT}/{revision}/release/"
    meta = json.loads(read_url(base + "manifest.json"))
    files = meta["files"]
    if len(files) != 62 or len({f["path"] for f in files}) != 62:
        raise ValueError("Unexpected book coverage")
    if meta["count"] != sum(f["pages"]-f["skipped"] for f in files):
        raise ValueError("Page totals do not reconcile")
    for item in files:
        p = Path(item["path"])
        if (p.is_absolute() or ".." in p.parts or p.parts[0] != "knowledge_source"
                or p.suffix.lower() != ".pdf" or not re.fullmatch("[0-9a-f]{64}", item["digest"])):
            raise ValueError("Invalid source record")
    root.mkdir(exist_ok=True, parents=True)
    index = root / (revision + ".fts")
    if not index.exists():
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            tmp = Path(scratch) / "new.fts"
            with tmp.open("wb") as out:
                for i, expected in enumerate(meta["parts"]):
                    data = read_url(base + f"part-{i:03d}.gz")
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError("Index part checksum mismatch")
                    with gzip.GzipFile(fileobj=io.BytesIO(data)) as part:
                        shutil.copyfileobj(part, out, 1024*1024)
            with closing(sqlite3.connect(tmp.as_uri()+"?mode=ro",uri=True)) as db:
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("Corrupt SQLite file")
                if db.execute("SELECT count(*) FROM books").fetchone()[0] != meta["count"]:
                    raise ValueError("Incomplete page index")
                if not db.execute("SELECT 1 FROM books WHERE books MATCH 'المسافر' LIMIT 1").fetchone():
                    raise ValueError("Arabic search check failed")
            tmp.replace(index)
    return files, meta["count"], index


def book_for(item, files):
    if not files:
        return None
    key = str(item.get("key", ""))
    m = re.fullmatch(r"pdf:(\d+):(\d+):(text|low|ocr)",key)
    if not m:
        return None
    i, n = int(m[1]), int(m[2])
    if i >= len(files):
        return None
    meta = files[i]
    if str(n) != str(item.get("page")) or n < 1 or n > meta["pages"] or Path(meta["path"]).stem != item["title"]:
        return None
    return meta


def original_file(root, item):
    from urllib.parse import quote
    from originals import REVISION
    root.mkdir(exist_ok=True, parents=True)
    pdf = root / (item["digest"] + ".pdf")
    if pdf.exists():
        return pdf
    url = "https://media.githubusercontent.com/media/azoic13/Haikal-AI/" + REVISION + "/" + quote(item["path"])
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        tmp = Path(scratch) / "download.pdf"
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=(7,90)) as r, tmp.open("wb") as out:
            r.raise_for_status()
            for chunk in r.iter_content(1024*1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != item["digest"]:
            raise ValueError("Unexpected PDF checksum")
        tmp.replace(pdf)
    return pdf
