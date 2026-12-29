"""Locate a likely scanned page using overlapping Arabic word pairs.

Only page signatures, never OCR-generated quotations, are used for matching.
"""
import base64
import hashlib
import re
import threading
import zlib
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from search import words, match_key

ROOT = Path(__file__).resolve().parent
REVISION = "aac10ae90d29029cd1eb5b377d9301de24b576b1"
BOOK = "ar_24_Fatawa_Ibn_Taymiyyah"
DIGEST = "758beb71eef4560b10b4dfef6e4bc29bf071efaaab9349f7d4c4bbd8c3d413ba"
LOCK = threading.Lock()


@lru_cache(maxsize=1)
def catalog():
    entries = {}
    for file in (ROOT / "knowledge_source").rglob("*"):
        if file.suffix.lower() != ".pdf":
            continue
        rel = file.relative_to(ROOT).as_posix()
        entries[file.stem.casefold()] = rel
        if "Tafsir Ibn Kathir" in rel and "Arabic" in rel:
            entries["تفسير ابن كثير"] = rel
    return entries


def lookup(title):
    key = re.sub(r"\.pdf$", "", title.strip(), flags=re.I).casefold()
    if re.fullmatch(r"تفسير ابن كثير\s+[0-9٠-٩]+", key):
        # Only a collection-level link. The indexed edition may differ.
        key = "تفسير ابن كثير"
    return catalog().get(key)


def github_link(rel):
    return f"https://github.com/azoic13/Haikal-AI/blob/{REVISION}/" + quote(rel)


def signature(text):
    tokens = [match_key(w) for w in words(text) if re.fullmatch("[ء-ي]+", w)]
    return {zlib.crc32((a+" "+b).encode()) & 0xffffff
            for a, b in zip(tokens, tokens[1:]) if len(a+b) >= 5}


def encode_page(text):
    return base64.b64encode(b"".join(n.to_bytes(3, "big") for n in sorted(signature(text)))).decode()


@lru_cache(maxsize=1)
def pages():
    result = []
    for line in (ROOT / "vol24.pairs").read_text(encoding="ascii").splitlines():
        data = base64.b64decode(line, validate=True)
        result.append({int.from_bytes(data[i:i+3], "big") for i in range(0, len(data), 3)})
    return result


def suggest(text):
    target = signature(text)
    if len(target) < 8:
        return None
    scores = sorted(((len(target & pairs), i) for i, pairs in enumerate(pages(), 1)), reverse=True)
    (hits, page), (runner, other) = scores[:2]
    if hits < max(6, len(target)*0.08) or (hits < 1.5*runner and abs(page-other)>1):
        return None
    return page


@lru_cache(maxsize=1)
def fetch_volume():
    import requests
    rel = lookup(BOOK)
    url = f"https://media.githubusercontent.com/media/azoic13/Haikal-AI/{REVISION}/" + quote(rel)
    response = requests.get(url, timeout=(5, 20))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != DIGEST:
        raise ValueError("Volume checksum mismatch")
    return response.content


def page_image(pdf_bytes, page):
    import pypdfium2 as pdfium
    # PDFium cannot be called concurrently across Streamlit sessions.
    with LOCK, pdfium.PdfDocument(pdf_bytes) as pdf:
        if not 1 <= page <= len(pdf):
            raise ValueError("Page out of range")
        sheet = pdf[page-1]
        try:
            bitmap = sheet.render(scale=2.7)
            try:
                return bitmap.to_pil().copy()
            finally:
                bitmap.close()
        finally:
            sheet.close()
