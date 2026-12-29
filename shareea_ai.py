from __future__ import annotations

import hashlib
from search import terms, words
import json
import re
import shutil
import stat
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

import chromadb
import gdown
import requests
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi


BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "knowledge_source"
DATA_DIR = Path.home() / ".shareea_ai"
INDEX_DIR = DATA_DIR / "chroma"
BOOK_COLLECTION = "shareea_books_v2"
VIDEO_COLLECTION = "shareea_videos_v2"

CHANNELS = (
    {
        "name": "Mostafa El Adawy",
        "handle": "@mostafaaladwy",
        "url": "https://www.youtube.com/@mostafaaladwy",
    },
    {
        "name": "Fatawa Al Adawy",
        "handle": "@fatawaaladwy",
        "url": "https://www.youtube.com/@fatawaaladwy",
    },
)

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
PDF_BATCH_SIZE = 32
MAX_ARCHIVE_UNPACKED_BYTES = 3 * 1024**3
YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")

    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _pdf_files(source_dir: Path) -> list[Path]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"PDF source directory does not exist: {source_dir}")
    files = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not files:
        raise FileNotFoundError(f"No PDF files found under: {source_dir}")
    return files


def _fingerprint(files: Iterable[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(
            f"{path.relative_to(root)}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8")
        )
    return digest.hexdigest()


def _state_path(index_dir: Path, collection_name: str) -> Path:
    return index_dir / f"{collection_name}.json"


def _save_index_state(
    index_dir: Path,
    collection_name: str,
    fingerprint: str,
    source_dir: Path,
    source_kind: str = "pdf",
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    state_path = _state_path(index_dir, collection_name)
    temporary_path = state_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "source_dir": str(source_dir),
                "source_kind": source_kind,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(state_path)


def _get_or_create_collection(
    client: chromadb.ClientAPI,
    embedding_function: OllamaEmbeddingFunction,
    name: str,
) -> chromadb.Collection:
    collection = client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def index_book_pdfs(
    client: chromadb.ClientAPI,
    embedding_function: OllamaEmbeddingFunction,
    source_dir: Path,
    index_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> tuple[chromadb.Collection, int, int]:
    source_dir = source_dir.resolve()
    files = _pdf_files(source_dir)
    fingerprint = _fingerprint(files, source_dir)
    collection = _get_or_create_collection(
        client, embedding_function, BOOK_COLLECTION
    )
    state_path = _state_path(index_dir, BOOK_COLLECTION)
    state_fingerprint = None
    state_source_dir = None
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state_fingerprint = state.get("fingerprint")
        state_source_dir = state.get("source_dir")
    if (
        state_fingerprint == fingerprint
        and state_source_dir == str(source_dir)
        and collection.count() > 0
    ):
        return collection, collection.count(), 0

    batch_ids: list[str] = []
    batch_documents: list[str] = []
    batch_metadatas: list[dict] = []
    indexed_chunks = 0
    skipped_pages = 0

    def flush_batch() -> None:
        nonlocal indexed_chunks
        if not batch_ids:
            return
        collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
        )
        indexed_chunks += len(batch_ids)
        batch_ids.clear()
        batch_documents.clear()
        batch_metadatas.clear()

    for file_number, pdf_path in enumerate(files, start=1):
        if progress:
            progress(f"Reading PDF {file_number}/{len(files)}: {pdf_path.name}")
        reader = PdfReader(str(pdf_path), strict=False)
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            chunks = split_text(page_text)
            if not chunks:
                skipped_pages += 1
                continue
            relative_path = pdf_path.relative_to(source_dir).as_posix()
            for chunk_number, chunk in enumerate(chunks):
                chunk_id = hashlib.sha256(
                    f"{fingerprint}\0{relative_path}\0{page_number}\0{chunk_number}".encode(
                        "utf-8"
                    )
                ).hexdigest()
                batch_ids.append(chunk_id)
                batch_documents.append(chunk)
                batch_metadatas.append(
                    {
                        "kind": "book",
                        "title": relative_path,
                        "page": page_number,
                        "fingerprint": fingerprint,
                    }
                )
                if len(batch_ids) >= PDF_BATCH_SIZE:
                    flush_batch()
    flush_batch()

    if indexed_chunks == 0:
        raise ValueError("No searchable text was extracted from the PDF collection.")
    collection.delete(where={"fingerprint": {"$ne": fingerprint}})
    _save_index_state(index_dir, BOOK_COLLECTION, fingerprint, source_dir)
    return collection, indexed_chunks, skipped_pages


def active_book_fingerprint(
    index_dir: Path = INDEX_DIR,
    source_dir: Path | None = None,
) -> str | None:
    state_path = _state_path(index_dir, BOOK_COLLECTION)
    if not state_path.exists():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    fingerprint = state.get("fingerprint")
    if not isinstance(fingerprint, str):
        return None
    if source_dir is not None:
        source_dir = source_dir.resolve()
        if not source_dir.is_dir():
            return None
        if state.get("source_dir") != str(source_dir):
            return None
        if state.get("source_kind", "pdf") == "pdf":
            files = sorted(
                path
                for path in source_dir.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            )
            if not files or _fingerprint(files, source_dir) != fingerprint:
                return None
    return fingerprint


def _transcript_text(video_id: str) -> str:
    transcript = YouTubeTranscriptApi().fetch(video_id, languages=["ar", "en"])
    return " ".join(
        str(snippet.text).strip()
        for snippet in transcript
        if getattr(snippet, "text", "").strip()
    )


def timed_excerpt(snippets, query):
    """Pick an overlapping caption window and link to its actual start time."""
    wanted = set(terms(query))
    best, start, score = "", 0, 0
    parts = [(int(max(0, x.start)), x.text.strip()) for x in snippets if x.text.strip()]
    for i in range(0, len(parts), 6):
        text = " ".join(t for _, t in parts[i:i+12])[:1200]
        hits = len(wanted.intersection(words(text)))
        if hits > score:
            best, score = text, hits
            start = next((t for t, line in parts[i:i+12] if wanted.intersection(words(line))), parts[i][0])
    return best, start


def _normalized_terms(text: str) -> set[str]:
    return set(terms(text))


def _transcript_excerpt(text: str, query: str, max_chars: int = 1400) -> str:
    chunks = split_text(text, chunk_size=max_chars, overlap=160)
    if not chunks:
        return ""
    terms = _normalized_terms(query)
    ranked = sorted(
        enumerate(chunks),
        key=lambda item: (
            len(terms & _normalized_terms(item[1])),
            -item[0],
        ),
        reverse=True,
    )
    best_chunk = ranked[0][1]
    return best_chunk[:max_chars] if terms & _normalized_terms(best_chunk) else ""


def _youtube_api_get(path: str, params: dict) -> dict:
    try:
        response = requests.get(
            f"{YOUTUBE_API_BASE}/{path}",
            params=params,
            timeout=(5, 20),
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"YouTube Data API request failed ({type(exc).__name__})."
        ) from None
    if not response.ok:
        try:
            detail = response.json().get("error", {}).get("message", "")
        except ValueError:
            detail = ""
        api_key = params.get("key")
        if api_key and detail:
            detail = detail.replace(str(api_key), "[redacted]")
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"YouTube Data API returned HTTP {response.status_code}{suffix}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("YouTube Data API returned an invalid response.")
    return payload


@lru_cache(maxsize=8)
def _youtube_channel_id(api_key: str, handle: str) -> str:
    payload = _youtube_api_get(
        "channels",
        {
            "part": "id",
            "forHandle": handle,
            "key": api_key,
        },
    )
    items = payload.get("items") or []
    if not items or not items[0].get("id"):
        raise ValueError(f"YouTube could not find the configured channel {handle}.")
    return str(items[0]["id"])


def search_online_video_transcripts(
    query: str,
    api_key: str,
    max_per_channel: int = 10,
    timestamped: bool = False,
) -> tuple[list[dict], list[str]]:
    if not query.strip():
        return [], []
    if not api_key.strip():
        return [], ["Add a YouTube Data API key as YOUTUBE_API_KEY to enable video search."]
    if max_per_channel < 1:
        raise ValueError("max_per_channel must be positive.")

    results: list[dict] = []
    errors: list[str] = []
    for channel in CHANNELS:
        try:
            channel_id = _youtube_channel_id(api_key, channel["handle"])
            search = _youtube_api_get(
                "search",
                {
                    "part": "snippet",
                    "type": "video",
                    "channelId": channel_id,
                    "q": query,
                    "order": "relevance",
                    "maxResults": max_per_channel,
                    "key": api_key,
                },
            )
        except Exception as exc:
            errors.append(f"{channel['name']} YouTube search failed: {exc}")
            continue
        for item in search.get("items") or []:
            video_id = str(item.get("id", {}).get("videoId") or "")
            snippet = item.get("snippet") or {}
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id)
                or snippet.get("channelId") != channel_id
            ):
                continue
            try:
                start = 0
                if timestamped:
                    snippets = YouTubeTranscriptApi().fetch(video_id, languages=["ar","en"])
                    excerpt, start = timed_excerpt(snippets, query)
                else:
                    excerpt = _transcript_excerpt(_transcript_text(video_id), query)
            except Exception as exc:
                if len(errors) < 10:
                    errors.append(
                        f"Captions unavailable for {snippet.get('title', video_id)}: {exc}"
                    )
                continue
            if not excerpt:
                continue
            results.append(
                {
                    "kind": "video",
                    "title": str(snippet.get("title") or "Untitled video"),
                    "text": excerpt,
                    "distance": 1.0,
                    "url": f"https://www.youtube.com/watch?v={video_id}" + (f"&t={start}s" if start else ""),
                    "start": start,
                    "channel": channel["name"],
                    "page": None,
                }
            )
    return results, errors


def retrieve_sources(
    query: str,
    books_collection: chromadb.Collection,
    videos_collection: chromadb.Collection,
    selected_kinds: tuple[str, ...] = ("book", "video"),
    per_kind: int = 4,
    book_fingerprint: str | None = None,
) -> list[dict]:
    results = []
    collections = {
        "book": books_collection,
        "video": videos_collection,
    }
    for kind in selected_kinds:
        if kind == "book" and not book_fingerprint:
            continue
        collection = collections[kind]
        count = collection.count()
        if count == 0:
            continue
        query_options = {}
        if kind == "book":
            query_options["where"] = {"fingerprint": book_fingerprint}
        response = collection.query(
            query_texts=[query],
            n_results=min(per_kind, count),
            include=["documents", "metadatas", "distances"],
            **query_options,
        )
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]
        for document, metadata, distance in zip(documents, metadatas, distances):
            results.append(
                {
                    "kind": kind,
                    "title": metadata["title"],
                    "text": document,
                    "distance": float(distance),
                    "page": metadata.get("page"),
                    "url": metadata.get("url"),
                }
            )
    return sorted(results, key=lambda source: source["distance"])


def _drive_file_id(url: str) -> str:
    match = re.search(r"/file/d/([A-Za-z0-9_-]+)", url)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([A-Za-z0-9_-]+)", url)
    if match:
        return match.group(1)
    raise ValueError("Enter a Google Drive file URL that points to a ZIP archive.")


def download_drive_archive(url: str, data_dir: Path) -> Path:
    value = url.strip()
    file_id = (
        value
        if re.fullmatch(r"[A-Za-z0-9_-]+", value)
        else _drive_file_id(value)
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / f"knowledge_source_{file_id}.zip"
    if archive_path.is_file() and zipfile.is_zipfile(archive_path):
        return archive_path
    archive_path.unlink(missing_ok=True)
    result = gdown.download(
        id=file_id,
        output=str(archive_path),
        quiet=False,
    )
    if result is None or not archive_path.is_file() or archive_path.stat().st_size == 0:
        raise RuntimeError("Google Drive did not provide a downloadable ZIP file.")
    if not zipfile.is_zipfile(archive_path):
        raise ValueError("The downloaded Google Drive file is not a valid ZIP archive.")
    return archive_path


def archive_fingerprint(archive_path: Path) -> str:
    digest = hashlib.sha256()
    with archive_path.open("rb") as archive:
        for block in iter(lambda: archive.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_drive_source_dir(
    source_dir: Path,
    data_dir: Path = DATA_DIR,
    source_kind: str = "pdf",
) -> None:
    source_dir = source_dir.resolve()
    data_root = data_dir.resolve()
    if data_root not in source_dir.parents:
        raise ValueError("The imported PDF directory must be inside the app data folder.")
    data_dir.mkdir(parents=True, exist_ok=True)
    state_path = data_dir / "drive_source.json"
    temporary_path = state_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(
            {"source_dir": str(source_dir), "source_kind": source_kind},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(state_path)


def cached_drive_source_dir(data_dir: Path = DATA_DIR) -> Path | None:
    state_path = data_dir / "drive_source.json"
    if not state_path.exists():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    source_dir = state.get("source_dir")
    if not isinstance(source_dir, str):
        return None
    source_path = Path(source_dir).resolve()
    if data_dir.resolve() not in source_path.parents or not source_path.is_dir():
        return None
    return source_path


def cached_drive_source_kind(data_dir: Path = DATA_DIR) -> str | None:
    state_path = data_dir / "drive_source.json"
    if not state_path.exists():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    source_kind = state.get("source_kind")
    return source_kind if source_kind in {"pdf", "chroma"} else "pdf"


def safe_extract_pdf_archive(archive_path: Path, destination: Path) -> tuple[Path, int]:
    destination.mkdir(parents=True, exist_ok=True)
    total_size = 0
    extracted_count = 0

    with zipfile.ZipFile(archive_path) as archive:
        pdf_members = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.lower().endswith(".pdf")
        ]
        if not pdf_members:
            raise ValueError("No PDF files were found inside the ZIP archive.")

        for member in pdf_members:
            relative_path = PurePosixPath(member.filename)
            if (
                relative_path.is_absolute()
                or ".." in relative_path.parts
                or "\\" in member.filename
                or ":" in member.filename
            ):
                raise ValueError("The ZIP archive contains an unsafe file path.")
            if member.file_size < 0:
                raise ValueError("The ZIP archive contains an invalid file size.")
            total_size += member.file_size
            if total_size > MAX_ARCHIVE_UNPACKED_BYTES:
                raise ValueError("The ZIP archive expands beyond the 3 GiB safety limit.")

        for member in pdf_members:
            relative_path = Path(*PurePosixPath(member.filename).parts)
            output_path = (destination / relative_path).resolve()
            if destination.resolve() not in output_path.parents:
                raise ValueError("The ZIP archive contains an unsafe file path.")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, output_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            extracted_count += 1

    return destination, extracted_count


def safe_extract_chroma_archive(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    total_size = 0

    with zipfile.ZipFile(archive_path) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        if not members:
            raise ValueError("The ZIP archive is empty.")

        for member in members:
            relative_path = PurePosixPath(member.filename)
            mode = member.external_attr >> 16
            if (
                relative_path.is_absolute()
                or ".." in relative_path.parts
                or "\\" in member.filename
                or ":" in member.filename
                or stat.S_ISLNK(mode)
            ):
                raise ValueError("The ZIP archive contains an unsafe file path.")
            if member.file_size < 0:
                raise ValueError("The ZIP archive contains an invalid file size.")
            total_size += member.file_size
            if total_size > MAX_ARCHIVE_UNPACKED_BYTES:
                raise ValueError("The ZIP archive expands beyond the 3 GiB safety limit.")

        for member in members:
            relative_path = Path(*PurePosixPath(member.filename).parts)
            output_path = (destination / relative_path).resolve()
            if destination.resolve() not in output_path.parents:
                raise ValueError("The ZIP archive contains an unsafe file path.")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, output_path.open("wb") as target:
                shutil.copyfileobj(source, target)

    if not list(destination.rglob("chroma.sqlite3")):
        raise ValueError(
            "No Chroma database file (chroma.sqlite3) was found in the ZIP. "
            "This archive may need to be exported again, or the original PDFs may be required."
        )
    return destination


def load_public_chroma_collection(
    file_id: str,
    embedding_function: object,
    data_dir: Path = DATA_DIR,
    collection_name: str | None = None,
) -> tuple[chromadb.Collection, int, str]:
    archive_path = download_drive_archive(file_id, data_dir)
    archive_key = archive_fingerprint(archive_path)
    extracted_dir = data_dir / "public_chroma_sources" / archive_key
    if not extracted_dir.exists():
        staging = extracted_dir.with_name(archive_key + ".partial")
        if staging.exists():
            shutil.rmtree(staging)
        safe_extract_chroma_archive(archive_path, staging)
        staging.rename(extracted_dir)

    database_files = list(extracted_dir.rglob("chroma.sqlite3"))
    if len(database_files) != 1:
        raise ValueError("Expected exactly one Chroma database in the Drive archive.")

    legacy_client = chromadb.PersistentClient(path=str(database_files[0].parent))
    available = legacy_client.list_collections()
    available_names = [
        item if isinstance(item, str) else item.name
        for item in available
    ]
    if not available_names:
        raise ValueError("The Drive archive contains no Chroma collections.")

    if collection_name:
        if collection_name not in available_names:
            raise ValueError(
                f"Collection '{collection_name}' was not found in the Drive archive. "
                f"Available collections: {', '.join(available_names)}"
            )
        selected_name = collection_name
    elif "religious_knowledge" in available_names:
        selected_name = "religious_knowledge"
    else:
        counts = {
            name: legacy_client.get_collection(
                name,
                embedding_function=None,
            ).count()
            for name in available_names
        }
        selected_name = max(counts, key=counts.get)

    collection = legacy_client.get_collection(
        selected_name,
        embedding_function=embedding_function,
    )
    sample = collection.get(limit=1, include=["documents"])
    documents = sample.get("documents") or []
    if not any(isinstance(document, str) and document.strip() for document in documents):
        raise ValueError(
            "The selected Chroma collection does not contain stored document text. "
            "A text-bearing Chroma ZIP or the original PDFs are required."
        )
    return collection, collection.count(), selected_name


def migrate_chroma_documents(
    client: chromadb.ClientAPI,
    embedding_function: OllamaEmbeddingFunction,
    legacy_database_dir: Path,
    archive_path: Path,
    index_dir: Path,
    progress: Callable[[str], None] | None = None,
) -> tuple[chromadb.Collection, int]:
    database_files = list(legacy_database_dir.rglob("chroma.sqlite3"))
    if len(database_files) != 1:
        raise ValueError("Expected exactly one Chroma database in the imported archive.")
    legacy_client = chromadb.PersistentClient(path=str(database_files[0].parent))
    legacy_collections = legacy_client.list_collections()
    collection_names = [
        collection if isinstance(collection, str) else collection.name
        for collection in legacy_collections
    ]
    if not collection_names:
        raise ValueError("The Chroma archive contains no collections.")

    fingerprint = archive_fingerprint(archive_path)
    target_collection = _get_or_create_collection(
        client, embedding_function, BOOK_COLLECTION
    )
    batch_ids: list[str] = []
    batch_documents: list[str] = []
    batch_metadatas: list[dict] = []
    migrated_count = 0

    def flush_batch() -> None:
        nonlocal migrated_count
        if not batch_ids:
            return
        target_collection.upsert(
            ids=batch_ids,
            documents=batch_documents,
            metadatas=batch_metadatas,
        )
        migrated_count += len(batch_ids)
        batch_ids.clear()
        batch_documents.clear()
        batch_metadatas.clear()

    for collection_name in collection_names:
        source_collection = legacy_client.get_collection(
            collection_name,
            embedding_function=None,
        )
        total_documents = source_collection.count()
        for offset in range(0, total_documents, PDF_BATCH_SIZE):
            if progress:
                progress(
                    f"Migrating {collection_name}: "
                    f"{min(offset + PDF_BATCH_SIZE, total_documents)}/{total_documents}"
                )
            records = source_collection.get(
                limit=PDF_BATCH_SIZE,
                offset=offset,
                include=["documents", "metadatas"],
            )
            for record_id, document, metadata in zip(
                records["ids"],
                records.get("documents") or [],
                records.get("metadatas") or [],
            ):
                if not document or not isinstance(document, str):
                    continue
                metadata = metadata or {}
                title = (
                    metadata.get("source")
                    or metadata.get("title")
                    or metadata.get("file_name")
                    or collection_name
                )
                page_value = metadata.get("page", metadata.get("page_number", 0))
                try:
                    page = int(page_value)
                except (TypeError, ValueError):
                    page = 0
                batch_ids.append(
                    hashlib.sha256(
                        f"{fingerprint}\0{collection_name}\0{record_id}".encode("utf-8")
                    ).hexdigest()
                )
                batch_documents.append(document)
                batch_metadatas.append(
                    {
                        "kind": "book",
                        "title": str(title),
                        "page": page,
                        "fingerprint": fingerprint,
                    }
                )
                if len(batch_ids) >= PDF_BATCH_SIZE:
                    flush_batch()

    flush_batch()
    if migrated_count == 0:
        raise ValueError(
            "The Chroma archive contains no stored document text. "
            "The original PDFs are required to rebuild the index."
        )

    target_collection.delete(where={"fingerprint": {"$ne": fingerprint}})
    _save_index_state(
        index_dir,
        BOOK_COLLECTION,
        fingerprint,
        legacy_database_dir.resolve(),
        source_kind="chroma",
    )
    return target_collection, migrated_count
