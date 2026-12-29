"""Arabic-aware on-disk BM25 and optional semantic search."""
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

FOLD = str.maketrans("أإآٱى", "ااااي", "ـ")
IGNORE = set("من ما هو هي هل في علي عن هذا هذه ان الي او كيف ماذا حكم يجوز the of is in on what are can to and".split())


def words(text):
    clean = unicodedata.normalize("NFKC", text).lower().translate(FOLD)
    return re.findall(r"[^\W_]+", "".join(c for c in clean if not unicodedata.combining(c)))


def terms(text):
    return list(dict.fromkeys(w for w in words(text) if len(w) > 1 and w not in IGNORE))[:24]


def passage(doc, meta, key):
    meta = meta or {}
    title = next((meta[k] for k in ("title", "source", "file_name") if meta.get(k)), "المكتبة")
    return dict(key=key, kind="book", title=str(title).replace("\\", "/").split("/")[-1],
                page=meta.get("page", meta.get("page_number")), text=doc)


def rows(response, nested=False):
    def field(name):
        data = response.get(name)
        return (data[0] if nested else data) if data else []
    metadata = field("metadatas")
    for i, (key, doc) in enumerate(zip(field("ids"), field("documents"))):
        if doc and doc.strip():
            yield passage(doc, metadata[i] if i < len(metadata) else {}, key)


def build_index(collection, path: Path):
    """Build once per immutable archive + collection. Caller serializes initialization."""
    if path.is_file():
        return
    tmp = path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as db:
        db.execute("CREATE VIRTUAL TABLE books USING fts5(body, id UNINDEXED, title UNINDEXED, page UNINDEXED, original UNINDEXED)")
        for offset in range(0, collection.count(), 256):
            batch = collection.get(limit=256, offset=offset, include=["documents", "metadatas"])
            db.executemany("INSERT INTO books VALUES (?,?,?,?,?)", (
                (" ".join(words(p["text"])), p["key"], p["title"], p["page"], p["text"])
                for p in rows(batch)))
        if not db.execute("SELECT 1 FROM books LIMIT 1").fetchone():
            raise ValueError("No stored passages")
        db.commit()
    tmp.replace(path)


def lexical(path, query):
    tokens = terms(query)
    if not tokens:
        return []
    expression = " OR ".join('"' + term + '"' for term in tokens)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return [passage(doc, {"title": title, "page": page}, key)
                for key, title, page, doc in db.execute(
                    "SELECT id,title,page,original FROM books WHERE books MATCH ? ORDER BY rank LIMIT 30",
                    (expression,))]


def combine(query, lexical_hits, vector_hits, limit=8):
    """Reciprocal rank fusion. Keep semantic-only suggestions visibly separate."""
    pool, scores = {}, {}
    for group in (lexical_hits, vector_hits):
        for rank, item in enumerate(group, 1):
            key = item["key"]
            pool[key] = item
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    wanted = set(terms(query))
    seen, results = set(), []
    for key in sorted(pool, key=scores.get, reverse=True):
        p = pool[key]
        normalized = " ".join(words(p["text"]))
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        overlap = len(wanted.intersection(normalized.split()))
        results.append(dict(p, related=overlap < min(2, max(1, len(wanted)))))
    return sorted(results, key=lambda p: p["related"])[:limit]


class MiniLM:
    """Run the original multilingual MiniLM without a PyTorch dependency."""
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.tokenizer = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(hf_hub_download(model, "onnx/model.onnx"),
                                            options, providers=["CPUExecutionProvider"])

    def encode(self, text):
        import numpy as np
        t = self.tokenizer.encode(text)
        inputs = dict(input_ids=t.ids, attention_mask=t.attention_mask, token_type_ids=t.type_ids)
        values = {x.name: np.array([inputs[x.name]], dtype=np.int64) for x in self.session.get_inputs()}
        hidden = self.session.run(None, values)[0]
        vector = hidden[0].mean(axis=0) if hidden.ndim == 3 else hidden[0]
        if vector.shape != (384,):
            raise ValueError("Expected 384 dimensions")
        return vector.tolist()


def semantic(collection, model, query):
    response = collection.query(query_embeddings=[model.encode(query)],
                                n_results=min(30, collection.count()),
                                include=["documents", "metadatas"])
    return list(rows(response, nested=True))
