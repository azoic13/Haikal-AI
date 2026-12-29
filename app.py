"""Public, read-only library. No remote generative model is required."""
import hashlib
import logging
import os
import time
from collections import deque
from threading import Lock

import streamlit as st

from search import MiniLM, build_index, combine, lexical, semantic, terms
from shareea_ai import (DATA_DIR, archive_fingerprint, download_drive_archive,
                        load_public_chroma_collection, search_online_video_transcripts)


def config(key, default=""):
    if os.getenv(key):
        return os.environ[key].strip()
    try:
        return str(st.secrets.get(key, default)).strip()
    except FileNotFoundError:
        return default


def report(stage, exc):
    logging.warning("Shareea %s: %s", stage, type(exc).__name__)


@st.cache_resource(show_spinner=False)
def library(file_id, name, expected):
    archive = download_drive_archive(file_id, DATA_DIR)
    digest = archive_fingerprint(archive)
    if expected and expected.lower() != digest:
        raise ValueError("Archive hash mismatch")
    collection, count, _ = load_public_chroma_collection(file_id, None, data_dir=DATA_DIR, collection_name=name)
    index = DATA_DIR / (hashlib.sha256((digest + name).encode()).hexdigest() + ".v1.fts")
    build_index(collection, index)
    try:
        import resource
        logging.info("Shareea index ready. %s passages, peak RSS %s KiB (Linux)",
                     count, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except ImportError:
        pass
    return collection, count, index


@st.cache_resource(show_spinner=False)
def encoder():
    try:
        return MiniLM()
    except Exception as exc:
        report("encoder", exc)
        return None


@st.cache_resource
def shared():
    return Lock(), deque()


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def videos(query):
    lock, history = shared()
    with lock:
        now = time.monotonic()
        while history and now - history[0] >= 86400:
            history.popleft()
        if len(history) >= 45:
            raise RuntimeError("Video search budget reached")
        history.append(now)
    hits, errors = search_online_video_transcripts(query, config("YOUTUBE_API_KEY"), max_per_channel=3)
    return hits[:4], bool(errors)


def main():
    st.set_page_config(page_title="شريعة | Sharee’a", page_icon="📖", layout="centered")
    ar = st.sidebar.radio("اللغة / Language", ["العربية", "English"], horizontal=True) == "العربية"
    def tr(a, b):
        return a if ar else b
    st.markdown("""<style>
    .block-container{max-width:840px;padding-top:3.4rem}
    [data-testid="stMain"] p{line-height:1.9;unicode-bidi:plaintext}
    [data-testid="stTextInput"] input{unicode-bidi:plaintext;text-align:start}
    h1 {color:#228878}
    </style>""", unsafe_allow_html=True)
    st.title(tr("شريعة  ·  مكتبة البحث", "Sharee’a  ·  Library search"))
    st.caption(tr("نصوص من المصادر الأصلية للبحث والمراجعة. لا تُعدّ فتوى شخصية.",
                  "Search original excerpts for research. These results are not personal rulings."))
    file_id = config("KNOWLEDGE_ZIP_FILE_ID")
    if not file_id:
        st.info(tr("أضف معرّف ملف المكتبة إلى إعدادات التطبيق.", "Set KNOWLEDGE_ZIP_FILE_ID in Secrets."))
        st.stop()
    try:
        with st.spinner(tr("جارٍ تجهيز المكتبة…", "Preparing the library…")):
            collection, count, index = library(file_id, config("KNOWLEDGE_COLLECTION", "religious_knowledge"),
                                                config("KNOWLEDGE_SHA256"))
    except Exception as exc:
        report("library", exc)
        st.error(tr("تعذر فتح المكتبة. تحقّق من ملف الفهرس وإعداداته.",
                    "Library unavailable. Check the archive, collection name and app logs."))
        st.stop()
    st.sidebar.metric(tr("عدد المقاطع", "Indexed passages"), f"{count:,}")
    hybrid = config("ENABLE_SEMANTIC", "false").lower() == "true"
    st.sidebar.caption(tr("بحث هجين", "Hybrid search") if hybrid else tr("بحث بالكلمات", "Keyword search"))
    with st.form("search"):
        query = st.text_input(tr("ما الذي تبحث عنه؟", "What are you looking for?"),
                              max_chars=300, placeholder=tr("مثال: صلاة المسافر", "Example: prayer while travelling"))
        video = False
        if config("YOUTUBE_API_KEY"):
            video = st.checkbox(tr("البحث أيضًا في قناتي الشيخ مصطفى العدوي", "Also search both Al-Adawi channels"))
            st.caption(tr("عند التفعيل يُرسل البحث إلى YouTube. تجنب البيانات الشخصية.",
                          "When enabled, your query goes to YouTube. Avoid personal details."))
        go = st.form_submit_button(tr("بحث", "Search"), type="primary")
    if go:
        query = query.strip()
        st.session_state.pop("last", None)
        if not terms(query):
            st.info(tr("أضف كلمات أكثر تحديدًا.", "Please enter more specific keywords."))
            st.stop()
        with st.spinner(tr("جارٍ البحث…", "Searching…")):
            vector, warnings = [], []
            if hybrid:
                try:
                    vector = semantic(collection, encoder(), query)
                except Exception as exc:
                    report("semantic", exc)
                    warnings.append("semantic")
            books = combine(query, lexical(index, query), vector)
            clips = []
            if video:
                try:
                    clips, partial = videos(query)
                    if partial:
                        warnings.append("video")
                except Exception as exc:
                    report("video", exc)
                    warnings.append("video")
            st.session_state.last = query, books + clips, warnings
    if "last" not in st.session_state:
        return
    q, results, warnings = st.session_state.last
    if "semantic" in warnings:
        st.warning(tr("البحث الدلالي غير متاح. تظهر نتائج الكلمات فقط.", "Semantic search unavailable. Showing keyword matches."))
    if "video" in warnings:
        st.warning(tr("تعذر تحميل بعض المقاطع.", "Some or all captions are unavailable."))
    st.text(q)
    if not results:
        st.info(tr("لم أجد نصوصًا مطابقة. جرّب كلمات أخرى.", "No matching passages. Try different terms."))
    for n, item in enumerate(results, 1):
        with st.container(border=True):
            page = item.get("page")
            label = f"[S{n}]  " + item["title"]
            if page is not None and page != "":
                label += tr("  ·  ص ", "  ·  p. ") + str(page)
            st.text(label)
            if item.get("related"):
                st.caption(tr("تطابق جزئي أو دلالي فقط", "Partial or semantic match only"))
            st.text(item["text"])
            if item["kind"] == "video":
                st.link_button(tr("مشاهدة الفيديو", "Watch video"), item["url"])
    if st.button(tr("مسح النتائج", "Clear results")):
        del st.session_state.last
        st.rerun()


if __name__ == "__main__":
    main()
