"""Public, read-only library. No remote generative model is required."""
import hashlib
from html import escape
from urllib.parse import urlencode
import logging
import os
import time
from collections import deque
from threading import Lock

import streamlit as st
import originals

from search import reading_text, MiniLM, build_index, combine, lexical, semantic, terms
from shareea_ai import (CHANNELS, DATA_DIR, archive_fingerprint, download_drive_archive,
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
    hits, errors = search_online_video_transcripts(query, config("YOUTUBE_API_KEY"), max_per_channel=3, timestamped=True)
    return hits[:4], bool(errors)


def excerpt_html(text):
    return ('<div class="excerpt" dir="auto">' +
            escape(reading_text(text)) + '</div>')


@st.fragment
def show_scan(key, candidate, ar):
    def tr(a, b):
        return a if ar else b
    label = (tr(f"عرض الأصل · صفحة محتملة {candidate}", f"View scan · possible page {candidate}")
             if candidate else tr("تصفح المجلد المصوّر", "Browse scanned volume"))
    if not st.toggle(label, key="open_" + key):
        return
    page = st.number_input(tr("صفحة ملف PDF", "PDF page"), 1, 400, candidate or 1,
                           key="page_" + key)
    try:
        with st.spinner(tr("تحميل الصفحة…", "Loading page…")):
            image = originals.page_image(originals.fetch_volume(), page)
        st.image(image, width="stretch")
    except Exception as exc:
        report("scan", exc)
        st.info(tr("تعذر عرض الصفحة. افتح ملف الكتاب أعلاه.", "Preview unavailable. Open the PDF link above."))


def original_source(item, n, ar):
    rel = originals.lookup(item["title"])
    if not rel:
        return
    if rel.startswith("knowledge_source/Tafsir Ibn Kathir/"):
        label = "تفسير ابن كثير · قد تختلف الطبعة" if ar else "Tafsir PDF · edition may differ"
    else:
        label = "فتح الكتاب على GitHub" if ar else "Open book on GitHub"
    st.link_button(label, originals.github_link(rel))
    if rel == originals.lookup(originals.BOOK):
        key = hashlib.sha256(item["text"].encode()).hexdigest()[:20]
        show_scan(f"{n}_{key}", originals.suggest(item["text"]), ar)


def channel_links(query, ar):
    st.subheader("البحث على YouTube" if ar else "Search YouTube")
    labels = ["دروس الشيخ مصطفى العدوي", "فتاوى الشيخ مصطفى العدوي"]
    for index, (column, channel) in enumerate(zip(st.columns(2), CHANNELS)):
        url = channel["url"] + "/search?" + urlencode({"query": query})
        column.link_button(labels[index] if ar else channel["name"], url, width="stretch")


def main():
    st.set_page_config(page_title="شريعة | Sharee’a", page_icon="📖", layout="centered")
    ar = st.sidebar.radio("اللغة / Language", ["العربية", "English"], horizontal=True) == "العربية"
    def tr(a, b):
        return a if ar else b
    st.markdown("""<style>
    .block-container{max-width:840px;padding-top:3.4rem}
    [data-testid="stMain"] p{line-height:1.9;unicode-bidi:plaintext}
    [data-testid="stTextInput"] input{unicode-bidi:plaintext;text-align:start}
    .excerpt {font-family:"Noto Naskh Arabic","Traditional Arabic",Tahoma,Arial,sans-serif;
        font-size:1.22rem;line-height:2.1;letter-spacing:normal;text-align:start;
        white-space:pre-line;overflow-wrap:anywhere;unicode-bidi:isolate}
    h1 {color:#228878}
    </style>""", unsafe_allow_html=True)
    if ar:
        st.markdown("""<style>
        [data-testid="stMain"] :is(h1,p,input,[data-testid="stText"]){
            direction:rtl;text-align:right;letter-spacing:normal}
        </style>""", unsafe_allow_html=True)
    st.title(tr("شريعة  ·  مكتبة البحث", "Sharee’a  ·  Library search"))
    st.caption(tr("نصوص من المصادر الأصلية للبحث والمراجعة. لا تُعدّ فتوى شخصية.",
                  "Search original excerpts for research. These results are not personal rulings."))
    modes = [tr("الكتب", "Books"), "YouTube", tr("الكتب وYouTube", "Books + YouTube")]
    mode = st.radio(tr("مصادر البحث", "Sources"), modes, horizontal=True)
    use_books = mode != modes[1]
    video = mode != modes[0]
    use_api = video and bool(config("YOUTUBE_API_KEY"))
    if video:
        if use_api:
            st.caption(tr("يُرسل بحثك إلى YouTube للبحث في قناتي الشيخ مصطفى العدوي. تجنب التفاصيل الشخصية.",
                          "Your query goes to YouTube to search the two Al-Adawi channels. Avoid personal details."))
        else:
            st.caption(tr("اكتب ما تبحث عنه ثم اختر إحدى القناتين. يُرسل البحث إلى YouTube عند فتح الرابط فقط.",
                          "Submit a query, then choose a channel. Your query goes to YouTube only when you open the link."))
    if use_books:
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
        go = st.form_submit_button(tr("بحث", "Search"), type="primary")
    if go:
        query = query.strip()
        st.session_state.pop("last", None)
        if not query or (use_books and not video and not terms(query)):
            st.info(tr("أضف كلمات أكثر تحديدًا.", "Please enter more specific keywords."))
            st.stop()
        with st.spinner(tr("جارٍ البحث…", "Searching…")):
            vector, warnings = [], []
            if use_books and hybrid:
                try:
                    vector = semantic(collection, encoder(), query)
                except Exception as exc:
                    report("semantic", exc)
                    warnings.append("semantic")
            books = combine(query, lexical(index, query), vector) if use_books else []
            clips = []
            if use_api:
                try:
                    clips, partial = videos(query)
                    if partial:
                        warnings.append("video")
                except Exception as exc:
                    report("video", exc)
                    warnings.append("video")
            st.session_state.last = query, clips + books, warnings, modes.index(mode), use_api
    if "last" not in st.session_state:
        return
    if len(st.session_state.last) != 5:
        return
    q, results, warnings, previous, searched_api = st.session_state.last
    if previous != modes.index(mode):
        return
    if "semantic" in warnings:
        st.warning(tr("البحث الدلالي غير متاح. تظهر نتائج الكلمات فقط.", "Semantic search unavailable. Showing keyword matches."))
    if "video" in warnings:
        st.warning(tr("تعذر تحميل بعض المقاطع.", "Some or all captions are unavailable."))
    st.text(q)
    if video:
        channel_links(q, ar)
        if searched_api and not any(p["kind"]=="video" for p in results):
            st.caption(tr("لم يتوفر نص مطابق. يمكنك البحث في القناتين أعلاه.",
                          "No matching captions available. Use the channel links above."))
    if use_books and not any(p["kind"]=="book" for p in results):
        st.info(tr("لم أجد نصوصًا مطابقة. جرّب كلمات أخرى.", "No matching passages. Try different terms."))
    if any(p.get("kind") == "book" for p in results):
        st.caption(tr("قد يخطئ التعرّف الآلي على النص. راجع الصفحة الأصلية قبل الاقتباس.",
                      "Text recognition may contain errors. Check the original page before quoting."))
    for n, item in enumerate(results, 1):
        with st.container(border=True):
            page = item.get("page")
            label = f"[S{n}]  " + item["title"]
            if page is not None and page != "":
                label += tr("  ·  ص ", "  ·  p. ") + str(page)
            st.text("\u2066" + label.replace(item["title"], "\u2068" + reading_text(item["title"]) + "\u2069", 1) + "\u2069")
            if item.get("related"):
                st.caption(tr("تطابق جزئي أو دلالي فقط", "Partial or semantic match only"))
            if item["kind"] == "video":
                st.caption("YouTube · " + item["channel"])
            flag = item.get("flag")
            if flag:
                title = (tr("نص قد يحتوي على أخطاء في القراءة الآلية", "Possible OCR errors")
                         if flag == "ocr" else tr("قد يكون هذا المقطع فهرسًا", "Possible index or contents page"))
                with st.expander(title):
                    st.html(excerpt_html(item["text"]))
            else:
                st.html(excerpt_html(item["text"]))
            if item["kind"] == "book":
                original_source(item, n, ar)
            if item["kind"] == "video":
                minute, second = divmod(item.get("start", 0), 60)
                st.link_button(tr("مشاهدة المقطع", "Watch video") + f" · {minute}:{second:02}", item["url"])
    if st.button(tr("مسح النتائج", "Clear results")):
        del st.session_state.last
        st.rerun()


if __name__ == "__main__":
    main()
