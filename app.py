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
import page_library
import reading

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


def explained_html(text, english=False):
    chunks = []
    annotate = reading.english_annotations if english else reading.annotated
    for source, meaning in annotate(reading_text(text)):
        word = escape(source)
        if meaning:
            word = f'<strong>{word}</strong> <mark>〔{escape(meaning)}〕</mark>'
        chunks.append(word)
    direction = "ltr" if english else "rtl"
    return f'<div class="excerpt" dir="{direction}">' + "".join(chunks) + "</div>"


def choose_topic():
    if st.session_state.get("plain_choice"):
        st.session_state["book_query"] = st.session_state["plain_choice"]
        st.session_state.pop("last", None)


@st.fragment
def show_scan(key, candidate, ar, record=None, initial=False):
    def tr(a, b):
        return a if ar else b
    label = (tr(f"عرض الأصل · صفحة محتملة {candidate}", f"View scan · possible page {candidate}")
             if candidate else tr("تصفح المجلد المصوّر", "Browse scanned volume"))
    if record:
        label = tr(f"عرض الأصل · صفحة PDF {candidate}", f"View scan · PDF page {candidate}")
    if not st.toggle(label, value=initial, key="open_" + key):
        return
    page = st.number_input(tr("صفحة ملف PDF", "PDF page"), 1, record["pages"] if record else 400, candidate or 1,
                           key="page_" + key)
    try:
        with st.spinner(tr("تحميل الصفحة…", "Loading page…")):
            source = page_library.original_file(DATA_DIR / "scans", record) if record else originals.fetch_volume()
            image = originals.page_image(source, page)
        st.image(image, width="stretch")
    except Exception as exc:
        report("scan", exc)
        st.info(tr("تعذر عرض الصفحة. افتح ملف الكتاب أعلاه.", "Preview unavailable. Open the PDF link above."))


def original_source(item, n, ar, files, explained=False):
    record = page_library.book_for(item, files)
    rel = record["path"] if record else originals.lookup(item["title"])
    if not rel:
        return
    if not record and rel.startswith("knowledge_source/Tafsir Ibn Kathir/"):
        label = "تفسير ابن كثير · قد تختلف الطبعة" if ar else "Tafsir PDF · edition may differ"
    else:
        label = "فتح الكتاب على GitHub" if ar else "Open book on GitHub"
    if record:
        # Open only one small scan by default. Large Tafsir PDFs stay opt-in.
        initial = not explained and n == 1 and not rel.startswith("knowledge_source/Tafsir")
        show_scan(f"{n}_{item['key']}", int(item["page"]), ar, record, initial)
    st.link_button(label, originals.github_link(rel))
    if record:
        return
    if rel == originals.lookup(originals.BOOK):
        key = hashlib.sha256(item["text"].encode()).hexdigest()[:20]
        show_scan(f"{n}_{key}", originals.suggest(item["text"]), ar)


def channel_links(query, ar):
    st.subheader("البحث على YouTube" if ar else "Search YouTube")
    labels = ["دروس الشيخ مصطفى العدوي", "فتاوى الشيخ مصطفى العدوي"]
    for index, (column, channel) in enumerate(zip(st.columns(2), CHANNELS)):
        url = channel["url"] + "/search?" + urlencode({"query": query})
        column.link_button(labels[index] if ar else channel["name"], url, width="stretch")


@st.cache_resource(show_spinner=False)
def rebuilt(revision):
    return page_library.download_index(DATA_DIR, revision)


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
    .excerpt mark {background:#d6f5e9;color:#114e43;font-size:0.94em;border-radius:4px}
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
    files = None
    if use_books:
        file_id = config("KNOWLEDGE_ZIP_FILE_ID")
        revision = page_library.DATA_REVISION
        if config("LIBRARY_MODE", "pages") == "legacy":
            revision = ""
        if revision:
            try:
                with st.spinner(tr("جارٍ تجهيز فهرس الصفحات…", "Preparing the PDF page index…")):
                    files, count, index = rebuilt(revision)
            except Exception as exc:
                report("page index", exc)
                st.warning(tr("تعذر تحميل فهرس الصفحات. محاولة فتح النسخة السابقة.",
                              "Page index unavailable. Trying the previous archive."))
        if not files:
            if not file_id:
                st.info(tr("تعذر فتح المكتبة. لا يزال بحث YouTube متاحًا.", "Book library unavailable. YouTube search remains available."))
                st.stop()
            try:
                with st.spinner(tr("جارٍ تجهيز المكتبة…", "Preparing the library…")):
                    collection, count, index = library(file_id, config("KNOWLEDGE_COLLECTION", "religious_knowledge"),
                                                        config("KNOWLEDGE_SHA256"))
            except Exception as exc:
                report("library", exc)
                st.error(tr("تعذر فتح المكتبة. تحقّق من ملف الفهرس وإعداداته.", "Check the archive, collection name and logs."))
                st.stop()
        metric = tr("الصفحات المفهرسة", "Indexed pages") if files else tr("عدد المقاطع", "Indexed passages")
        st.sidebar.metric(metric, f"{count:,}")
        if files:
            st.sidebar.caption(tr(f"المكتبة · {len(files)} ملف PDF", f"Library · {len(files)} PDFs"))
        hybrid = not files and config("ENABLE_SEMANTIC", "false").lower() == "true"
        st.sidebar.caption(tr("بحث هجين", "Hybrid search") if hybrid else tr("بحث بالكلمات", "Keyword search"))
    if files and not video:
        st.selectbox(tr("أسئلة لها شرح مبسّط", "Questions with simple answers"),
                     [(n if ar else n["en"])["question"] for n in reading.NOTES],
                     index=None, placeholder=tr("اختر سؤالًا ثم اضغط بحث، أو اكتب بحثك أدناه",
                                                "Choose a question and press Search, or type your own below"),
                     on_change=choose_topic, key="plain_choice")
    with st.form("search"):
        query = st.text_input(tr("ما الذي تبحث عنه؟", "What are you looking for?"),
                              key="book_query", max_chars=300, placeholder=tr("مثال: صلاة المسافر", "Example: prayer while travelling"))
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
            books = combine(query, lexical(index, query), vector, limit=48 if files else 8) if use_books else []
            if files:
                books = reading.prioritize(query, books, reading.reviewed_pages(query, index, files))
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
    english = not ar or reading.english_query(q)
    if files and any(p["kind"] == "book" for p in results):
        if not any(reading.detail(q, p, page_library.book_for(p, files)) for p in results if p["kind"] == "book"):
            st.caption("No reviewed answer matches this search yet. Here are the closest passages." if english else "لا يوجد شرح مبسّط مطابق لهذا البحث حتى الآن. المقاطع التالية من نتائج البحث الآلي.")
    for n, item in enumerate(results, 1):
        with st.container(border=True):
            page = item.get("page")
            title_fn = reading.english_title if english else reading.arabic_title
            display = title_fn(item["title"]) if item["kind"] == "book" else item["title"]
            label = f"[S{n}]  " + display
            if page is not None and page != "":
                label += ("  ·  PDF " if files else tr("  ·  ص ", "  ·  p. ")) + str(page)
            st.text("\u2066" + label.replace(display, "\u2068" + reading_text(display) + "\u2069", 1) + "\u2069")
            if item.get("related"):
                st.caption(tr("تطابق جزئي أو دلالي فقط", "Partial or semantic match only"))
            if item["kind"] == "video":
                st.caption("YouTube · " + item["channel"])
            if files and item["kind"] == "book":
                record = page_library.book_for(item, files)
                note = reading.detail(q, item, record)
                if note:
                    answer = note["en"] if english else note
                    st.markdown("**" + answer["question"] + "**")
                    st.caption("In simple English" if english else "المعنى المبسّط لهذا المقطع")
                    st.write(answer["explanation"])
                    source_label = "Read the original Arabic" if english else "اقرأ العبارة من الكتاب"
                    if "pages" in note:
                        source_label += " · " + (note["pages"].translate(str.maketrans("٠١٢٣٤٥٦٧٨٩","0123456789")) if english else note["pages"])
                    with st.expander(source_label):
                        st.html(excerpt_html("«" + note["quote"] + "»"))
                elif not item["key"].endswith(":text"):
                    excerpt = reading.snippet(q, item["text"])
                    if excerpt and not item["key"].endswith(":low"):
                        if english and reading.EN_RE.search(excerpt):
                            st.caption("Words in brackets are reading aids. Check the scan for the exact wording.")
                            st.html(explained_html(excerpt, english=True))
                        elif ar and reading.guide(excerpt):
                            st.caption("المعاني بين 〔 〕 لتسهيل القراءة. النص آلي وقد يخطئ.")
                            st.html(explained_html(excerpt))
                        else:
                            st.caption(tr("موضع البحث · قراءة آلية قد تخطئ", "Search excerpt · OCR may contain errors"))
                            st.html(excerpt_html(excerpt))
                    else:
                        st.caption(tr("النص غير واضح بما يكفي. افتح صورة الصفحة للقراءة.", "Check the scan for reliable wording."))
                original_source(item, n, ar, files, explained=bool(note))
            flag = item.get("flag")
            if files and item["kind"] == "book" and not item["key"].endswith(":text"):
                flag = "ocr"
            if flag:
                title = (tr("نص آلي للبحث فقط · قد يحتوي على أخطاء", "OCR search text · may contain errors")
                         if flag == "ocr" else tr("قد يكون هذا المقطع فهرسًا", "Possible index or contents page"))
                with st.expander(title):
                    st.html(excerpt_html(item["text"]))
            else:
                st.html(excerpt_html(item["text"]))
            if not files and item["kind"] == "book":
                original_source(item, n, ar, files)
            if item["kind"] == "video":
                minute, second = divmod(item.get("start", 0), 60)
                st.link_button(tr("مشاهدة المقطع", "Watch video") + f" · {minute}:{second:02}", item["url"])
    if st.button(tr("مسح النتائج", "Clear results")):
        del st.session_state.last
        st.rerun()


if __name__ == "__main__":
    main()
