"""Arabic reading aids. Keep OCR, transcription and commentary separate."""
import re
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import unicodedata
from originals import DIGEST
from search import match_key, terms, words

DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def arabic_title(name):
    stem = name.removesuffix(".pdf")
    m = re.fullmatch(r"ar_(\d+)_Fatawa_Ibn_Taymiyyah", stem)
    if m:
        return "مجموع الفتاوى لابن تيمية · المجلد " + str(int(m[1])).translate(DIGITS)
    if stem.startswith("Tafsir Ibn Kathir"):
        return "تفسير ابن كثير" + (" · بالإنجليزية" if "English" in stem else "")
    if stem == "Kitab Al-Iman Ibn Taymeyyah":
        return "كتاب الإيمان لابن تيمية"
    for key, title in [("Tirmidhi", "جامع الترمذي"), ("Bukhari", "صحيح البخاري"),
                       ("Muslim", "صحيح مسلم")]:
        m = re.search(key + r" vol\.\s*(\d+)", stem, re.I)
        if m:
            return title + " · المجلد " + m[1].translate(DIGITS)
    return name


# Each explanation is keyed to one immutable PDF and one physical page.
NOTES = json.loads(Path(__file__).with_name("plain_arabic.json").read_text(encoding="utf-8"))


def keys(text):
    return set(map(match_key, terms(text)))


def topic(text):
    tokens = words(text)
    for prefix in ("ما هو حكم", "ما هو", "ما هي", "ما حكم", "ما معني", "حكم", "شرح", "ما"):
        head = prefix.split()
        if tokens[:len(head)] == head:
            tokens = tokens[len(head):]
            break
    return " ".join(match_key(t.removeprefix("ال") if len(t) > 4 else t) for t in tokens)


def matches(query):
    # Do not drop extra conditions or negation from a question.
    key = topic(query)
    return [n for n in NOTES if key and any(topic(q) == key for q in [n["question"], *n["queries"]])]


def detail(query, item, record):
    if record:
        return next((n for n in matches(query) if n["digest"] == record.get("digest")
                     and n["page"] == int(item["page"])), None)


def note(query, item, record):
    n = detail(query, item, record)
    if n:
        return n["quote"], n["explanation"]


def reviewed_pages(query, path, files):
    by_digest = {f.get("digest"): (i, f) for i, f in enumerate(files)}
    wanted = {}
    for entry in matches(query):
        if entry["digest"] in by_digest:
            i, f = by_digest[entry["digest"]]
            wanted[f"pdf:{i}:{entry['page']}"] = Path(f["path"]).stem
    if not wanted:
        return []
    ids = [k + ":" + flag for k in wanted for flag in ("ocr", "low", "text")]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        sql = "SELECT id,title,page,original FROM books WHERE id IN (" + ",".join("?" * len(ids)) + ")"
        found = {}
        for k, title, page, doc in db.execute(sql, ids):
            prefix = k.rsplit(":", 1)[0]
            if wanted.get(prefix) == title and prefix.endswith(":" + str(page)):
                found[prefix] = dict(key=k, title=title, page=page, text=doc,
                                     kind="book", flag="ocr", related=False)
    return [found[k] for k in wanted if k in found]


def contents(p):
    text = p["text"]
    return (p["flag"] == "index" or bool(re.match("ar_3[67]_Fatawa", p["title"]))
            or bool(re.search("فهرس|فيرس|الفهارس", text[:110]))
            or len(re.findall(r"\d+", text)) >= 10
            or len(re.findall(r"\d", text)) > len(text) * .08)


def prioritize(query, hits, reviewed=()):
    if re.search("[ء-ي]", query):
        hits = sorted(hits, key=lambda p: (p["related"],
                      contents(p),
                      p["key"].endswith(":low")))
    known = {item["key"] for item in reviewed}
    return (list(reviewed) + [item for item in hits if item["key"] not in known])[:8]


def snippet(query, text):
    """Return a contiguous word window. Do not stitch, reorder or repair OCR."""
    wanted = keys(query)
    spans = list(re.finditer(r"\S+", text))
    tokens = [set(map(match_key, words(m[0]))) & wanted for m in spans]
    best, bounds = (0, 0), None
    for i, token in enumerate(tokens):
        if not token:
            continue
        start, end = max(0, i-16), min(len(tokens), i+34)
        score = (len(set.union(*tokens[start:end])), len(set.union(*tokens[i:i+6])))
        if score > best:
            best, bounds = score, (start, end)
    if not bounds:
        return ""
    start, end = bounds
    part = text[spans[start].start():spans[end-1].end()]
    if re.search("[ء-ي]", query):
        letters = len(re.findall("[ء-ي]", part))
        if letters < 15 or letters < 3 * len(re.findall("[a-zA-Z0-9٠-٩]", part)):
            return ""
    return ("… " if start else "") + part + (" …" if end < len(tokens) else "")


# Keep source words intact. Show the easier wording right after its match.
PLAIN = {
    "ما لم": "الكلام مرتبط بعدم حدوث ما يأتي بعدها",
    "على قولين": "في المسألة رأيان", "فيه قولان": "لهذه المسألة رأيان",
    "تنازع العلماء": "اختلف العلماء", "جمهور العلماء": "أكثر العلماء",
    "جماهير العلماء": "أكثر العلماء", "جمهور الفقهاء": "أكثر الفقهاء",
    "باتفاق العلماء": "اتفق العلماء على ذلك", "بلا نزاع": "بلا خلاف",
    "فإن قيل": "إذا سأل أحد", "قيل له": "كان الردّ عليه",
    "والمراد": "والمقصود", "والصواب": "والرأي الذي يراه المتكلم صحيحًا",
    "ليس المراد": "ليس المقصود", "لا ريب": "لا شكّ", "لا بد من": "يلزم",
    "لا حرج": "لا بأس", "لا جناح": "لا إثم", "لا بأس به": "ليس فيه حرج",
    "لم يجز": "لم يكن جائزًا", "لا يلزمه": "ليس واجبًا عليه",
    "يجب عليه": "عليه أن يفعل ذلك", "يلزمه": "يجب عليه",
    "لا يجزئه": "لا يكفيه", "يجزئه": "يكفيه", "أجزأه": "كفاه",
    "لا يجزئ": "لا يكفي", "فله أن": "فيجوز له أن",
    "من غير": "بدون", "حينئذ": "في تلك الحالة", "إذ ذاك": "في ذلك الوقت",
    "كما تقدم": "كما ذُكر من قبل", "كما سيأتي": "كما سيُذكر لاحقًا",
    "على هذا القول": "بحسب هذا الرأي", "على هذا التقدير": "إذا افترضنا ذلك",
    "بخلاف": "على عكس", "وذلك أن": "والسبب أن", "وذلك لأن": "والسبب أن",
    "فلهذا": "ولهذا السبب", "ولهذا": "ولهذا السبب", "فلهذا السبب": "لذلك",
    "ومما يدل على ذلك": "ومن الأدلة على ذلك", "يدل على": "يشير إلى",
    "والدليل على ذلك": "وما يثبت ذلك", "ومع هذا": "ورغم ذلك",
    "فأما": "بالنسبة إلى", "وأما": "وبالنسبة إلى",
    "بمنزلة": "بمثابة", "بقدر": "بمقدار",
    "في الجملة": "بشكل عام", 
    "نظير ذلك": "مثال يشبه ذلك", "ومثله": "ومثال آخر يشبهه",
    "غير واحد": "أكثر من شخص",
    "من جملة": "من ضمن", "عند الجمهور": "في رأي الأكثرية",
    "من أهل العلم": "من العلماء", "أهل العلم": "العلماء",
    "المراد به": "المقصود به", "بلا خلاف": "دون اختلاف في الرأي",
    "لا خلاف": "لا اختلاف في الرأي", "فحينئذ": "ففي هذه الحالة",
    "فإن لم": "فإذا لم", 
    "وحينئذ": "وفي هذه الحالة", "ما تقدم": "ما سبق ذكره",
}


def annotated(text):
    """Non-overlapping glosses, with no changes to spelling or word order."""
    spans = list(re.finditer(r"[ء-يً-ٰٟٱ]+", text))
    tokens = [unicodedata.normalize("NFC", m[0]) for m in spans]
    clean = ["".join(c for c in token if not unicodedata.combining(c) and c != "ـ")
             for token in tokens]
    out, cursor, i, seen = [], 0, 0, set()
    while i < len(spans) and len(seen) < 4:
        for end in range(min(len(spans), i+5), i, -1):
            phrase = " ".join(clean[i:end])
            if phrase not in PLAIN or phrase in seen:
                continue
            if any(not text[spans[j].end():spans[j+1].start()].isspace()
                   for j in range(i, end-1)):
                continue
            if i and clean[i-1] in ("لا", "لم", "لن", "ليس", "ما", "غير"):
                continue
            a, b = spans[i].start(), spans[end-1].end()
            out.extend([(text[cursor:a], None), (text[a:b], PLAIN[phrase])])
            cursor, i = b, end
            seen.add(phrase)
            break
        else:
            i += 1
    return out + [(text[cursor:], None)]


def guide(text):
    return [(source, hint) for source, hint in annotated(text) if hint]
