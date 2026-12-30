"""Arabic reading aids. Keep OCR, transcription and commentary separate."""
import re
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


# Transcribed from the page images of volume 24. Never infer a note from OCR.
NOTES = {
    103: ("صلاة المسافر خلف المقيم الجماعة",
          "وهذا مما يبين أن صلاة المسافر من جنس صلاة المقيم فإنه قد سلم جماهير العلماء أن يصلي هذا خلف هذا",
          "يذكر ابن تيمية أن جمهور العلماء يجيزون أن يصلّي المسافر خلف المقيم، وأن يصلّي المقيم خلف المسافر."),
    10: ("قصر الصلاة صلاة المسافر السفر ركعتين الرباعية القصر",
         "السنة أن يقصر المسافر الصلاة، فيصلي الرباعية ركعتين",
         "يقول ابن تيمية إنّ السنّة للمسافر أن يصلّي الصلاة التي فيها أربع ركعات ركعتين. ثم يذكر أن العلماء اختلفوا في حكم صلاتها أربعًا."),
    42: ("مسافة السفر القصر المسافة سفر قصر",
         "وأما إذا قيل ليست محدودة بالمسافة بل الاعتبار بما هو سفر فمن سافر ما يسمى سفراً قصر وإلا فلا",
         "يعرض المؤلف قولًا لا يحدّد السفر بمسافة ثابتة. فعلى هذا القول، يقصر الشخص الصلاة إذا كان ما يفعله يُسمّى سفرًا، وإلا فلا يقصر."),
}


def keys(text):
    return set(map(match_key, terms(text)))


def note(query, item, record):
    if not record or record.get("digest") != DIGEST:
        return None
    entry = NOTES.get(int(item["page"]))
    wanted = keys(query)
    if entry and len(wanted) >= 2 and wanted <= keys(entry[0]):
        return entry[1:]


def reviewed_pages(query, path, files):
    """Include matching transcriptions even if the OCR missed their words."""
    wanted = keys(query)
    pages = [n for n, entry in NOTES.items() if len(wanted) >= 2 and wanted <= keys(entry[0])]
    if not pages:
        return []
    for i, record in enumerate(files):
        if record.get("digest") != DIGEST:
            continue
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT id, title, page, original FROM books WHERE title=? AND page IN (10,42,103,'10','42','103')",
                              (Path(record["path"]).stem,))
            found = {int(n): dict(key=k, title=t, page=n, text=doc, kind="book", flag="ocr", related=False)
                     for k, t, n, doc in rows if k.startswith(f"pdf:{i}:{n}:")}
        return [found[n] for n in pages if n in found]
    return []


def prioritize(query, hits, reviewed=()):
    if re.search("[ء-ي]", query):
        hits = sorted(hits, key=lambda p: (p["related"],
                      bool(re.match("ar_3[67]_Fatawa", p["title"])) or p["flag"] == "index",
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


GUIDE = {
    "فإن قيل": "هنا يبدأ سؤال أو اعتراض. ابحث عن الجواب بعده.",
    "فالجواب": "هنا يبدأ الردّ على السؤال السابق.",
    "لا ريب": "لا شكّ",
    "ليس المراد": "هذا ليس المعنى المقصود",
    "بخلاف": "على عكس",
    "وذلك أن": "والسبب أن",
    "على قولين": "هناك رأيان في المسألة.",
    "اختلف العلماء": "للعلماء آراء مختلفة في هذه المسألة.",
    "تنازع العلماء": "اختلف العلماء في الرأي.",
    "كما تقدم": "كما ذُكر من قبل",
    "حينئذ": "في ذلك الوقت أو في تلك الحالة",
    "إلا إذا": "ما بعدها يبيّن الحالة المستثناة.",
    "ما لم": "الكلام السابق مقيّد بعدم حدوث ما يأتي بعدها.",
    "وأما": "هنا ينتقل الكلام إلى حالة أو موضوع آخر.",
    "وقيل": "هنا يُنقل رأي، وقد لا يكون رأي المؤلف.",
    "فقال": "ما بعدها كلام من يُنقل عنه.",
    "يعني": "هنا يبدأ توضيح المقصود.",
    "فإذا": "ابحث عمّا يحدث عند تحقق الحالة المذكورة.",
    "إنما": "غالبًا ما تُستعمل لحصر المعنى في شيء محدد.",
    "وهو": "ارجع إلى الاسم السابق لتعرف عمّن أو عمّا يتحدث النص.",
    "فقد": "انتبه إلى صلة الجملة بما سبقها.",
    "لأن": "هنا يذكر السبب.",
    "فإن": "قد يأتي بعدها شرط. اقرأ الجملة كاملة حتى يتضح الجواب.",
    "إذا": "اقرأ ما بعد هذه الكلمة لمعرفة الحالة وما يترتب عليها.",
    "إلا": "انتبه إلى ما يأتي بعد هذه الكلمة حتى لا تفهم الكلام على أنه يشمل كل الحالات.",
    "ولكن": "هنا يضيف المتكلّم توضيحًا قد يغيّر فهم ما سبق.",
    "بل": "هنا ينتقل المتكلّم إلى ما يريد تأكيده أو تصحيحه.",
    "روي": "ينقل النص رواية. لا تكفي هذه العبارة وحدها لمعرفة مدى صحتها.",
    "لا يجوز": "انتبه إلى النفي بكلمة «لا» عند قراءة الجملة.",
}


def guide(text):
    clean = "".join(c for c in unicodedata.normalize("NFKC", text)
                    if not unicodedata.combining(c) and c != "ـ")
    clean = " ".join(clean.split())
    matches = [(m.start(), phrase, hint) for phrase, hint in GUIDE.items()
               if (m := re.search(r"(?<!\w)" + phrase + r"(?!\w)", clean))]
    best = {}
    for offset, phrase, hint in sorted(matches, key=lambda row: -len(row[1])):
        best.setdefault(offset, (phrase, hint))
    return [best[pos] for pos in sorted(best)[:3]]
