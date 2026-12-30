"""Offline, resumable extraction. One JSON line per physical PDF page."""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote
from search import reading_text, words
ROOT = Path("knowledge_source")
OUT = Path("build")
PDFS = sorted(ROOT.rglob("*.pdf"))
AR = re.compile("[ء-ي]")
EN = re.compile("[A-Za-z]")
WORKERS = min(4, os.cpu_count() or 1)


def source(i):
    path = PDFS[i]
    if path.open("rb").read(5) == b"%PDF-":
        return path
    digest = re.search(r"oid sha256:([0-9a-f]{64})", path.read_text()).group(1)
    file = Path(f"source-{i}.pdf")
    if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        url = "https://media.githubusercontent.com/media/azoic13/Haikal-AI/" + os.environ["GITHUB_SHA"] + "/" + quote(path.as_posix())
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--max-time", "360", url, "-o", str(file)], check=True)
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError("Git LFS checksum mismatch")
    return file


def lang_for(path):
    if "English" in path.name and "Tafsir" in path.name:
        return "eng"
    if path.parent.name in ("Sahih Muslim", "Jami At-Tirmidhi", "Sahih Al-Bukhari"):
        return "ara+eng"
    return "ara"


def ocr(image, lang, dpi, mode):
    cmd = ["tesseract", "stdin", "stdout", "-l", lang, "--dpi", str(dpi),
           "--psm", str(mode), "-c", "tessedit_create_tsv=1"]
    result = subprocess.run(cmd, input=image, capture_output=True, check=True,
                            env=dict(os.environ, OMP_THREAD_LIMIT="1"), timeout=150)
    lines, scores = {}, []
    for row in csv.DictReader(io.StringIO(result.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"]:
            continue
        key = (row["block_num"], row["par_num"], row["line_num"])
        lines.setdefault(key, []).append(row["text"])
        scores.append(float(row["conf"]))
    return reading_text("\n".join(" ".join(line) for line in lines.values())), round(sum(scores)/max(1,len(scores)),1)


def extract(args):
    import fitz
    path, lang, num = args
    with fitz.open(path) as doc:
        page = doc[num-1]
        raw = reading_text(page.get_text()).strip()
        ar, en = len(AR.findall(raw)), len(EN.findall(raw))
        if (ar + en > 100 and "\ufffd" not in raw and
                (lang=="eng" and en>100 or lang=="ara" and ar>100 and en<ar*.02 or
                 lang=="ara+eng" and ar>50 and en>50) and
                not re.search(r"\b(?:هللا|ىلع|نم|يف)\b.*\b(?:هللا|ىلع|نم|يف)\b", raw, re.S)):
            return [num, "text", None, raw]
        dpi = min(300, int(3400*72/max(page.rect.width, page.rect.height)))
        image = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY).tobytes("png")
        text, score = ocr(image, lang, dpi, 4 if lang=="ara" else 3)
        if score < 60 and len(text)>40:
            alternate, confidence = ocr(image, lang, dpi, 6)
            if confidence > score+3 and len(alternate) >= .75*len(text):
                text, score = alternate, confidence
        return [num, "ocr", score, text]


def build(i):
    import fitz
    path = source(i)
    language = lang_for(PDFS[i])
    with fitz.open(path) as pdf:
        total = len(pdf)
    print(PDFS[i], total, language, flush=True)
    OUT.mkdir(exist_ok=True)
    jobs = ((path, language, n) for n in range(1,total+1))
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool, gzip.open(OUT/f"{i}.gz","wt",encoding="utf8") as out:
        for record in pool.map(extract,jobs):
            out.write(json.dumps(record, ensure_ascii=False)+"\n")
            if record[0] % 100 == 0:
                print(record[0], "/", total, flush=True)
    (OUT/f"{i}.json").write_text(json.dumps(dict(path=str(PDFS[i]), pages=total,
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),lang=language)))


def assemble():
    import sqlite3
    target = Path("release")
    target.mkdir(exist_ok=True)
    manifest = []
    assert len(PDFS)==62
    Path("rebuild.fts").unlink(missing_ok=True)
    db = sqlite3.connect("rebuild.fts")
    db.execute("CREATE VIRTUAL TABLE books USING fts5(body, id UNINDEXED, title UNINDEXED, page UNINDEXED, original UNINDEXED)")
    for i, path in enumerate(PDFS):
        meta = json.loads((OUT/f"{i}.json").read_text())
        assert meta["path"]==str(path)
        skipped = low = native = 0
        bilingual = meta["lang"] == "ara+eng"
        meta["columns"] = bilingual
        folder = Path("columns") if bilingual else OUT
        with gzip.open(folder/f"{i}.gz","rt",encoding="utf8") as data:
            for expected, line in enumerate(data,1):
                n, method, score, text = json.loads(line)
                assert expected==n
                native += method=="text"
                normalized = " ".join(words(text))
                if len(normalized)<35 or (score is not None and score<30):
                    skipped+=1
                    continue
                uncertain = score is not None and score<65
                low += uncertain
                key = f"pdf:{i}:{n}:" + ("low" if uncertain else method)
                db.execute("INSERT INTO books VALUES(?,?,?,?,?)",(normalized,key,path.stem,n,text))
        assert n == meta["pages"] and skipped < .8*n, (path,n,skipped)
        meta.update(skipped=skipped,review=low,native=native)
        manifest.append(meta)
        print(path, n, skipped, low)
    db.execute("INSERT INTO books(books) VALUES('optimize')")
    count=db.execute("SELECT count(*) FROM books").fetchone()[0]
    assert db.execute("select count(*) from books where books match 'المسافر'").fetchone()[0]>0
    assert db.execute("SELECT count(DISTINCT title) FROM books").fetchone()[0]==62
    assert db.execute("""SELECT count(*) FROM books WHERE books MATCH 'المسافر'
                  AND page=103 AND title='ar_24_Fatawa_Ibn_Taymiyyah'""").fetchone()[0]==1
    db.commit()
    assert db.execute("pragma integrity_check").fetchone()[0]=="ok"
    db.close()
    parts=[]
    with open("rebuild.fts","rb") as f:
        while chunk:=f.read(28*1024*1024):
            data=gzip.compress(chunk,compresslevel=5,mtime=0)
            filename=f"part-{len(parts):03d}.gz"
            (target/filename).write_bytes(data)
            parts.append(hashlib.sha256(data).hexdigest())
    (target/"manifest.json").write_text(json.dumps(dict(files=manifest,parts=parts,count=count),indent=2))
    print("Passages",count)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    arg=parser.parse_args().task
    if arg=="assemble":
        assemble()
    else:
        build(int(arg))
