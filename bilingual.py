"""OCR the main columns independently so English never replaces Arabic letters."""
import os
import re
import sys
import gzip
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import fitz
from rebuild import PDFS, source, ocr, WORKERS


def columns(pix):
    w, h = pix.width, pix.height
    raw = pix.samples
    # Seek the white gutter nearest the middle. Ignore page headers and footnotes.
    body = raw[(h//6)*w:(h*5//6)*w]
    def cost(x):
        strip = body[x::w]
        return sum(1 for b in strip if b < 155) + abs(x-w*.5)*.045
    split = min(range(int(.455*w),int(.56*w),3),key=cost)
    def part(x0,x1):
        target = fitz.Pixmap(fitz.csGRAY,fitz.IRect(x0,0,x1,h),False)
        target.copy(pix, target.irect)
        return target.tobytes("png")
    return part(split,w),part(0,split)


def scan(args):
    path, n = args
    with fitz.open(path) as doc:
        image = doc[n-1].get_pixmap(dpi=300, colorspace=fitz.csGRAY)
    return recognize(image,n)


def recognize(image,n):
    right,left = columns(image)
    ar,ac = ocr(right,"ara",300,6)
    en,ec = ocr(left,"eng",300,6)
    # These are search terms. Readers verify the whole page against the original scan.
    return n,"ocr",round((ac*len(ar)+ec*len(en))/max(1,len(ar)+len(en)),1),ar+"\n\n"+en


if __name__ == "__main__":
    i=int(sys.argv[1])
    assert i in [*range(37,43),*range(44,60)]
    path=source(i)
    with fitz.open(path) as doc:
        count=len(doc)
    Path("columns").mkdir(exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool, gzip.open(f"columns/{i}.gz","wt",encoding="utf8") as out:
        for r in pool.map(scan,((path,n) for n in range(1,count+1))):
            out.write(json.dumps(r,ensure_ascii=False)+"\n")
            if r[0]%100==0:
                print(r[0],count,flush=True)
