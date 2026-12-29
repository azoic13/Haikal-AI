from rebuild import source, PDFS
import fitz
from pathlib import Path
out=Path('samples')
out.mkdir(exist_ok=True)
for i in [44,37,53]:
    with fitz.open(source(i)) as pdf:
        for n in [len(pdf)//2,len(pdf)//2+1]:
            page=pdf[n]
            page.get_pixmap(dpi=300,colorspace=fitz.csGRAY).save(out/f"{i}-{n+1}.png")
