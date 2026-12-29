"""Offline only. Reproduce volume 24 fingerprints using Tesseract 5 and PyMuPDF."""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path

from originals import DIGEST, encode_page


def main():
    import fitz
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("tessdata", type=Path, help="Folder containing ara.traineddata from tessdata_best")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original volume 24 PDF. Fetch Git LFS files first.")
    lines = []
    with fitz.open(args.pdf) as doc:
        for page in doc:
            data = page.get_pixmap(dpi=300, colorspace=fitz.csGRAY).tobytes("png")
            result = subprocess.run(
                ["tesseract", "stdin", "stdout", "--tessdata-dir", str(args.tessdata),
                 "-l", "ara", "--psm", "4", "--dpi", "300"],
                input=data, stdout=subprocess.PIPE, check=True,
                env=dict(os.environ, OMP_THREAD_LIMIT="1"))
            lines.append(encode_page(result.stdout.decode("utf-8")))
    if len(lines) != 400:
        raise ValueError("Unexpected scan length")
    Path("vol24.pairs").write_text("\n".join(lines)+"\n", encoding="ascii")


if __name__ == "__main__":
    main()
