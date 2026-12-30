# Sharee’a AI · شريعة

The public app searches a pinned SQLite page index for 62 PDFs from knowledge_source.
It requires no AI subscription, visitor login or running home computer. The separate
[local app](LOCAL.md) retains Ollama answers, PDF indexing and Drive import.

## Public deployment

Deploy app.py on Streamlit from shareea-public-v2. No secret is required for
books or channel links. The first run checks and caches the compressed index
from the [data release](https://github.com/azoic13/Haikal-AI/tree/3f701b25ae70702f7ccf8fc31b392688f6635a81/release).
42,265 of 42,437 PDF pages are searchable. Short or very low confidence pages
may be absent. Use the scan control for the corresponding PDF page. Printed
numbers may differ. OCR is for finding passages and can misread words.

Arabic titles are display labels. The question picker lists Arabic and English explanations in plain_arabic.json.
English searches also work with the Arabic interface. Open the Arabic source
under each English explanation to check its wording.
Each note covers a specific question. Broad searches can find several narrower questions.
Unmatched searches use inline Arabic or English glosses in brackets and retain the OCR text.
The app does not generate a ruling from an unreviewed page.
These transcriptions are tied to a PDF digest and page. Check new notes against
the scan and preserve conditions, disagreements and attribution. No video,
external model or online search supplies content to book notes.

## Optional legacy archive deployment

Set LIBRARY_MODE = "legacy" to force the previous Chroma mode. A configured
archive also provides fallback if the page index cannot load.


1. Use your existing Google Drive ZIP containing one complete Chroma database
   including chroma.sqlite3, its vector directories and stored document text.
   The GitHub my_db directory alone is incomplete. Use only a trusted archive you
   control. Anyone with a public Drive link could download the whole ZIP. Only
   use this setup for material you have permission to distribute. Keep an original backup.
2. Extract this code ZIP. Put its contents at the root of a new GitHub branch
   named shareea-public-v2. Replace files with matching names. Leave your existing
   books and data unchanged. Do not upload the database, your virtual environment
   or real secrets. The source package also works in a clean repository.
3. At https://share.streamlit.io/ create a public app from GitHub. Select
   azoic13/Haikal-AI, branch shareea-public-v2, file app.py and Python 3.12.
   In Advanced settings add the following Secrets, replacing the example ID.
   Use the string between /d/ and /view in your Drive file link.

   ```toml
   KNOWLEDGE_ZIP_FILE_ID = "replace_with_your_drive_file_id"
   KNOWLEDGE_COLLECTION = "religious_knowledge"
   ENABLE_SEMANTIC = false
   ```

4. Deploy. The first run downloads the ZIP, extracts it and builds an Arabic-aware
   SQLite FTS5 index in batches. The host may repeat this after a restart.
   Check the passage count and search for a phrase you know. Open the public
   link in a signed-out browser and check the title, page and exact wording.
   Check memory and load with five people before enabling additional features.
5. For updates, upload a new archive with a new Drive ID, update Secrets including
   any checksum and reboot. Cached archives are keyed by file ID.

## Check your actual ZIP first on Windows

In PowerShell from the extracted project directory, with Python 3.12 installed,
run the following. Change the path to your actual ZIP. Allow space for the expanded
database and a temporary text index. No Ollama service or model download is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_archive.py "C:\Data\my_db.zip" --query "صلاة المسافر"
```

Copy the printed KNOWLEDGE_SHA256 line into Secrets to verify the download.
The checker uses a temporary copy. It cannot verify your cloud RAM or Drive permissions.
If the collection has a different name, pass --collection "your_name" and change Secrets.
For a local preview put the same settings in .streamlit/secrets.toml and run
`.\.venv\Scripts\python.exe -m streamlit run app.py`.

## Optional features

- Set ENABLE_SEMANTIC = true only for archives built with
  sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. The app downloads
  the ONNX model and merges up to 30 vector and 160 keyword hits using reciprocal
  rank fusion. Only eight distinct book excerpts are displayed. Likely OCR errors and contents pages are deprioritized and collapsed. Display strips directional controls only. For incorrect wording, re-extract and verify the original pages before replacing the archive. Partial or semantic
  matches are marked. Ranking does not certify a religious conclusion. With keyword
  search alone, use Arabic keywords for Arabic books. If memory is tight, disable
  semantic search and reboot. An out-of-memory termination cannot be caught in Python.
- Select Books, YouTube, or Books + YouTube. Without an API key, submitting
  shows two channel-specific YouTube links. Only opening a link sends the query
  to that channel search. YouTube mode works independently of the book archive.
- Set YOUTUBE_API_KEY in Secrets to add timestamped caption search on the two configured
  Al-Adawi channels. Queries are sent to YouTube only on opt-in. Up to three videos
  per channel are checked. Public captions may be unavailable. The app caches
  queries and clips in memory for up to an hour and limits uncached video searches
  to 45 per rolling day per process. Restarts reset this limit. Restrict the key to
  YouTube Data API v3 and apply provider-side quotas. Without the key, only the external links are used.
- The hosted app displays evidence directly. It does not call Gemini or generate
  fatwas. Run local_app.py on your own computer for Ollama generation. Never deploy
  local_app.py as a public endpoint.

## Troubleshooting

- Missing index or invalid ZIP — check for a real chroma.sqlite3, stored documents,
  a fully synced export, Drive access, a matching collection and an expanded archive
  under 3 GiB. A Git LFS pointer is not a PDF or database.
- Slow start — check Drive download restrictions and Streamlit logs. A compressed
  ZIP size does not predict runtime RAM. If keyword mode also exceeds memory,
  export a smaller collection or deploy a text-only database separately.
- Tests — run python -m unittest discover -s tests from this directory. Tests use
  temporary data, local fixtures and mocks. They do not access live model services.

## Legacy archive scan estimates

Recognized PDF names link to the source folder's corresponding GitHub file.
The Arabic Ibn Kathir collection link may represent another edition.
For Fatawa volume 24, use the scan toggle and PDF page number to inspect
the print. Opening the viewer fetches the checksum-verified PDF from GitHub
on the server. This preview sends no search text to GitHub.

The proposed page is an estimate based on overlap of Arabic word pairs.
Adjacent pages can both match a chunk. Verify the scan before quoting.
The legacy archive is unchanged. The file vol24.pairs contains
compact word-pair fingerprints, one line per page. To regenerate offline,
install PyMuPDF and Tesseract 5 with tessdata_best Arabic data, then run
python build_page_pairs.py PATH_TO_VOLUME_24 PATH_TO_TESSDATA.
