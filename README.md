# Sharee'a AI | شريعة AI

A local, source-restricted assistant for the PDFs in `knowledge_source` and
public captions from these two channels only:

- https://www.youtube.com/@mostafaaladwy
- https://www.youtube.com/@fatawaaladwy

It does not search the web. Answers use a local Ollama model; questions and
retrieved passages are not sent to a hosted language-model API. This is a
research aid, not a substitute for a qualified scholar.

## Run locally

1. Install [Ollama](https://ollama.com/download) and start it.
2. Check that the model is installed, and download it if needed:

   ```sh
   ollama list
   ollama pull gemma4:12b
   ollama pull bge-m3
   ```

   The app defaults to `gemma4:12b`. If you use another installed model, enter
   its exact name from `ollama list` in the app's sidebar. `bge-m3` is the
   separate multilingual embedding model used to search the local source index.
3. Install Python dependencies and start the app:

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   streamlit run app.py
   ```

   On Windows, activate the environment with `.venv\Scripts\activate`.
4. In the sidebar, choose the source type. For local or PDF archives, select
   **Index / refresh PDFs**. For an existing Chroma index ZIP, choose
   **Google Drive Chroma index ZIP**; the app imports its stored text and
   metadata, then re-embeds them with `bge-m3`. You do not need the original
   PDFs if the archive contains document text. Vector-only archives cannot be
   migrated and require the original PDFs.
5. To enable live YouTube lookup, create a YouTube Data API key and set the
   `YOUTUBE_API_KEY` environment variable. The app checks up to 10 matching
   videos per allowed channel at question time and caches results in memory for
   one hour. There is no transcript indexing step. Public transcript extraction
   is best-effort; some videos have unavailable captions. Search is constrained
   by the official API to the two configured channel IDs.

Indexes and an optional Drive download are stored under `~/.shareea_ai/`, not
in the repository. For a Google Drive ZIP, provide a read-only “Anyone with
the link” URL. Choose **Google Drive PDFs ZIP** for an archive of PDFs or
**Google Drive Chroma index ZIP** for a Chroma database archive. Chroma imports
must contain `chroma.sqlite3` and stored document text; old vectors are
re-embedded locally and are not reused.

In local mode, Ollama runs both models, so the app has no API billing and does
not send questions or passages to a hosted model. `bge-m3` is about 1.2 GB;
initial model and PDF-index downloads can take time and disk space.

## Public free-tier deployment

The public mode uses Streamlit Community Cloud, the existing Chroma ZIP stored
on Google Drive, and the Gemini Developer API free tier. It queries stored
vectors directly; it does not migrate or re-index the archive on each run.
Search queries use the same `paraphrase-multilingual-MiniLM-L12-v2` embedder
used by the original index. YouTube candidate videos and captions are checked
online per question (maximum 10 per channel); matching results are cached in
memory for one hour.

1. Make sure the Drive ZIP is available to the app with read-only
   “Anyone with the link” access. The ZIP must contain a Chroma database,
   the original `religious_knowledge` collection, and stored document text.
2. Push this repository branch to GitHub. Create a
   [Streamlit Community Cloud](https://share.streamlit.io/) app from the
   repository, selecting `app.py` as the entry point and the branch containing
   this implementation.
3. Enable **YouTube Data API v3** in a Google Cloud project and create an API
   key. Restrict the key to that API. The default quota allows 100 search calls
   per day; each uncached question uses two searches (about 50 questions/day
   shared by all users). Channel ID lookups use a separate low-cost endpoint
   and are cached in memory.
4. In the Streamlit app settings, add these secrets:

   ```toml
   APP_MODE = "public"
   GEMINI_API_KEY = "your-Gemini-API-key"
   YOUTUBE_API_KEY = "your-YouTube-Data-API-key"
   KNOWLEDGE_ZIP_FILE_ID = "the-file-id-from-your-Drive-link"
   KNOWLEDGE_COLLECTION = "religious_knowledge"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

   Keep both API keys in Streamlit Secrets; never commit them to GitHub.
5. Start the deployment and wait for its first load to download and extract
   the Chroma ZIP. Later questions reuse the local extracted copy while that
   app instance remains alive. Free hosts can restart or sleep, so a cold
   start may repeat the download.

Public mode sends each question and retrieved source excerpts to Gemini. The
free tier has quotas, may change, and Google's current terms say free-tier
content may be used to improve its products. Public YouTube caption access is
best-effort and may be restricted; the official captions-download API requires
caption-edit permission. A per-session limit of 15 questions per hour helps
protect the free API quota, but is not a robust abuse-prevention mechanism.
Streamlit Community Cloud resources and availability are limited, so this is
suitable for a small trial rather than guaranteed unlimited public use.
