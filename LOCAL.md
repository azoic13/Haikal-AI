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
   streamlit run local_app.py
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

