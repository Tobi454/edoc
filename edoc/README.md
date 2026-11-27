# edoc

Full explanation of how this works is in `PROJECT_DOCUMENTATION.docx`.
This file is just setup.

## 1. Get a Groq API key

OCR runs on Qwen 3.8 27B via Groq's API, not a local model. (Groq
deprecated both Llama 4 models in 2026 — this uses their current
production vision model instead.)

1. Sign up free at **console.groq.com**
2. Go to **API Keys** → **Create API Key**, copy it immediately (shown once)

## 2. Set up your `.env` file

```bash
cp .env.example .env
```

Then open `.env` and paste your real key in:

```
GROQ_API_KEY=your_actual_key_here
```

`.env` is already in `.gitignore` — it never gets committed. Both `app.py`
and `notebooks/01_digitization.ipynb` load it automatically at the top
(via `python-dotenv`) — a Jupyter kernel is a separate process from your
terminal, so it needs its own `load_dotenv()` call, same as the app does.

## 3. Run it

```bash
pip install -r requirements.txt
cd app
python app.py
# visit http://localhost:5000
```

If `GROQ_API_KEY` is missing or wrong, you'll get a clear error the
moment OCR actually runs — not a silent failure.

Flask's debug auto-reloader is deliberately turned off in `app.py`
(`use_reloader=False`). With it on, the server restarts itself the
moment torch/sentence-transformers get lazily imported on the first
grouping request — which happens every single time, forever, so that
request never finishes. If you ever re-enable it while debugging
something else, expect grouping requests to hang.

Upload accepts jpg, png, and other common image formats (camera capture
or picture upload). Each document downloads as a PDF — folders and
"download all" bundle these as a zip.

## Grouping: fully dynamic, no dataset dependency

There's no seeding step and no pre-trained categories. Every folder is
created from real uploaded content, from the very first document:

1. A document's OCR'd text is embedded (pretrained sentence-transformers
   model — inference only, nothing trained here).
2. That embedding is compared to every existing folder's centroid.
3. Close enough to one → it joins that folder, updating the centroid.
4. Not close enough to anything → a new folder is created, auto-named
   from the document's own content (space-separated keywords, e.g.
   "budget quarterly report").

An earlier version of this project combined 10 Hugging Face datasets in
a separate notebook to pre-populate some starting categories. That's
been removed entirely — it was a significant source of instability
(dataset repos changing or breaking, large downloads, rate limits) for
no real gain, since the dynamic mechanism above already builds sensible
folders on its own. Simpler and more reliable.

## Layout

```
edoc/
├── .env.example                Template — copy to .env and fill in your key
├── .gitignore                  Keeps .env and runtime data out of version control
├── requirements.txt
├── PROJECT_DOCUMENTATION.docx  Full architecture + library explanation
├── app/
│   ├── app.py                  Flask backend + routes (loads .env)
│   ├── utils/
│   │   ├── ocr_utils.py        Digitization: image cleanup + Qwen 3.8 27B OCR + PDF build
│   │   └── grouping_utils.py   Grouping: nearest-centroid similarity, fully dynamic, no dataset dependency
│   └── templates/index.html    UI (HTML + CSS + JS, all in one file)
├── notebooks/
│   └── 01_digitization.ipynb   Visual tuning of the OCR/cleanup pipeline (loads .env)
└── documents/                  Runtime output: folders of grouped PDFs + _index.json
```
