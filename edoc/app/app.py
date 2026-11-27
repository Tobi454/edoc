"""
app.py
------
Flask backend for edoc — the document digitizer + auto-grouper.

Session (batch) state is disk-backed, not an in-memory dict -- tracked by
which files exist under app/_sessions/<id>/, so an in-progress batch
survives the Flask process restarting mid-batch.

OCR (ocr_utils.py) uses Qwen 3.8 27B via Groq's API -- requires
GROQ_API_KEY, loaded here from a .env file in the project root (see
README for setup).

Endpoints
---------
POST /api/session/start                 -> create a new empty batch, returns session_id
POST /api/session/<id>/add              -> add one uploaded image to batch
GET  /api/session/<id>/pages            -> list pages currently in batch
POST /api/session/<id>/finish           -> run digitization + grouping on the whole batch
GET  /api/folders                       -> list all folders and their documents
GET  /api/folders/<folder>/download     -> zip + download one folder
GET  /api/download/all                  -> zip + download everything
GET  /api/document/<folder>/<doc_id>/<fmt>  -> download a single document (fmt: pdf or txt)
"""

# Must run before importing anything that reads GROQ_API_KEY (ocr_utils.py
# reads it lazily on first use, but loading .env here, first, guarantees
# it's already in os.environ by the time anything needs it).
from dotenv import load_dotenv
load_dotenv()

import os
import re
import uuid
import shutil
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS

from utils.ocr_utils import digitize_batch
from utils.grouping_utils import assign_document_to_folder, list_folders, zip_folder, zip_all

BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "documents")
SESSIONS_DIR = os.path.join(os.path.dirname(__file__), "_sessions")
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(SESSIONS_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "heic"}


def session_dir_path(session_id):
    return os.path.join(SESSIONS_DIR, session_id)


def session_exists(session_id):
    return os.path.isdir(session_dir_path(session_id))


def session_page_paths(session_id):
    d = session_dir_path(session_id)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d))


def next_doc_id():
    # Sequential "Document_1", "Document_2", ... instead of a random hash.
    highest = 0
    if os.path.isdir(BASE_DIR):
        for folder in os.listdir(BASE_DIR):
            folder_path = os.path.join(BASE_DIR, folder)
            if not os.path.isdir(folder_path):
                continue
            for f in os.listdir(folder_path):
                m = re.match(r"Document_(\d+)\.pdf$", f)
                if m:
                    highest = max(highest, int(m.group(1)))
    return f"Document_{highest + 1}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/session/start", methods=["POST"])
def start_session():
    session_id = uuid.uuid4().hex[:12]
    os.makedirs(session_dir_path(session_id), exist_ok=True)
    return jsonify({"session_id": session_id})


@app.route("/api/session/<session_id>/add", methods=["POST"])
def add_to_session(session_id):
    if not session_exists(session_id):
        return jsonify({"error": "unknown session"}), 404
    if "file" not in request.files:
        return jsonify({"error": "no file provided"}), 400

    f = request.files["file"]
    ext = os.path.splitext(f.filename)[1].lstrip(".").lower() or "jpg"
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"unsupported file type: .{ext}"}), 400

    page_index = len(session_page_paths(session_id))
    dest = os.path.join(session_dir_path(session_id), f"page_{page_index:03d}.{ext}")
    f.save(dest)

    return jsonify({"session_id": session_id, "pages_so_far": len(session_page_paths(session_id))})


@app.route("/api/session/<session_id>/pages", methods=["GET"])
def session_pages(session_id):
    if not session_exists(session_id):
        return jsonify({"error": "unknown session"}), 404
    return jsonify({"pages": [os.path.basename(p) for p in session_page_paths(session_id)]})


@app.route("/api/session/<session_id>/finish", methods=["POST"])
def finish_session(session_id):
    image_paths = session_page_paths(session_id)
    if not session_exists(session_id) or not image_paths:
        return jsonify({"error": "session empty or unknown"}), 400

    doc_id = next_doc_id()
    digitized = digitize_batch(image_paths, doc_id, BASE_DIR)
    folder_name, score = assign_document_to_folder(BASE_DIR, doc_id, digitized["text"])

    shutil.rmtree(session_dir_path(session_id), ignore_errors=True)

    return jsonify({
        "doc_id": doc_id,
        "folder": folder_name,
        "similarity": round(score, 3),
        "num_pages": digitized["num_pages"],
        "accuracy": digitized["accuracy"],
    })


@app.route("/api/folders", methods=["GET"])
def get_folders():
    return jsonify(list_folders(BASE_DIR))


@app.route("/api/folders/<folder>/download", methods=["GET"])
def download_folder(folder):
    tmp_zip = os.path.join(SESSIONS_DIR, f"{folder}.zip")
    zip_folder(BASE_DIR, folder, tmp_zip)
    return send_file(tmp_zip, as_attachment=True, download_name=f"{folder}.zip")


@app.route("/api/download/all", methods=["GET"])
def download_all():
    tmp_zip = os.path.join(SESSIONS_DIR, "all_documents.zip")
    zip_all(BASE_DIR, tmp_zip)
    return send_file(tmp_zip, as_attachment=True, download_name="all_documents.zip")


@app.route("/api/document/<folder>/<doc_id>/<fmt>", methods=["GET"])
def download_document(folder, doc_id, fmt):
    if fmt not in ("pdf", "txt"):
        return jsonify({"error": "unsupported format, use pdf or txt"}), 400
    path = os.path.join(BASE_DIR, folder, f"{doc_id}.{fmt}")
    if not os.path.exists(path):
        return jsonify({"error": "not found"}), 404
    return send_file(path, as_attachment=True, download_name=f"{doc_id}.{fmt}")


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)
