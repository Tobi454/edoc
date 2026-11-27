# grouping_utils.py — groups documents into folders via nearest-centroid similarity
# No trained/saved ML model. Embed text -> compare to folder centroids -> join closest
# or create new folder. Every folder starts from real uploaded content --
# no pre-seeded categories, no dataset dependency.

import os
import json
import shutil
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDER_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.45   # tune this directly if folders merge too easily or split too often
INDEX_FILENAME = "_index.json"

_embedder = None


def get_embedder():
    """Loads the pretrained sentence-embedding model once and reuses it.
    Nothing here is trained — this is inference-only, same model
    published by sentence-transformers, used as-is."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDER_NAME)
    return _embedder


def embed(text):
    return np.array(get_embedder().encode(text))


# ---------------------------------------------------------------------
# INDEX (folder <-> centroid) PERSISTENCE
# ---------------------------------------------------------------------
def load_index(base_dir):
    path = os.path.join(base_dir, INDEX_FILENAME)
    if not os.path.exists(path):
        return {"folders": {}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_index(base_dir, index):
    path = os.path.join(base_dir, INDEX_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)


def _top_keywords(text, n=3):
    """Cheap auto-naming for a brand new folder: pick the n most
    frequent meaningful words in the document."""
    import re
    from collections import Counter
    stop = {"the", "and", "for", "with", "this", "that", "from", "have",
            "has", "are", "was", "were", "you", "your", "our", "will",
            "shall", "not", "page", "break"}
    words = [w for w in re.findall(r"[a-zA-Z]{4,}", text.lower()) if w not in stop]
    common = [w for w, _ in Counter(words).most_common(n)]
    return " ".join(common) if common else "General"


# ---------------------------------------------------------------------
# MAIN ENTRY POINT — called by app.py for every finished upload batch
# ---------------------------------------------------------------------
def assign_document_to_folder(base_dir, doc_id, text, threshold=SIMILARITY_THRESHOLD):
    """
    Embeds the document, compares it to every existing folder's centroid,
    and either joins the closest one or creates a new folder. Moves the
    document's PDF/TXT into that folder and returns (folder_name, score).
    """
    os.makedirs(base_dir, exist_ok=True)
    index = load_index(base_dir)
    folders = index["folders"]

    new_vec = embed(text)

    best_folder, best_score = None, -1.0
    for fname, meta in folders.items():
        centroid = np.array(meta["centroid"])
        if centroid.shape != new_vec.shape:
            continue  # ignore stale entries from a different embedding model
        score = cosine_similarity([new_vec], [centroid])[0][0]
        if score > best_score:
            best_folder, best_score = fname, score

    if best_folder is not None and best_score >= threshold:
        folder_name = best_folder
        meta = folders[folder_name]
        n = meta["doc_count"]
        old_centroid = np.array(meta["centroid"])
        meta["centroid"] = ((old_centroid * n + new_vec) / (n + 1)).tolist()
        meta["doc_count"] = n + 1
    else:
        folder_name = _top_keywords(text)
        base_name, i = folder_name, 2
        while folder_name in folders:
            folder_name = f"{base_name} {i}"
            i += 1
        folders[folder_name] = {"centroid": new_vec.tolist(), "doc_count": 1}
        best_score = 1.0

    save_index(base_dir, index)

    folder_path = os.path.join(base_dir, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    for ext in ("pdf", "txt"):
        src = os.path.join(base_dir, f"{doc_id}.{ext}")
        if os.path.exists(src):
            shutil.move(src, os.path.join(folder_path, f"{doc_id}.{ext}"))

    return folder_name, float(best_score)


# ---------------------------------------------------------------------
# BROWSING / DOWNLOAD HELPERS (used by app.py)
# ---------------------------------------------------------------------
def list_folders(base_dir):
    # Returns {folder_name: [doc_id, ...]}
    if not os.path.isdir(base_dir):
        return {}
    result = {}
    for fname in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, fname)
        if not os.path.isdir(folder_path):
            continue
        result[fname] = sorted(
            f.rsplit(".", 1)[0] for f in os.listdir(folder_path) if f.endswith(".pdf")
        )
    return result


def zip_folder(base_dir, folder_name, dest_zip_path):
    folder_path = os.path.join(base_dir, folder_name)
    shutil.make_archive(dest_zip_path.replace(".zip", ""), "zip", folder_path)
    return dest_zip_path


def zip_all(base_dir, dest_zip_path):
    shutil.make_archive(dest_zip_path.replace(".zip", ""), "zip", base_dir)
    return dest_zip_path
