# ocr_utils.py — digitization: photo(s) -> cleaned image(s) -> OCR text -> PDF
# Uses Qwen 3.8 27B (via Groq's API) for text extraction instead of a
# dedicated OCR engine -- a vision-language model handles messy/degraded
# input and handwriting noticeably better than a classic OCR model, at
# the cost of needing an API key and network latency per page.

import os

# Must be set BEFORE cv2 import. OpenCV and PyTorch (still used by
# sentence-transformers in grouping_utils.py, in this same process) can
# deadlock each other if both load their own OpenMP runtime.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import base64
import json

import cv2
cv2.setNumThreads(1)

import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

from groq import Groq

# GROQ_API_KEY must be set as an environment variable -- never hardcode it.
#
# Model choice: Groq deprecated both Llama 4 models in 2026, so this uses
# Qwen 3.8 27B instead -- Groq's current production vision model (not
# qwen3.6-27b, which Groq flags as "preview" and can pull without notice,
# same as what just happened with Llama 4). No per-day request cap here,
# unlike free-tier Llama 4 elsewhere (e.g. OpenRouter's 50/day limit).
GROQ_MODEL = "qwen/qwen3.8-27b"
_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY environment variable is not set. "
                "Get a key from console.groq.com and put it in your .env file as: "
                "GROQ_API_KEY=your-key-here"
            )
        _client = Groq(api_key=api_key)
    return _client


# ---------------------------------------------------------------------
# 1. IMAGE PRE-PROCESSING
# ---------------------------------------------------------------------
def load_image(path_or_bytes):
    """Load an image from a filepath or raw bytes into an OpenCV (BGR) array."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(path_or_bytes)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def deskew(image_gray):
    """Estimate and correct small rotation (crooked phone photos)."""
    coords = np.column_stack(np.where(image_gray < 255))
    if coords.size == 0:
        return image_gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Deskewing should only ever fix a SMALL tilt (a few degrees, from
    # imperfect handheld photography). minAreaRect's angle is unreliable
    # for a full page of scattered text pixels and OpenCV's angle
    # convention has also changed across versions -- both can produce a
    # bogus ~90 degree "correction" that rotates an already-straight page
    # sideways. Skip the correction entirely for anything beyond a
    # genuinely small tilt rather than trust a wild angle.
    if abs(angle) > 10:
        return image_gray

    (h, w) = image_gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image_gray, M, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def find_document_contour(image):
    """
    Try to locate the 4-corner outline of a physical document/page in the
    photo, for perspective correction. Falls back to None if no clean
    quadrilateral is found (e.g. the page fills the whole frame already).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    edged = cv2.dilate(edged, None, iterations=2)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    image_area = image.shape[0] * image.shape[1]

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            # A screenshot, or a photo where the page already fills the
            # frame, has no real document edge to find. Canny/contour
            # detection can still latch onto some small internal shape
            # (a text block, a divider line) and mistake it for "the
            # document" -- warping/cropping to that tiny region throws
            # away almost everything, producing a blank output page.
            # Only trust a contour that covers a substantial share of
            # the image.
            if cv2.contourArea(approx) < 0.5 * image_area:
                continue
            return approx.reshape(4, 2)
    return None


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def four_point_warp(image, pts):
    """Perspective-correct the photographed page so it looks scanned flat."""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


MAX_IMAGE_DIM = 2200  # downscale before processing -- big win for speed,
                       # full-resolution phone photos don't help accuracy


def clean_page(image):
    # Downscale first -- modern phone photos are often needlessly huge.
    h, w = image.shape[:2]
    scale = MAX_IMAGE_DIM / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Perspective-correct -> grayscale -> denoise -> CLAHE contrast -> sharpen -> deskew
    contour = find_document_contour(image)
    working = four_point_warp(image, contour) if contour is not None else image.copy()

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=12)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)

    # "Restoration" pass -- makes faded ink, low-contrast scans, and worn
    # old documents visually clearer before the model sees them. This is
    # a lightweight sharpen (unsharp mask), not true reconstruction of
    # damaged/missing content -- that's a much harder problem out of
    # scope here -- but it genuinely helps borderline-legible pages.
    blurred = cv2.GaussianBlur(contrast, (0, 0), sigmaX=3)
    restored = cv2.addWeighted(contrast, 1.5, blurred, -0.5, 0)

    deskewed = deskew(restored)
    return deskewed


# ---------------------------------------------------------------------
# 2. OCR (Qwen 3.8 27B via Groq)
# ---------------------------------------------------------------------
OCR_PROMPT = """You are transcribing a photographed or scanned document page.

Carefully read every line of text in the image, top to bottom, left to right,
exactly as it appears. Do your best even if the text is faded, low-contrast,
handwritten, or from an old/worn document -- transcribe your best reading
rather than skipping unclear sections.

Respond with ONLY a JSON object, no other text, in exactly this shape:
{"text": "<the full transcribed text, with line breaks as \\n>", "confidence": <integer 0-100>}

"confidence" is YOUR estimate of how accurately you read this page overall
(100 = perfectly clear and certain, 50 = partially legible/uncertain in
places, 0 = mostly illegible)."""


def _encode_image_b64(image_gray):
    ok, buf = cv2.imencode(".jpg", image_gray, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode image for the API")
    return base64.b64encode(buf).decode("utf-8")


def ocr_page(clean_image):
    """Sends one cleaned page to Qwen 3.8 27B and returns (text, confidence).
    confidence is the model's own 0-100 self-estimate, or None if the
    response couldn't be parsed."""
    b64 = _encode_image_b64(clean_image)
    client = get_client()

    response = None
    for attempt in range(2):  # one retry for transient API/network errors
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.1,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
            )
            break
        except Exception as e:
            if attempt == 1:
                raise
            print(f"[ocr_page] API call failed ({e}), retrying once...")

    content = response.choices[0].message.content.strip()

    # Model is asked for pure JSON but may wrap it in ```json fences or
    # add stray text -- extract the JSON object defensively.
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        data = None
        if start != -1 and end != -1:
            try:
                data = json.loads(content[start:end + 1])
            except json.JSONDecodeError:
                data = None

    if data is None:
        # Couldn't parse JSON at all -- fall back to the raw response as
        # the text, with unknown confidence, rather than losing the page.
        return content, None

    text = data.get("text", "")
    confidence = data.get("confidence")
    try:
        confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        confidence = None

    return text.strip(), confidence


# ---------------------------------------------------------------------
# 3. BATCH -> DOCUMENT
# ---------------------------------------------------------------------
def digitize_batch(image_paths_or_bytes, doc_id, output_dir):
    # Takes ALL images belonging to ONE document (a single upload batch)
    # and produces output_dir/<doc_id>.pdf + .txt
    os.makedirs(output_dir, exist_ok=True)

    page_texts = []
    page_confidences = []
    pdf_path = os.path.join(output_dir, f"{doc_id}.pdf")
    c = canvas.Canvas(pdf_path, pagesize=A4)
    page_w, page_h = A4

    for raw in image_paths_or_bytes:
        img = load_image(raw)
        clean = clean_page(img)
        text, confidence = ocr_page(clean)
        page_texts.append(text)
        if confidence is not None:
            page_confidences.append(confidence)

        pil_clean = Image.fromarray(clean).convert("RGB")
        img_reader = ImageReader(pil_clean)
        iw, ih = pil_clean.size
        scale = min(page_w / iw, page_h / ih)
        draw_w, draw_h = iw * scale, ih * scale
        x = (page_w - draw_w) / 2
        y = (page_h - draw_h) / 2
        c.drawImage(img_reader, x, y, width=draw_w, height=draw_h)
        c.showPage()

    c.save()

    full_text = "\n\n----- PAGE BREAK -----\n\n".join(page_texts)
    txt_path = os.path.join(output_dir, f"{doc_id}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    avg_confidence = round(sum(page_confidences) / len(page_confidences), 1) if page_confidences else None

    return {
        "doc_id": doc_id,
        "pdf_path": pdf_path,
        "txt_path": txt_path,
        "text": full_text,
        "num_pages": len(page_texts),
        "accuracy": avg_confidence,  # 0-100, or None if the model never returned a usable confidence
    }
