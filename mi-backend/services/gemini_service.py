import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _load_dotenv() -> None:
    """Load key=value pairs from mi-backend/.env into os.environ if not already set."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_gemini_config() -> tuple[str | None, str]:
    _load_dotenv()
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or None
    model = (os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    return api_key, model


_IMAGE_PROMPT = """You are a precise document and invoice extraction engine.
Analyze the attached image (a photo of a document, which may be noisy, skewed, glare-affected, or at an angle,
with tables, grids, or key-value fields).

Return ONLY valid JSON with this exact structure:
{
  "data": {
    "Key Name": "Value"
  },
  "tables": [
    [
      { "Column Name": "Cell Value" }
    ]
  ],
  "accuracy_score": 0,
  "raw_text": ""
}

Strict rules:
1. "data" must be a single flat JSON object of non-table key-value pairs. OMIT any key that has no value, is empty, or is null.
2. "data" must contain ONLY genuine field:value pairs (e.g. "Invoice No": "12345", "Customer Name": "John Doe"). DO NOT include document titles, section headings, letterhead/banner text, decorative labels, or any text that has no associated value (e.g. do not add keys like "Title": "TAX INVOICE" or "Heading": "ORIGINAL FOR RECIPIENT").
3. "tables" must be an array of tables, where each table is an array of objects mapping exact "Column Name" to "Cell Value" strings. Keep all columns present in each row.
4. Every row in a table must be a distinct record. If the same line item appears more than once with identical values, include it only once.
5. "accuracy_score" must be an integer from 0 to 100 estimating your extraction confidence based on image/text clarity, completeness, and numeric consistency.
6. "raw_text" should contain the full readable plain text transcription of the document, including titles and headings (this field is the only place titles/headings belong).
"""

_PDF_PROMPT = """You are a precise document and invoice extraction engine.
Analyze the attached PDF (digital or scanned, possibly multi-page, with tables, grids, or key-value fields).

Return ONLY valid JSON with this exact structure:
{
  "data": {
    "Key Name": "Value"
  },
  "items": [
    { "Column Name": "Value" }
  ],
  "accuracy_score": 0,
  "raw_text": ""
}

Strict rules:
1. "data" must be a single flat JSON object of all non-table key-value fields and summary totals (e.g. Invoice No, Date, Dealer Name, Customer Name, GSTIN, Grand Total). OMIT any key that has no value, is empty, or is null.
2. "data" must contain ONLY genuine field:value pairs. DO NOT include document titles, section headings, letterhead/banner text, or decorative labels (e.g. do not add keys like "Title": "TAX INVOICE").
3. "items" must be a single flat array of line-item objects using the exact column names from the document's table. If there are no line items, return []. Every item must be a distinct record; if the same line item is repeated with identical values, include it only once.
4. "accuracy_score" must be an integer from 0 to 100 estimating your extraction confidence based on text clarity, completeness, and arithmetic consistency.
5. "raw_text" should contain the full readable plain text transcription of the document, including titles and headings (this field is the only place titles/headings belong).
"""


def _clean_flat_object(raw_data: Any) -> dict[str, str]:
    """Clean a flat key:value object, dropping empty keys/values and cross-key duplicate values."""
    if not isinstance(raw_data, dict):
        return {}
    cleaned: dict[str, str] = {}
    seen_values: set[str] = set()
    for k, v in raw_data.items():
        key = str(k).strip()
        val = "" if v is None else str(v).strip()
        if not key or not val:
            continue
        val_norm = val.lower()
        if val_norm in seen_values:
            continue
        seen_values.add(val_norm)
        cleaned[key] = val
    return cleaned


def _dedupe_rows(rows: list[Any]) -> list[dict[str, str]]:
    """Clean a list of row objects, dropping non-dict rows, empty rows, and exact duplicate rows."""
    rows_out: list[dict[str, str]] = []
    seen_rows: set[tuple[tuple[str, str], ...]] = set()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        row_out = {
            str(c).strip(): ("" if val is None else str(val).strip())
            for c, val in row.items()
            if str(c).strip()
        }
        if not any(row_out.values()):
            continue
        row_key = tuple(sorted(row_out.items()))
        if row_key in seen_rows:
            continue
        seen_rows.add(row_key)
        rows_out.append(row_out)
    return rows_out


def _clean_accuracy_score(raw_json: dict[str, Any]) -> int:
    score_raw = raw_json.get("accuracy_score", 85)
    try:
        return max(0, min(100, int(round(float(score_raw)))))
    except (TypeError, ValueError):
        return 85


def _sanitize_image_payload(raw_json: dict[str, Any]) -> dict[str, Any]:
    """Sanitize the image schema: data + tables (array of tables) + raw_text."""
    cleaned_tables: list[list[dict[str, str]]] = []
    for table in raw_json.get("tables") if isinstance(raw_json.get("tables"), list) else []:
        if not isinstance(table, list):
            continue
        rows_out = _dedupe_rows(table)
        if rows_out:
            cleaned_tables.append(rows_out)

    return {
        "data": _clean_flat_object(raw_json.get("data")),
        "tables": cleaned_tables,
        "accuracy_score": _clean_accuracy_score(raw_json),
        "raw_text": str(raw_json.get("raw_text") or "").strip(),
    }


def _sanitize_pdf_payload(raw_json: dict[str, Any]) -> dict[str, Any]:
    """Sanitize the PDF schema: data + items (single flat array), normalized to the
    same {data, tables, accuracy_score, raw_text} shape so ocr_service.py and the
    frontend can consume PDF and image results identically, even though the Gemini
    prompt/schema used to produce them differs per media type.
    """
    cleaned_items = _dedupe_rows(raw_json.get("items") if isinstance(raw_json.get("items"), list) else [])

    return {
        "data": _clean_flat_object(raw_json.get("data")),
        "tables": [cleaned_items] if cleaned_items else [],
        "accuracy_score": _clean_accuracy_score(raw_json),
        "raw_text": str(raw_json.get("raw_text") or "").strip(),
    }


_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 2
_RETRY_BACKOFF_SECONDS = 2.0


def _call_gemini_once(file_bytes: bytes, mime_type: str, api_key: str, model: str, prompt: str) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    request_body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(file_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini_with_retry(file_bytes: bytes, mime_type: str, api_key: str, model: str, prompt: str) -> dict[str, Any]:
    """Call Gemini generateContent, retrying transient errors (429/500/502/503/504).

    Without this, a single transient error would silently degrade extraction
    quality by falling back to the local Tesseract/OpenCV path.
    """
    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return _call_gemini_once(file_bytes, mime_type, api_key, model, prompt)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            last_error = RuntimeError(f"Gemini API HTTP {exc.code}: {detail}")
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt == _MAX_RETRIES - 1:
                raise last_error from exc
            time.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))
    raise last_error  # pragma: no cover - loop always returns or raises above


def _extract_text_from_response(resp_data: dict[str, Any]) -> dict[str, Any]:
    candidates = resp_data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates")

    parts = candidates[0].get("content", {}).get("parts") or []
    text_out = "".join(p.get("text", "") for p in parts).strip()
    if not text_out:
        raise RuntimeError("Gemini API returned empty content")

    return json.loads(text_out)


def extract_image_with_gemini(file_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Extract structured data from a phone photo / image using the tables+raw_text schema."""
    api_key, model = get_gemini_config()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    resp_data = _call_gemini_with_retry(file_bytes, mime_type, api_key, model, _IMAGE_PROMPT)
    parsed = _extract_text_from_response(resp_data)
    sanitized = _sanitize_image_payload(parsed)
    sanitized["extractor"] = model
    return sanitized


def extract_pdf_with_gemini(file_bytes: bytes, mime_type: str = "application/pdf") -> dict[str, Any]:
    """Extract structured data from a digital/scanned PDF using a flat items-array schema."""
    api_key, model = get_gemini_config()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    resp_data = _call_gemini_with_retry(file_bytes, mime_type, api_key, model, _PDF_PROMPT)
    parsed = _extract_text_from_response(resp_data)
    sanitized = _sanitize_pdf_payload(parsed)
    sanitized["extractor"] = model
    return sanitized


def extract_with_gemini(file_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Dispatch to the PDF or image extraction path based on mime_type.

    PDFs and photos use deliberately different prompts/schemas (flat "items" array
    for PDFs vs grouped "tables" for photos) since they come from different ocr_service.py
    code paths (process_pdf_bytes vs process_image_bytes) and have different structure.
    """
    if mime_type == "application/pdf":
        return extract_pdf_with_gemini(file_bytes, mime_type)
    return extract_image_with_gemini(file_bytes, mime_type)
