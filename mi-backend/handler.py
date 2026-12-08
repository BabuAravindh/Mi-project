import base64
import json
import os

import pytesseract

from services.invoice_service import prepare_invoice_records
from services.ocr_service import extract_document_payload

# Auto-detect Tesseract on Windows if not in PATH
_WIN_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.name == "nt" and os.path.exists(_WIN_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = _WIN_TESSERACT

MAX_FILE_BYTES = 4 * 1024 * 1024  # Keep base64 requests under AWS Lambda's 6 MB sync limit

_CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
}


def _response(status_code: int, payload: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": _CORS_HEADERS,
        "body": json.dumps(payload),
    }


def _parse_event_body(event: dict) -> dict:
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    return json.loads(raw)


def hello(event, context):
    return _response(200, {"message": "Backend is running"})


def ocr(event, context):
    """Extract structured document JSON from a base64-encoded image or PDF."""
    try:
        body = _parse_event_body(event)
        file_b64 = body.get("file") or body.get("image")
        if not file_b64:
            return _response(400, {"error": "Missing 'file' or 'image' field (base64 string)"})

        is_pdf = "application/pdf" in file_b64[:60].lower() or body.get("mimeType") == "application/pdf"
        explicit_mime = body.get("mimeType")
        if not explicit_mime and file_b64.startswith("data:") and ";" in file_b64[:60]:
            explicit_mime = file_b64.split(";", 1)[0].replace("data:", "", 1)
        if "," in file_b64:
            file_b64 = file_b64.split(",", 1)[1]

        file_bytes = base64.b64decode(file_b64)
        if len(file_bytes) > MAX_FILE_BYTES:
            return _response(413, {"error": "File is larger than 4 MB limit"})

        if file_bytes[:4] == b"%PDF":
            is_pdf = True

        result = extract_document_payload(file_bytes, is_pdf=is_pdf, mime_type=explicit_mime)
        return _response(200, result)
    except ValueError as exc:
        return _response(400, {"error": str(exc)})
    except Exception as exc:
        return _response(500, {"error": str(exc)})


def save_invoice(event, context):
    """Validate and structure edited document data for PostgreSQL persistence."""
    try:
        body = _parse_event_body(event)
        prepared = prepare_invoice_records(body)
        return _response(201, prepared)
    except ValueError as exc:
        return _response(400, {"error": str(exc)})
    except Exception as exc:
        return _response(500, {"error": str(exc)})
