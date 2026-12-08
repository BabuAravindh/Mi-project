import base64
import json
import os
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


_GEMINI_PROMPT = """You are a high-precision document and invoice extraction engine.
Analyze the attached PDF or image and return ONLY clean, easy-to-read JSON with this exact structure:
{
  "accuracy_score": 98,
  "data": {
    "Key Name": "Value"
  },
  "items": [
    { "Column Name": "Value" }
  ]
}

Strict rules:
1. "data": a single flat object of all non-table key-value fields and summary totals (e.g., Invoice No, Date, Dealer Name, Customer Name, GSTIN, Grand Total). OMIT any key whose value is empty or null.
2. "items": a single clean array of line-item objects (using the exact column names from the document). If there are no line items, return [].
3. "accuracy_score": integer 0-100 reflecting extraction confidence and arithmetic consistency.
4. Keep the JSON neat, concise, and free of raw text dumps or nested arrays of arrays.
"""


def _sanitize_gemini_payload(raw_json: dict[str, Any]) -> dict[str, Any]:
    raw_data = raw_json.get("data") if isinstance(raw_json.get("data"), dict) else {}
    cleaned_data: dict[str, str] = {}
    for k, v in raw_data.items():
        key = str(k).strip()
        val = "" if v is None else str(v).strip()
        if key and val:
            cleaned_data[key] = val

    raw_items = raw_json.get("items") if isinstance(raw_json.get("items"), list) else []
    cleaned_items: list[dict[str, str]] = []
    for row in raw_items:
        if isinstance(row, dict):
            cleaned_row = {
                str(c).strip(): ("" if val is None else str(val).strip())
                for c, val in row.items()
                if str(c).strip()
            }
            if any(cleaned_row.values()):
                cleaned_items.append(cleaned_row)

    score_raw = raw_json.get("accuracy_score", 95)
    try:
        accuracy_score = max(0, min(100, int(round(float(score_raw)))))
    except (TypeError, ValueError):
        accuracy_score = 95

    return {
        "accuracy_score": accuracy_score,
        "data": cleaned_data,
        "items": cleaned_items,
    }


def extract_with_gemini(file_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Call Gemini generateContent API to extract neat JSON with accuracy_score."""
    api_key, model = get_gemini_config()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    request_body = {
        "contents": [
            {
                "parts": [
                    {"text": _GEMINI_PROMPT},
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

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

    candidates = resp_data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates")

    parts = candidates[0].get("content", {}).get("parts") or []
    text_out = "".join(p.get("text", "") for p in parts).strip()
    if not text_out:
        raise RuntimeError("Gemini API returned empty content")

    parsed = json.loads(text_out)
    return _sanitize_gemini_payload(parsed)
