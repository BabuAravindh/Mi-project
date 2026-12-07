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


_GEMINI_PROMPT = """You are a precise document and invoice extraction engine.
Analyze the attached image or PDF (which may be noisy, skewed, or a multi-layout document with tables, grids, or key-value fields).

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
2. "tables" must be an array of tables, where each table is an array of objects mapping exact "Column Name" to "Cell Value" strings. Keep all columns present in each row.
3. "accuracy_score" must be an integer from 0 to 100 estimating your extraction confidence based on image/text clarity, completeness, and numeric consistency.
4. "raw_text" should contain the readable plain text transcription of the document.
"""


def _sanitize_gemini_payload(raw_json: dict[str, Any]) -> dict[str, Any]:
    raw_data = raw_json.get("data") if isinstance(raw_json.get("data"), dict) else {}
    cleaned_data: dict[str, str] = {}
    for k, v in raw_data.items():
        key = str(k).strip()
        val = "" if v is None else str(v).strip()
        if key and val:
            cleaned_data[key] = val

    raw_tables = raw_json.get("tables") if isinstance(raw_json.get("tables"), list) else []
    cleaned_tables: list[list[dict[str, str]]] = []
    for table in raw_tables:
        if not isinstance(table, list):
            continue
        rows_out: list[dict[str, str]] = []
        for row in table:
            if isinstance(row, dict):
                rows_out.append({str(c): ("" if val is None else str(val)) for c, val in row.items()})
        if rows_out:
            cleaned_tables.append(rows_out)

    score_raw = raw_json.get("accuracy_score", 85)
    try:
        accuracy_score = max(0, min(100, int(round(float(score_raw)))))
    except (TypeError, ValueError):
        accuracy_score = 85

    return {
        "data": cleaned_data,
        "tables": cleaned_tables,
        "accuracy_score": accuracy_score,
        "raw_text": str(raw_json.get("raw_text") or "").strip(),
    }


def extract_with_gemini(file_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Call Gemini generateContent API to extract structured data, tables, and accuracy score."""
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
            "temperature": 0.1,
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
    sanitized = _sanitize_gemini_payload(parsed)
    sanitized["extractor"] = model
    return sanitized
