import io
import re
from typing import Any

import pymupdf
from PIL import Image, ImageFilter, ImageOps
import pytesseract

from services.gemini_service import extract_with_gemini, get_gemini_config

try:
    import pdfplumber

    _HAS_PDFPLUMBER = True
except ImportError:
    pdfplumber = None
    _HAS_PDFPLUMBER = False

try:
    import cv2
    import numpy as np

    _HAS_CV2 = True
except ImportError:
    cv2 = None
    np = None
    _HAS_CV2 = False


def _deskew_cv2(gray: "np.ndarray") -> "np.ndarray":
    """Estimate small skew angle and rotate image to straighten text lines."""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.3 or abs(angle) > 15.0:
        return gray

    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_image(image: Image.Image) -> Image.Image:
    """Normalize orientation, upscale, denoise, deskew, and binarize noisy photos for OCR."""
    img = ImageOps.exif_transpose(image)

    if not _HAS_CV2:
        gray = img.convert("L")
        gray = ImageOps.autocontrast(gray, cutoff=1)
        if gray.width < 2000:
            gray = gray.resize((gray.width * 2, gray.height * 2), Image.Resampling.LANCZOS)
        return gray.filter(ImageFilter.SHARPEN)

    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if gray.shape[1] < 2000:
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    deskewed = _deskew_cv2(denoised)
    adaptive = cv2.adaptiveThreshold(
        deskewed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return Image.fromarray(adaptive)


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^0-9.]", "", str(value).replace(",", ""))
    if not cleaned or cleaned.count(".") > 1:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _words_from_tesseract(word_data: dict) -> list[dict]:
    words = []
    for i in range(len(word_data["text"])):
        text = (word_data["text"][i] or "").strip()
        if not text:
            continue
        words.append(
            {
                "text": text,
                "left": float(word_data["left"][i]),
                "top": float(word_data["top"][i]),
                "width": float(max(word_data["width"][i], 1)),
                "height": float(max(word_data["height"][i], 1)),
            }
        )
    return words


def _words_from_pdf_page(page: pymupdf.Page) -> list[dict]:
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        words.append(
            {
                "text": cleaned,
                "left": float(x0),
                "top": float(y0),
                "width": float(max(x1 - x0, 1.0)),
                "height": float(max(y1 - y0, 1.0)),
            }
        )
    return words


def _words_from_pdfplumber_page(page: Any) -> list[dict]:
    words = []
    for w in page.extract_words() or []:
        cleaned = (w.get("text") or "").strip()
        if not cleaned:
            continue
        x0 = float(w.get("x0", 0.0))
        x1 = float(w.get("x1", x0 + 1.0))
        top = float(w.get("top", 0.0))
        bottom = float(w.get("bottom", top + 1.0))
        words.append(
            {
                "text": cleaned,
                "left": x0,
                "top": top,
                "width": max(x1 - x0, 1.0),
                "height": max(bottom - top, 1.0),
            }
        )
    return words


def _convert_pdfplumber_tables(raw_tables: list[list[list[str | None]]]) -> list[list[dict[str, str]]]:
    """Convert pdfplumber's 2D cell grids into arrays of {column_name: value} objects."""
    converted: list[list[dict[str, str]]] = []
    for raw_table in raw_tables or []:
        if not raw_table or len(raw_table) < 2:
            continue
        header_cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in raw_table[0]]
        if not any(header_cells):
            continue

        col_names = [
            name if name else f"Column_{idx + 1}" for idx, name in enumerate(header_cells)
        ]
        rows_out: list[dict[str, str]] = []
        for raw_row in raw_table[1:]:
            row_obj: dict[str, str] = {}
            non_empty = 0
            for idx, col in enumerate(col_names):
                cell = raw_row[idx] if idx < len(raw_row) else ""
                cleaned_val = re.sub(r"\s+", " ", (cell or "")).strip()
                if cleaned_val:
                    non_empty += 1
                row_obj[col] = cleaned_val
            if non_empty >= 2:
                rows_out.append(row_obj)

        if rows_out:
            converted.append(rows_out)
    return converted


def _group_words_into_rows(words: list[dict]) -> list[list[dict]]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: w["top"])
    rows: list[list[dict]] = []
    row_y: list[float] = []
    for w in ordered:
        cy = w["top"] + w["height"] / 2.0
        if not rows or abs(cy - row_y[-1]) > max(6.0, w["height"] * 0.7):
            rows.append([w])
            row_y.append(cy)
        else:
            rows[-1].append(w)
            row_y[-1] = sum(item["top"] + item["height"] / 2.0 for item in rows[-1]) / len(rows[-1])
    return [sorted(r, key=lambda w: w["left"]) for r in rows]


def _cluster_header_columns(header_row: list[dict]) -> list[tuple[str, float]]:
    """Group nearby header words on the same row into column headers with x-centers."""
    if not header_row:
        return []
    avg_h = sum(w["height"] for w in header_row) / len(header_row)
    gap_threshold = max(12.0, avg_h * 1.4)

    groups: list[list[dict]] = [[header_row[0]]]
    for w in header_row[1:]:
        prev = groups[-1][-1]
        prev_right = prev["left"] + prev["width"]
        if w["left"] - prev_right <= gap_threshold:
            groups[-1].append(w)
        else:
            groups.append([w])

    columns: list[tuple[str, float]] = []
    for grp in groups:
        label = " ".join(item["text"] for item in grp).strip()
        center_x = sum(item["left"] + item["width"] / 2.0 for item in grp) / len(grp)
        columns.append((label, center_x))
    return columns


_TABLE_HEADER_KEYWORDS = re.compile(
    r"\b(sn|s\.?no|sr\.?no|part\s*no|partno|part\s*name|item|description|hsn|sac|qty|quantity|"
    r"mrp|rate|price|amount|amt|total|taxable|cgst|sgst|igst|cess|tax\s*category)\b",
    re.IGNORECASE,
)


def extract_tables_and_row_indices(words: list[dict]) -> tuple[list[list[dict[str, str]]], set[int]]:
    """Extract tables as an array of arrays of {column_name: value} objects."""
    rows = _group_words_into_rows(words)
    if not rows:
        return [], set()

    tables: list[list[dict[str, str]]] = []
    table_row_indices: set[int] = set()
    idx = 0

    while idx < len(rows):
        row = rows[idx]
        joined = " ".join(w["text"] for w in row)
        keyword_hits = len(_TABLE_HEADER_KEYWORDS.findall(joined))
        if keyword_hits >= 2 and ":" not in joined:
            col_defs = _cluster_header_columns(row)
            if len(col_defs) >= 3:
                col_names = [c[0] for c in col_defs]
                col_centers = [c[1] for c in col_defs]
                table_rows: list[dict[str, str]] = []
                header_idx = idx
                prev_row_bottom: float | None = None
                idx += 1

                while idx < len(rows):
                    data_row = rows[idx]
                    data_joined = " ".join(w["text"] for w in data_row)
                    if len(_TABLE_HEADER_KEYWORDS.findall(data_joined)) >= 3 and ":" not in data_joined:
                        break
                    if re.search(r"AUTHORISED\s+SIGNATURE|Rupees\s*:", data_joined, re.IGNORECASE):
                        break

                    bucket: dict[str, list[str]] = {name: [] for name in col_names}
                    for w in data_row:
                        wx = w["left"] + w["width"] / 2.0
                        nearest_i = min(range(len(col_centers)), key=lambda ci: abs(col_centers[ci] - wx))
                        bucket[col_names[nearest_i]].append(w["text"])

                    populated = sum(1 for v in bucket.values() if v)
                    row_top = min(w["top"] for w in data_row)
                    row_bottom = max(w["top"] + w["height"] for w in data_row)
                    avg_h = sum(w["height"] for w in data_row) / len(data_row)

                    if populated >= 2:
                        row_obj = {col: " ".join(bucket[col]).strip() for col in col_names}
                        table_rows.append(row_obj)
                        table_row_indices.add(idx)
                        prev_row_bottom = row_bottom
                    elif (
                        populated == 1
                        and table_rows
                        and ":" not in data_joined
                        and prev_row_bottom is not None
                        and (row_top - prev_row_bottom) <= max(14.0, avg_h * 1.8)
                    ):
                        # Merge wrapped multi-line cell text into the previous row
                        for col in col_names:
                            if bucket[col]:
                                extra = " ".join(bucket[col]).strip()
                                sep = " " if extra.startswith("&") or not table_rows[-1][col] else " "
                                table_rows[-1][col] = f"{table_rows[-1][col]}{sep}{extra}".strip()
                        table_row_indices.add(idx)
                        prev_row_bottom = row_bottom
                    idx += 1

                if table_rows:
                    table_row_indices.add(header_idx)
                    tables.append(table_rows)
                continue
        idx += 1

    return tables, table_row_indices


_KV_KEY_PATTERN = re.compile(r"(?:^|\s{2,})([A-Za-z][A-Za-z0-9 /&()._-]{1,35}?)\s*:\s*")


def extract_non_table_object(rows: list[list[dict]], table_row_indices: set[int]) -> dict[str, str]:
    """Extract non-table key: value pairs into a single object, omitting keys without values."""
    result: dict[str, str] = {}
    last_key: str | None = None
    last_bottom: float | None = None

    for idx, row in enumerate(rows):
        if idx in table_row_indices:
            last_key = None
            last_bottom = None
            continue
        line = " ".join(w["text"] for w in row).strip()
        if not line:
            continue

        row_top = min(w["top"] for w in row)
        row_bottom = max(w["top"] + w["height"] for w in row)
        avg_h = sum(w["height"] for w in row) / len(row)

        if ":" not in line:
            if (
                last_key
                and last_bottom is not None
                and (row_top - last_bottom) <= max(16.0, avg_h * 2.0)
                and not re.search(r"TAX\s+INVOICE|ORIGINAL|AUTHORISED\s+SIGNATURE", line, re.IGNORECASE)
            ):
                result[last_key] = f"{result[last_key]} {line}".strip()
                last_bottom = row_bottom
            else:
                last_key = None
                last_bottom = None
            continue

        matches = list(_KV_KEY_PATTERN.finditer(line))
        if not matches:
            last_key = None
            last_bottom = None
            continue

        row_last_key: str | None = None
        for mi, match in enumerate(matches):
            key = re.sub(r"\s+", " ", match.group(1)).strip()
            val_start = match.end()
            val_end = matches[mi + 1].start() if mi + 1 < len(matches) else len(line)
            value = re.sub(r"\s+", " ", line[val_start:val_end]).strip()
            if key and value:
                result[key] = value
                row_last_key = key
        last_key = row_last_key if len(matches) == 1 else None
        last_bottom = row_bottom if last_key else None

    return result


def process_image_bytes(image_bytes: bytes) -> tuple[str, dict[str, str], list[list[dict[str, str]]]]:
    raw_image = Image.open(io.BytesIO(image_bytes))
    image = preprocess_image(raw_image)
    raw_text = pytesseract.image_to_string(image, config="--psm 6")
    word_data = pytesseract.image_to_data(
        image, config="--psm 6", output_type=pytesseract.Output.DICT
    )
    words = _words_from_tesseract(word_data)
    rows = _group_words_into_rows(words)
    tables, table_row_indices = extract_tables_and_row_indices(words)
    non_table_data = extract_non_table_object(rows, table_row_indices)
    return raw_text, non_table_data, tables


def process_pdf_bytes(pdf_bytes: bytes) -> tuple[str, dict[str, str], list[list[dict[str, str]]], str]:
    """Extract text and tables from digital PDFs with pdfplumber (fallback pymupdf), and OCR scanned pages."""
    fitz_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    plumber_doc = pdfplumber.open(io.BytesIO(pdf_bytes)) if _HAS_PDFPLUMBER else None

    page_texts: list[str] = []
    merged_data: dict[str, str] = {}
    all_tables: list[list[dict[str, str]]] = []
    engines_used: set[str] = set()

    try:
        for page_idx, fitz_page in enumerate(fitz_doc):
            plumber_page = plumber_doc.pages[page_idx] if plumber_doc else None
            page_text = (
                (plumber_page.extract_text() or "").strip()
                if plumber_page is not None
                else (fitz_page.get_text("text") or "").strip()
            )

            if len(page_text) >= 40:
                page_texts.append(page_text)
                if plumber_page is not None:
                    engines_used.add("pdfplumber")
                    words = _words_from_pdfplumber_page(plumber_page)
                    rows = _group_words_into_rows(words)
                    plumber_tables = _convert_pdfplumber_tables(plumber_page.extract_tables() or [])
                    coord_tables, table_row_indices = extract_tables_and_row_indices(words)
                    tables = plumber_tables if plumber_tables else coord_tables
                    page_data = extract_non_table_object(rows, table_row_indices)
                else:
                    engines_used.add("pymupdf")
                    words = _words_from_pdf_page(fitz_page)
                    rows = _group_words_into_rows(words)
                    tables, table_row_indices = extract_tables_and_row_indices(words)
                    page_data = extract_non_table_object(rows, table_row_indices)
            else:
                engines_used.add("opencv+tesseract")
                pix = fitz_page.get_pixmap(dpi=200)
                ocr_text, page_data, tables = process_image_bytes(pix.tobytes("png"))
                page_texts.append(ocr_text.strip())

            for k, v in page_data.items():
                if k not in merged_data and v:
                    merged_data[k] = v
            all_tables.extend(tables)
    finally:
        if plumber_doc is not None:
            plumber_doc.close()

    engine_label = "+".join(sorted(engines_used)) if engines_used else "pdfplumber"
    return "\n\n".join(t for t in page_texts if t), merged_data, all_tables, engine_label


_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_ok(gstin: str | None) -> bool:
    """Validate Indian 15-character GSTIN format and mod-36 check character."""
    if not gstin:
        return False
    cleaned = gstin.strip().upper()
    if not re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", cleaned):
        return False
    total = 0
    for i, ch in enumerate(cleaned[:14]):
        prod = _GSTIN_CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        total += prod // 36 + prod % 36
    return _GSTIN_CHARS[(36 - total % 36) % 36] == cleaned[14]


def validate_extracted_payload(
    data_obj: dict[str, str], tables: list[list[dict[str, str]]]
) -> dict[str, Any]:
    """Run non-blocking format and consistency checks on whatever fields/tables were detected."""
    warnings: list[str] = []

    if not data_obj and not tables:
        warnings.append("No structured key-value fields or tables detected")

    pan_val: str | None = None
    gstin_vals: list[tuple[str, str]] = []

    for key, val in data_obj.items():
        lk = key.lower()
        if "pan" in lk:
            pan_val = val.strip().upper()
            if not re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", pan_val):
                warnings.append(f"{key}: invalid PAN format ({val})")
        elif "gstn" in lk or "gstin" in lk:
            gstin_vals.append((key, val.strip().upper()))
            if not gstin_ok(val):
                warnings.append(f"{key}: invalid GSTIN checksum or format ({val})")
        elif lk == "irn":
            if not re.fullmatch(r"[0-9a-fA-F]{64}", val.strip()):
                warnings.append(f"{key}: expected 64-character hex IRN")

    if pan_val and gstin_vals:
        if not any(g_val[2:12] == pan_val for _, g_val in gstin_vals if len(g_val) >= 12):
            warnings.append("PAN does not match digits [2:12] of any detected GSTIN")

    return {
        "passed": len(warnings) == 0,
        "warnings": warnings,
    }


def _detect_mime_type(file_bytes: bytes, is_pdf: bool, explicit_mime: str | None = None) -> str:
    if explicit_mime:
        return explicit_mime
    if is_pdf or file_bytes[:4] == b"%PDF":
        return "application/pdf"
    if file_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if file_bytes[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if file_bytes[:4] == b"RIFF" and file_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _compute_fallback_accuracy(
    data_obj: dict[str, str],
    tables: list[list[dict[str, str]]],
    validation: dict[str, Any],
    is_pdf: bool,
) -> int:
    if not data_obj and not tables:
        return 15
    score = 92 if is_pdf else 78
    if data_obj and tables:
        score += 5
    score -= min(30, len(validation.get("warnings") or []) * 8)
    return max(0, min(100, score))


def extract_document_payload(
    file_bytes: bytes,
    is_pdf: bool,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """Extract structured data, tables, validation, and accuracy_score (Gemini primary, OCR/PDF fallback)."""
    resolved_mime = _detect_mime_type(file_bytes, is_pdf, mime_type)
    api_key, _ = get_gemini_config()
    fallback_reason: str | None = None

    if api_key:
        try:
            gemini_result = extract_with_gemini(file_bytes, resolved_mime)
            validation = validate_extracted_payload(
                gemini_result["data"], gemini_result["tables"]
            )
            score = gemini_result["accuracy_score"] - min(
                20, len(validation.get("warnings") or []) * 5
            )
            gemini_result["accuracy_score"] = max(0, min(100, score))
            gemini_result["validation"] = validation
            return gemini_result
        except Exception as exc:
            fallback_reason = str(exc)

    if is_pdf:
        raw_text, data_obj, tables, engine = process_pdf_bytes(file_bytes)
    else:
        raw_text, data_obj, tables = process_image_bytes(file_bytes)
        engine = "opencv+tesseract" if _HAS_CV2 else "pillow+tesseract"

    validation = validate_extracted_payload(data_obj, tables)
    accuracy_score = _compute_fallback_accuracy(data_obj, tables, validation, is_pdf)

    payload: dict[str, Any] = {
        "data": data_obj,
        "tables": tables,
        "raw_text": raw_text.strip(),
        "extractor": engine,
        "accuracy_score": accuracy_score,
        "validation": validation,
    }
    if fallback_reason:
        payload["fallback_reason"] = fallback_reason
    return payload


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python services/ocr_service.py <input.pdf|image> [output.json]")
        sys.exit(1)

    in_path = sys.argv[1]
    with open(in_path, "rb") as fh:
        payload_bytes = fh.read()

    pdf_flag = in_path.lower().endswith(".pdf") or payload_bytes[:4] == b"%PDF"
    output = extract_document_payload(payload_bytes, is_pdf=pdf_flag)

    if len(sys.argv) >= 3:
        with open(sys.argv[2], "w", encoding="utf-8") as out_fh:
            json.dump(output, out_fh, indent=2, ensure_ascii=False)
        print(
            f"Saved {sys.argv[2]} | keys: {len(output['data'])} | "
            f"tables: {len(output['tables'])} | validation: {output['validation']}"
        )
    else:
        print(json.dumps(output, indent=2, ensure_ascii=False))
