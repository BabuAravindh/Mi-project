import io
import re
from typing import Any

import pymupdf
try:
    from PIL import Image, ImageFilter, ImageOps
    _HAS_PIL = True
except ImportError:
    Image = ImageFilter = ImageOps = None
    _HAS_PIL = False

try:
    import pytesseract
    _HAS_PYTESSERACT = True
except ImportError:
    pytesseract = None
    _HAS_PYTESSERACT = False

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


# ============================================================================
# Pipeline A: Gemini Vision (primary), used for photos and scanned PDFs (anything
# without reliable selectable text). Photos have no fallback if Gemini is
# unavailable; scanned PDF pages still fall back to local Tesseract/OpenCV OCR
# (process_image_bytes below, reused by process_pdf_bytes).
# ============================================================================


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


_OCR_CONFUSIONS = {
    "I": "1", "1": "I",
    "O": "0", "0": "O",
    "S": "5", "5": "S",
    "B": "8", "8": "B",
    "Z": "2", "2": "Z",
}


def _try_fix_gstin(value: str) -> str | None:
    """Try single-character OCR look-alike swaps (I/1, O/0, S/5, B/8, Z/2) and return the
    corrected GSTIN if exactly one swap yields a checksum-valid result, else None.
    """
    cleaned = value.strip().upper()
    candidates = set()
    for i, ch in enumerate(cleaned):
        swap = _OCR_CONFUSIONS.get(ch)
        if swap is None:
            continue
        candidate = cleaned[:i] + swap + cleaned[i + 1 :]
        if gstin_ok(candidate):
            candidates.add(candidate)
    return candidates.pop() if len(candidates) == 1 else None


def validate_extracted_payload(
    data_obj: dict[str, str], tables: list[list[dict[str, str]]]
) -> dict[str, Any]:
    """Run non-blocking format/consistency checks on whatever fields/tables were detected,
    and derive accuracy_score as the pass rate of those checks (same approach as the
    digital-PDF pipeline's validate_invoice_data), instead of trusting a model's own
    self-reported confidence number, which is unverifiable and inconsistent call-to-call.

    Auto-corrects GSTIN values that fail checksum due to a single OCR look-alike
    misread (e.g. "1" read as "I") when exactly one correction restores a valid checksum.
    """
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    has_content = bool(data_obj) or bool(tables)
    add_check(
        "structured_content_extracted",
        has_content,
        f"{len(data_obj)} field(s), {sum(len(t) for t in tables)} table row(s)"
        if has_content
        else "No structured key-value fields or tables detected",
    )

    pan_val: str | None = None
    gstin_vals: list[tuple[str, str]] = []

    for key, val in data_obj.items():
        lk = key.lower()
        if "pan" in lk:
            pan_val = val.strip().upper()
            pan_ok = bool(re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", pan_val))
            add_check(f"{key}_format", pan_ok, pan_val if pan_ok else f"{key}: invalid PAN format ({val})")
        elif "gstn" in lk or "gstin" in lk:
            cleaned_val = val.strip().upper()
            if not gstin_ok(cleaned_val):
                fixed = _try_fix_gstin(cleaned_val)
                if fixed:
                    data_obj[key] = fixed
                    cleaned_val = fixed
            gstin_vals.append((key, cleaned_val))
            checksum_ok = gstin_ok(cleaned_val)
            add_check(
                f"{key}_checksum",
                checksum_ok,
                cleaned_val if checksum_ok else f"{key}: invalid GSTIN checksum or format ({val})",
            )
        elif lk == "irn":
            irn_ok = bool(re.fullmatch(r"[0-9a-fA-F]{64}", val.strip()))
            add_check(f"{key}_format", irn_ok, val if irn_ok else f"{key}: expected 64-character hex IRN")

    if pan_val and gstin_vals:
        match = any(g_val[2:12] == pan_val for _, g_val in gstin_vals if len(g_val) >= 12)
        add_check(
            "pan_matches_gstin",
            match,
            "PAN matches GSTIN" if match else "PAN does not match digits [2:12] of any detected GSTIN",
        )

    passed = all(c["passed"] for c in checks)
    warnings = [c["detail"] for c in checks if not c["passed"]]
    accuracy_score = round(100 * sum(1 for c in checks if c["passed"]) / len(checks))

    return {
        "passed": passed,
        "warnings": warnings,
        "accuracy_score": accuracy_score,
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


def _extract_via_ocr_pipeline(
    file_bytes: bytes,
    is_pdf: bool,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """Extract {data, tables, raw_text, accuracy_score, validation} for photos and
    scanned PDFs, where there's no reliable selectable text layer.

    Photos (is_pdf=False) are Gemini Vision only: there is no local OCR fallback, so
    if Gemini is unavailable or fails, this raises rather than returning a less
    reliable Tesseract-based guess. Scanned PDF pages still fall back to
    pdfplumber/pymupdf + local Tesseract/OpenCV OCR via process_pdf_bytes, since
    that path has no vision-model alternative today.
    """
    resolved_mime = _detect_mime_type(file_bytes, is_pdf, mime_type)
    api_key, _ = get_gemini_config()

    if not api_key and not is_pdf:
        raise RuntimeError("Vision extraction unavailable: GEMINI_API_KEY is not configured")

    fallback_reason: str | None = None
    if api_key:
        try:
            gemini_result = extract_with_gemini(file_bytes, resolved_mime)
            validation = validate_extracted_payload(
                gemini_result["data"], gemini_result["tables"]
            )
            gemini_result["accuracy_score"] = validation.pop("accuracy_score")
            gemini_result["validation"] = validation
            return gemini_result
        except Exception as exc:
            if not is_pdf:
                raise RuntimeError(f"Vision extraction unavailable: {exc}") from exc
            fallback_reason = str(exc)

    raw_text, data_obj, tables, engine = process_pdf_bytes(file_bytes)

    validation = validate_extracted_payload(data_obj, tables)
    accuracy_score = validation.pop("accuracy_score")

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


# ============================================================================
# Pipeline B: digital PDF fast path (selectable text, pymupdf word coordinates).
# Free and more precise than Gemini/OCR when the PDF has a real text layer, since
# it reads exact table columns and runs explicit arithmetic/format validation.
# ============================================================================


def _to_number(val: str | None) -> float | int | None:
    if val is None:
        return None
    cleaned = re.sub(r"[^0-9.-]", "", str(val).replace(",", ""))
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        f = float(cleaned)
        return int(f) if f.is_integer() and "." not in str(val) else round(f, 4)
    except ValueError:
        return None


def _clean_key(raw: str) -> str:
    k = raw.strip().lower()
    k = re.sub(r"[^a-z0-9]+", "_", k).strip("_")
    aliases = {
        "e_mail": "email",
        "irn_dt": "irn_date",
        "date": "invoice_date",
        "dlr_gstn_no": "dealer_gstn_no",
        "gstn_no": "customer_gstn_no",
        "accounting_typ": "accounting_type",
    }
    return aliases.get(k, k)


def _cluster_by_y(words: list[dict], tol: float = 3.0) -> list[list[dict]]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w["y0"], w["x0"]))
    lines: list[list[dict]] = [[ordered[0]]]
    ref_y = ordered[0]["y0"]
    for w in ordered[1:]:
        if abs(w["y0"] - ref_y) <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
            ref_y = w["y0"]
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def _extract_words_pymupdf(page: pymupdf.Page) -> list[dict]:
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        t = (text or "").strip()
        if t:
            words.append({"x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1), "text": t})
    return words


def _find_table_header_band(words: list[dict]) -> tuple[float, float, list[dict]] | None:
    """Locate the item table header row (containing SN / PartNo / HSN) and return (y_top, y_bottom, words)."""
    lines = _cluster_by_y(words, tol=4.0)
    for line in lines:
        joined = " ".join(w["text"] for w in line)
        if re.search(r"\bSN\b", joined) and re.search(r"Part\s*No|PartNo|HSN", joined, re.IGNORECASE):
            y_top = min(w["y0"] for w in line) - 10.0
            # Find the first 4-digit SN anchor below the header to bound the header cleanly
            first_sn_y = min(
                (w["y0"] for w in words if w["y0"] > max(w["y0"] for w in line) + 2.0 and w["x0"] < 60.0 and re.fullmatch(r"\d{4}", w["text"])),
                default=max(w["y1"] for w in line) + 12.0,
            )
            y_bottom = min(max(w["y1"] for w in line) + 12.0, first_sn_y - 4.0)
            band_words = [w for w in words if y_top <= w["y0"] <= y_bottom]
            actual_bottom = min(max((w["y1"] for w in band_words), default=y_bottom) + 0.5, first_sn_y - 4.0)
            return y_top, actual_bottom, band_words
    return None


_COPY_TYPE_RE = re.compile(r"^(ORIGINAL|DUPLICATE|TRIPLICATE|EXTRA\s+COPY|OFFICE\s+COPY)$", re.I)


def _extract_dealer_address(lines: list[list[dict]]) -> tuple[str, float | None, float | None]:
    """Extract multi-line dealer address right of 'Address :' down to before 'TEL', excluding 'PAN NO : ...'."""
    addr_y0: float | None = None
    addr_colon_x1: float | None = None
    tel_y0: float | None = None

    for line in lines:
        for idx, w in enumerate(line):
            if addr_y0 is None and w["text"].rstrip(":").lower() == "address":
                prev_txt = line[idx - 1]["text"].lower() if idx > 0 else ""
                if prev_txt != "customer":
                    # Find ':' right of 'Address'
                    colon_tok = next(
                        (t for t in line[idx:] if t["text"] == ":" or t["text"].endswith(":")),
                        w,
                    )
                    addr_y0 = w["y0"]
                    addr_colon_x1 = colon_tok["x1"]
            elif addr_y0 is not None and w["y0"] > addr_y0 + 2.0 and w["text"].rstrip(":").upper() == "TEL":
                tel_y0 = w["y0"]
                break
        if tel_y0 is not None:
            break

    if addr_y0 is None or addr_colon_x1 is None:
        return "", None, None

    end_y = tel_y0 - 2.0 if tel_y0 is not None else addr_y0 + 50.0
    addr_lines: list[str] = []
    for line in lines:
        line_y = line[0]["y0"]
        if not (addr_y0 - 2.0 <= line_y < end_y):
            continue
        # Stop before right-column fields such as PAN NO / Page No / User
        right_x = 9999.0
        for w in line:
            if w["x0"] > addr_colon_x1 + 80.0 and w["text"].upper() in ("PAN", "PAGE", "USER"):
                right_x = min(right_x, w["x0"] - 2.0)

        tokens = [
            w["text"]
            for w in line
            if w["x0"] > addr_colon_x1
            and w["x0"] < right_x
            and not _COPY_TYPE_RE.fullmatch(w["text"].strip())
        ]
        if tokens:
            cleaned = re.sub(r"\s+,", ",", " ".join(tokens)).strip()
            if cleaned:
                addr_lines.append(cleaned)

    if not addr_lines:
        return "", addr_y0, end_y

    full_addr = addr_lines[0]
    for nxt in addr_lines[1:]:
        sep = " " if full_addr.endswith(",") else ", "
        full_addr = f"{full_addr}{sep}{nxt}"
    return full_addr.strip(), addr_y0, end_y


def _extract_header_from_words(words: list[dict], cutoff_y: float) -> dict[str, str]:
    """Extract every header label:value pair, keeping empty values as ''."""
    header_words = [w for w in words if w["y0"] < cutoff_y]
    lines = _cluster_by_y(header_words, tol=3.0)
    header: dict[str, str] = {}

    if any(w["text"].upper() == "TAX" for w in header_words) and any(
        w["text"].upper() == "INVOICE" for w in header_words
    ):
        header["document_type"] = "TAX INVOICE"

    for w in header_words:
        if _COPY_TYPE_RE.fullmatch(w["text"].strip()):
            header["copy_type"] = w["text"].strip().upper()
            break

    dealer_address, addr_y0, addr_end_y = _extract_dealer_address(lines)

    for line in lines:
        avg_line_h = sum(w["y1"] - w["y0"] for w in line) / len(line)
        col_gap = max(4.5, avg_line_h * 0.55)

        raw_colons: list[tuple[int, int, str]] = []
        for i, w in enumerate(line):
            if w["text"] == ":":
                raw_colons.append((i, i, ""))
            elif w["text"].endswith(":") and len(w["text"]) > 1:
                raw_colons.append((i, i, w["text"][:-1]))

        colon_positions: list[tuple[int, int, str]] = []
        for c_start, c_end, inline_label in raw_colons:
            # Ignore 'NO :' inside the dealer address value (not a field label), but keep 'PAN NO :'
            prev_tok = line[c_start - 2]["text"].upper() if c_start >= 2 else ""
            if c_start > 0 and line[c_start - 1]["text"].upper() == "NO" and prev_tok != "PAN":
                prev_words = " ".join(t["text"] for t in line[: c_start - 1])
                if "," in prev_words or (
                    addr_y0 is not None and addr_end_y is not None and addr_y0 - 2.0 <= line[0]["y0"] < addr_end_y
                ):
                    continue
            if not colon_positions:
                colon_positions.append((c_start, c_end, inline_label))
                continue
            prev_c_end = colon_positions[-1][1]
            has_col_gap = any(
                (line[k]["x0"] - line[k - 1]["x1"]) > col_gap
                for k in range(prev_c_end + 1, c_start + 1)
            )
            if has_col_gap:
                colon_positions.append((c_start, c_end, inline_label))

        if not colon_positions:
            continue

        for ci, (c_start, c_end, inline_label) in enumerate(colon_positions):
            prev_colon_idx = colon_positions[ci - 1][1] if ci > 0 else -1
            label_tokens: list[dict] = []
            if inline_label:
                label_tokens = [{"text": inline_label, "x0": line[c_start]["x0"]}]
            else:
                j = c_start - 1
                while j > prev_colon_idx:
                    gap = (
                        line[j + 1]["x0"] - line[j]["x1"]
                        if j + 1 < c_start
                        else line[c_start]["x0"] - line[j]["x1"]
                    )
                    if label_tokens and gap > col_gap:
                        break
                    if j - 1 > prev_colon_idx and (line[j]["x0"] - line[j - 1]["x1"]) > col_gap:
                        label_tokens.insert(0, line[j])
                        break
                    label_tokens.insert(0, line[j])
                    j -= 1

            raw_label = " ".join(t["text"] for t in label_tokens).strip()
            if not raw_label:
                continue
            key = _clean_key(raw_label)

            if ci + 1 < len(colon_positions):
                next_c_start = colon_positions[ci + 1][0]
                next_inline = colon_positions[ci + 1][2]
                if next_inline:
                    val_end_idx = next_c_start
                else:
                    k = next_c_start - 1
                    while k > c_end:
                        if k - 1 > c_end and (line[k]["x0"] - line[k - 1]["x1"]) > col_gap:
                            break
                        k -= 1
                    val_end_idx = k
            else:
                val_end_idx = c_end + 1
                while val_end_idx < len(line):
                    if val_end_idx > c_end + 1 and (line[val_end_idx]["x0"] - line[val_end_idx - 1]["x1"]) > max(18.0, avg_line_h * 2.0):
                        break
                    if _COPY_TYPE_RE.fullmatch(line[val_end_idx]["text"].strip()):
                        break
                    val_end_idx += 1

            val_tokens = line[c_end + 1 : val_end_idx]
            val_str = re.sub(r"\s+,", ",", " ".join(w["text"] for w in val_tokens)).strip()
            if key == "address" and dealer_address:
                header["address"] = dealer_address
            else:
                header[key] = val_str

    if addr_y0 is not None and "address" not in header:
        header["address"] = dealer_address

    return header


def _derive_column_boundaries(band_words: list[dict]) -> list[tuple[str, float, float]]:
    """Derive dynamic (col_key, x_min, x_max) intervals from table header words."""
    # Step 1: group adjacent words on the same y-line (1-space gap) into phrases
    phrases: list[dict] = []
    for line in _cluster_by_y(band_words, tol=3.0):
        avg_h = sum(w["y1"] - w["y0"] for w in line) / len(line)
        phrase_gap = max(2.2, avg_h * 0.35)
        cur = [line[0]]
        for w in line[1:]:
            if w["x0"] - cur[-1]["x1"] <= phrase_gap:
                cur.append(w)
            else:
                phrases.append(
                    {
                        "x0": min(x["x0"] for x in cur),
                        "x1": max(x["x1"] for x in cur),
                        "y0": min(x["y0"] for x in cur),
                        "text": " ".join(x["text"] for x in cur),
                    }
                )
                cur = [w]
        phrases.append(
            {
                "x0": min(x["x0"] for x in cur),
                "x1": max(x["x1"] for x in cur),
                "y0": min(x["y0"] for x in cur),
                "text": " ".join(x["text"] for x in cur),
            }
        )

    # Step 2: merge vertically stacked phrases whose horizontal spans overlap
    phrases.sort(key=lambda p: (p["x0"] + p["x1"]) / 2.0)
    col_clusters: list[list[dict]] = []
    for p in phrases:
        placed = False
        for grp in col_clusters:
            grp_x0 = min(item["x0"] for item in grp)
            grp_x1 = max(item["x1"] for item in grp)
            overlap = min(grp_x1, p["x1"]) - max(grp_x0, p["x0"])
            if overlap > 2.0:
                grp.append(p)
                placed = True
                break
        if not placed:
            col_clusters.append([p])

    col_clusters.sort(key=lambda grp: sum((p["x0"] + p["x1"]) / 2.0 for p in grp) / len(grp))
    centers = [sum((p["x0"] + p["x1"]) / 2.0 for p in grp) / len(grp) for grp in col_clusters]
    labels = [" ".join(p["text"] for p in sorted(grp, key=lambda x: (x["y0"], x["x0"]))) for grp in col_clusters]

    # Map known header labels to clean column keys
    def map_col_key(lbl: str, idx: int) -> str:
        low = lbl.lower()
        if re.search(r"\bsn\b", low):
            return "sn"
        if "partno" in low or "part no" in low:
            return "part_no"
        if "part name" in low or "description" in low:
            return "part_name"
        if "hsn" in low:
            return "hsn"
        if "aft" in low:
            return "after_dc_mrp"
        if "mrp" in low:
            return "mrp"
        if "b.d/c" in low or "a.d/c" in low:
            return "dc_pct_stacked"
        if "qty" in low:
            return "qty"
        if "taxable" in low:
            return "taxable_value"
        if "sgst" in low and "%" in low:
            return "sgst_pct"
        if "cgst" in low and "%" in low:
            return "cgst_cess_pct_stacked"
        if "sgst" in low:
            return "sgst_amount"
        if "cgst" in low or "cess" in low:
            return "cgst_cess_amt_stacked"
        return _clean_key(lbl) or f"col_{idx}"

    bounds: list[tuple[str, float, float]] = []
    for i, lbl in enumerate(labels):
        x_min = 0.0 if i == 0 else (centers[i - 1] + centers[i]) / 2.0
        x_max = 9999.0 if i == len(centers) - 1 else (centers[i] + centers[i + 1]) / 2.0
        bounds.append((map_col_key(lbl, i), x_min, x_max))
    return bounds


def _join_wrapped_lines(lines: list[list[dict]]) -> str:
    """Join wrapped text lines in top-to-bottom order, preserving spaces and repairing mid-word wraps."""
    if not lines:
        return ""
    line_strs = [" ".join(w["text"] for w in line).strip() for line in lines]
    result = line_strs[0]
    for nxt in line_strs[1:]:
        if not nxt:
            continue
        if nxt.startswith(("&", "(")):
            result += " " + nxt
        elif result.endswith("-") or nxt.startswith(("-", ",")):
            result += nxt
        elif result and result[-1].isalnum() and nxt[0].isalnum():
            last_word = result.split()[-1]
            if len(last_word) <= 4 or result.endswith(("ASS", "DO", "IN", "BLOW", "INTAK", "WH", "FI", "SY", "VE")):
                result += nxt
            else:
                result += " " + nxt
        else:
            result += " " + nxt
    return result


def get_part_numbers(doc_or_words_pages: list[list[dict]]) -> dict[int, tuple[str, float]]:
    """Extract {sn: (part_no, x1)} for each 4-digit SN row without using a column x-range."""
    result: dict[int, tuple[str, float]] = {}
    for words in doc_or_words_pages:
        for s in words:
            if not re.fullmatch(r"0\d{3}", s["text"]):
                continue
            sn_y = (s["y0"] + s["y1"]) / 2.0
            right = sorted(
                (
                    w
                    for w in words
                    if w["x0"] > s["x0"] and abs((w["y0"] + w["y1"]) / 2.0 - sn_y) < 6.0
                ),
                key=lambda w: w["x0"],
            )
            for w in right:
                t = w["text"]
                if (
                    re.fullmatch(r"[0-9A-Z-]{8,15}", t)
                    and re.search(r"\d", t)
                    and not re.fullmatch(r"\d{8}", t)
                ):
                    result[int(s["text"])] = (t, w["x1"])
                    break
    return result


def _extract_items_from_page(
    words: list[dict],
    col_bounds: list[tuple[str, float, float]],
    header_y_bottom: float,
    part_numbers: dict[int, tuple[str, float]],
) -> list[dict[str, Any]]:
    """Anchor each item by 4-digit SN at the left; use get_part_numbers for part_no and x1 boundary."""
    sn_col_max = col_bounds[0][2] if col_bounds else 45.0
    anchors = sorted(
        [
            w
            for w in words
            if w["y0"] > header_y_bottom
            and w["x0"] < sn_col_max
            and re.fullmatch(r"\d{4}", w["text"])
        ],
        key=lambda w: w["y0"],
    )
    if not anchors:
        return []

    def _cy(w: dict) -> float:
        return (w["y0"] + w["y1"]) / 2.0

    # Find Part Name's right boundary (left edge of HSN column)
    part_name_x_max = next((x_max for k, _, x_max in col_bounds if k == "part_name"), 165.0)
    non_part_bounds = [(k, x_min, x_max) for k, x_min, x_max in col_bounds if k not in ("part_no", "part_name")]

    items: list[dict[str, Any]] = []
    for idx, anchor in enumerate(anchors):
        sn_num = int(anchor["text"])

        row_y_min = max(header_y_bottom, _cy(anchor) - 18.0) if idx == 0 else (_cy(anchors[idx - 1]) + _cy(anchor)) / 2.0
        row_y_max = (_cy(anchor) + _cy(anchors[idx + 1])) / 2.0 if idx + 1 < len(anchors) else _cy(anchor) + 28.0

        row_words = [
            w
            for w in words
            if row_y_min <= _cy(w) < row_y_max and not (w["x0"] < sn_col_max and w is not anchor)
        ]

        part_no, part_no_x1 = part_numbers.get(sn_num, ("", anchor["x1"]))

        col_buckets: dict[str, list[dict]] = {key: [] for key, _, _ in col_bounds}
        for w in row_words:
            # Part Name column must start strictly AFTER the part number's right edge
            if w["x0"] > part_no_x1 and (w["x0"] + w["x1"]) / 2.0 < part_name_x_max:
                col_buckets.setdefault("part_name", []).append(w)
                continue

            cx = (w["x0"] + w["x1"]) / 2.0
            for key, x_min, x_max in non_part_bounds:
                if x_min <= cx < x_max:
                    col_buckets.setdefault(key, []).append(w)
                    break

        def single_val(key: str) -> str:
            ws = sorted(col_buckets.get(key, []), key=lambda x: (x["y0"], x["x0"]))
            return " ".join(w["text"] for w in ws).strip()

        def stacked_vals(key: str) -> tuple[Any, Any]:
            ws = col_buckets.get(key, [])
            lines = _cluster_by_y(ws, tol=2.5)
            top_v = _to_number(" ".join(w["text"] for w in lines[0])) if len(lines) >= 1 else None
            bot_v = _to_number(" ".join(w["text"] for w in lines[1])) if len(lines) >= 2 else None
            return top_v, bot_v

        part_name_lines = _cluster_by_y(col_buckets.get("part_name", []), tol=2.5)
        part_name = _join_wrapped_lines(part_name_lines)

        bdc_pct, adc_pct = stacked_vals("dc_pct_stacked")
        cgst_pct, cess_pct = stacked_vals("cgst_cess_pct_stacked")
        cgst_amt, cess_amt = stacked_vals("cgst_cess_amt_stacked")

        items.append(
            {
                "sn": sn_num,
                "part_no": part_no,
                "part_name": part_name,
                "hsn": single_val("hsn"),
                "mrp": _to_number(single_val("mrp")),
                "bdc_pct": bdc_pct,
                "adc_pct": adc_pct,
                "after_dc_mrp": _to_number(single_val("after_dc_mrp")),
                "qty": _to_number(single_val("qty")),
                "taxable_value": _to_number(single_val("taxable_value")),
                "sgst_pct": _to_number(single_val("sgst_pct")),
                "cgst_pct": cgst_pct,
                "cess_pct": cess_pct,
                "sgst_amount": _to_number(single_val("sgst_amount")),
                "cgst_amount": cgst_amt,
                "cess_amount": cess_amt,
            }
        )

    return items


def _extract_totals_from_words(words: list[dict]) -> dict[str, Any]:
    """Extract tax summary totals and grand total from summary page words."""
    totals: dict[str, Any] = {}
    lines = _cluster_by_y(words, tol=3.0)
    for line in lines:
        joined = " ".join(w["text"] for w in line)
        m_total = re.match(
            r"^Total\s+([\d,.]+)\s+([\d,.]+)\s+([\d,.]+)\s+([\d,.]+)\s+([\d,.]+)\s+([\d,.]+)$",
            joined,
            re.IGNORECASE,
        )
        if m_total:
            vals = [_to_number(g) for g in m_total.groups()]
            totals.update(
                {
                    "taxable_amount": vals[0],
                    "sgst_amount": vals[1],
                    "cgst_amount": vals[2],
                    "igst_amount": vals[3],
                    "cess_amount": vals[4],
                    "total_amount": vals[5],
                }
            )
            continue

        m_grand = re.match(r"^Grand\s*Total\s*\(Rounded\)\s*[:\-]?\s*([\d,.]+)$", joined, re.IGNORECASE)
        if m_grand:
            totals["grand_total_rounded"] = _to_number(m_grand.group(1))
            continue

        m_tcs = re.match(r"^TCS@\s*([\d,.]+)%\s+([\d,.]+)$", joined, re.IGNORECASE)
        if m_tcs:
            totals["tcs_pct"] = _to_number(m_tcs.group(1))
            totals["tcs_amount"] = _to_number(m_tcs.group(2))
            continue

        m_words = re.match(r"^Rupees\s*:\s*(.+)$", joined, re.IGNORECASE)
        if m_words:
            totals["amount_in_words"] = m_words.group(1).strip()

    return totals


def validate_invoice_data(
    header: dict[str, Any], items: list[dict[str, Any]], totals: dict[str, Any]
) -> dict[str, Any]:
    """Run explicit mathematical and format checks and report pass/fail per check."""
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add_check("items_extracted", len(items) > 0, f"{len(items)} item row(s) extracted")

    if items:
        bad_part_no = [
            it.get("sn")
            for it in items
            if not str(it.get("part_no") or "").strip()
            or not re.search(r"\d", str(it.get("part_no") or ""))
        ]
        add_check(
            "all_part_no_present",
            len(bad_part_no) == 0,
            "all items have valid part_no with digits"
            if not bad_part_no
            else f"invalid or missing part_no on SN: {bad_part_no}",
        )
        empty_part_name = [it.get("sn") for it in items if not str(it.get("part_name") or "").strip()]
        add_check(
            "all_part_name_present",
            len(empty_part_name) == 0,
            "all items have part_name" if not empty_part_name else f"missing part_name on SN: {empty_part_name}",
        )
        sns = [it.get("sn") for it in items]
        expected_sns = list(range(1, len(items) + 1))
        add_check(
            "sn_continuous",
            sns == expected_sns,
            f"1..{len(items)}" if sns == expected_sns else f"got {sns}, expected {expected_sns}",
        )

    if items and "taxable_amount" in totals and totals["taxable_amount"] is not None:
        sum_taxable = round(sum(float(it.get("taxable_value") or 0.0) for it in items), 2)
        tot_taxable = float(totals["taxable_amount"])
        add_check(
            "sum_taxable_matches_total",
            abs(sum_taxable - tot_taxable) <= 0.05,
            f"items sum={sum_taxable:.2f}, total={tot_taxable:.2f}",
        )

    if items and "sgst_amount" in totals and totals["sgst_amount"] is not None:
        sum_sgst = round(sum(float(it.get("sgst_amount") or 0.0) for it in items), 2)
        tot_sgst = float(totals["sgst_amount"])
        add_check(
            "sum_sgst_matches_total",
            abs(sum_sgst - tot_sgst) <= 0.05,
            f"items sum={sum_sgst:.2f}, total={tot_sgst:.2f}",
        )

    if items and "cgst_amount" in totals and totals["cgst_amount"] is not None:
        sum_cgst = round(sum(float(it.get("cgst_amount") or 0.0) for it in items), 2)
        tot_cgst = float(totals["cgst_amount"])
        add_check(
            "sum_cgst_matches_total",
            abs(sum_cgst - tot_cgst) <= 0.05,
            f"items sum={sum_cgst:.2f}, total={tot_cgst:.2f}",
        )

    if (
        totals.get("taxable_amount") is not None
        and totals.get("total_amount") is not None
    ):
        calc_total = round(
            float(totals.get("taxable_amount") or 0.0)
            + float(totals.get("sgst_amount") or 0.0)
            + float(totals.get("cgst_amount") or 0.0)
            + float(totals.get("igst_amount") or 0.0)
            + float(totals.get("cess_amount") or 0.0),
            2,
        )
        inv_total = float(totals["total_amount"])
        add_check(
            "taxable_plus_taxes_equals_total",
            abs(calc_total - inv_total) <= 0.05,
            f"taxable+taxes={calc_total:.2f}, invoice_total={inv_total:.2f}",
        )

    if totals.get("total_amount") is not None and totals.get("grand_total_rounded") is not None:
        rounded_calc = round(float(totals["total_amount"]))
        grand_rounded = float(totals["grand_total_rounded"])
        add_check(
            "grand_total_rounding",
            abs(rounded_calc - grand_rounded) <= 0.01,
            f"round({totals['total_amount']})={rounded_calc}, grand_total_rounded={grand_rounded}",
        )

    for g_key in ("dealer_gstn_no", "customer_gstn_no"):
        if header.get(g_key):
            add_check(f"{g_key}_valid", gstin_ok(header[g_key]), str(header[g_key]))

    if header.get("irn"):
        irn_valid = bool(re.fullmatch(r"[0-9a-fA-F]{64}", str(header["irn"]).strip()))
        add_check("irn_64_hex", irn_valid, f"len={len(str(header['irn']).strip())}")

    pan_no = str(header.get("pan_no") or "").strip().upper()
    if "pan_no" in header or pan_no:
        pan_format_ok = bool(re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", pan_no))
        add_check(
            "pan_no_format",
            pan_format_ok,
            pan_no if pan_format_ok else f"invalid pan_no: {pan_no!r}",
        )
        dealer_gstn = str(header.get("dealer_gstn_no") or "").strip().upper()
        if dealer_gstn:
            pan_matches_gstn = pan_format_ok and len(dealer_gstn) >= 12 and pan_no == dealer_gstn[2:12]
            add_check(
                "pan_matches_dealer_gstn",
                pan_matches_gstn,
                f"pan={pan_no}, dealer_gstn[2:12]={dealer_gstn[2:12]}",
            )

    addr = str(header.get("address") or "").strip()
    if "address" in header or header:
        addr_ok = bool(addr)
        add_check(
            "dealer_address_present",
            addr_ok,
            addr if addr_ok else "address missing",
        )

    return {
        "passed": all(c["passed"] for c in checks) if checks else False,
        "checks": checks,
    }


def _process_selectable_pdf(pdf_bytes: bytes) -> dict[str, Any]:
    """Parse selectable-text PDF across all pages using PyMuPDF x,y word coordinates."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page_words_list = [_extract_words_pymupdf(page) for page in doc]
    part_numbers = get_part_numbers(page_words_list)

    merged_header: dict[str, str] = {}
    all_items: list[dict[str, Any]] = []
    totals: dict[str, Any] = {}

    for page_idx, page in enumerate(doc):
        words = page_words_list[page_idx]
        band = _find_table_header_band(words)
        if band:
            header_y_top, header_y_bottom, band_words = band
            if page_idx == 0:
                merged_header = _extract_header_from_words(words, cutoff_y=header_y_top)
            col_bounds = _derive_column_boundaries(band_words)
            page_items = _extract_items_from_page(words, col_bounds, header_y_bottom, part_numbers)
            all_items.extend(page_items)
        elif page_idx == 0:
            merged_header = _extract_header_from_words(words, cutoff_y=page.rect.height * 0.45)

        page_totals = _extract_totals_from_words(words)
        if page_totals:
            totals.update(page_totals)

    validation = validate_invoice_data(merged_header, all_items, totals)
    return {
        "header": merged_header,
        "items": all_items,
        "totals": totals,
        "validation": validation,
    }


def _normalize_digital_pdf_result(result: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Normalize {header, items, totals, validation{passed,checks}} into the common
    {data, tables, raw_text, accuracy_score, validation{passed,warnings}} contract shared
    with the OCR/Gemini pipeline, so handler.py and the frontend don't need to branch on
    whether a digital PDF or a photo/scanned PDF was uploaded.
    """
    header = result["header"]
    totals = result["totals"]
    items = result["items"]
    checks = result["validation"]["checks"]

    data: dict[str, str] = {}
    for k, v in {**header, **totals}.items():
        if v is None or v == "":
            continue
        data[k] = str(v)

    table_rows = [
        {k: ("" if v is None else str(v)) for k, v in item.items()} for item in items
    ]

    passed = all(c["passed"] for c in checks) if checks else False
    warnings = [c["detail"] for c in checks if not c["passed"]]
    accuracy_score = (
        round(100 * sum(1 for c in checks if c["passed"]) / len(checks)) if checks else 70
    )

    return {
        "data": data,
        "tables": [table_rows] if table_rows else [],
        "raw_text": raw_text,
        "extractor": "pymupdf-digital-pdf",
        "accuracy_score": accuracy_score,
        "validation": {"passed": passed, "warnings": warnings},
    }


def extract_document_payload(
    file_bytes: bytes,
    is_pdf: bool,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """Extract {data, tables, raw_text, accuracy_score, validation} JSON from any
    supported document.

    Dispatches between two pipelines:
    - Digital PDF with a real selectable-text layer: fast, free pymupdf
      word-coordinate extraction (_process_selectable_pdf), which reads exact table
      columns and runs explicit arithmetic/format validation checks.
    - Photo, scanned PDF, or anything without reliable selectable text: Gemini
      Vision (primary) with local Tesseract/OpenCV OCR as a fallback
      (_extract_via_ocr_pipeline).
    """
    looks_like_pdf = is_pdf or file_bytes[:4] == b"%PDF"
    if looks_like_pdf:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        has_text = any(len((p.get_text("text") or "").strip()) >= 40 for p in doc)
        if has_text:
            raw_text = "\n\n".join((p.get_text("text") or "").strip() for p in doc).strip()
            digital_result = _process_selectable_pdf(file_bytes)
            return _normalize_digital_pdf_result(digital_result, raw_text)

    return _extract_via_ocr_pipeline(file_bytes, is_pdf=looks_like_pdf, mime_type=mime_type)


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
            f"Saved {sys.argv[2]} | extractor: {output['extractor']} | keys: {len(output['data'])} | "
            f"tables: {len(output['tables'])} | validation: {output['validation']}"
        )
    else:
        print(json.dumps(output, indent=2, ensure_ascii=False))
