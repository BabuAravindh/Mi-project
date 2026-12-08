# Invoice PDF to JSON — Documentation

## 1. Overview
This feature converts digital (selectable-text) tax invoice PDFs into structured, validated JSON using an **Angular** frontend (`mi-frontend`) and an **AWS Lambda / Serverless Python** backend (`mi-backend`).

- **Supported**: Digital PDFs with a selectable text layer (`>= 40` characters per page), multi-page invoices, wrapped part numbers/names, stacked tax/discount columns, and tax summary totals.
- **Not supported**: Scanned image-only PDFs, phone photos, or files larger than **4 MB**.

---

## 2. How It Works
```text
Angular UI (upload PDF, base64)
  -> AWS Lambda / API Gateway (POST /ocr)
  -> PyMuPDF word-coordinate parser (header, items, totals)
  -> Validation checks (math, formats, sequence)
  -> Clean JSON response + Pass/Fail UI
  -> Save to DB (POST /invoices -> PostgreSQL-ready records)
```

### Checks Run (`validation.checks`)
- **Items & Sequence**: `items_extracted` (`> 0`), `all_part_no_present` (non-empty and contains a digit), `all_part_name_present` (non-empty), `sn_continuous` (`1..N`).
- **Arithmetic (`±0.05` tolerance)**:
  - Sum of item `taxable_value` = `totals.taxable_amount`
  - Sum of item `sgst_amount` = `totals.sgst_amount`
  - Sum of item `cgst_amount` = `totals.cgst_amount`
  - `taxable + sgst + cgst + igst + cess` = `totals.total_amount`
  - `round(total_amount)` = `totals.grand_total_rounded`
- **Formats & Address**:
  - `dealer_gstn_no_valid` / `customer_gstn_no_valid` (15-char GSTIN + mod-36 checksum)
  - `pan_no_format` (`^[A-Z]{5}\d{4}[A-Z]$`) & `pan_matches_dealer_gstn` (`pan_no == dealer_gstn_no[2:12]`)
  - `irn_64_hex` (64-char hex, when present)
  - `dealer_address_valid` (empty = **FAIL**; missing 6-digit PIN = **WARNING**; valid 6-digit PIN = **PASS**)

---

## 3. API

### `POST /ocr`
**Request (`application/json`):**
```json
{
  "image": "data:application/pdf;base64,JVBERi0xLjQK..."
}
```

**Response (`200 OK`):**
```json
{
  "header": {
    "document_type": "TAX INVOICE",
    "copy_type": "ORIGINAL",
    "dealer_name": "KUN AUTO CO PVT LTD",
    "address": "KUN MOBIS, NO : 22 & 23, AMBATTUR INDUSTRIAL ESTATE, AMBATTUR, CHENNAI 600 058",
    "pan_no": "AAACK8991K",
    "invoice_no": "S1DBAIJ21023"
  },
  "items": [
    {
      "sn": 1,
      "part_no": "770030X050",
      "part_name": "PANEL ASSY-REAR DOOR,LH",
      "hsn": "87089900",
      "mrp": 8252.0,
      "bdc_pct": 10,
      "adc_pct": 0,
      "after_dc_mrp": 7426.8,
      "qty": 1,
      "taxable_value": 6293.9,
      "sgst_pct": 9,
      "cgst_pct": 9,
      "cess_pct": 0,
      "sgst_amount": 566.45,
      "cgst_amount": 566.45,
      "cess_amount": 0.0
    }
  ],
  "totals": {
    "taxable_amount": 6293.9,
    "sgst_amount": 566.45,
    "cgst_amount": 566.45,
    "igst_amount": 0.0,
    "cess_amount": 0.0,
    "total_amount": 7426.8,
    "grand_total_rounded": 7427
  },
  "validation": {
    "passed": true,
    "checks": [
      { "name": "items_extracted", "passed": true, "detail": "1 item row(s) extracted" }
    ]
  }
}
```

### `POST /invoices`
Validates `{ header, items, totals, validation }` and returns `201 Created` with PostgreSQL-ready records (`persisted: false` until DB connection is enabled).

### Status Codes
| Code | Meaning |
|---|---|
| `200` | PDF parsed and validated successfully (`POST /ocr`) |
| `201` | Invoice structured for PostgreSQL (`POST /invoices`) |
| `400` | Missing `file`/`image` field, invalid payload, non-PDF, or scanned/image-only PDF |
| `413` | File exceeds 4 MB limit |
| `500` | Unexpected server error |

---

## 4. Setup and Testing

### Packages Used
| Layer | Package | Purpose |
|---|---|---|
| Backend (Python) | **`pymupdf`** | Extracts selectable text and exact `(x, y)` word coordinates from digital PDFs |
| Backend (Serverless) | **`serverless-offline`** | Runs AWS Lambda + API Gateway locally on `http://localhost:3000` |
| Backend (Serverless) | **`serverless-python-requirements`** | Bundles `requirements.txt` Python dependencies for AWS Lambda |
| Frontend (Angular) | **`@angular/common/http`** & **`rxjs`** | Sends PDF base64 to `POST /ocr` and saves validated JSON to `POST /invoices` |

### Dependency (`mi-backend/requirements.txt`)
```text
pymupdf
```

### `mi-backend/serverless.yml` Block
```yaml
functions:
  ocr:
    handler: handler.ocr
    timeout: 30
    memorySize: 1024
    events:
      - httpApi:
          path: /ocr
          method: post
  saveInvoice:
    handler: handler.save_invoice
    timeout: 15
    memorySize: 512
    events:
      - httpApi:
          path: /invoices
          method: post
```

### Run Locally / Deploy
- **Local (`serverless-offline`)**:
  ```powershell
  cd mi-backend
  pip install -r requirements.txt
  npx serverless offline
  ```
- **Deploy to AWS Lambda**:
  ```powershell
  cd mi-backend
  npx serverless deploy
  ```
  *(Note: On Windows, `dockerizePip: non-linux` requires Docker Desktop running, or deploy from Linux / CI / a Python-matched Lambda Layer.)*

### `curl` Test
```powershell
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("invoice.pdf"))
curl.exe -X POST "http://localhost:3000/ocr" `
  -H "Content-Type: application/json" `
  -d "{`"image`":`"data:application/pdf;base64,$b64`"}"
```
**Expected result**: HTTP `200` JSON with `header`, `items`, `totals`, and `validation.passed: true`.

---

## 5. Limitations
- **Digital text PDFs only**: Scanned PDFs and camera photos are rejected (`HTTP 400`).
- **Layout assumptions**: Built around 4-digit `SN`-anchored tax invoice tables (`PartNo`, `Part Name`, `HSN`, stacked tax/discount columns) and `label : value` headers.
- **No authentication yet**: `/ocr` and `/invoices` are currently open endpoints with no authorizer.
- **Database not connected yet**: `POST /invoices` prepares PostgreSQL records (`persisted: false`) without writing to a live database.
- **4 MB payload cap**: Base64 requests are capped at 4 MB to stay under AWS Lambda's 6 MB synchronous limit.
- **Not yet deployed/tested on live AWS Lambda**: Tested locally; `serverless.yml` runtime (`python3.9` vs `3.10+` type hints) and `pymupdf` version pinning (`pymupdf==1.24.14` to stay under the 250 MB unzipped limit) should be aligned before deploying to AWS.

---

## 6. Image (Photo) to JSON — Vision/OCR Pipeline

### 6.1 Overview
This feature converts a photo or scanned image of a tax invoice (PNG/JPEG/WEBP) into the same structured, validated JSON shape as the PDF pipeline, using **Gemini Vision** as the sole extractor — there is no local OCR fallback for standalone photo uploads.

- **Supported**: PNG, JPEG, WEBP photos of tax invoices — skewed, glare-affected, or at an angle; files up to **4 MB**.
- **Why a separate pipeline from PDFs**: a photo has no selectable text layer, so exact `(x, y)` word coordinates aren't reliable enough for the strict arithmetic checks the PDF pipeline runs. This path instead asks a vision model to read the document directly, then runs format/checksum validation on whatever it returns.

### 6.2 How It Works
```text
Angular UI (upload image, base64)
  -> AWS Lambda / API Gateway (POST /ocr)
  -> _detect_mime_type (sniff PNG/JPEG/WEBP header bytes)
  -> Gemini Vision (only extractor): generateContent w/ image + extraction prompt, temperature 0.0
       -> _sanitize_image_payload (drop empty values, dedupe values/rows)
     -- on Gemini failure/missing API key: raises, no fallback attempted --
  -> validate_extracted_payload (format/checksum checks -> accuracy_score)
  -> Clean JSON response + accuracy_score/warnings UI
```

### 6.3 Checks Run (`validate_extracted_payload`)
Unlike the PDF pipeline (which reports a `checks` array), the image pipeline reports `{ passed, warnings }`, with `accuracy_score` derived as the **pass rate of these checks** (not a self-reported confidence number from the model):
- **Content presence**: at least one key-value field or table row was extracted.
- **PAN format**: any key containing `pan` must match `^[A-Z]{5}\d{4}[A-Z]$`.
- **GSTIN checksum**: any key containing `gstn`/`gstin` must pass the 15-char + mod-36 checksum (`gstin_ok`). If it fails, a single-character OCR look-alike swap (`I/1`, `O/0`, `S/5`, `B/8`, `Z/2`) is tried, and the value is **auto-corrected in place** if exactly one swap restores a valid checksum.
- **IRN format**: any key named `irn` must be exactly 64 hex characters (`[0-9a-fA-F]{64}`). This has no internal checksum, so unlike GSTIN it **cannot be auto-corrected** — a misread character here will always surface as a warning.
- **PAN ↔ GSTIN cross-check**: PAN digits must match digits `[2:12]` of at least one detected GSTIN.

### 6.4 API

#### `POST /ocr`
**Request (`application/json`):**
```json
{
  "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA..."
}
```

**Response (`200 OK`):**
```json
{
  "data": {
    "Dealer Name": "GRG GLOBAL VENTURE",
    "Invoice No": "S4DABIJ04790",
    "DLR GSTN NO": "33AAEFC3377J1ZG",
    "PAN NO": "AAEFC3377J"
  },
  "tables": [
    [
      { "SN": "0001", "PartNo": "56540B4000", "Part Name": "INR BALL JOINT ASSY", "Qty": "3", "Taxable Value": "2,321.52" }
    ]
  ],
  "raw_text": "TAX INVOICE\nDealer Name: GRG GLOBAL VENTURE\n...",
  "extractor": "gemini-3.5-flash-lite",
  "accuracy_score": 83,
  "validation": {
    "passed": false,
    "warnings": ["IRN: expected 64-character hex IRN"]
  }
}
```
If Gemini fails or no API key is configured, the request fails with `HTTP 500` and `{"error": "Vision extraction unavailable: <reason>"}` — there is no fallback result for photo uploads.

### 6.5 Setup

| Layer | Package | Purpose |
|---|---|---|
| Backend (Python) | **`google generativelanguage REST API`** (via `urllib`, no SDK) | Sends the image + prompt to Gemini Vision, retries 429/500/502/503/504 |

### Environment (`mi-backend/.env`)
```text
GEMINI_API_KEY=your-api-key
GEMINI_MODEL=gemini-2.5-flash   # optional, defaults to gemini-2.5-flash
```

### `curl` Test
```powershell
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("invoice-photo.png"))
curl.exe -X POST "http://localhost:3000/ocr" `
  -H "Content-Type: application/json" `
  -d "{`"image`":`"data:image/png;base64,$b64`"}"
```
**Expected result**: HTTP `200` JSON with `data`, `tables`, `raw_text`, `extractor`, `accuracy_score`, and `validation`.

### 6.6 Limitations
- **No ground-truth completeness check**: `accuracy_score` reflects only the format/checksum checks that *ran* on fields the model chose to return — if a field (e.g. IRN) is omitted entirely rather than misread, no check runs against it and the score isn't penalized for the omission.
- **Non-deterministic extraction**: even at `temperature: 0.0`, Gemini can extract a different subset of fields across identical calls on the same image, so `accuracy_score` can vary run-to-run.
- **IRN cannot be auto-corrected**: it has no embedded checksum (unlike GSTIN), so a misread hex character always surfaces as a warning with no way to algorithmically confirm/fix the correct digit.
- **Photo quality is the ceiling**: blur, skew, glare, and low resolution directly degrade Gemini's reading; no pre-upload image-quality validation is performed (only file size and MIME-type sniffing happen before the file is sent for extraction).
- **No local OCR fallback**: unlike the scanned-PDF path, a photo upload has no Tesseract/OpenCV backup — if Gemini is unreachable, errors, or `GEMINI_API_KEY` isn't set, the request fails outright (`HTTP 500`) instead of returning a lower-confidence local-OCR result.
- **4 MB payload cap**: same Lambda base64 limit as the PDF pipeline.
