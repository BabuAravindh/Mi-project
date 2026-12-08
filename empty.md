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
