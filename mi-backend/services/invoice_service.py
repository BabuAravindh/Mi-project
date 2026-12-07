from datetime import datetime, timezone
from typing import Any
import uuid


def _pick_first(data: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    lowered = {k.lower(): v for k, v in data.items()}
    for key in candidates:
        val = lowered.get(key.lower())
        if val:
            return val
    return None


def prepare_invoice_records(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and structure non-table object and table arrays for PostgreSQL.

    - Non-table data (`data`): object of {key: value}, omitting keys without values.
    - Table data (`tables`): array of tables, each table an array of {column_name: value} objects.
    Note: PostgreSQL connection is intentionally not wired yet.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    raw_data = payload.get("data") or {}
    raw_tables = payload.get("tables") or []

    if not isinstance(raw_data, dict):
        raise ValueError("'data' must be a key-value object")
    if not isinstance(raw_tables, list):
        raise ValueError("'tables' must be an array of table row-object arrays")

    cleaned_data: dict[str, str] = {}
    for k, v in raw_data.items():
        key = str(k).strip()
        val = "" if v is None else str(v).strip()
        if key and val:
            cleaned_data[key] = val

    cleaned_tables: list[list[dict[str, str]]] = []
    for table in raw_tables:
        if not isinstance(table, list):
            continue
        cleaned_rows: list[dict[str, str]] = []
        for row in table:
            if isinstance(row, dict):
                cleaned_rows.append({str(col): ("" if val is None else str(val)) for col, val in row.items()})
        if cleaned_rows:
            cleaned_tables.append(cleaned_rows)

    if not cleaned_data and not cleaned_tables:
        raise ValueError("Payload must include non-empty 'data' or 'tables'")

    invoice_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    invoice_record = {
        "id": invoice_id,
        "invoice_no": _pick_first(cleaned_data, ("invoice no", "invoice_no", "invoice number")),
        "invoice_date": _pick_first(cleaned_data, ("date", "invoice date", "invoice_date")),
        "company_name": _pick_first(cleaned_data, ("dealer name", "company name", "company_name", "vendor name")),
        "customer_name": _pick_first(cleaned_data, ("customer name", "customer_name", "buyer name")),
        "non_table_data": cleaned_data,
        "tables_data": cleaned_tables,
        "raw_text": payload.get("raw_text") or "",
        "source_filename": payload.get("source_filename"),
        "created_at": created_at,
    }

    return {
        "invoice_id": invoice_id,
        "persisted": False,
        "message": "Structured records prepared for PostgreSQL (DB connection not yet enabled).",
        "records": {
            "invoices": invoice_record,
        },
    }
