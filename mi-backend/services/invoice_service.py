from datetime import datetime, timezone
from typing import Any
import uuid


def prepare_invoice_records(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and structure { header, items, totals, validation } for PostgreSQL.

    Note: PostgreSQL connection is intentionally not wired yet.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    header = payload.get("header") or {}
    items = payload.get("items") or []
    totals = payload.get("totals") or {}
    validation = payload.get("validation") or {}

    if not isinstance(header, dict):
        raise ValueError("'header' must be an object")
    if not isinstance(items, list):
        raise ValueError("'items' must be an array")
    if not isinstance(totals, dict):
        raise ValueError("'totals' must be an object")

    if not header and not items and not totals:
        raise ValueError("Payload must include 'header', 'items', or 'totals'")

    invoice_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    invoice_record = {
        "id": invoice_id,
        "invoice_no": header.get("invoice_no") or None,
        "invoice_date": header.get("invoice_date") or None,
        "dealer_name": header.get("dealer_name") or None,
        "customer_name": header.get("customer_name") or None,
        "total_amount": totals.get("total_amount"),
        "header_data": header,
        "items_data": items,
        "totals_data": totals,
        "validation_data": validation,
        "source_filename": payload.get("source_filename"),
        "created_at": created_at,
    }

    return {
        "invoice_id": invoice_id,
        "persisted": False,
        "message": "Structured invoice records prepared for PostgreSQL (DB connection not yet enabled).",
        "records": {
            "invoices": invoice_record,
        },
    }
