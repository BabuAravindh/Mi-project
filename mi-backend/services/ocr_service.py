import re
from typing import Any

import pymupdf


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


_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_ok(gstin: str | None) -> bool:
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
        addr_ok = bool(addr) and bool(re.search(r"\b(?:\d{6}|\d{3}\s+\d{3})\s*$", addr))
        add_check(
            "dealer_address_valid",
            addr_ok,
            addr if addr_ok else "address missing or does not end with 6-digit PIN code",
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


def extract_document_payload(
    file_bytes: bytes,
    is_pdf: bool,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """Extract { header, items, totals, validation } from a digital (selectable-text) PDF."""
    if not is_pdf and file_bytes[:4] != b"%PDF":
        raise ValueError("Only digital PDF files are supported.")

    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    has_text = any(len((p.get_text("text") or "").strip()) >= 40 for p in doc)
    if not has_text:
        raise ValueError("Scanned or image-only PDFs are not supported. Please upload a digital PDF with selectable text.")

    return _process_selectable_pdf(file_bytes)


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
            f"Saved {sys.argv[2]} | items: {len(output['items'])} | "
            f"validation passed: {output['validation']['passed']}"
        )
    else:
        print(json.dumps(output, indent=2, ensure_ascii=False))
