"""Streamlit panel: detected schema, overrides, preview and remembered mappings."""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from . import cleaner, detector, pharmacy

HEADER_CHOICES = {"Auto-detect": "auto", "First row is header": "header", "No header": "none"}
NOT_MAPPED = "— not in this file —"
OTHER_FIELDS = [f for f in cleaner.FIELDS if f not in detector.ROLES]


def _badge(confidence: int, column) -> str:
    if not column:
        return "—"
    return f"{'🟢' if confidence >= 80 else '🟡' if confidence >= 60 else '🔴'} {confidence}%"


def mapping_memory_sidebar() -> None:
    store = st.session_state.setdefault("schema_memory", {})
    with st.sidebar.expander("Saved column mappings"):
        upload = st.file_uploader("Import mapping JSON", type=["json"], key="mapping_import")
        if upload is not None and st.session_state.get("imported_id") != upload.file_id:
            try:
                store.update(detector.import_mappings(upload.getvalue()))
                st.session_state["imported_id"] = upload.file_id
                st.success("Mappings imported.")
            except ValueError as exc:
                st.error(str(exc))
        if store:
            st.download_button("Export mapping JSON", detector.export_mappings(store),
                               "salespulse_mappings.json", "application/json", width="stretch")
        else:
            st.caption("Lock in a mapping and it is remembered for files with the same layout.")


def _usable(saved: dict | None, columns: list[str], detected: dict) -> dict | None:
    if saved and all(v is None or v in columns for v in saved.values()) and cleaner.mapping_is_usable(saved):
        # fields added after a mapping was saved fall back to what is detected now
        return {f: saved[f] if f in saved else detected.get(f) for f in cleaner.FIELDS}
    return None


def schema_inspector(name: str, frame: pd.DataFrame, found: detector.Detection, clean,
                     dayfirst: bool, dedupe: bool) -> dict | None:
    """Show what was detected and return the mapping to analyse, or None to wait for the user."""
    store = st.session_state.setdefault("schema_memory", {})
    columns = list(frame.columns)
    detected = found.full_mapping()
    saved = _usable(store.get(found.signature), columns, detected)
    mapping = saved or detected
    ready = saved is not None or found.confident()
    header = frame.attrs.get("header", {"detected": True, "row": None, "score": 100, "reasons": []})
    state = "saved mapping" if saved else "auto-detected" if ready else "needs your confirmation"
    widget = hashlib.md5(f"{name}|{found.signature}|{sorted(mapping.items(), key=str)}".encode()).hexdigest()[:10]

    with st.expander(f"{'✅' if ready else '⚠️'} Detected Schema & Measures — {name} ({state})",
                     expanded=not ready):
        if not header["detected"]:
            st.info("No header row found, so columns are named col_0, col_1, …")
        for warning in found.warnings:
            st.warning(warning)
        rows = []
        for role, info in found.roles.items():
            column = mapping.get(role)
            auto = column == info["column"]
            rows.append({"Role": role, "Column": column or NOT_MAPPED,
                         "Confidence": _badge(info["confidence"], column) if auto else "✍️ your choice",
                         "Type": info["role_type"],
                         "Why": "; ".join(info["reasons"]) if auto else "Set by a saved or manual mapping"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Why": st.column_config.TextColumn(width="large")})

        if st.toggle("Show every column", key=f"all_{widget}"):
            st.dataframe(pd.DataFrame([{
                "Column": p.name, "Detected as": p.semantic, "Missing": f"{p.null_rate:.0%}",
                "Distinct": p.unique, "Min": p.minimum, "Max": p.maximum, "Skew": round(p.skew, 1),
                "Note": found.non_additive.get(p.name, "")} for p in found.profiles.values()]),
                hide_index=True, width="stretch")

        st.markdown("**Override**")
        options = [NOT_MAPPED] + columns
        draft = {field: mapping.get(field) for field in cleaner.FIELDS}
        more = st.toggle("Show pack pricing, payment split and privacy fields", key=f"more_{widget}")
        grid = st.columns(3)
        for i, field in enumerate(detector.ROLES + (OTHER_FIELDS if more else [])):
            current = draft.get(field) or NOT_MAPPED
            pick = grid[i % 3].selectbox(field, options, index=options.index(current),
                                         key=f"{widget}_{field}")
            draft[field] = None if pick == NOT_MAPPED else pick

        with st.container(border=True):
            st.markdown("**Preview Calculated Totals**")
            status = f"header on row {header['row']}" if header["row"] else \
                "names taken from the file" if header["detected"] else "no header row"
            st.caption(f"{len(frame):,} data rows · {status} (header score {header['score']}%)")
            st.caption("Formula check: " + ("; ".join(found.formulas) or "no quantity × price = total match found"))
            if draft.get("revenue") in found.non_additive:
                st.error(f"'{draft['revenue']}' repeats per bill. Summing it will overstate product revenue.")
            if cleaner.mapping_is_usable(draft):
                cleaned, report = clean(frame, draft, name, dayfirst, dedupe)
                a, b, c, d = st.columns(4)
                a.metric("Rows kept", f"{report['rows_kept']:,}")
                b.metric("Revenue", f"{cleaned['revenue'].sum():,.2f}")
                c.metric("Units", f"{cleaned['quantity'].sum():,.0f}")
                d.metric("Tax", f"{cleaned['tax'].sum():,.2f}" if draft.get("tax") else "—")
                pricing = detector.reconcile_pricing(cleaned)
                if pricing["mode"] and draft.get("unit_price") or pricing["mode"] and draft.get("pack_rate"):
                    {"ok": st.success, "partial": st.warning, "mismatch": st.error}[pricing["status"]](
                        "Price check: " + pricing["badge"])
                    if len(pricing["mismatches"]):
                        st.caption("Examples of rows that differ:")
                        st.dataframe(pricing["mismatches"][["product_name", "quantity", "unit_price", "revenue",
                                                            "expected"]].head(5), hide_index=True)
                bills = pharmacy.bill_reconciliation(cleaned)
                split = [f"line revenue {bills['line_revenue']:,.2f}", f"tax {bills['tax']:,.2f}"]
                if bills["bill_total"] is not None:
                    split.append(f"bill totals {bills['bill_total']:,.2f} "
                                 f"({bills['bills_mismatched']} of {bills['bills_checked']} bills differ)")
                split += [f"{k} {v:,.2f}" for k, v in bills["payments"].items()]
                st.caption("Line revenue vs tax vs payment splits: " + " · ".join(split))
                shown = [f for f in detector.ROLES if draft.get(f)]
                if "revenue" not in shown:
                    shown.append("revenue")
                st.dataframe(cleaned[shown].head(5), hide_index=True, width="stretch")
            else:
                st.info("Pick a product column and either revenue or unit price.")
            st.caption("First rows as read:")
            st.dataframe(frame.head(3).astype(str), hide_index=True)

        left, right = st.columns([1, 4])
        if left.button("Lock in mapping", type="primary", key=f"lock_{widget}",
                       disabled=not cleaner.mapping_is_usable(draft)):
            store[found.signature] = draft
            st.rerun()
        if found.signature in store and right.button("Forget saved mapping", key=f"forget_{widget}"):
            del store[found.signature]
            st.rerun()

    if not ready:
        st.warning(f"**{name}** is waiting: check its detected columns above and click **Lock in mapping**.")
        return None
    return mapping
