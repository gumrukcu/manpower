#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""'My plans' tab: the signed-in user's saved plans — open, rename, download, delete."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

import plans_db
from results_view import render_results_summary
from user_auth import logout

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _session_expired():
    logout("Your session expired. Please log in again.")
    st.rerun()


def _fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%b %d, %Y %H:%M UTC")
    except Exception:
        return str(iso)


def _safe_filename(name: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in " ._-" else " " for ch in name).strip()
    return " ".join(keep.split())[:80] or "plan"


def open_plan(row: dict, output_bytes: bytes) -> None:
    """Make a saved plan the current one: results panel + Map tab show it."""
    st.session_state["last_xlsx_bytes"] = output_bytes
    st.session_state["last_units"] = row.get("units", "km")
    st.session_state["last_log"] = row.get("log_text") or ""
    st.session_state["plan_current"] = {"id": row["id"], "name": row["name"]}


def _plans_table(plans: list) -> pd.DataFrame:
    rows = []
    for p in plans:
        s = p.get("summary") or {}
        u = s.get("units") or p.get("units") or "km"
        rows.append({
            "Name": p["name"],
            "Store list": p.get("input_filename") or "",
            "Created": _fmt_time(p["created_at"]),
            "Visits": f'{s.get("scheduled", 0):,} / {s.get("required", 0):,}',
            "Coverage": s.get("coverage_pct"),
            "Merchandisers": s.get("merchandisers"),
            "Avg utilization": s.get("avg_util_pct"),
            "Travel": f'{s.get("total_distance", 0):,.0f} {u}',
        })
    return pd.DataFrame(rows)


def render_my_plans() -> None:
    try:
        plans = plans_db.list_plans()
    except plans_db.SessionExpired:
        _session_expired()
    except Exception as e:
        st.error(f"Couldn't load your plans: {e}")
        return

    if not plans:
        st.info("You don't have any saved plans yet. Create one in the **📅 Generate plan** tab. "
                "Every plan you run is saved here automatically.")
        return

    st.markdown(f"#### Your plans ({len(plans)})")
    # Always-visible checkbox column (st.dataframe's own selection boxes only show on hover).
    # Only one plan can be ticked: ticking another one switches the selection to it.
    version = st.session_state.get("myplans_version", 0)
    ids = [p["id"] for p in plans]
    selected = st.session_state.get("myplans_selected_id")
    if selected not in ids:
        selected = None
    table = _plans_table(plans)
    table.insert(0, "Select", [pid == selected for pid in ids])
    edited = st.data_editor(
        table, hide_index=True, use_container_width=True, key=f"myplans_table_{version}",
        disabled=[c for c in table.columns if c != "Select"],
        column_config={
            "Select": st.column_config.CheckboxColumn("", width="small", help="Tick a plan to work with it"),
            "Coverage": st.column_config.NumberColumn(format="%.0f%%"),
            "Avg utilization": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
        },
    )
    ticked = [pid for pid, on in zip(ids, edited["Select"].tolist()) if on]
    newly = [pid for pid in ticked if pid != selected]
    new_sel = newly[-1] if newly else (selected if selected in ticked else None)
    if new_sel != selected or len(ticked) > 1:
        st.session_state["myplans_selected_id"] = new_sel
        st.session_state["myplans_version"] = version + 1  # redraw the table with exactly one box ticked
        st.rerun()
    if new_sel is None:
        st.caption("☑️ Tick a plan to open, rename, download or delete it.")
        return

    meta = plans[ids.index(new_sel)]
    cache = st.session_state.setdefault("myplans_cache", {})
    if meta["id"] not in cache:
        try:
            with st.spinner("Loading plan…"):
                cache[meta["id"]] = plans_db.load_plan(meta["id"])
        except plans_db.SessionExpired:
            _session_expired()
        except Exception as e:
            st.error(f"Couldn't load this plan: {e}")
            return
    row, input_bytes, output_bytes = cache[meta["id"]]

    st.markdown(f"### {row['name']}")
    st.caption(f"Created {_fmt_time(row['created_at'])}"
               + (f" · store list **{row['input_filename']}**" if row.get("input_filename") else ""))

    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("📂 Open", type="primary", use_container_width=True, key=f"open_{row['id']}"):
        open_plan(row, output_bytes)
        # rerun so the Generate and Map tabs (drawn earlier on the page) show this plan too
        st.session_state["flash"] = f"Opened “{row['name']}”. You can see it on the 🗺️ Map tab."
        st.rerun()
    b2.download_button("⬇️ Plan Excel", data=output_bytes, mime=XLSX_MIME, use_container_width=True,
                       file_name=f"{_safe_filename(row['name'])}.xlsx", key=f"dl_out_{row['id']}")
    if input_bytes:
        b3.download_button("⬇️ Store list", data=input_bytes, mime=XLSX_MIME, use_container_width=True,
                           file_name=row.get("input_filename") or "store_list.xlsx", key=f"dl_in_{row['id']}")
    with b4.popover("✏️ Rename", use_container_width=True):
        # A form sends the typed name and the click together (outside a form the click can be lost).
        with st.form(f"rename_form_{row['id']}", border=False):
            new_name = st.text_input("New name", value=row["name"], key=f"rename_input_{row['id']}")
            save_clicked = st.form_submit_button("Save name")
        if save_clicked:
            try:
                plans_db.rename_plan(row["id"], new_name)
                cache.pop(row["id"], None)
                cur = st.session_state.get("plan_current")
                if cur and cur["id"] == row["id"]:
                    cur["name"] = new_name.strip()
                st.rerun()
            except plans_db.SessionExpired:
                _session_expired()
            except Exception as e:
                st.error(str(e))
    with b5.popover("🗑️ Delete", use_container_width=True):
        st.write(f"Delete **{row['name']}**? This can't be undone.")
        if st.button("Yes, delete", type="primary", key=f"delete_yes_{row['id']}"):
            try:
                plans_db.delete_plan(row["id"])
                cache.pop(row["id"], None)
                cur = st.session_state.get("plan_current")
                if cur and cur["id"] == row["id"]:
                    for k in ("plan_current", "last_xlsx_bytes", "last_units", "last_log"):
                        st.session_state.pop(k, None)
                st.session_state["myplans_selected_id"] = None
                st.session_state["myplans_version"] = version + 1  # clear the selection
                st.rerun()
            except plans_db.SessionExpired:
                _session_expired()
            except Exception as e:
                st.error(str(e))

    params = row.get("params") or {}
    if params:
        with st.expander("Settings used for this plan"):
            nice = {k.replace("_", " ").capitalize(): ("" if v is None else str(v)) for k, v in params.items()}
            st.dataframe(pd.DataFrame(list(nice.items()), columns=["Setting", "Value"]),
                         hide_index=True, use_container_width=True)

    render_results_summary(output_bytes, row.get("log_text") or "", row.get("units", "km"))
