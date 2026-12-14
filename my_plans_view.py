#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""'My plans' tab: the signed-in user's saved plans — open, rename, download, delete."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

import plans_db
from results_view import render_results_summary
from timefmt import browser_tz, date_time, iso_text
from user_auth import logout

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _session_expired():
    logout("Your session expired. Please log in again.")
    st.rerun()


def _fmt_time(iso: str) -> str:
    return iso_text(iso)


def _safe_filename(name: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in " ._-" else " " for ch in name).strip()
    return " ".join(keep.split())[:80] or "plan"


def open_plan(row: dict, output_bytes: bytes) -> None:
    """Make a saved plan the current one: results panel + Map tab show it."""
    st.session_state["last_xlsx_bytes"] = output_bytes
    st.session_state["last_units"] = row.get("units", "km")
    st.session_state["last_log"] = row.get("log_text") or ""
    st.session_state["last_params"] = row.get("params") or {}
    st.session_state["plan_current"] = {"id": row["id"], "name": row["name"]}


# ---------- small caches (per browser session) ----------
_LIST_TTL_SECONDS = 60


def get_plans_list() -> list:
    """The user's plans (without files). Cached briefly so map filters don't hit the database each time."""
    cached = st.session_state.get("myplans_list")
    now = datetime.now().timestamp()
    if cached and now - cached[0] < _LIST_TTL_SECONDS:
        return _upgrade_old_names(cached[1])   # no-op once done for this time zone
    plans = plans_db.list_plans()
    plans = _upgrade_old_names(plans)
    st.session_state["myplans_list"] = (now, plans)
    return plans


# Automatic plan names end with a date and time: "us_demo · Dec 11, 2026 1:30 PM"
# (older ones with a 24-hour UTC time: "us_demo · Dec 11, 2026 18:30").
_AUTO_SUFFIX = re.compile(r"^(.*· )([A-Z][a-z]{2} \d{1,2}, \d{4} (\d{1,2}:\d{2})( [AP]M)?)$")


def _upgrade_old_names(plans: list) -> list:
    """Once per session (and time zone): put automatic plan names in the viewer's own time.
    - 24-hour names (UTC) -> converted to the viewer's time with AM/PM.
    - AM/PM names more than 45 min away from when the plan was saved (as seen on this computer),
      i.e. written in another time zone -> the time the plan was saved, in the viewer's time.
    Names the user typed themselves don't end with that pattern and are kept."""
    tz = browser_tz()
    if tz is None:          # not known yet (first run after login): try again on the next run
        return plans
    flag = f"myplans_names_tz_{tz.key}"
    if st.session_state.get(flag):
        return plans
    st.session_state[flag] = True
    for p in plans:
        m = _AUTO_SUFFIX.match(p.get("name") or "")
        if not m:
            continue
        try:
            if m.group(4):     # AM/PM: compare with the saved time, on this computer's clock
                shown = datetime.strptime(m.group(2), "%b %d, %Y %I:%M %p")
                saved = datetime.fromisoformat(str(p["created_at"]).replace("Z", "+00:00"))
                saved_local = saved.astimezone(tz).replace(tzinfo=None)
                if abs((shown - saved_local).total_seconds()) <= 45 * 60:
                    continue
                when = saved
            else:              # old 24-hour UTC name
                when = datetime.strptime(m.group(2), "%b %d, %Y %H:%M").replace(tzinfo=timezone.utc)
            new_name = m.group(1) + date_time(when, with_zone=False)
            if new_name != p["name"]:
                plans_db.rename_plan(p["id"], new_name)
                p["name"] = new_name
        except Exception:
            pass   # keep the old name; it's only cosmetic
    return plans


def invalidate_plans_list() -> None:
    st.session_state.pop("myplans_list", None)


def load_plan_cached(plan_id: str):
    cache = st.session_state.setdefault("myplans_cache", {})
    if plan_id not in cache:
        cache[plan_id] = plans_db.load_plan(plan_id)
    return cache[plan_id]


# ---------- plan picker on the Map tab ----------
_PICK_KEY = "plan_map_pick"
_UNSAVED = "__unsaved__"
_NONE = "__none__"


def _on_map_pick() -> None:
    pid = st.session_state.get(_PICK_KEY)
    if pid in (None, _UNSAVED, _NONE):
        return
    try:
        row, _inp, out = load_plan_cached(pid)
        open_plan(row, out)
    except plans_db.SessionExpired:
        logout("Your session expired. Please log in again.")
    except Exception as e:
        st.session_state["plan_pick_error"] = f"Couldn't load this plan: {e}"


def render_plan_picker() -> None:
    """'Plan' dropdown at the top of the Map tab: show any saved plan on the map."""
    try:
        plans = get_plans_list()
    except plans_db.SessionExpired:
        _session_expired()
    except Exception as e:
        st.warning(f"Couldn't load your saved plans: {e}")
        return
    if not plans:
        return

    # add the creation time unless the name already ends with it (the suggested names do)
    names = {p["id"]: p["name"] if p["name"].endswith(_fmt_time(p["created_at"]).rsplit(" ", 1)[0])
             else f'{p["name"]}  ·  {_fmt_time(p["created_at"])}' for p in plans}
    current = st.session_state.get("plan_current")
    options = []
    if current and current["id"] in names:
        wanted = current["id"]
    elif st.session_state.get("last_xlsx_bytes"):
        options.append(_UNSAVED)          # a plan run in this session that isn't saved
        wanted = _UNSAVED
    else:
        options.append(_NONE)
        wanted = _NONE
    options += [p["id"] for p in plans]

    # keep the dropdown in step with whatever plan is current (e.g. after a new run or Open)
    if st.session_state.get(_PICK_KEY) != wanted:
        st.session_state[_PICK_KEY] = wanted

    labels = {_UNSAVED: "Latest run (not saved)", _NONE: "— Choose a saved plan —", **names}
    st.selectbox("Plan", options, key=_PICK_KEY, format_func=lambda o: labels.get(o, o),
                 on_change=_on_map_pick, help="Pick any of your saved plans to see it on the map.")
    err = st.session_state.pop("plan_pick_error", None)
    if err:
        st.error(err)


def _routing_label(params: dict) -> str:
    """How distances were measured for a plan: road network (OSRM) or straight line."""
    if str(params.get("road_engine", "none")).lower() == "osrm":
        return "🛣️ Road (OSRM)"
    if not params:
        return "–"  # plan saved without settings
    return "📏 Straight-line"


def _plans_table(plans: list) -> pd.DataFrame:
    rows = []
    for p in plans:
        s = p.get("summary") or {}
        u = s.get("units") or p.get("units") or "km"
        rows.append({
            "Name": p["name"],
            "Store list": p.get("input_filename") or "",
            "Routing": _routing_label(p.get("params") or {}),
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
        plans = get_plans_list()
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
               + (f" · store list **{row['input_filename']}**" if row.get("input_filename") else "")
               + f" · distances: **{_routing_label(row.get('params') or {})}**")

    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("🗺️ Open on map", type="primary", use_container_width=True, key=f"open_{row['id']}"):
        open_plan(row, output_bytes)
        # rerun so the Generate and Map tabs (drawn earlier on the page) show this plan too
        st.session_state["flash"] = f"Opened “{row['name']}”. ℹ️ How it works explains why it came out this way."
        st.session_state["goto_map"] = True     # app.py switches to the Map tab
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
                invalidate_plans_list()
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
                invalidate_plans_list()
                cur = st.session_state.get("plan_current")
                if cur and cur["id"] == row["id"]:
                    for k in ("plan_current", "last_xlsx_bytes", "last_units", "last_log", "last_params"):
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
