#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optimization results panel: how well the plan met the goals, read from the scheduler's Excel."""

from __future__ import annotations

import io
from typing import Optional

import pandas as pd
import streamlit as st

REASON_LABELS = {
    "capacity": "Not enough time left in any day",
    "duplicate_same_day": "More visits per week than workdays",
    "distance_all_day": "Too far from the day's other stops",
    "distance_adjacent": "Too far from the previous stop",
    "min_gap_days": "Minimum gap between visits",
    "missing_gps": "Missing GPS (Lat/Long)",
    "visit duration > daily_capacity": "Single visit longer than a workday",
    "no_slot_found": "No suitable day found",
}


def _metric(sheet: pd.DataFrame, name: str) -> Optional[float]:
    if sheet is None or sheet.empty:
        return None
    row = sheet[sheet["Metric"] == name]
    return float(row["Value"].iat[0]) if not row.empty else None


@st.cache_data(show_spinner=False)
def _load(xlsx_bytes: bytes):
    return pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=None)


def render_results_summary(xlsx_bytes: bytes, log_text: str = "", units: str = "km"):
    sheets = _load(xlsx_bytes)
    sched = sheets.get("Schedule", pd.DataFrame())
    summary = sheets.get("Summary", pd.DataFrame())
    effort = sheets.get("Effort_Summary", pd.DataFrame())
    unsched = sheets.get("Unscheduled", pd.DataFrame())
    total_sheet = sheets.get("Weekly_Miles" if units == "mi" else "Weekly_KM", pd.DataFrame())
    total_col = "TotalMiles" if units == "mi" else "TotalKM"
    u = "mi" if units == "mi" else "km"

    scheduled = len(sched)
    missed = len(unsched)
    required = scheduled + missed
    coverage = (scheduled / required * 100.0) if required else 0.0
    merchs = sched["Merchandiser"].nunique() if not sched.empty else 0
    lower_bound = _metric(effort, "Effort-based Merch (Global LB, Scheduled)")
    peak_need = _metric(effort, "Peak-day Effort Merch (Concurrency)")
    capacity = _metric(effort, "Daily Capacity (min)") or 0.0
    util = pd.to_numeric(summary.get("UtilizationPct", pd.Series(dtype=float)), errors="coerce")
    avg_util = float(util.mean()) if not util.empty else 0.0
    max_util = float(util.max()) if not util.empty else 0.0
    over_days = int((util > 100.01).sum())
    total_dist = float(pd.to_numeric(total_sheet.get(total_col, pd.Series(dtype=float)), errors="coerce").sum())
    work_days = summary[["Merchandiser", "Day"]].drop_duplicates().shape[0] if not summary.empty else 0

    st.markdown("### Optimization results")

    # Plain-language headline
    parts = []
    if missed == 0:
        parts.append(f"✅ **All {required:,} required visits are scheduled**")
    else:
        parts.append(f"⚠️ **{scheduled:,} of {required:,} required visits are scheduled** ({missed:,} could not be placed)")
    team = f"using **{merchs} merchandisers**"
    if lower_bound:
        team += f" (theoretical minimum by workload: {int(lower_bound)}"
        team += f", busiest day needs {int(peak_need)})" if peak_need else ")"
    parts.append(team + ".")
    if over_days == 0:
        parts.append(f"Every workday fits within the {capacity:.0f}-minute capacity,")
    else:
        parts.append(f"{over_days} workday(s) exceed the {capacity:.0f}-minute capacity,")
    parts.append(f"and merchandisers are **{avg_util:.0f}% utilized** on average.")
    st.markdown(" ".join(parts))

    c = st.columns(5)
    c[0].metric("Visit coverage", f"{coverage:.0f}%", f"{scheduled:,} / {required:,} visits",
                delta_color="normal" if missed == 0 else "inverse")
    c[1].metric("Merchandisers", f"{merchs}",
                help="Theoretical minimum = total work minutes ÷ capacity per merchandiser. "
                     "The real plan also has to respect distance, frequency and one-merchandiser-per-store rules.")
    if lower_bound:
        c[1].caption(f"Theoretical minimum {int(lower_bound)}")
    c[2].metric("Avg. utilization", f"{avg_util:.0f}%")
    c[2].caption(f"Busiest day {max_util:.0f}%")
    c[3].metric("Days over capacity", f"{over_days}")
    c[3].caption("None ✓" if over_days == 0 else "⚠️ See the Summary sheet")
    c[4].metric("Total travel", f"{total_dist:,.0f} {u}")
    if work_days:
        c[4].caption(f"{total_dist / work_days:,.1f} {u} per merchandiser-day")

    left, right = st.columns([1.6, 1]) if missed else (st.container(), None)
    with left:
        st.markdown("##### Workload per merchandiser")
        if not sched.empty:
            hop_col = next((x for x in ("HopMiles", "HopKM") if x in sched.columns), None)
            w = sched.groupby("Merchandiser").agg(
                Visits=("Store", "size"),
                Stores=("Store", "nunique"),
                Days=("Day", "nunique"),
                Distance=(hop_col, "sum") if hop_col else ("Store", "size"),
            ).reset_index()
            if not summary.empty:
                us = summary.groupby("Merchandiser").agg(AvgMin=("DailyMinutes", "mean"),
                                                         Util=("UtilizationPct", "mean")).reset_index()
                w = w.merge(us, on="Merchandiser", how="left")
            w["_n"] = w["Merchandiser"].str.extract(r"(\d+)$")[0].astype(float)
            w = w.sort_values(["_n", "Merchandiser"]).drop(columns="_n")
            st.dataframe(
                w, hide_index=True, use_container_width=True,
                column_config={
                    "Days": st.column_config.NumberColumn("Work days"),
                    "Distance": st.column_config.NumberColumn(f"Distance ({u})", format="%.0f"),
                    "AvgMin": st.column_config.NumberColumn("Avg min/day", format="%.0f"),
                    "Util": st.column_config.ProgressColumn("Avg utilization", format="%.0f%%",
                                                           min_value=0, max_value=100),
                },
            )
    if right is not None:
        with right:
            st.markdown("##### Why visits couldn't be placed")
            reasons = (unsched["Reason"].map(lambda r: REASON_LABELS.get(str(r), str(r)))
                       .value_counts().rename_axis("Reason").reset_index(name="Visits"))
            st.dataframe(reasons, hide_index=True, use_container_width=True)
            st.caption("Full list in the **Unscheduled** sheet of the Excel.")

    if log_text:
        with st.expander("Scheduler log"):
            st.code(log_text, language="text")
