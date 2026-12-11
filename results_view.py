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
    "visit_spacing": "Visits of the store would be too close together in the week",
    "more_visits_per_week_than_workdays": "More visits per week than workdays",
}


def _metric(sheet: pd.DataFrame, name: str) -> Optional[float]:
    if sheet is None or sheet.empty:
        return None
    row = sheet[sheet["Metric"] == name]
    return float(row["Value"].iat[0]) if not row.empty else None


@st.cache_data(show_spinner=False)
def _load(xlsx_bytes: bytes):
    return pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=None)


def compute_summary(xlsx_bytes: bytes, units: str = "km") -> dict:
    """Headline numbers of a plan (used by the results panel and stored with saved plans)."""
    sheets = _load(xlsx_bytes)
    sched = sheets.get("Schedule", pd.DataFrame())
    summary = sheets.get("Summary", pd.DataFrame())
    effort = sheets.get("Effort_Summary", pd.DataFrame())
    unsched = sheets.get("Unscheduled", pd.DataFrame())
    total_sheet = sheets.get("Weekly_Miles" if units == "mi" else "Weekly_KM", pd.DataFrame())
    total_col = "TotalMiles" if units == "mi" else "TotalKM"
    util = pd.to_numeric(summary.get("UtilizationPct", pd.Series(dtype=float)), errors="coerce")
    scheduled, missed = len(sched), len(unsched)
    required = scheduled + missed

    def _num(x):
        return None if x is None or pd.isna(x) else float(x)

    return {
        "scheduled": scheduled,
        "unscheduled": missed,
        "required": required,
        "coverage_pct": (scheduled / required * 100.0) if required else 0.0,
        "merchandisers": int(sched["Merchandiser"].nunique()) if not sched.empty else 0,
        "merch_lower_bound": _num(_metric(effort, "Effort-based Merch (Global LB, Scheduled)")),
        "peak_day_need": _num(_metric(effort, "Peak-day Effort Merch (Concurrency)")),
        "daily_capacity": _num(_metric(effort, "Daily Capacity (min)")) or 0.0,
        "avg_util_pct": float(util.mean()) if not util.dropna().empty else 0.0,
        "max_util_pct": float(util.max()) if not util.dropna().empty else 0.0,
        "days_over_capacity": int((util > 100.01).sum()),
        "total_distance": float(pd.to_numeric(total_sheet.get(total_col, pd.Series(dtype=float)), errors="coerce").sum()),
        "work_days": int(summary[["Merchandiser", "Day"]].drop_duplicates().shape[0]) if not summary.empty else 0,
        "units": "mi" if units == "mi" else "km",
    }


def render_results_summary(xlsx_bytes: bytes, log_text: str = "", units: str = "km"):
    sheets = _load(xlsx_bytes)
    sched = sheets.get("Schedule", pd.DataFrame())
    summary = sheets.get("Summary", pd.DataFrame())
    unsched = sheets.get("Unscheduled", pd.DataFrame())
    u = "mi" if units == "mi" else "km"

    s = compute_summary(xlsx_bytes, units)
    scheduled, missed, required = s["scheduled"], s["unscheduled"], s["required"]
    coverage, merchs = s["coverage_pct"], s["merchandisers"]
    lower_bound, peak_need, capacity = s["merch_lower_bound"], s["peak_day_need"], s["daily_capacity"]
    avg_util, max_util, over_days = s["avg_util_pct"], s["max_util_pct"], s["days_over_capacity"]
    total_dist, work_days = s["total_distance"], s["work_days"]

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
    skipped = sheets.get("Skipped_Rows")
    if skipped is not None and not skipped.empty:
        rows = ", ".join(str(r) for r in skipped.get("Excel row", pd.Series(dtype=int)).tolist()[:10])
        st.warning(f"⚠️ {len(skipped)} row(s) of your Excel were skipped because the duration or frequency is "
                   f"missing (Excel row {rows}{' …' if len(skipped) > 10 else ''}). They're listed in the "
                   f"**Skipped_Rows** sheet of the downloaded Excel.")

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
            ret_col = next((x for x in ("ReturnMiles", "ReturnKM") if x in sched.columns), None)
            sched = sched.assign(_dist=(pd.to_numeric(sched[hop_col], errors="coerce").fillna(0.0) if hop_col else 0.0)
                                 + (pd.to_numeric(sched[ret_col], errors="coerce").fillna(0.0) if ret_col else 0.0))
            agg = dict(Visits=("Store", "size"), Stores=("Store", "nunique"), Days=("Day", "nunique"),
                       Distance=("_dist", "sum"))
            if "Area" in sched.columns:   # home-base plans
                agg["Area"] = ("Area", "first")
            w = sched.groupby("Merchandiser").agg(**agg).reset_index()
            if "Area" in w.columns:
                w = w[["Merchandiser", "Area"] + [c for c in w.columns if c not in ("Merchandiser", "Area")]]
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
