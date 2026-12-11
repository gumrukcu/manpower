#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ℹ️ How it works tab: the planning steps, the rules filled in with the current settings,
and a plain-language explanation of why the current plan came out the way it did."""

from __future__ import annotations

import html
import io
import math
from itertools import combinations
from typing import Optional

import pandas as pd
import streamlit as st

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Colours for the "where the time goes" bar (validated categorical palette; free time is neutral grey)
C_VISIT, C_HOP, C_HOME, C_FREE = "#257de0", "#f47230", "#00b894", "#d9dde3"

CSS = """
<style>
.hiw-flow { display:flex; gap:6px; align-items:stretch; flex-wrap:wrap; margin:4px 0 8px 0; }
.hiw-step { flex:1 1 150px; background:#ffffff; border:1px solid #e3e8f0; border-radius:12px; padding:12px 12px 10px 12px;
            box-shadow:0 1px 2px rgba(16,24,40,.04); }
.hiw-step.off { opacity:.45; }
.hiw-num { display:inline-flex; width:24px; height:24px; border-radius:12px; background:#1b6ef3; color:#fff;
           font-weight:600; font-size:.8rem; align-items:center; justify-content:center; margin-right:6px; }
.hiw-title { font-weight:600; font-size:.98rem; }
.hiw-body { color:#4b5563; font-size:.86rem; margin-top:6px; line-height:1.35; }
.hiw-arrow { align-self:center; color:#9ca3af; font-size:1.3rem; }
.hiw-bar { display:flex; gap:2px; height:26px; width:100%; margin:6px 0 6px 0; }
.hiw-bar div { height:100%; }
.hiw-bar div:first-child { border-radius:4px 0 0 4px; }
.hiw-bar div:last-child { border-radius:0 4px 4px 0; }
.hiw-legend { margin-bottom:10px; display:flex; flex-wrap:wrap; gap:14px; font-size:.86rem; color:#374151; }
.hiw-legend span.sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; }
</style>
"""


# ---------- helpers ----------
def even_weekday_patterns(n: int, workdays: int):
    """Same rule as scheduler.even_weekday_patterns: weekday sets whose gaps (counting across the
    weekend) are floor/ceil(workdays / n). Kept here so the app doesn't import the scheduler."""
    if n <= 0 or n > workdays:
        return []
    lo, hi = workdays // n, -(-workdays // n)
    out = []
    for combo in combinations(range(workdays), n):
        gaps = [combo[i + 1] - combo[i] for i in range(n - 1)] + [combo[0] + workdays - combo[-1]]
        if all(lo <= g <= hi for g in gaps):
            out.append(combo)
    return out


def _pat(combo) -> str:
    return "/".join(DAY_NAMES[i] for i in combo)


def _num(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def _hours(minutes: float) -> str:
    return f"{minutes / 60:,.0f} h"


def _day(label) -> str:
    """'Week1-Thu' -> 'Thu of week 1'."""
    w, _, d = str(label).partition("-")
    return f"{d} of week {w.replace('Week', '')}" if d else str(label)


def _metric(sheet: pd.DataFrame, name: str) -> Optional[float]:
    if sheet is None or sheet.empty or "Metric" not in sheet.columns:
        return None
    row = sheet[sheet["Metric"] == name]
    return float(row["Value"].iat[0]) if not row.empty else None


@st.cache_data(show_spinner=False)
def _load(xlsx_bytes: bytes):
    return pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=None)


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------- 1. steps ----------
def _render_steps(s: dict):
    u = s["dist_label"]
    home_on = s["home_base"] == "area"
    pool = s.get("merch_mode")
    steps = [
        ("📥 Read your stores",
         "Each Excel row gives a store, its city, minutes per visit, how often it's visited and its GPS location."),
        ("🏠 Areas & home bases",
         (f"Cities within <b>{_num(s['area_km'])} {u}</b> of each other form an area. Each area's most central "
          f"store is the home base where days start and end.") if home_on else
         "Off (Home base = None): days start at the first store and end at the last one."),
        ("📆 Fix visit days",
         "Every store gets fixed weekdays, evenly spaced across the week and the weekend "
         "(e.g. 2×/week → Tue/Fri, never Mon/Fri)."),
        ("👥 Assign merchandisers",
         "Each store goes to the merchandiser who can take it with the least extra time, preferably on days they "
         "already work. " + ("A fixed pool is used." if pool else
                             "A new merchandiser is added only when nobody can take the store.")),
        ("🧭 Order the routes",
         "Each day's stops are put in a short driving order" + (", from and back to the base." if home_on else ".")),
    ]
    parts = []
    for i, (title, body) in enumerate(steps, 1):
        off = " off" if (i == 2 and not home_on) else ""
        parts.append(f'<div class="hiw-step{off}"><span class="hiw-num">{i}</span><span class="hiw-title">{title}</span>'
                     f'<div class="hiw-body">{body}</div></div>')
        if i < len(steps):
            parts.append('<div class="hiw-arrow">→</div>')
    st.markdown(f'<div class="hiw-flow">{"".join(parts)}</div>', unsafe_allow_html=True)
    st.caption("The planner checks every rule below each time it places a visit. When a visit can't be placed "
               "without breaking a rule, it's listed as unscheduled with the reason.")


# ---------- 2. rules with the current settings ----------
def _monthly_example(weeks: int, s: dict) -> str:
    """e.g. ' (2×/month in 4 weeks = 2 visits: weeks 1 + 3 or 2 + 4)'."""
    mw = float(s.get("month_weeks") or 4.345)
    n = int(round(2 * weeks / mw))
    if n < 2 or n > weeks:
        return ""
    pats = [" + ".join(str(w + 1) for w in sorted(p)) for p in even_weekday_patterns(n, weeks)]
    shown = " or ".join(pats[:3]) + (" …" if len(pats) > 3 else "")
    return f" (2×/month in {weeks} weeks = {n} visits: weeks {shown})"


def _render_rules(s: dict):
    u, sp = s["dist_label"], s["speed_label"]
    home_on = s["home_base"] == "area"
    cap = float(s["daily_capacity"])
    wd = int(s["workdays"])
    weeks = int(s["weeks"])
    days = ", ".join(DAY_NAMES[:wd])

    if s.get("default_travel_set") and s.get("default_travel") is not None:
        travel = f"Every drive between two stops counts as **{_num(float(s['default_travel']))} minutes** (fixed)."
    else:
        travel = f"Driving time = distance ÷ **{_num(float(s['speed']))} {sp}**."
    if s["road_engine"] == "osrm":
        travel += " Distances are **real road distances** (OSRM)."
    else:
        travel += (" Distances are **straight-line** distances ("
                   + ("on the Earth's real shape" if s["distance_model"] == "geodesic" else "fast sphere formula")
                   + "), so real driving distances are longer.")

    scope = ("**every pair** of stores on the same day" if s["distance_scope"] == "all_day"
             else "**consecutive stops** on the same day")
    if s["frequency_period"] == "month":
        freq = (f"Frequency is **per month** by default: visits in the plan = frequency × {weeks} weeks ÷ "
                f"{s['month_weeks']:.3f} weeks per month, rounded, spread over the weeks.")
    else:
        freq = f"Frequency is **per week** by default: a 2×/week store gets 2 × {weeks} = **{2 * weeks} visits** in the plan."
    freq += " A *Frequency Period* column in the Excel overrides this per store."

    rules = [
        ("⏱️ Workday length",
         f"A merchandiser works **{days}** for **{weeks} week(s)**. A day is at most **{_num(cap)} minutes** "
         f"({cap / 60:.1f} h) of visits + driving" + (", including the drive from and back to the home base" if home_on else "")
         + ". It's never exceeded."),
        ("🚗 Travel", travel),
        ("📏 Same-day distance",
         f"Stores visited on the same day are at most **{_num(float(s['max_km_same_day']))} {u}** apart, checked for {scope}."),
        ("🔁 Visits in the plan", freq),
        ("📆 Visit spacing",
         "A store is never visited twice on one day. A store with the same number of visits every week keeps the "
         "**same weekdays every week**, chosen so the gaps between visits are as even as possible, counting across "
         "the weekend. Allowed weekdays with your settings are in the table below. **Monthly** stores get at most "
         "one visit a week, on the same weekday, in **evenly spaced weeks**" + _monthly_example(weeks, s) + "."),
        ("🏪 Store and merchandiser",
         "All visits to a store are done by **the same merchandiser**." if s["keep_store_together"] else
         "A store's visits **may be shared** between merchandisers."),
        ("🧩 When a store doesn't fit",
         "If not all of a store's visits fit, **the whole store is left unscheduled**." if not s["partial_stores"] else
         "If not all of a store's visits fit, **the ones that fit are scheduled** and only the rest are listed."),
        ("🏠 Home base",
         (f"Cities within **{_num(float(s['area_km']))} {u}** form an area; a merchandiser only works in one area and "
          f"starts and ends each day at its base (the area's most central store). A store too far for a day trip "
          f"gets a merchandiser based near it.") if home_on else
         "Off: days start at the first store and end at the last one; no home trips are counted."),
        ("👥 Team size",
         (f"A fixed pool of **{s['merch_count']} merchandisers** is used." if s.get("merch_mode") == "count" else
          f"A fixed pool is used: **{s.get('merch_names') or '—'}**." if s.get("merch_mode") == "names" else
          "Automatic: a new merchandiser is added only when no existing one can take a store. Among those who can, "
          "the planner picks the one who can take the most visits, then the one who adds the fewest minutes.")),
        ("📌 Fill busy days first",
         "Among a store's allowed days, the planner prefers days the merchandiser already works, so days are full "
         "and the team stays small."),
        ("🧭 Route order",
         "Each day starts with the stop nearest " + ("the base" if home_on else "the day's centre")
         + ", then goes to the nearest next stop, with one improvement pass. The shorter of that order and the "
         "planned order is kept."),
    ]
    for i, (title, text) in enumerate(rules, 1):
        st.markdown(f"**{i}. {title}** — {text}")

    # Allowed weekday patterns for the current workdays
    rows = []
    for n in range(1, min(wd, 4) + 1):
        pats = even_weekday_patterns(n, wd)
        lo, hi = wd // n, -(-wd // n)
        gap = f"{lo} workdays" if lo == hi else f"{lo}–{hi} workdays"
        if n == 1:
            shown = "Any one weekday, the same every week"
        else:
            shown = ", ".join(_pat(p) for p in pats)
        excluded = ""
        if n == 2 and wd >= 4:
            bad = [c for c in combinations(range(wd), 2) if c not in pats]
            excluded = ", ".join(_pat(c) for c in bad)
        rows.append({"Visits / week": f"{n}×", "Allowed weekdays": shown,
                     "Gap between visits": gap if n > 1 else "1 week", "Not allowed (too uneven)": excluded})
    st.markdown(f"**Allowed visit days with {wd} workdays a week**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"Allowed weekdays": st.column_config.TextColumn(width="large"),
                                "Not allowed (too uneven)": st.column_config.TextColumn(width="medium")})
    if wd < 7:
        st.caption(f"Stores with more than {wd} visits a week can't all fit; the extra visits are listed as unscheduled. "
                   "Stores whose weekly count varies (e.g. 1.5×/week) keep same-week visits apart, "
                   "but their weekdays can change between weeks.")


# ---------- 3. why this result ----------
REASON_ADVICE = {
    "capacity": ("No day had enough time left",
                 "Raise “Daily capacity”, or remove the fixed merchandiser pool so more people can be added."),
    "distance_all_day": ("Too far from the other stops of every possible day",
                         "Raise “Max distance between same-day visits”, or set “Distance scope” to “adjacent”."),
    "distance_adjacent": ("Too far from the previous stop on every possible day",
                          "Raise “Max distance between same-day visits”."),
    "visit duration > daily_capacity": ("One visit is longer than a whole workday",
                                        "Raise “Daily capacity”, or shorten the visit in the Excel."),
    "more_visits_per_week_than_workdays": ("More visits per week than workdays",
                                           "Lower the frequency or raise “Workdays per week”."),
    "duplicate_same_day": ("More visits per week than workdays",
                           "Lower the frequency or raise “Workdays per week”."),
    "visit_spacing": ("No evenly spaced weekdays were free",
                      "Choose “Schedule the visits that fit”, or turn off “Keep each store with one merchandiser”."),
    "missing_gps": ("Missing GPS (Lat/Long)", "Add Lat/Long for these stores in the Excel."),
    "min_gap_days": ("Minimum gap between visits", "Lower the minimum gap."),
    "no_slot_found": ("No suitable day found", "Check “Daily capacity” and the distance settings."),
}


def _time_bar(parts):
    total = sum(v for _, v, _ in parts) or 1.0
    segs, legend = [], []
    for label, val, color in parts:
        pct = val / total * 100
        if pct <= 0:
            continue
        tip = html.escape(f"{label}: {pct:.0f}% ({_hours(val)})")
        segs.append(f'<div title="{tip}" style="width:{pct:.2f}%;background:{color}"></div>')
        legend.append(f'<span><span class="sw" style="background:{color}"></span>{html.escape(label)} '
                      f'<b>{pct:.0f}%</b> · {_hours(val)}</span>')
    st.markdown(f'<div class="hiw-bar">{"".join(segs)}</div><div class="hiw-legend">{"".join(legend)}</div>'
                '<div style="height:12px"></div>',
                unsafe_allow_html=True)


def _render_why(xlsx_bytes: bytes, units: str, params: Optional[dict], plan_name: Optional[str]):
    sheets = _load(xlsx_bytes)
    sched = sheets.get("Schedule", pd.DataFrame())
    summary = sheets.get("Summary", pd.DataFrame())
    effort = sheets.get("Effort_Summary", pd.DataFrame())
    unsched = sheets.get("Unscheduled", pd.DataFrame())
    if sched.empty:
        st.info("This plan has no scheduled visits, so there's nothing to explain yet.")
        return
    u = "mi" if units == "mi" else "km"
    params = params or {}

    cap = _metric(effort, "Daily Capacity (min)") or float(params.get("daily_capacity") or 480)
    wd = int(_metric(effort, "Workdays") or params.get("workdays") or 5)
    weeks = int(_metric(effort, "Weeks") or params.get("weeks") or 1)
    per_merch = cap * wd * weeks

    num = lambda c: pd.to_numeric(sched[c], errors="coerce").fillna(0.0) if c in sched.columns else pd.Series(0.0, index=sched.index)
    dur, trav, ret = num("Duration"), num("ActualTravel"), num("ReturnTravel")
    home_mode = "BaseLat" in sched.columns and sched["BaseLat"].notna().any()
    first = (pd.to_numeric(sched["Seq"], errors="coerce") == 1) if "Seq" in sched.columns else pd.Series(False, index=sched.index)
    home_min = float(trav[first].sum() + ret.sum()) if home_mode else 0.0
    hop_min = float(trav.sum()) - (float(trav[first].sum()) if home_mode else 0.0)
    visit_min = float(dur.sum())
    work_min = visit_min + hop_min + home_min

    merchs = int(sched["Merchandiser"].nunique())
    work_days = int(sched[["Merchandiser", "Day"]].drop_duplicates().shape[0])
    lb = math.ceil(work_min / per_merch - 1e-9) if per_merch else 0

    title = f"for **{plan_name}**" if plan_name else "for the current plan"
    st.markdown(f"#### Why this result {title}")

    # --- Coverage ---
    req = len(sched) + len(unsched)
    if unsched.empty:
        st.markdown(f"✅ **All {req:,} visits are scheduled.** Every store gets the number of visits in your Excel.")
    else:
        st.markdown(f"⚠️ **{len(sched):,} of {req:,} visits are scheduled.** {len(unsched):,} couldn't be placed "
                    "without breaking a rule:")
        rows = []
        for reason, cnt in unsched["Reason"].astype(str).value_counts().items():
            label, advice = REASON_ADVICE.get(reason, (reason, ""))
            stores = unsched[unsched["Reason"].astype(str) == reason]
            n_st = stores[["Store", "City"]].drop_duplicates().shape[0] if {"Store", "City"} <= set(stores.columns) else None
            rows.append({"Reason": label, "Visits": int(cnt), "Stores": n_st, "What you can change": advice})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # --- Team size ---
    st.markdown(f"##### 👥 Why {merchs} merchandiser{'s' if merchs != 1 else ''}")
    lines = [
        f"**Workload:** the plan has **{_hours(work_min)}** of work: {_hours(visit_min)} in stores and "
        f"{_hours(hop_min + home_min)} driving. One merchandiser can work **{_hours(per_merch)}** in this plan "
        f"({cap:.0f} min × {wd} days × {weeks} week{'s' if weeks != 1 else ''}). "
        f"{_hours(work_min)} ÷ {_hours(per_merch)} = {work_min / per_merch:.2f}, so at least **{lb}** are needed."
    ]
    floor_ = lb

    area_df = None
    local = []
    if "Area" in sched.columns and sched["Area"].notna().any():
        s2 = sched.assign(_w=dur + trav + ret)
        rows = []
        for area, g in s2.groupby("Area"):
            need = float(g["_w"].sum()) / per_merch
            # the area's own base = the most common base; other bases are local bases near far-away stores
            bases = g.groupby(["BaseLat", "BaseLong"])["Merchandiser"].nunique().sort_values(ascending=False)
            main = bases.index[0] if len(bases) else None
            for m, gm in g.groupby("Merchandiser"):
                b = (gm["BaseLat"].iat[0], gm["BaseLong"].iat[0])
                if main is not None and b != main and pd.notna(b[0]):
                    km = _haversine_km(b[0], b[1], main[0], main[1])
                    near = gm.assign(_d=((gm["Lat"] - b[0]) ** 2 + (gm["Long"] - b[1]) ** 2)).sort_values("_d")["Store"].iat[0]
                    local.append((m, area, near, km * (0.621371 if u == "mi" else 1.0)))
            rows.append({"Area": area, "Cities": ", ".join(sorted(g["City"].astype(str).unique())),
                         "Stores": g[["Store", "City"]].drop_duplicates().shape[0],
                         "Workload (merchandisers)": round(need, 1), "Needs at least": math.ceil(need - 1e-9),
                         "Used": g["Merchandiser"].nunique()})
        area_df = pd.DataFrame(rows).sort_values("Workload (merchandisers)", ascending=False)
        area_floor = int(area_df["Needs at least"].sum())
        if len(area_df) > 1 and area_floor > floor_:
            lines.append(f"**Areas:** merchandisers stay in their own area, so each of the **{len(area_df)} areas** is "
                         f"rounded up on its own: together they need at least **{area_floor}**.")
            floor_ = area_floor
        elif len(area_df) > 1:
            lines.append(f"**Areas:** {len(area_df)} areas; rounding each one up doesn't need anyone extra.")

    peak_day, peak_need = None, 0
    if not summary.empty:
        wk = summary.assign(Weekday=summary["Day"].astype(str).str.split("-").str[-1])
        per = wk.groupby("Day")["DailyMinutes"].sum()
        peak_day = per.idxmax()
        peak_need = math.ceil(per.max() / cap - 1e-9)
        if peak_need > floor_:
            lines.append(f"**Busiest day:** stores keep fixed weekdays, and **{_day(peak_day)}** has "
                         f"{_hours(per.max())} of work = **{peak_need}** merchandisers' days. So at least {peak_need} "
                         f"are needed that day.")
            floor_ = peak_need

    if local:
        names = "; ".join(f"**{m}** near {html.escape(str(st_))} ({km:,.0f} {u} from the {a} base)"
                          for m, a, st_, km in local[:5])
        who = "1 merchandiser is" if len(local) == 1 else f"{len(local)} merchandisers are"
        lines.append(f"**Far-away stores:** {who} based near stores too far for a day trip from their area's base: "
                     f"{names}.")

    extra = merchs - floor_
    if extra <= 0:
        lines.append(f"✅ **{merchs} is the minimum** these rules allow.")
    else:
        dist = params.get("max_km_same_day")
        dist_txt = f"max {_num(float(dist))} {u} between same-day stores" if dist not in (None, "") else "the same-day distance limit"
        lines.append(f"**{extra} more** {'is' if extra == 1 else 'are'} needed because of {dist_txt}, the fixed evenly "
                     f"spaced weekdays and keeping each store with one merchandiser. Together they mean some days "
                     f"can't be filled completely.")
    for ln in lines:
        st.markdown("- " + ln)
    if area_df is not None and len(area_df) > 0:
        st.dataframe(area_df, hide_index=True, use_container_width=True,
                     column_config={"Workload (merchandisers)": st.column_config.NumberColumn(format="%.1f",
                                    help="Work minutes in the area ÷ what one merchandiser can work in this plan.")})

    # --- Where the time goes ---
    st.markdown("##### ⏱️ Where the time goes")
    cap_total = work_days * cap
    free = max(0.0, cap_total - work_min)
    parts = [("In stores", visit_min, C_VISIT), ("Driving between stores", hop_min, C_HOP)]
    if home_mode:
        parts.append(("Driving from/to the base", home_min, C_HOME))
    parts.append(("Free time", free, C_FREE))
    _time_bar(parts)
    util = work_min / cap_total * 100 if cap_total else 0
    drive_share = (hop_min + home_min) / work_min * 100 if work_min else 0
    msg = (f"Over **{work_days} work days**, merchandisers are **{util:.0f}% busy** on average. "
           f"**{drive_share:.0f}%** of their working time is driving.")
    if home_mode and home_min > 0:
        msg += f" The drive from and back to the base takes {home_min / work_days:.0f} min a day on average."
    st.markdown(msg)

    dist_sheet = sheets.get("DailyMiles" if u == "mi" else "DailyKM")
    dcol = "DayMiles" if u == "mi" else "DayKM"
    if dist_sheet is not None and dcol in dist_sheet.columns and not dist_sheet.empty:
        dd = pd.to_numeric(dist_sheet[dcol], errors="coerce")
        top = dist_sheet.loc[dd.idxmax()]
        st.caption(f"🚗 {dd.sum():,.0f} {u} in total, {dd.mean():,.0f} {u} per work day on average. Longest day: "
                   f"{top['Merchandiser']} on {_day(top['Day'])} ({dd.max():,.0f} {u}).")

    # --- Visit spacing ---
    st.markdown("##### 📆 Visit days")
    v = sched.assign(Week=sched["Day"].astype(str).str.split("-").str[0],
                     Wd=sched["Day"].astype(str).str.split("-").str[-1])
    order = {d: i for i, d in enumerate(DAY_NAMES)}
    rows, fixed, total_st = {}, 0, 0
    for (store, city), g in v.groupby(["Store", "City"]):
        per_week = g.groupby("Week")["Wd"].apply(lambda x: tuple(sorted(x, key=lambda d: order.get(d, 9))))
        counts = {len(p) for p in per_week}
        total_st += 1
        if len(counts) != 1:
            continue
        n = counts.pop()
        same = per_week.nunique() == 1
        fixed += same
        r = rows.setdefault(n, {"stores": 0, "same": 0, "patterns": {}})
        r["stores"] += 1
        r["same"] += same
        key = "/".join(per_week.iat[0])
        r["patterns"][key] = r["patterns"].get(key, 0) + 1
    out = []
    for n in sorted(rows):
        r = rows[n]
        pats = sorted(r["patterns"].items(), key=lambda kv: -kv[1])
        out.append({"Visits / week": f"{n}×", "Stores": r["stores"],
                    "Same weekdays every week": f"{r['same']} of {r['stores']}",
                    "Weekdays used (stores)": ", ".join(f"{p} ({c})" for p, c in pats[:6]) + (" …" if len(pats) > 6 else "")})
    if out:
        st.markdown(f"**{fixed} of {total_st} stores** are visited on the same weekdays every week, evenly spaced "
                    "across the week. Stores are spread over different weekdays so no day gets overloaded.")
        st.dataframe(pd.DataFrame(out), hide_index=True, use_container_width=True)


# ---------- entry point ----------
def render_how_it_works(settings: dict, xlsx_bytes: Optional[bytes], units: str = "km",
                        plan_params: Optional[dict] = None, plan_name: Optional[str] = None):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("### How the planner works")
    _render_steps(settings)

    st.markdown("### The rules, with your current settings")
    st.caption("These follow the settings in the sidebar. Change a setting and the text updates.")
    _render_rules(settings)

    st.divider()
    if xlsx_bytes:
        _render_why(xlsx_bytes, units, plan_params, plan_name)
    else:
        st.markdown("#### Why this result")
        st.info("Run a plan in **📅 Generate plan**" + (" or open one from **📁 My plans**" if settings.get("has_accounts") else "")
                + " to see why it came out the way it did: team size, where the time goes and visit days.")
