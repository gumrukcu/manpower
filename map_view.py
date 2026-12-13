#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interactive map view for scheduler results (Streamlit + Folium).

Reads the Excel produced by scheduler.py and lets the user explore it:
- filter by week / day, merchandiser, city, cluster, store name
- one day selected  -> numbered route per merchandiser with estimated arrival times
- all days selected -> store coverage (one marker per store, sized by visit count)
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, time as dtime
from typing import Dict, List, Optional

import folium
import numpy as np
import pandas as pd
import streamlit as st
import json

import streamlit.components.v1 as components
from folium.plugins import Fullscreen, PolyLineTextPath
from timefmt import clock

WEEKDAY_ORDER = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
ALL = "All"

# Distinct, readable colours for routes (cycled if there are more merchandisers).
PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d",
    "#ea580c", "#4f46e5", "#0d9488", "#be123c", "#ca8a04", "#9333ea", "#0284c7", "#15803d",
    "#b45309", "#c026d3", "#1d4ed8", "#e11d48",
]

# Basemaps that need no API key. Each: (base tiles, attribution, optional labels overlay).
# (CARTO "positron" now needs an API key, so it's not used.)
_ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
TILES = {
    "Light": (_ESRI.format("Canvas/World_Light_Gray_Base"), "Tiles &copy; Esri",
              _ESRI.format("Canvas/World_Light_Gray_Reference")),
    "Streets": ("OpenStreetMap", None, None),
    "Satellite": (_ESRI.format("World_Imagery"), "Tiles &copy; Esri",
                  _ESRI.format("Reference/World_Boundaries_and_Places")),
}

MAP_CSS = """
<style>
  .kpi-row [data-testid="stMetricValue"] { font-size: 1.6rem; }
  .legend-chip { display:inline-flex; align-items:center; gap:6px; margin:2px 10px 2px 0;
                 font-size:.88rem; color:#374151; white-space:nowrap; }
  .legend-dot { width:12px; height:12px; border-radius:50%; display:inline-block;
                box-shadow:0 0 0 2px #fff, 0 0 0 3px rgba(0,0,0,.12); }
</style>
"""


# ======================
# Loading & preparation
# ======================

@st.cache_data(show_spinner=False)
def load_results(xlsx_bytes: bytes) -> Dict[str, object]:
    """Read the scheduler Excel and add helper columns. Works for km and miles outputs."""
    sheets = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=None)
    sched = sheets.get("Schedule", pd.DataFrame()).copy()
    summary = sheets.get("Summary", pd.DataFrame()).copy()

    hop_col = next((c for c in sched.columns if c in ("HopMiles", "HopKM")), None)
    unit = "mi" if hop_col == "HopMiles" else "km"
    sched["Hop"] = pd.to_numeric(sched[hop_col], errors="coerce").fillna(0.0) if hop_col else 0.0
    # home-base plans: drive back to the base after the last stop, and each merchandiser's base
    ret_col = next((c for c in sched.columns if c in ("ReturnMiles", "ReturnKM")), None)
    sched["Ret"] = pd.to_numeric(sched[ret_col], errors="coerce").fillna(0.0) if ret_col else 0.0
    sched["ReturnTravel"] = (pd.to_numeric(sched["ReturnTravel"], errors="coerce").fillna(0.0)
                             if "ReturnTravel" in sched.columns else 0.0)
    for c in ("BaseLat", "BaseLong"):
        sched[c] = pd.to_numeric(sched[c], errors="coerce") if c in sched.columns else np.nan

    for c in ("Lat", "Long", "Duration", "ActualTravel", "Seq"):
        if c in sched.columns:
            sched[c] = pd.to_numeric(sched[c], errors="coerce")
    for c in ("Store", "City", "Merchandiser", "Day"):
        if c in sched.columns:
            sched[c] = sched[c].astype(str)
    if "Cluster" in sched.columns:
        sched["Cluster"] = sched["Cluster"].astype(str)

    parts = sched["Day"].str.extract(r"Week(\d+)-(\w{3})")
    sched["Week"] = pd.to_numeric(parts[0], errors="coerce").fillna(1).astype(int)
    sched["Weekday"] = parts[1].fillna("")
    sched["DayOrder"] = sched["Week"] * 10 + sched["Weekday"].map(WEEKDAY_ORDER).fillna(9).astype(int)

    if not summary.empty and "Day" in summary.columns:
        summary["Merchandiser"] = summary["Merchandiser"].astype(str)
        summary["Day"] = summary["Day"].astype(str)

    return {"schedule": sched, "summary": summary, "unit": unit}


def day_sort_key(day: str):
    m = re.match(r"Week(\d+)-(\w{3})", str(day))
    return (int(m.group(1)), WEEKDAY_ORDER.get(m.group(2), 9)) if m else (999, 9)


def merch_sort_key(name: str):
    m = re.match(r"(.*?)(\d+)$", str(name))
    return (m.group(1), int(m.group(2))) if m else (str(name), 0)


def merch_colors(merchs: List[str]) -> Dict[str, str]:
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(sorted(merchs, key=merch_sort_key))}


def add_times(df: pd.DataFrame, start: dtime) -> pd.DataFrame:
    """Estimated arrival/departure per visit: start of day + travel + time in store, in Seq order."""
    out = df.sort_values(["Merchandiser", "DayOrder", "Seq"]).copy()
    arr, dep, back = [], [], []
    for _, g in out.groupby(["Merchandiser", "Day"], sort=False):
        t = datetime.combine(datetime.today(), start)
        n = len(g)
        for i, (_, r) in enumerate(g.iterrows()):
            t += timedelta(minutes=float(r.get("ActualTravel") or 0.0))
            arr.append(clock(t))
            t += timedelta(minutes=float(r.get("Duration") or 0.0))
            dep.append(clock(t))
            has_base = pd.notna(r.get("BaseLat")) and pd.notna(r.get("BaseLong"))
            if i == n - 1 and has_base:     # home-base plans: time back at the base
                back.append(clock(t + timedelta(minutes=float(r.get("ReturnTravel") or 0.0))))
            else:
                back.append("")
    out["Arrive"] = arr
    out["Leave"] = dep
    out["BackAtBase"] = back
    return out


def _home_icon(color: str) -> folium.DivIcon:
    html = (f'<div style="background:#fff;border:3px solid {color};border-radius:50%;width:32px;height:32px;'
            f'line-height:26px;text-align:center;font-size:17px;box-shadow:0 1px 5px rgba(0,0,0,.4);">🏠</div>')
    return folium.DivIcon(html=html, icon_size=(32, 32), icon_anchor=(16, 16))


def _bases(df: pd.DataFrame) -> pd.DataFrame:
    """One row per merchandiser with a home base: Merchandiser, BaseLat, BaseLong, Area."""
    if "BaseLat" not in df.columns or df["BaseLat"].isna().all():
        return pd.DataFrame(columns=["Merchandiser", "BaseLat", "BaseLong"])
    cols = ["Merchandiser", "BaseLat", "BaseLong"] + (["Area"] if "Area" in df.columns else [])
    return df.dropna(subset=["BaseLat", "BaseLong"])[cols].drop_duplicates(subset=["Merchandiser"])


def _add_home_markers(df: pd.DataFrame, colors: Dict[str, str], layers: Dict[str, folium.FeatureGroup]) -> None:
    for r in _bases(df).itertuples(index=False):
        area = getattr(r, "Area", "")
        tip = f"🏠 Home base of {r.Merchandiser}" + (f" · {area} area" if area else "")
        folium.Marker([r.BaseLat, r.BaseLong], icon=_home_icon(colors.get(r.Merchandiser, "#2563eb")),
                      tooltip=tip, z_index_offset=1000).add_to(layers[r.Merchandiser])


# ======================
# Map building
# ======================

def _base_map(points: pd.DataFrame, tile_name: str) -> folium.Map:
    tiles, attr, labels = TILES[tile_name]
    if points.empty:
        center, zoom = [25.2, 55.3], 10
    else:
        center, zoom = [points["Lat"].mean(), points["Long"].mean()], 14  # 14 = single location
    fmap = folium.Map(location=center, zoom_start=zoom, tiles=tiles, attr=attr, control_scale=True, max_zoom=18)
    if labels:
        folium.TileLayer(labels, attr=attr, overlay=True, control=False, max_zoom=18).add_to(fmap)
    bounds = None
    if not points.empty:
        sw = [float(points["Lat"].min()), float(points["Long"].min())]
        ne = [float(points["Lat"].max()), float(points["Long"].max())]
        if sw != ne:
            bounds = [sw, ne]
            fmap.fit_bounds(bounds, padding=(40, 40), max_zoom=15)
    Fullscreen(position="topleft").add_to(fmap)
    _add_refit_on_show(fmap, bounds)
    return fmap


def _add_refit_on_show(fmap: folium.Map, bounds) -> None:
    """The map is often created while its tab is hidden (size 0), which leaves it blank / mis-zoomed.
    When the map container gets a real size, redraw it and fit the stores again."""
    js = """
    (function () {
      // This runs before folium creates the map object, so look it up when it's needed.
      var b = %(bounds)s, el = document.getElementById('%(name)s');
      if (!el || typeof ResizeObserver === 'undefined') return;
      var hidden = el.clientWidth < 10 || el.clientHeight < 10;
      new ResizeObserver(function () {
        var m = window['%(name)s'];
        var nowHidden = el.clientWidth < 10 || el.clientHeight < 10;
        if (m && !nowHidden) {
          m.invalidateSize();
          if (hidden && b) { m.fitBounds(b, {padding: [40, 40], maxZoom: 15}); }
        }
        hidden = nowHidden;
      }).observe(el);
    })();
    """ % {"name": fmap.get_name(), "bounds": json.dumps(bounds) if bounds else "null"}
    fmap.get_root().script.add_child(folium.Element(js))


def _numbered_icon(n: int, color: str) -> folium.DivIcon:
    html = (f'<div style="background:{color};color:#fff;border:2px solid #fff;border-radius:50%;'
            f'width:26px;height:26px;line-height:22px;text-align:center;font:600 12px/22px system-ui,sans-serif;'
            f'box-shadow:0 1px 4px rgba(0,0,0,.35);">{n}</div>')
    return folium.DivIcon(html=html, icon_size=(26, 26), icon_anchor=(13, 13))


def _popup(rows: List[str]) -> folium.Popup:
    body = "".join(rows)
    return folium.Popup(f'<div style="font:13px system-ui,sans-serif;min-width:190px">{body}</div>', max_width=300)


def _with_bases(pts: pd.DataFrame) -> pd.DataFrame:
    b = _bases(pts).rename(columns={"BaseLat": "Lat", "BaseLong": "Long"})[["Lat", "Long"]]
    return pd.concat([pts[["Lat", "Long"]], b], ignore_index=True)


def build_route_map(df: pd.DataFrame, colors: Dict[str, str], unit: str, tile_name: str, show_lines: bool) -> folium.Map:
    pts = df.dropna(subset=["Lat", "Long"])
    fmap = _base_map(_with_bases(pts), tile_name)
    layers: Dict[str, folium.FeatureGroup] = {}
    for merch in sorted(pts["Merchandiser"].unique(), key=merch_sort_key):
        color = colors[merch]
        g = pts[pts["Merchandiser"] == merch].sort_values(["DayOrder", "Seq"])
        layer = folium.FeatureGroup(name=f'<span style="color:{color}">●</span> {merch}', show=True)
        layers[merch] = layer
        for _, day_g in g.groupby("Day", sort=False):
            rows = list(day_g.itertuples(index=False))
            first, last = rows[0], rows[-1]
            if show_lines and pd.notna(first.BaseLat) and pd.notna(first.BaseLong):
                # home-base plans: dashed lines from the base to the first stop and back from the last stop
                out_tip = (f'<b style="color:{color}">{merch}</b> · {first.Day}<br>🏠 Home → Stop {int(first.Seq)} '
                           f'({first.Store})<br>{first.Hop:.1f} {unit} · {first.ActualTravel:.0f} min · arrive {first.Arrive}')
                back_tip = (f'<b style="color:{color}">{merch}</b> · {last.Day}<br>Stop {int(last.Seq)} ({last.Store}) → 🏠 Home'
                            f'<br>{last.Ret:.1f} {unit} · {last.ReturnTravel:.0f} min · back {last.BackAtBase}')
                for a, b, tip in (((first.BaseLat, first.BaseLong), (first.Lat, first.Long), out_tip),
                                  ((last.Lat, last.Long), (last.BaseLat, last.BaseLong), back_tip)):
                    seg = folium.PolyLine([list(a), list(b)], color=color, weight=3, opacity=0.7, dash_array="8 8",
                                          tooltip=folium.Tooltip(tip, sticky=True))
                    seg.add_to(layer)
                    PolyLineTextPath(seg, "►", center=True, offset=5,
                                     attributes={"fill": color, "font-size": "13", "font-weight": "bold"}).add_to(layer)
            if show_lines:
                # One segment per leg (stop i -> stop i+1) with a direction arrow and a from/to tooltip.
                for a, b in zip(rows, rows[1:]):
                    tip = (f'<b style="color:{color}">{merch}</b> · {b.Day}<br>'
                           f'Stop {int(a.Seq)} → Stop {int(b.Seq)}<br>'
                           f'{a.Store} → {b.Store}<br>'
                           f'{b.Hop:.1f} {unit} · {b.ActualTravel:.0f} min · leave {a.Leave}, arrive {b.Arrive}')
                    seg = folium.PolyLine([[a.Lat, a.Long], [b.Lat, b.Long]], color=color, weight=4,
                                          opacity=0.85, tooltip=folium.Tooltip(tip, sticky=True))
                    seg.add_to(layer)
                    PolyLineTextPath(seg, "►", center=True, offset=5,
                                     attributes={"fill": color, "font-size": "14", "font-weight": "bold"}).add_to(layer)
            for _, r in day_g.iterrows():
                popup = _popup([
                    f'<b style="font-size:14px">{r["Store"]}</b><br>',
                    f'<span style="color:#6b7280">{r["City"]}</span><hr style="margin:6px 0">',
                    f'<b style="color:{color}">{merch}</b> · {r["Day"]} · stop #{int(r["Seq"])}<br>',
                    f'Arrive {r["Arrive"]} · Leave {r["Leave"]}<br>',
                    f'In store {r["Duration"]:.0f} min · Travel {r["ActualTravel"]:.0f} min '
                    f'({r["Hop"]:.1f} {unit})',
                ])
                folium.Marker([r["Lat"], r["Long"]], icon=_numbered_icon(int(r["Seq"]), color),
                              popup=popup, tooltip=f'#{int(r["Seq"])} {r["Store"]} · {r["Arrive"]}').add_to(layer)
    _add_home_markers(pts, colors, layers)
    for merch in layers:
        layers[merch].add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def build_coverage_map(df: pd.DataFrame, colors: Dict[str, str], tile_name: str) -> folium.Map:
    pts = df.dropna(subset=["Lat", "Long"])
    fmap = _base_map(_with_bases(pts), tile_name)
    stores = (pts.groupby(["Store", "City"], as_index=False)
              .agg(Lat=("Lat", "first"), Long=("Long", "first"),
                   Merchandiser=("Merchandiser", lambda s: s.value_counts().idxmax()),
                   Merchs=("Merchandiser", lambda s: ", ".join(sorted(s.unique(), key=merch_sort_key))),
                   Visits=("Day", "size"),
                   Minutes=("Duration", "sum"),
                   Days=("Day", lambda s: ", ".join(sorted(s.unique(), key=day_sort_key)))))
    vmax = max(1, int(stores["Visits"].max())) if not stores.empty else 1
    layers: Dict[str, folium.FeatureGroup] = {}
    for _, r in stores.sort_values("Visits").iterrows():
        merch = r["Merchandiser"]
        color = colors.get(merch, "#2563eb")
        if merch not in layers:
            layers[merch] = folium.FeatureGroup(name=f'<span style="color:{color}">●</span> {merch}', show=True)
        radius = 6 + 10 * (r["Visits"] / vmax) ** 0.5
        popup = _popup([
            f'<b style="font-size:14px">{r["Store"]}</b><br>',
            f'<span style="color:#6b7280">{r["City"]}</span><hr style="margin:6px 0">',
            f'<b style="color:{color}">{r["Merchs"]}</b><br>',
            f'{int(r["Visits"])} visits · {r["Minutes"]:.0f} min in store<br>',
            f'<span style="color:#6b7280;font-size:12px">{r["Days"]}</span>',
        ])
        folium.CircleMarker([r["Lat"], r["Long"]], radius=radius, color="#ffffff", weight=2,
                            fill=True, fill_color=color, fill_opacity=0.85, popup=popup,
                            tooltip=f'{r["Store"]} · {int(r["Visits"])} visits').add_to(layers[merch])
    for m in _bases(pts)["Merchandiser"]:
        if m not in layers:
            c = colors.get(m, "#2563eb")
            layers[m] = folium.FeatureGroup(name=f'<span style="color:{c}">●</span> {m}', show=True)
    _add_home_markers(pts, colors, layers)
    for merch in sorted(layers, key=merch_sort_key):
        layers[merch].add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


# ======================
# Streamlit UI
# ======================

def _legend(colors: Dict[str, str], merchs: List[str]):
    chips = "".join(
        f'<span class="legend-chip"><span class="legend-dot" style="background:{colors[m]}"></span>{m}</span>'
        for m in sorted(merchs, key=merch_sort_key)
    )
    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)


def render_map_tab(xlsx_bytes: Optional[bytes]):
    st.markdown(MAP_CSS, unsafe_allow_html=True)

    with st.expander("Load a schedule file", expanded=xlsx_bytes is None):
        up = st.file_uploader("Open a schedule Excel produced by this app", type=["xlsx"], key="map_upload")
        if up is not None:
            xlsx_bytes = up.getvalue()
    if xlsx_bytes is None:
        st.info("Run the scheduler in the **Generate plan** tab, or load a schedule file above, to see it on the map.")
        return

    data = load_results(xlsx_bytes)
    sched: pd.DataFrame = data["schedule"]
    summary: pd.DataFrame = data["summary"]
    unit: str = data["unit"]
    if sched.empty:
        st.warning("This schedule has no visits.")
        return

    all_merchs = sorted(sched["Merchandiser"].unique(), key=merch_sort_key)
    colors = merch_colors(all_merchs)

    # ---- filters ----
    f1, f2, f3, f4 = st.columns([1, 1.2, 2.2, 1.6])
    weeks = sorted(sched["Week"].unique())
    # Always opens on one week (Week 1), also when another plan is opened; "All weeks" is last.
    week = f1.selectbox("Week", [f"Week {w}" for w in weeks] + [ALL], index=0,
                        format_func=lambda w: "All weeks" if w == ALL else w,
                        key=f"map_week_{hash(xlsx_bytes) & 0xffffffff}")
    week_n = None if week == ALL else int(week.split()[1])
    day_pool = sched if week_n is None else sched[sched["Week"] == week_n]
    day_options = sorted(day_pool["Day"].unique(), key=day_sort_key)
    day_labels = {d: (d.split("-")[1] if week_n is not None else d.replace("Week", "W").replace("-", " ")) for d in day_options}
    day = f2.selectbox("Day", [ALL] + day_options, format_func=lambda d: "All days" if d == ALL else day_labels[d])
    merch_sel = f3.multiselect("Merchandisers", all_merchs, placeholder="All merchandisers")
    # Searchable dropdown: type to filter, pick one or more stores. Label is "Store · City"
    # so same-named stores in different cities stay distinct.
    store_keys = sorted(sched[["Store", "City"]].drop_duplicates().itertuples(index=False, name=None),
                        key=lambda sc: (sc[0].lower(), sc[1].lower()))
    store_sel = f4.multiselect("Stores", store_keys, format_func=lambda sc: f"{sc[0]} · {sc[1]}",
                               placeholder="All stores (type to search)")

    g1, g2, g3, g4 = st.columns([1.6, 1.6, 1, 1])
    city_sel = g1.multiselect("City", sorted(sched["City"].unique()), placeholder="All cities")
    cluster_sel = g2.multiselect("Cluster", sorted(sched["Cluster"].unique(), key=lambda c: (len(c), c)),
                                 placeholder="All clusters") if "Cluster" in sched.columns else []
    tile_name = g3.selectbox("Map style", list(TILES), index=0)
    start_opts = [dtime(h, m) for h in range(5, 13) for m in (0, 15, 30, 45)]
    start = g4.selectbox("Day starts at", start_opts, index=start_opts.index(dtime(9, 0)), format_func=clock)

    df = day_pool if day == ALL else day_pool[day_pool["Day"] == day]
    if merch_sel:
        df = df[df["Merchandiser"].isin(merch_sel)]
    if city_sel:
        df = df[df["City"].isin(city_sel)]
    if cluster_sel:
        df = df[df["Cluster"].isin(cluster_sel)]
    if store_sel:
        keys = set(store_sel)
        df = df[[k in keys for k in zip(df["Store"], df["City"])]]

    if df.empty:
        st.warning("No visits match these filters.")
        return
    df = add_times(df, start)

    # ---- KPIs ----
    util = None
    if not summary.empty and "UtilizationPct" in summary.columns:
        keys = df[["Merchandiser", "Day"]].drop_duplicates()
        s = summary.merge(keys, on=["Merchandiser", "Day"])
        util = float(s["UtilizationPct"].mean()) if not s.empty else None
    st.markdown('<div class="kpi-row">', unsafe_allow_html=True)
    k = st.columns(5)
    k[0].metric("Visits", f"{len(df):,}")
    k[1].metric("Stores", f"{df[['Store', 'City']].drop_duplicates().shape[0]:,}")
    k[2].metric("Merchandisers", f"{df['Merchandiser'].nunique():,}")
    k[3].metric("Travel distance", f"{(df['Hop'] + df['Ret']).sum():,.1f} {unit}",
                help="Includes the drive from and back to the home base when the plan uses home bases.")
    k[4].metric("Avg. day utilization", f"{util:.0f}%" if util is not None else "–")
    st.markdown("</div>", unsafe_allow_html=True)

    # ---- map ----
    v1, v2 = st.columns([2, 3])
    view = v1.radio("View", ["Routes", "Store coverage"], horizontal=True,
                    help="Routes: each merchandiser's visits in order, with arrows. "
                         "Store coverage: one dot per store, sized by number of visits.")
    if view == "Routes":
        show_lines = v2.toggle("Show route lines", value=True)
        tip = "Numbers show the visit order. Hover a line for from → to details; click a stop for arrival time."
        if day == ALL and df[["Merchandiser", "Day"]].drop_duplicates().shape[0] > 10:
            tip += " Tip: pick one day or one merchandiser for a clearer picture."
        st.caption(tip)
        fmap = build_route_map(df, colors, unit, tile_name, show_lines)
    else:
        st.caption("Each dot is a store, coloured by its merchandiser and sized by number of visits.")
        fmap = build_coverage_map(df, colors, tile_name)
    _legend(colors, df["Merchandiser"].unique().tolist())
    # Fixed-height iframe: it keeps its size even while the Map tab is hidden, and the map
    # re-fits itself when it becomes visible (see _add_refit_on_show). New HTML per filter change
    # also means the map always zooms to the stores currently shown.
    components.html(fmap.get_root().render(), height=620)

    no_gps = df[df["Lat"].isna() | df["Long"].isna()]
    if not no_gps.empty:
        st.caption(f"⚠️ {no_gps[['Store', 'City']].drop_duplicates().shape[0]} store(s) have no GPS and aren't on the map.")

    # ---- itinerary table ----
    st.markdown("#### Itinerary")
    merch_rank = {m: i for i, m in enumerate(all_merchs)}
    table = df.assign(_m=df["Merchandiser"].map(merch_rank)).sort_values(["DayOrder", "_m", "Seq"])
    cols = ["Day", "Merchandiser", "Seq", "Store", "City", "Arrive", "Leave", "Duration", "ActualTravel", "Hop"]
    has_home = bool(table["BackAtBase"].astype(str).str.len().gt(0).any()) if "BackAtBase" in table.columns else False
    if has_home:  # home-base plans: drive back after the last stop of each day
        cols += ["Ret", "BackAtBase"]
    table = table[[c for c in cols if c in table.columns]].rename(columns={
        "Seq": "Stop", "Duration": "In store (min)", "ActualTravel": "Travel (min)", "Hop": f"Distance ({unit})",
        "Ret": f"Drive home ({unit})", "BackAtBase": "Back at base"})
    if has_home:
        table[f"Drive home ({unit})"] = table[f"Drive home ({unit})"].where(table["Back at base"] != "", None)
    st.dataframe(
        table, hide_index=True, use_container_width=True, height=min(420, 38 + 35 * len(table)),
        column_config={
            "Travel (min)": st.column_config.NumberColumn(format="%.0f"),
            f"Distance ({unit})": st.column_config.NumberColumn(format="%.1f"),
            f"Drive home ({unit})": st.column_config.NumberColumn(format="%.1f"),
            "In store (min)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    if has_home:
        st.caption("The first stop's travel is the drive from the home base. 'Back at base' is when the day ends.")
    st.download_button("⬇️ Download this view (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name="itinerary_filtered.csv", mime="text/csv")
