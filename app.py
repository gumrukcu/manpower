#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io, sys, re, math, tempfile, subprocess
from hashlib import md5

import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

# ======================
# Config & simple styles
# ======================
SCRIPT_PATH = os.environ.get("SCHEDULER_SCRIPT", "scheduler.py")  # your updated script
DEFAULT_OUTPUT_NAME = "schedule_output.xlsx"
PAGE_TITLE = "Merchandiser Scheduler"
PAGE_ICON = "📅"
PRIMARY_COLOR = "#1b6ef3"

CSS = """
<style>
  .stApp { background: radial-gradient(1200px 800px at 20% -10%, #f8fbff 0%, white 55%) no-repeat; }
  header[data-testid="stHeader"] { background: transparent; }
  .title h1 { letter-spacing: .3px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; background:#eef2ff; color:#3730a3; font-size:.8rem; margin-left:6px; }
  .small-muted { color:#6b7280; font-size:.9rem; }
  .linkbar a { margin-right:12px; text-decoration:none; }
</style>
"""

# =================
# Cached sheet read
# =================
@st.cache_data(show_spinner=False)
def read_sheet(xlsx_bytes, sheet: str):
    with io.BytesIO(xlsx_bytes) as bio:
        return pd.read_excel(bio, sheet_name=sheet)

def _ensure_script_exists():
    if not os.path.exists(SCRIPT_PATH):
        st.error(f"Cannot find scheduler script at '{SCRIPT_PATH}'. Place your script here or set SCHEDULER_SCRIPT.")
        st.stop()

# ===========================
# CLI builder for your script
# ===========================
def build_cli_args(params: dict):
    args = ["--input", params["input_path"], "--output", params["output_path"]]

    def add_flag(name: str, value):
        if isinstance(value, bool):
            if value:
                args.append(name)
        elif value not in (None, ""):
            args.extend([name, str(value)])

    add_flag("--weeks", params["weeks"])
    add_flag("--workdays", params["workdays"])
    add_flag("--daily_capacity", params["daily_capacity"])
    add_flag("--speed", params["speed"])
    if params["default_travel_set"]:
        add_flag("--default_travel", params["default_travel"])
    add_flag("--max_km_same_day", params["max_km_same_day"])
    if params["strict_same_merch"]:
        args.append("--strict_same_merch")
    if params["clusters"]:
        add_flag("--clusters", params["clusters"])
    add_flag("--cluster_mode", params["cluster_mode"])
    if params["cluster_radius_km"]:
        add_flag("--cluster_radius_km", params["cluster_radius_km"])
    add_flag("--distance_model", params["distance_model"])

    # NEW: distance scope + fast heuristic
    add_flag("--distance_scope", params["distance_scope"])  # all_day | adjacent
    if params.get("fast", False):
        args.append("--fast")

    # Frequency controls
    add_flag("--frequency_period", params["frequency_period"])
    add_flag("--month_weeks", params["month_weeks"])

    # Merge controls
    add_flag("--merge_utilization_threshold", params["merge_utilization_threshold"])
    if params["merge_cross_cluster"]:
        args.append("--merge_cross_cluster")

    # NEW: Fixed merch pool
    if params.get("merch_mode") == "count" and params.get("merch_count"):
        add_flag("--merch_count", int(params["merch_count"]))
    elif params.get("merch_mode") == "names" and params.get("merch_names"):
        add_flag("--merch_names", params["merch_names"])
    if params.get("fixed_strict_capacity", False):
        args.append("--fixed_strict_capacity")

    # NEW: Road distance (land) options
    add_flag("--road_engine", params["road_engine"])  # none | osrm
    if params["road_engine"] != "none":
        add_flag("--router_url", params["router_url"])  # only when using OSRM

    # NEW: Day-KM computation mode (route | table)
    add_flag("--router_mode", params.get("router_mode", "route"))

    add_flag("--cache_precision", params["cache_precision"])
    if params["verbose"]:
        args.append("--verbose")
    # NEW: compress-days post-pass
    add_flag("--compress_days", params.get("compress_days", False))
    return args

# ===============
# Map helpers
# ===============
def week_key(day_str: str):
    m = re.search(r"Week(\d+)", str(day_str) if pd.notna(day_str) else "")
    return (int(m.group(1)) if m else 1, str(day_str))

def color_for_merch(name: str):
    h = md5(str(name).encode("utf-8")).hexdigest()
    r = 100 + (int(h[0:2], 16) % 156)
    g = 100 + (int(h[2:4], 16) % 156)
    b = 100 + (int(h[4:6], 16) % 156)
    return "#{:02x}{:02x}{:02x}".format(r, g, b)

def to_numeric_latlon(df: pd.DataFrame):
    for col in ["Lat", "Long"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def fit_bounds(df: pd.DataFrame):
    if df.empty or df["Lat"].isna().all() or df["Long"].isna().all():
        return [[-60, -130], [60, 130]], [0.0, 0.0], 2
    lat_min, lat_max = float(df["Lat"].min()), float(df["Lat"].max())
    lon_min, lon_max = float(df["Long"].min()), float(df["Long"].max())
    center = [(lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0]
    bounds = [[lat_min, lon_min], [lat_max, lon_max]]
    span = max(lat_max - lat_min, lon_max - lon_min, 0.0001)
    zoom = max(2, min(14, int(12 - math.log(max(span, 1e-4), 2) - 1)))
    return bounds, center, zoom

# --- OSRM helpers: draw real road polyline (ferry excluded) ---
@st.cache_data(show_spinner=False, ttl=86400)
def _osrm_segment_geojson(base_url: str, lon1: float, lat1: float, lon2: float, lat2: float,
                          overview: str = "simplified"):
    """Return list of (lat, lon) along the road route from A->B using OSRM /route.
    Falls back to [] on failure. Cached per segment."""
    try:
        import requests
        url = f"{base_url.rstrip('/')}/route/v1/driving/{lon1:.5f},{lat1:.5f};{lon2:.5f},{lat2:.5f}"
        params = {
            "overview": overview,          # "simplified" or "full"
            "geometries": "geojson",
            "steps": "false",
            "alternatives": "false",
            "exclude": "ferry",            # ⛴️ never take ferries
            "continue_straight": "true",
        }
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        data = r.json()
        coords = data["routes"][0]["geometry"]["coordinates"]  # [[lon,lat], ...]
        return [(lat, lon) for lon, lat in coords]
    except Exception:
        return []

def _draw_polyline_real_or_straight(fmap, latlon_points, color: str,
                                    draw_real: bool, router_url: str, overview: str = "simplified"):
    """Draw real road polyline via OSRM when draw_real=True; otherwise straight."""
    if not latlon_points or len(latlon_points) < 2:
        return
    if draw_real and router_url:
        # Build by chaining segment routes (safer than one giant request)
        all_latlon = []
        for (lat1, lon1), (lat2, lon2) in zip(latlon_points[:-1], latlon_points[1:]):
            seg = _osrm_segment_geojson(router_url, lon1, lat1, lon2, lat2, overview=overview)
            if seg:
                if not all_latlon:
                    all_latlon.extend(seg)
                else:
                    all_latlon.extend(seg[1:])  # avoid duplicating junction
            else:
                if not all_latlon:
                    all_latlon.extend([(lat1, lon1), (lat2, lon2)])
                else:
                    all_latlon.append((lat2, lon2))
        folium.PolyLine(all_latlon, color=color, weight=4, opacity=0.95).add_to(fmap)
    else:
        folium.PolyLine(latlon_points, color=color, weight=4, opacity=0.9).add_to(fmap)

def build_leaflet(schedule_df: pd.DataFrame,
                  merch_filter, day_filter, cluster_filter, city_filter,
                  *, draw_real_routes: bool = False, router_url: str = "", overview: str = "simplified"):
    df = schedule_df.copy()
    if "Store" not in df.columns and "Store Name" in df.columns:
        df = df.rename(columns={"Store Name": "Store"})
    df = to_numeric_latlon(df).dropna(subset=["Lat", "Long"])
    df["Merchandiser"] = df["Merchandiser"].astype(str)

    if merch_filter:
        df = df[df["Merchandiser"].isin(merch_filter)]
    if day_filter:
        df = df[df["Day"].astype(str).isin(day_filter)]
    if cluster_filter and "Cluster" in df.columns:
        df = df[df["Cluster"].isin(cluster_filter)]
    if city_filter and "City" in df.columns:
        df = df[df["City"].astype(str).isin(city_filter)]

    bounds, center, zoom = fit_bounds(df)
    fmap = folium.Map(location=center, zoom_start=zoom, tiles="CartoDB Positron")

    for (m_id, day), g in df.sort_values(["Merchandiser", "Day", "Seq"]) \
                            .groupby(["Merchandiser", "Day"], sort=False):
        color = color_for_merch(m_id)
        latlon = [(float(r["Lat"]), float(r["Long"])) for _, r in g.iterrows()]

        # draw polyline: real road via OSRM or straight fallback
        _draw_polyline_real_or_straight(
            fmap, latlon, color,
            draw_real=draw_real_routes, router_url=router_url, overview=overview
        )

        for _, r in g.iterrows():
            folium.CircleMarker(
                location=[float(r["Lat"]), float(r["Long"])],
                radius=4, color=color, fill=True, fill_opacity=1.0,
                tooltip=f'{r.get("Store","")}\n{r.get("City","")}\n{m_id} • Seq {r.get("Seq","")}'
            ).add_to(fmap)

    if bounds != [[-60, -130], [60, 130]]:
        fmap.fit_bounds(bounds, padding=(10, 10))
    return fmap, df

# =========================
# App routing & navigation
# =========================
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

def render_linkbar():
    current = dict(st.query_params)
    def _qs(d): return "&".join(f"{k}={v}" for k, v in d.items() if v is not None)
    st.markdown(
        f'<div class="linkbar">🔗 '
        f'<a href="?{_qs({**current, "view": "home"})}">Home</a> | '
        f'<a href="?{_qs({**current, "view": "map"})}">Map</a>'
        f'</div>', unsafe_allow_html=True
    )

view = st.query_params.get("view", "home")

# -------------
# MAP VIEW (Leaflet only)
# -------------
if view == "map":
    render_linkbar()
    st.markdown(
        '<div class="title"><h1>Map <span class="pill">routes & filters</span></h1>'
        '<p class="small-muted">Visualize routes and filter by cluster → city → merchandiser → day.</p></div>',
        unsafe_allow_html=True
    )

    xlsx_bytes = st.session_state.get("last_xlsx_bytes")
    if xlsx_bytes is None:
        up2 = st.file_uploader("Upload a generated Schedule .xlsx (sheet: 'Schedule')", type=["xlsx"], key="map_uploader")
        if up2 is not None:
            xlsx_bytes = up2.read()

    if xlsx_bytes is None:
        st.stop()

    try:
        sched_df = read_sheet(xlsx_bytes, "Schedule")
    except Exception as e:
        st.error(f"Could not read 'Schedule' sheet: {e}")
        st.stop()

    required_cols = {"Lat", "Long", "Merchandiser", "Day", "Seq"}
    if not required_cols.issubset(sched_df.columns):
        st.warning(f"'Schedule' must include: {sorted(required_cols)}.")
        st.dataframe(sched_df.head())
        st.stop()

    def multiselect_cascade(label, key, options, *, default_all=True, dependents=(), sort_key=None):
        opts = list(options) if options is not None else []
        if sort_key:
            opts = sorted(opts, key=sort_key)
        else:
            opts = sorted(opts)
        prev = st.session_state.get(key)
        if prev is None or any(v not in opts for v in prev or []):
            st.session_state[key] = opts if default_all else []
        val = st.multiselect(label, opts, default=st.session_state[key], key=key)
        if set(val) != set(prev or []):
            for dep in dependents:
                st.session_state.pop(dep, None)
            st.rerun()
        return val

    df_all = sched_df.copy()
    df_all["Merchandiser"] = df_all["Merchandiser"].astype(str)
    if "City" in df_all.columns:
        df_all["City"] = df_all["City"].astype(str)
    if "Cluster" in df_all.columns:
        df_all["Cluster"] = pd.to_numeric(df_all["Cluster"], errors="coerce")

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])

    with c1:
        cluster_opts = []
        if "Cluster" in df_all.columns:
            cluster_opts = [int(c) for c in df_all["Cluster"].dropna().unique().tolist()]
        sel_clusters = multiselect_cascade(
            "Clusters", "sel_clusters", cluster_opts,
            default_all=True,
            dependents=("sel_cities", "sel_merch", "sel_days"),
        )
    df_c1 = df_all[df_all["Cluster"].isin(sel_clusters)] if sel_clusters else df_all

    with c2:
        city_opts = df_c1["City"].dropna().unique().tolist() if "City" in df_c1.columns else []
        sel_cities = multiselect_cascade(
            "Cities", "sel_cities", city_opts,
            default_all=True,
            dependents=("sel_merch", "sel_days"),
        )
    df_c2 = df_c1[df_c1["City"].isin(sel_cities)] if sel_cities else df_c1

    with c3:
        merch_opts = df_c2["Merchandiser"].dropna().unique().tolist()
        sel_merch = multiselect_cascade(
            "Merchandisers", "sel_merch", merch_opts,
            default_all=True,
            dependents=("sel_days",),
        )
    df_c3 = df_c2[df_c2["Merchandiser"].isin(sel_merch)] if sel_merch else df_c2

    with c4:
        day_opts = df_c3["Day"].astype(str).dropna().unique().tolist()
        sel_days = multiselect_cascade(
            "Days", "sel_days", day_opts,
            default_all=True,
            dependents=(),
            sort_key=week_key,
        )

    # --- draw-mode controls (only for Map view) ---
    cc1, cc2, cc3 = st.columns([1, 1.4, 1])
    with cc1:
        draw_real_routes = st.toggle("Draw road routes (OSRM)", value=False,
                                     help="When on, polylines follow the OSRM driving route (no ferries).")
    with cc2:
        router_url_map = st.text_input("OSRM URL for map", value="http://localhost:5050",
                                       help="Used only for drawing on the map.")
    with cc3:
        overview = st.selectbox("Detail", options=["simplified", "full"], index=0,
                                help="Polyline detail from OSRM. 'simplified' is faster.")

    fmap, filtered_df = build_leaflet(
        sched_df,
        merch_filter=sel_merch,
        day_filter=sel_days,
        cluster_filter=sel_clusters,
        city_filter=sel_cities,
        draw_real_routes=draw_real_routes,
        router_url=router_url_map,
        overview=overview,
    )
    st_folium(fmap, width=None, height=650)

    st.caption(
        f"{len(filtered_df)} stops shown • "
        f"{len(filtered_df[['Merchandiser','Day']].drop_duplicates())} day-routes • "
        f"Draw mode: {'OSRM road' if draw_real_routes else 'straight'}"
    )

# -------------
# HOME / GENERATE VIEW
# -------------
else:
    render_linkbar()
    st.markdown(
        '<div class="title"><h1>Merchandiser Scheduler <span class="pill">web UI</span></h1>'
        '<p class="small-muted">Upload your Excel, configure options, generate the plan — then jump to the Map view.</p></div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.4, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload input Excel", type=["xlsx", "xls"],
            help="Required columns: City, Store Name, Estimated Duration In a store, Frequency. Optional: Lat, Long, Cluster, Frequency Period."
        )
        st.caption("Tip: Use a 'Frequency Period' column (week/month) for per-row overrides. Otherwise choose it in the sidebar.")

    with st.sidebar:
        st.header("Parameters")
        weeks = st.number_input("Weeks to schedule", min_value=1, max_value=52, value=4)
        workdays = st.number_input("Workdays per week", min_value=1, max_value=7, value=5)
        daily_capacity = st.number_input("Daily capacity (minutes)", min_value=60, max_value=1440, value=480)
        speed = st.number_input("Avg speed (km/h)", min_value=1.0, max_value=200.0, value=30.0)

        default_travel_set = st.toggle("Use fixed travel minutes per hop?", value=False)
        default_travel = None
        if default_travel_set:
            default_travel = st.number_input("Fixed travel minutes per hop", min_value=0.0, max_value=300.0, value=0.0)

        max_km_same_day = st.number_input("Max distance between same-day visits (km)", min_value=0.0, max_value=1000.0, value=50.0)
        strict_same_merch = st.checkbox("Strict same merch per store", value=False)

        st.divider(); st.subheader("Clustering")
        cluster_mode = st.selectbox("Cluster mode", options=["kmeans","radius"], index=0)
        clusters = st.text_input("KMeans k (leave blank for auto)", value="")
        cluster_radius_km = st.text_input("Radius (km) for DBSCAN (if radius mode)", value="")

        st.divider(); st.subheader("Distance & Frequency")
        distance_model = st.selectbox("Distance model (fallback)", options=["haversine","euclidean","geodesic"], index=0,
                                      help="Used when road routing is off or unavailable.")
        distance_scope = st.selectbox("Same-day distance scope", options=["all_day","adjacent"], index=0,
                                      help="adjacent = only compare with previous stop; all_day = compare with every same-day stop.")
        fast = st.checkbox("Fast placement heuristic", value=True, help="Prefer lighter days first when placing visits.")
        frequency_period = st.selectbox("Interpret 'Frequency' values as", options=["week","month"], index=0)
        month_weeks = st.number_input("Weeks per month (used when 'month')", min_value=1.0, max_value=6.0, value=4.345, step=0.005, format="%.3f")

        st.divider(); st.subheader("Road distance (land)")
        use_road = st.checkbox("Use road-network distance (OSRM)", value=False,
                               help="When enabled, the planner queries OSRM driving distance (ferries excluded).")
        if use_road:
            road_engine = "osrm"
            router_url = st.text_input("OSRM router URL", value="http://localhost:5050")
            router_mode = st.selectbox("Day KM mode", options=["table","route"], index=0,
                                       help="How day hop distances are computed in reports. 'table' batches hops and is faster.")
        else:
            road_engine = "none"
            router_url = ""
            router_mode = "route"

        st.divider(); st.subheader("Merchandisers (optional)")
        use_fixed_pool = st.checkbox("Use a fixed merch pool (exact count or explicit names)", value=False)
        merch_mode = None
        merch_count = None
        merch_names = None
        if use_fixed_pool:
            merch_mode = st.radio("Pool mode", options=["By count","By names"], horizontal=True)
            if merch_mode == "By count":
                merch_count = st.number_input("Merchandiser count", min_value=1, max_value=500, value=10, step=1)
                merch_mode = "count"
            else:
                merch_names_text = st.text_area(
                    "Comma-separated merch names",
                    placeholder="e.g. TeamA, TeamB, TeamC",
                    height=80
                )
                names = [s.strip() for s in (merch_names_text or "").replace("\n", ",").split(",") if s.strip()]
                merch_names = ",".join(names) if names else ""
                merch_mode = "names"
            fixed_strict_capacity = st.checkbox("Never exceed daily capacity (skip extra visits)", value=False)
        else:
            fixed_strict_capacity = False

        st.divider(); st.subheader("Post-processing")
        compress_days = st.checkbox(
            "Compress days after scheduling",
            value=False,
            help="Pack each merch's visits into as few days as possible without breaking capacity & distance rules."
        )

        st.divider(); st.subheader("Merge underutilized")
        merge_utilization_threshold = st.slider("Utilization threshold (0 disables)", 0.0, 1.0, 0.0, 0.05)
        merge_cross_cluster = st.checkbox("Allow cross-cluster merge", value=False)

        st.divider()
        cache_precision = st.slider("Haversine cache precision (decimals)", 0, 7, 5)
        verbose = st.checkbox("Verbose console logs", value=True)

    st.markdown("### Run\nConfigure options, then click Run.")
    run = st.button("Run Scheduler", type="primary", use_container_width=True, disabled=(uploaded is None))

    if run and uploaded is not None:
        _ensure_script_exists()
        with st.status("Running scheduler…", expanded=True) as status:
            tmpdir = tempfile.mkdtemp(prefix="sched_app_")
            in_path = os.path.join(tmpdir, uploaded.name)
            out_path = os.path.join(tmpdir, DEFAULT_OUTPUT_NAME)
            with open(in_path, "wb") as f:
                f.write(uploaded.getbuffer())

            params = dict(
                input_path=in_path, output_path=out_path,
                weeks=weeks, workdays=workdays, daily_capacity=daily_capacity,
                speed=speed, default_travel_set=default_travel_set, default_travel=default_travel,
                max_km_same_day=max_km_same_day, strict_same_merch=strict_same_merch,
                clusters=clusters.strip(), cluster_mode=cluster_mode, cluster_radius_km=cluster_radius_km.strip(),
                distance_model=distance_model, distance_scope=distance_scope, fast=fast,
                frequency_period=frequency_period, month_weeks=month_weeks,
                # Fixed merch pool
                merch_mode=merch_mode, merch_count=merch_count, merch_names=merch_names,
                fixed_strict_capacity=fixed_strict_capacity,
                # Merge & misc
                merge_utilization_threshold=merge_utilization_threshold, merge_cross_cluster=merge_cross_cluster,
                # Road distance + report hop mode
                road_engine=road_engine, router_url=router_url, router_mode=router_mode,
                cache_precision=cache_precision, verbose=verbose,
                compress_days=compress_days,
            )
            cli_args = [sys.executable, SCRIPT_PATH] + build_cli_args(params)
            st.write("**Command**:", " ".join(cli_args))

            proc = subprocess.Popen(cli_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            lines, placeholder = [], st.empty()
            for line in iter(proc.stdout.readline, ''):
                lines.append(line)
                placeholder.code("".join(lines), language="bash")
            proc.stdout.close()
            ret = proc.wait()

            if ret != 0:
                status.update(label=f"Script exited with code {ret}", state="error", expanded=True)
                st.error("The scheduler reported an error. Check logs above.")
            else:
                status.update(label="Done!", state="complete", expanded=False)
                with open(out_path, "rb") as f:
                    xlsx_bytes = f.read()
                st.session_state["last_xlsx_bytes"] = xlsx_bytes

                st.success("Schedule generated.")
                st.download_button("⬇️ Download Excel (Schedule, Summary, DailyKM, Weekly_KM)",
                                   data=xlsx_bytes, file_name=DEFAULT_OUTPUT_NAME,
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
