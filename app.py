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
PAGE_TITLE = "Smart Merchandiser Planner"
PAGE_ICON = "📅"
PRIMARY_COLOR = "#1b6ef3"
# Options with known bugs (compress days, merge underutilized, min gap) are hidden
# unless SHOW_EXPERIMENTAL=1 is set. Hidden options run with their safe defaults.
SHOW_EXPERIMENTAL = os.environ.get("SHOW_EXPERIMENTAL", "0") == "1"

CSS = """
<style>
  .stApp { background: radial-gradient(1200px 800px at 20% -10%, #f8fbff 0%, white 55%) no-repeat; }
  header[data-testid="stHeader"] { background: transparent; }
  .title h1 { letter-spacing: .3px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:9px; background:#eef2ff; color:#3730a3; font-size:.8rem; margin-left:6px; }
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
        st.error(f"Could not find {SCRIPT_PATH}. Put your scheduler script next to this app or set SCHEDULER_SCRIPT env var.")
        st.stop()

# ===========================
def build_cli_args(params: dict):
    args = ["--input", params["input_path"], "--output", params["output_path"]]

    def add_flag(name: str, value):
        if isinstance(value, bool):
            if value:
                args.append(name)
        elif value not in (None, ""):
            args.extend([name, str(value)])

    add_flag("--units", params["units"])  # km | mi — distances/speed below are in this unit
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

    # NEW: distance scope + min-gap + fast heuristic
    add_flag("--distance_scope", params["distance_scope"])  # all_day | adjacent
    add_flag("--min_gap_days", params["min_gap_days"])       # ✅ new in scheduler
    if params.get("fast", False):
        args.append("--fast")

    # Frequency controls
    add_flag("--frequency_period", params["frequency_period"])  # week | month
    add_flag("--month_weeks", params["month_weeks"])            # 4.345 default

    # Fixed-pool options
    if params["merch_mode"] == "count" and params["merch_count"]:
        add_flag("--merch_count", params["merch_count"])
    elif params["merch_mode"] == "names" and params["merch_names"]:
        add_flag("--merch_names", params["merch_names"])
    if params.get("fixed_strict_capacity", False):
        args.append("--fixed_strict_capacity")

    # Merge & misc
    add_flag("--merge_utilization_threshold", params["merge_utilization_threshold"])
    if params.get("merge_cross_cluster", False):
        args.append("--merge_cross_cluster")

    # NEW: Road distance (land) options
    add_flag("--road_engine", params["road_engine"])  # none | osrm
    if params["road_engine"] != "none":
        add_flag("--router_url", params["router_url"])  # only when using OSRM

    # NEW: Day-KM computation mode (route | table)
    add_flag("--router_mode", params.get("router_mode", "route"))

    # Caching & reproducibility
    add_flag("--cache_precision", params["cache_precision"])  # haversine/geodesic rounding
    if params["verbose"]:
        args.append("--verbose")
    add_flag("--seed", params["seed"])                          # ✅ new in scheduler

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

# --------------
# Simple nav bar
# --------------
def render_linkbar():
    st.markdown(
        f'<div class="linkbar"><a href="#generate">Generate</a><a href="#map">Map</a></div>',
        unsafe_allow_html=True,
    )

# -------------
# HOME / GENERATE VIEW
# -------------
if "view" not in st.session_state:
    st.session_state["view"] = "generate"

st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if st.session_state.get("view") == "map":
    st.title("Map")
    st.write("(Map view content omitted for brevity; unchanged logic for plotting routes and markers.)")
else:
    st.markdown(
        '<div class="title"><h1>Smart Merchandiser Planner <span class="pill">web UI</span></h1>'
        '<p class="small-muted">Upload your Excel, configure options, generate the plan — then jump to the Map view.</p></div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.4, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload input Excel", type=["xlsx", "xls"],
            help="Required columns: City, Store Name, Estimated Minutes per Store, Frequency. Optional: Lat, Long, Cluster, Frequency Period."
        )
        st.caption("Tip: Use a 'Frequency Period' column (week/month) for per-row overrides. Otherwise choose it in the sidebar.")

    with st.sidebar:
        st.header("Parameters")
        unit_choice = st.radio("Distance unit", options=["Kilometers", "Miles"], horizontal=True)
        units = "mi" if unit_choice == "Miles" else "km"
        dist_label = "mi" if units == "mi" else "km"
        speed_label = "mph" if units == "mi" else "km/h"
        weeks = st.number_input("Weeks to schedule", min_value=1, max_value=52, value=4)
        workdays = st.number_input("Workdays per week", min_value=1, max_value=7, value=5)
        daily_capacity = st.number_input("Daily capacity (minutes)", min_value=60, max_value=1440, value=480)
        speed = st.number_input(f"Avg speed ({speed_label})", min_value=1.0, max_value=200.0,
                                value=20.0 if units == "mi" else 30.0)

        default_travel_set = st.toggle("Use fixed travel minutes per hop?", value=False)
        default_travel = None
        if default_travel_set:
            default_travel = st.number_input("Fixed travel minutes per hop", min_value=0.0, max_value=300.0, value=0.0)

        max_km_same_day = st.number_input(f"Max distance between same-day visits ({dist_label})", min_value=0.0, max_value=1000.0,
                                          value=30.0 if units == "mi" else 50.0)
        strict_same_merch = st.checkbox("Strict same merch per store", value=False)

        # Hidden by default: drops visits (see SHOW_EXPERIMENTAL)
        min_gap_days = 0
        if SHOW_EXPERIMENTAL:
            min_gap_days = st.number_input("Minimum gap between same-store visits (workdays)", min_value=0, max_value=60, value=0)

        st.divider(); st.subheader("Clustering")
        cluster_mode = st.selectbox("Cluster mode", options=["kmeans","radius"], index=0)
        clusters = st.text_input("KMeans k (leave blank for auto)", value="")
        cluster_radius_km = st.text_input(f"Radius ({dist_label}) for radius mode", value="")
        distance_model = st.selectbox("Distance model", options=["haversine","geodesic","euclidean"], index=0)

        st.divider(); st.subheader("Distance scope & heuristics")
        distance_scope = st.selectbox("Distance scope", options=["all_day","adjacent"], index=0, help="Whether to consider all hops in a day or only adjacent hops for the daily KM cap.")
        fast = st.checkbox("Enable fast heuristic", value=False)

        st.divider(); st.subheader("Frequency")
        frequency_period = st.selectbox("Default frequency period", options=["week","month"], index=0)
        month_weeks = st.number_input("Weeks per month (for 'month' frequency)", min_value=2.0, max_value=6.0, value=4.345, step=0.001, format="%.3f")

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

        # Hidden by default: can exceed capacity / break weekly frequency (see SHOW_EXPERIMENTAL)
        compress_days = False
        merge_utilization_threshold = 0.0
        merge_cross_cluster = False
        if SHOW_EXPERIMENTAL:
            st.divider(); st.subheader("Post-processing")
            compress_days = st.checkbox(
                "Compress days after scheduling",
                value=False,
                help="Pack each merch's visits into as few days as possible without breaking capacity & distance rules."
            )

            st.divider(); st.subheader("Merge underutilized")
            merge_utilization_threshold = st.slider("Utilization threshold (0 disables)", 0.0, 1.0, 0.0, 0.05)
            merge_cross_cluster = st.checkbox("Allow cross-cluster merge", value=False)

        st.divider(); st.subheader("Road distances & routing")
        road_engine = st.selectbox("Road engine", options=["none","osrm"], index=0)
        router_url = st.text_input("OSRM base URL", value="https://router.project-osrm.org")
        router_mode = st.selectbox("Daily KM computation via OSRM", options=["route","table"], index=0, help="'table' batches hop distances per day and can be faster.")

        st.divider(); st.subheader("Advanced")
        cache_precision = st.slider("Haversine cache precision (decimals)", 0, 7, 5)
        verbose = st.checkbox("Verbose console logs", value=True)
        seed = st.number_input("Random seed", min_value=0, max_value=100000, value=42, step=1)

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
                input_path=in_path, output_path=out_path, units=units,
                weeks=weeks, workdays=workdays, daily_capacity=daily_capacity,
                speed=speed, default_travel_set=default_travel_set, default_travel=default_travel,
                max_km_same_day=max_km_same_day, strict_same_merch=strict_same_merch,
                clusters=clusters.strip(), cluster_mode=cluster_mode, cluster_radius_km=cluster_radius_km.strip(),
                distance_model=distance_model, distance_scope=distance_scope, fast=fast,
                frequency_period=frequency_period, month_weeks=month_weeks,
                # Fixed merch pool
                merch_mode=merch_mode, merch_count=merch_count, merch_names=merch_names,
                fixed_strict_capacity=fixed_strict_capacity,
                # ✅ New
                min_gap_days=min_gap_days, seed=seed,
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
                unit_tag = "Miles" if units == "mi" else "KM"
                st.download_button(f"⬇️ Download Excel (Schedule, Summary, Daily{unit_tag}, Weekly_{unit_tag})",
                                   data=xlsx_bytes, file_name=DEFAULT_OUTPUT_NAME,
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
