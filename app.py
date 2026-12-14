#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io, sys, tempfile, subprocess

import pandas as pd
import streamlit as st


from how_it_works_view import render_how_it_works
from timefmt import browser_tz, now_text
from map_view import render_map_tab
from results_view import compute_summary, render_results_summary
from user_auth import accounts_enabled, render_user_badge, require_login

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
  /* Clean look for clients: hide the top-right toolbar (Share, GitHub, Fork, Deploy, ⋮ menu)
     and the coloured line at the very top. The sidebar open/close button stays. */
  [data-testid="stToolbar"], [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
  [data-testid="stMainMenu"], #MainMenu, [data-testid="stDecoration"] { display: none !important; visibility: hidden !important; }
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
    if not params.get("keep_store_together", True):
        args.append("--split_stores")        # a store's visits may go to different merchandisers
    if params.get("partial_stores", False):
        args.append("--partial_stores")      # schedule the visits that fit instead of skipping the store
    if params["clusters"]:
        add_flag("--clusters", params["clusters"])
    add_flag("--cluster_mode", params["cluster_mode"])
    if params["cluster_radius_km"]:
        add_flag("--cluster_radius_km", params["cluster_radius_km"])
    add_flag("--distance_model", params["distance_model"])

    # distance scope + min-gap
    add_flag("--distance_scope", params["distance_scope"])  # all_day | adjacent
    add_flag("--min_gap_days", params["min_gap_days"])

    # Frequency controls
    add_flag("--frequency_period", params["frequency_period"])  # week | month
    add_flag("--month_weeks", params["month_weeks"])            # 4.345 default

    # Fixed-pool options
    if params["merch_mode"] == "count" and params["merch_count"]:
        add_flag("--merch_count", params["merch_count"])
    elif params["merch_mode"] == "names" and params["merch_names"]:
        add_flag("--merch_names", params["merch_names"])

    # Merge & misc
    add_flag("--merge_utilization_threshold", params["merge_utilization_threshold"])
    if params.get("merge_cross_cluster", False):
        args.append("--merge_cross_cluster")

    # NEW: Road distance (land) options
    add_flag("--road_engine", params["road_engine"])  # none | osrm
    add_flag("--home_base", params.get("home_base", "none"))  # none | area
    if params.get("home_base") == "area":
        add_flag("--area_km", params.get("area_km"))
    if params["road_engine"] != "none":
        add_flag("--router_url", params["router_url"])  # only when using OSRM

    # Caching & reproducibility
    add_flag("--cache_precision", params["cache_precision"])  # haversine/geodesic rounding
    if params["verbose"]:
        args.append("--verbose")
    add_flag("--seed", params["seed"])                          # ✅ new in scheduler

    # NEW: compress-days post-pass
    add_flag("--compress_days", params.get("compress_days", False))
    return args

# -------------
# PAGE: Generate plan | Map
# -------------
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# Accounts: with Supabase configured, everyone must log in and plans are saved per user.
# Without it (local mode) the app works as before and nothing is saved.
browser_tz()   # remember the viewer's time zone while the browser reports it (not every rerun does)
user = require_login()
if user:
    render_user_badge(user)
flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash)

st.markdown(
    '<div class="title"><h1>Smart Merchandiser Planner <span class="pill">web UI</span></h1>'
    '<p class="small-muted">Upload your Excel, configure options, generate the plan — then explore it in the Map tab.</p></div>',
    unsafe_allow_html=True
)
if not accounts_enabled():
    st.caption("Local mode: accounts are not configured, so plans are not saved.")

if user:
    tab_plans, tab_generate, tab_map, tab_how = st.tabs(["📁 My plans", "📅 Generate plan", "🗺️ Map", "ℹ️ How it works"])
else:
    tab_plans = None
    tab_generate, tab_map, tab_how = st.tabs(["📅 Generate plan", "🗺️ Map", "ℹ️ How it works"])

with tab_generate:
    col1, col2 = st.columns([1.4, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload input Excel", type=["xlsx", "xls"],
            help="Required columns: City, Store Name, Estimated Minutes per Store, Frequency. Optional: Lat, Long, Cluster, Frequency Period."
        )
        st.caption("Tip: Use a 'Frequency Period' column (week/month) for per-row overrides. Otherwise choose it in the sidebar.")
        plan_name = ""
        if user:
            # Suggest a name when a (new) file is uploaded; afterwards keep what the user typed.
            src = uploaded.name if uploaded is not None else ""
            if st.session_state.get("plan_name_src") != src or "plan_name_input" not in st.session_state:
                st.session_state["plan_name_input"] = (f"{os.path.splitext(src)[0]} · " if src else "Plan · ") + \
                    now_text()
                st.session_state["plan_name_src"] = src
            plan_name = st.text_input("Plan name", key="plan_name_input", max_chars=200,
                                      help="The plan is saved under this name in 📁 My plans when you run it.")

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

        # Hidden by default: drops visits (see SHOW_EXPERIMENTAL)
        min_gap_days = 0
        if SHOW_EXPERIMENTAL:
            min_gap_days = st.number_input("Minimum gap between same-store visits (workdays)", min_value=0, max_value=60, value=0)

        st.divider(); st.subheader("Store rules")
        keep_store_together = st.checkbox(
            "Keep each store with one merchandiser", value=True,
            help="On: all visits to a store are done by the same merchandiser. "
                 "Off: a store's visits may be shared between merchandisers.")
        partial_choice = st.selectbox(
            "If a store's visits don't all fit", ["Skip the whole store", "Schedule the visits that fit"], index=0,
            help="When not all of a store's visits can be placed: either leave all of them unscheduled, "
                 "or schedule the ones that fit and list only the rest as unscheduled.")
        partial_stores = partial_choice == "Schedule the visits that fit"

        st.divider(); st.subheader("Distances")
        distance_model = st.selectbox("Distance model", options=["haversine","geodesic"], index=0,
                                      help="haversine: straight-line distance on a sphere (fast). "
                                           "geodesic: on the Earth's real shape (slightly more precise).")
        distance_scope = st.selectbox("Distance scope", options=["all_day","adjacent"], index=0,
                                      help="all_day: every pair of stores on the same day must be within the max distance. "
                                           "adjacent: only consecutive stops must be.")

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

        st.divider(); st.subheader("Home base")
        home_choice = st.selectbox(
            "Merchandiser home base", options=["Auto per area", "None"], index=0,
            help="Auto per area: nearby cities are grouped into areas; every merchandiser works in one area and "
                 "starts and ends the day at its base (the area's most central store), and the drive from and back "
                 "to the base counts as travel. A store too far for a daily trip gets a merchandiser based there. "
                 "None: days start at the first store and end at the last one (no home trips).")
        home_base = "area" if home_choice == "Auto per area" else "none"
        area_km = st.number_input(
            f"Area size: group cities within ({dist_label})", min_value=1.0, max_value=1000.0,
            value=37.0 if units == "mi" else 60.0, disabled=home_base != "area",
            help="Cities whose centres are within this distance of each other form one area.")

        st.divider()
        # Settings most users never need to change: collapsed by default, defaults apply when closed.
        with st.expander("Advanced settings", expanded=False):
            st.markdown("**Clustering**")
            st.caption("Stores are planned cluster by cluster (nearby stores one after another). "
                       "Clusters only set the planning order; they never decide who serves a store.")
            cluster_mode = st.selectbox("Cluster mode", options=["kmeans","radius"], index=0)
            clusters = st.text_input("KMeans k (leave blank for auto)", value="",
                                     help="Number of clusters. Blank = automatic (√ number of stores).")
            cluster_radius_km = st.text_input(f"Radius ({dist_label}) for radius mode", value="",
                                              help="Radius mode: stores within this distance of each other form a cluster. Required in radius mode.")
            st.markdown("**Technical**")
            cache_precision = st.slider("Haversine cache precision (decimals)", 0, 7, 5)
            verbose = st.checkbox("Verbose console logs", value=True)
            seed = st.number_input("Random seed", min_value=0, max_value=100000, value=42, step=1,
                                   help="Makes KMeans clustering repeatable: same seed, same clusters.")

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
                max_km_same_day=max_km_same_day,
                keep_store_together=keep_store_together, partial_stores=partial_stores,
                clusters=clusters.strip(), cluster_mode=cluster_mode, cluster_radius_km=cluster_radius_km.strip(),
                distance_model=distance_model, distance_scope=distance_scope,
                frequency_period=frequency_period, month_weeks=month_weeks,
                # Fixed merch pool
                merch_mode=merch_mode, merch_count=merch_count, merch_names=merch_names,
                # ✅ New
                min_gap_days=min_gap_days, seed=seed,
                # Merge & misc
                merge_utilization_threshold=merge_utilization_threshold, merge_cross_cluster=merge_cross_cluster,
                # Road distance
                road_engine=road_engine, router_url=router_url,
                home_base=home_base, area_km=area_km,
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
                st.session_state["last_units"] = units
                st.session_state["last_log"] = "".join(lines)
                st.session_state["last_params"] = {k: v for k, v in params.items() if k not in ("input_path", "output_path")}
                st.session_state.pop("plan_current", None)

                if user:  # save automatically to My plans
                    import plans_db
                    saved_params = {k: v for k, v in params.items() if k not in ("input_path", "output_path")}
                    try:
                        saved = plans_db.save_plan(
                            name=plan_name or "Untitled plan", units=units, params=saved_params,
                            summary=compute_summary(xlsx_bytes, units), input_filename=uploaded.name,
                            input_bytes=uploaded.getvalue(), output_bytes=xlsx_bytes,
                            log_text=st.session_state["last_log"])
                        st.session_state["plan_current"] = {"id": saved["id"], "name": saved["name"]}
                        st.session_state.pop("myplans_cache", None)
                        st.session_state.pop("myplans_list", None)  # refresh the plan list
                    except plans_db.SessionExpired:
                        st.session_state["plan_save_error"] = ("Your session expired, so this plan wasn't saved. "
                                                               "Download the Excel below, then log in again.")
                    except Exception as e:
                        st.session_state["plan_save_error"] = f"The plan was created but couldn't be saved: {e}"

    # Result stays available after any later interaction (not only right after Run)
    save_error = st.session_state.pop("plan_save_error", None)
    if save_error:
        st.warning(save_error)
    if st.session_state.get("last_xlsx_bytes"):
        last_units = st.session_state.get("last_units", "km")
        unit_tag = "Miles" if last_units == "mi" else "KM"
        current = st.session_state.get("plan_current")
        if current:
            st.success(f"Saved in 📁 My plans as **{current['name']}**.")
        render_results_summary(st.session_state["last_xlsx_bytes"],
                               st.session_state.get("last_log", ""), last_units)
        d1, d2 = st.columns([1, 1.4])
        d1.download_button(f"⬇️ Download Excel (Schedule, Summary, Daily{unit_tag}, Weekly_{unit_tag})",
                           data=st.session_state["last_xlsx_bytes"], file_name=DEFAULT_OUTPUT_NAME,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.info("Open the **🗺️ Map** tab to see routes on the map, and **ℹ️ How it works** for why the plan "
                "came out this way.")

# Map tab is filled after the Generate tab so a plan created in this run shows up immediately.
with tab_map:
    if user:  # pick any saved plan to show on the map
        from my_plans_view import render_plan_picker
        render_plan_picker()
    render_map_tab(st.session_state.get("last_xlsx_bytes"))

# How it works: the rules use the sidebar's current settings; "Why this result" explains the current plan.
with tab_how:
    _cur = st.session_state.get("plan_current") or {}
    render_how_it_works(
        dict(units=units, dist_label=dist_label, speed_label=speed_label, weeks=weeks, workdays=workdays,
             daily_capacity=daily_capacity, speed=speed, default_travel_set=default_travel_set,
             default_travel=default_travel, max_km_same_day=max_km_same_day, keep_store_together=keep_store_together,
             partial_stores=partial_stores, distance_model=distance_model, distance_scope=distance_scope,
             frequency_period=frequency_period, month_weeks=month_weeks, merch_mode=merch_mode,
             merch_count=merch_count, merch_names=merch_names, road_engine=road_engine, home_base=home_base,
             area_km=area_km, has_accounts=bool(user)),
        st.session_state.get("last_xlsx_bytes"), st.session_state.get("last_units", "km"),
        plan_params=st.session_state.get("last_params"), plan_name=_cur.get("name"))

# My plans is filled last so a plan saved in this run is already in the list.
if tab_plans is not None:
    with tab_plans:
        from my_plans_view import render_my_plans
        render_my_plans()

# "Open on map" in My plans: switch to the Map tab. Streamlit can't select a tab from Python,
# so a tiny script clicks the Map tab button once the page is drawn.
if st.session_state.pop("goto_map", False):
    import streamlit.components.v1 as components
    components.html("""<script>
      (function go(n) {
        const tabs = Array.from(window.parent.document.querySelectorAll('button[data-baseweb="tab"]'));
        const t = tabs.find(b => b.innerText.trim().endsWith("Map"));
        if (t) { t.click(); window.parent.scrollTo(0, 0); } else if (n > 0) { setTimeout(() => go(n - 1), 100); }
      })(40);
    </script>""", height=0)
